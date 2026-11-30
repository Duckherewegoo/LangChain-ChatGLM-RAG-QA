"""pytest 共享 Fixture 与确定性 Fake 实现。

两套运行模式，由 --integration 开关选择，二者互斥：

默认（不传 --integration）：只跑确定性测试。模型是注册表里的 FakeChatModel，
向量库与 Embedding 都是进程内内存实现，不联网、不下载模型、不需要凭证。
CI 与本地开发走这条路径。

传 --integration：只跑标记为 integration 的用例，并且**强制真实**——
FakeChatModel 不再注册，任何不小心用了 Fake 的用例都会在这里失败而不是
悄悄通过。真实凭证来自环境变量（MODEL_CHAT_API_KEY 等），缺失即 skip，
绝不会退化成 Fake。
"""

from __future__ import annotations

import os
import typing

import pytest

from model.protocol import ChatModel, ChatRequest, ChatResponse
from model.registry import is_registered, register_provider
from model.routing_types import (
    ModelRouterSettings,
    ModelRoutingEntry,
    UseCaseBinding,
)
from rag.retrieval import RetrievalPipeline
from rag.service import RAGService
from rag.tools import Guardrails, ToolRegistry, create_rag_tool_registry
from rag.vector_store import SearchResult, VectorRecord
from settings import (
    AgentSettings,
    AppSettings,
    GuardrailsSettings,
    RetrievalSettings,
)

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

_FAKE_PROVIDER = "fake"


def pytest_addoption(parser: pytest.Parser) -> None:
    """注册 --integration 开关。"""
    parser.addoption(
        "--integration",
        action="store_true",
        default=False,
        help=(
            "只运行标记为 @pytest.mark.integration 的用例（真实 LLM / 真实服务）。"
            "不传此参数时，integration 用例会被整体跳过，且全程使用 Fake 组件。"
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """登记自定义 marker，避免 --strict-markers 报错。"""
    config.addinivalue_line(
        "markers",
        "integration: 需要真实外部依赖（真实 LLM / 真实服务）的用例",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """按模式筛选用例，并让"忘了标记"的测试在集成模式下暴露出来。

    - 非集成模式：跳过所有 integration 用例（原因写清楚，便于发现"测试没跑"）。
    - 集成模式：反向跳过所有非 integration 用例。这样一次运行里不可能出现
      "一部分真、一部分假"——要么全真，要么全假。
    """
    integration = config.getoption("--integration")
    skip_integration = pytest.mark.skip(reason="需要 --integration 开关（真实 LLM）")
    skip_unit = pytest.mark.skip(reason="非 integration 用例，本次只跑 --integration")
    for item in items:
        marked = "integration" in item.keywords
        if integration and not marked:
            item.add_marker(skip_unit)
        elif not integration and marked:
            item.add_marker(skip_integration)


class FakeChatModel:
    """确定性 Fake 模型，用于服务和 Agent 测试。

    通过鸭子类型满足 ChatModel 协议，不显式继承 Protocol。
    """

    name = _FAKE_PROVIDER

    def __init__(self, settings: typing.Any) -> None:
        self._settings = settings
        self.tool_calls: list[dict[str, typing.Any]] = []
        self.tools: list[dict[str, typing.Any]] = []
        self.responses: list[ChatResponse] = [
            ChatResponse(
                content="基于资料，答案是42。",
                model=settings.model_name,
                provider=_FAKE_PROVIDER,
            )
        ]

    def bind_tools(self, tools: typing.Sequence[dict[str, typing.Any]]) -> FakeChatModel:
        self.tools = [dict(item) for item in tools]
        return self

    def invoke(self, request: ChatRequest) -> ChatResponse:
        self.tool_calls.append({"messages": list(request.messages), "tools": list(self.tools)})
        if self.responses:
            return self.responses.pop(0)
        return ChatResponse(
            content="完成",
            model=self._settings.model_name,
            provider=_FAKE_PROVIDER,
        )

    async def ainvoke(self, request: ChatRequest) -> ChatResponse:
        return self.invoke(request)


class FakeEmbedder:
    """确定性 Embedding，避免任何网络或磁盘模型加载。

    normalize=True 显式声明，供 fingerprint_embedder 做集合维度治理。
    """

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension
        self.normalize = True

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(index + 1)] * self.dimension for index in range(len(texts))]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("query empty")
        return [1.0] * self.dimension


class FakeVectorStore:
    """内存向量库，忽略 embedding 的真实相似度计算。"""

    def __init__(self, **kwargs: typing.Any) -> None:
        self._records: dict[str, tuple[dict[str, typing.Any], float]] = {}
        self._dimension: int | None = None

    def add(
        self,
        records: Sequence[VectorRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if embeddings:
            self._dimension = len(embeddings[0])
        for record, vector in zip(records, embeddings, strict=False):
            if len(vector) != (self._dimension or len(vector)):
                raise ValueError("embedding dimension mismatch")
            self._records[record.chunk_id] = (record.model_dump(), 0.9)
        return len(records)

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        tenant_id: str = "default",
        top_k: int = 8,
        allowed_sources: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        items: list[SearchResult] = []
        for data, score in self._records.values():
            if data["tenant_id"] != tenant_id:
                continue
            record = VectorRecord(
                **{key: value for key, value in data.items() if key != "text"},
                text=data["text"],
            )
            items.append(SearchResult(record=record, score=score))
        if allowed_sources:
            items = [item for item in items if item.record.source in allowed_sources]
        return items[:top_k]

    def list_all(self) -> list[VectorRecord]:
        return [
            VectorRecord(**{k: v for k, v in data.items() if k != "text"}, text=data["text"])
            for data, _ in self._records.values()
        ]

    def delete_by_document(self, document_id: str, tenant_id: str = "default") -> int:
        target = [chunk_id for chunk_id, (data, _) in self._records.items() if data["document_id"] == document_id]
        for chunk_id in target:
            del self._records[chunk_id]
        return len(target)

    def count(self) -> int:
        """全集合计数；与 ChromaVectorStore.count() 语义一致，不支持按租户。"""
        return len(self._records)

    def dimension(self) -> int | None:
        return self._dimension

    def describe(self) -> dict[str, typing.Any]:
        return {"type": "fake", "collection": "test", "dimension": self._dimension}

    def close(self) -> None:
        return None


@pytest.fixture
def app_settings() -> AppSettings:
    """返回测试安全的最小应用配置。"""
    return AppSettings(
        model_chat={
            "provider": _FAKE_PROVIDER,
            "model_name": "fake-model",
        },
        model_embedding={
            "provider": "local",
            "model_name": "fake-embed",
            "device": "cpu",
            "batch_size": 8,
        },
        retrieval=RetrievalSettings(
            vector_store={
                "type": "chromadb",
                "collection": "test",
                "persist_directory": "./data/index",
            },
            top_k=4,
            fetch_multiplier=2,
            rerank={
                "enabled": False,
                "model_name": "fake-rerank",
                "top_k": 2,
                "min_score": 0.0,
            },
        ),
        agent=AgentSettings(max_iterations=3, max_tool_calls=4),
        guardrails=GuardrailsSettings(max_question_length=500, max_history_messages=4),
        model_router=ModelRouterSettings(
            models={
                "fake-primary": ModelRoutingEntry(
                    name="fake-primary",
                    provider=_FAKE_PROVIDER,
                    model_name="fake-model",
                    api_key=os.environ.get("MODEL_CHAT_API_KEY", "test-key"),
                )
            },
            use_cases={
                "chat": UseCaseBinding(use_case="chat", primary="fake-primary"),
                "agent": UseCaseBinding(use_case="agent", primary="fake-primary"),
            },
            default_use_case="chat",
        ),
    )


def _drop_fake_provider() -> None:
    """只撤销本 fixture 注册的 Fake，不动注册表里的其他条目。

    注册表是模块级全局单例，真实 provider（zhipu / deepseek / qwen ...）由
    src/model/providers/*.py 的**import 副作用**注册。早期实现在 teardown 里
    调用 clear_registry() 全表清空，于是：某个用例先 import 了 providers 模块
    → 真实 provider 进入注册表 → teardown 把整张表清光 → 之后任何按配置解析
    "zhipu" 的用例都以 ConfigurationError 失败。表现为
    test_router_resolves_chat_chain_order 只在全量跑时红、单跑必绿——
    典型的测试间顺序耦合，被测代码本身没有问题。

    这里改为只移除自己登记的名字，别人注册的条目原样留在表里。
    """
    if is_registered(_FAKE_PROVIDER):
        # 注册表没有单条删除 API，取回现有条目后重建除 fake 之外的部分。
        from model import registry as _registry

        with _registry._registry_lock:
            _registry._REGISTRY.pop(_FAKE_PROVIDER, None)


@pytest.fixture(autouse=True)
def _register_fake_provider(request: pytest.FixtureRequest) -> typing.Iterator[None]:
    """注册并清理确定性 Fake 提供者。

    集成模式下**不注册**：这是刻意的防线。如果某个用例在集成模式下仍然
    resolve 到 fake provider，它会因为提供者未注册而直接失败，
    而不是安静地用一个假模型跑出绿色结果。

    teardown 只撤销 fake 自己（见 _drop_fake_provider），不清空整张注册表。
    集成模式下同样如此：真实 provider 残留是**正确**状态——被测代码在集成
    模式下本就该看到环境里真实存在的 provider；把表清空反而会制造
    "凭空少了个 provider"的顺序相关失败。
    """
    if not request.config.getoption("--integration"):
        register_provider(_FAKE_PROVIDER, FakeChatModel)
    try:
        yield
    finally:
        _drop_fake_provider()


@pytest.fixture(scope="session")
def live_credentials() -> dict[str, str]:
    """集成测试所需的真实凭证；缺失则整个集成用例 skip。

    只读环境变量，绝不提供任何默认值——一旦有默认值，就会有人在本地
    跑出一个"通过"的集成测试，而它实际连的是别人的服务或根本没连上。
    """
    api_key = os.environ.get("MODEL_CHAT_API_KEY", "").strip()
    if not api_key:
        pytest.skip("未设置 MODEL_CHAT_API_KEY，跳过真实 LLM 集成测试。")
    return {
        "api_key": api_key,
        "provider": os.environ.get("MODEL_CHAT_PROVIDER", "").strip(),
        "model_name": os.environ.get("MODEL_CHAT_MODEL_NAME", "").strip(),
        "base_url": os.environ.get("MODEL_CHAT_BASE_URL", "").strip(),
    }


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_vector_store() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def populated_vector_store(fake_vector_store: FakeVectorStore) -> FakeVectorStore:
    fake_vector_store.add(
        [
            VectorRecord(
                document_id="doc1",
                chunk_id="doc1#0",
                text="企业知识库答案42。",
                source="a.md",
                tenant_id="tenant-a",
                title="知识A",
            ),
            VectorRecord(
                document_id="doc1",
                chunk_id="doc1#1",
                text="无关内容。",
                source="a.md",
                tenant_id="tenant-a",
                title="知识A",
            ),
            VectorRecord(
                document_id="doc2",
                chunk_id="doc2#0",
                text="另一个租户的机密。",
                source="secret.md",
                tenant_id="tenant-b",
                title="机密",
            ),
        ],
        [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    )
    return fake_vector_store


@pytest.fixture
def retrieval_service(
    app_settings: AppSettings,
    fake_embedder: FakeEmbedder,
    populated_vector_store: FakeVectorStore,
) -> RAGService:
    pipeline = RetrievalPipeline(
        vector_store=populated_vector_store,
        embedder=fake_embedder,
        settings=app_settings.retrieval,
    )
    return RAGService(
        retrieval=pipeline,
        chat_model=FakeChatModel(app_settings.model_chat),
        executor=_single_executor(FakeChatModel(app_settings.model_chat)),
        embedder=fake_embedder,
        settings=app_settings.retrieval,
        guardrails=app_settings.guardrails,
    )


@pytest.fixture
def tool_registry(retrieval_service: RAGService) -> ToolRegistry:
    return create_rag_tool_registry(retrieval_service)


@pytest.fixture
def guardrails(app_settings: AppSettings) -> Guardrails:
    return Guardrails(app_settings.guardrails, agent_settings=app_settings.agent)


def _single_executor(model: ChatModel):
    """构造只包含一个模型、不重试的 FallbackExecutor。"""
    from model.fallback import FallbackExecutor

    return FallbackExecutor(primary=model, secondaries=[], max_attempts_per_provider=1)
