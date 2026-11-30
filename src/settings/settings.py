"""应用配置。

从环境变量、可选的 .env 文件和可选的 YAML 文档加载配置。
优先级：overrides > 环境变量 > YAML > 默认值。
环境变量中 RAG_ 前缀风格最后合并，因此优先于 MODEL_CHAT_ 等扁平风格。

AppSettings 启用 extra="forbid"：YAML 中出现未声明的字段会在启动时报
ConfigurationError，而不是静默忽略。新增配置项时必须同步在此处声明，
避免"配置文件写了但代码不读"的漂移。
"""

from __future__ import annotations

import json
import os
import typing
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from base.exceptions import ConfigurationError
from base.observability import get_logger
from model.routing_types import ModelEmbeddingSettings, ModelRouterSettings

logger = get_logger(__name__)


class ModelChatSettings(BaseModel):
    """单个 LLM 端点的配置。"""

    provider: str = Field(default="", description="提供者标识，如 openai / zhipu / deepseek")
    model_name: str = Field(default="", description="模型标识")
    api_key: str = Field(default="", description="API Key；生产环境从环境变量注入")
    base_url: str | None = Field(default=None, description="可选的自定义端点")
    temperature: float = Field(default=0.2, ge=0.0)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(
        default=2, ge=0,
                description="全局重试预算：每个 provider 的重试次数（不含首次），"
                "实际尝试次数 = max_retries + 1，由 FallbackExecutor 统一消费",
    )
    max_total_attempts: int | None = Field(
        default=None, ge=1,
        description="整条回退链的总尝试次数上限；None 表示只受 max_retries 约束",
    )

    @property
    def is_configured(self) -> bool:
        """三者齐全才视为可用。"""
        return bool(self.provider and self.model_name and self.api_key)


class VectorStoreSettings(BaseModel):
    """向量存储连接配置。"""

    type: str = Field(default="chromadb", description="chromadb | faiss | milvus")
    collection: str = Field(default="enterprise_knowledge")
    collection_strategy: str = Field(
        default="model_fingerprint",
        description="model_fingerprint | model_name",
    )
    max_collection_name_length: int = Field(default=63, ge=1)
    persist_directory: str = Field(default="./data/index")
    hnsw_space: str = Field(default="cosine")


class RerankSettings(BaseModel):
    """重排阶段配置。"""

    enabled: bool = False
    model_name: str = ""
    min_score: float = Field(
        default=0.0, ge=0.0,
        description="重排分数低于此阈值的候选会被丢弃；0 表示不过滤",
    )


class KeywordSettings(BaseModel):
    """关键词检索通道配置。"""

    enabled: bool = False


class FusionSettings(BaseModel):
    """多路结果融合配置。"""

    type: str = Field(default="rrf", description="rrf | weighted | dedupe")
    k: int = Field(default=60, ge=1, description="RRF 常数；仅 type=rrf 时生效")
    weights: dict[str, float] = Field(
        default_factory=dict,
        description="加权融合的各 source 权重；仅 type=weighted 时生效",
    )


class RetrievalSettings(BaseModel):
    """检索阶段的顶层可调参数。"""

    top_k: int = Field(default=5, ge=1, description="最终返回给 LLM 的证据条数")
    fetch_multiplier: int = Field(default=3, ge=1, description="召回放大倍数")
    per_query_top_k: int = Field(default=20, ge=1, description="混合检索每条查询的召回上限")
    query_rewrite: str = Field(
        default="expansion", description="identity | expansion | llm",
    )
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    keyword: KeywordSettings = Field(default_factory=KeywordSettings)
    fusion: FusionSettings = Field(default_factory=FusionSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)


class IngestSettings(BaseModel):
    """文档摄入配置。"""

    chunk_size: int = Field(default=512, ge=1)
    chunk_overlap: int = Field(default=64, ge=0)
    min_characters: int = Field(default=50, ge=1)
    supported_extensions: list[str] = Field(
        default_factory=lambda: ["txt", "md", "json", "pdf", "docx"],
    )
    allowed_roots: list[str] = Field(
        default_factory=list,
        description=(
            "/v1/ingest 允许读取的根目录白名单。空列表表示不限制（仅适合本机开发）。"
            "每条按 os.path.realpath 解析；body.path 解析后的真实路径必须等于某一根或位于其下，"
            "符号链接在解析之后才比较，无法通过软链逃出白名单。"
        ),
    )


class ReviewSettings(BaseModel):
    """答案审核阶段配置。"""

    enabled: bool = True
    use_llm: bool = False
    max_retries: int = Field(default=1, ge=0, description="审核不通过时带反馈重试的次数")
    max_evidence_chars: int = Field(default=4000, ge=0, description="喂给审核器的证据最大字符数")


class AgentSettings(BaseModel):
    """Agent 循环与工具配置。"""

    max_iterations: int = Field(default=8, ge=1, description="reason->tool 最大循环轮次")
    max_tool_calls: int = Field(default=16, ge=1, description="单次请求内工具调用总数上限")
    allowed_tools: list[str] | None = Field(
        default=None,
        description="工具白名单；None 表示当前注册的所有工具均可用，[] 表示全部禁用",
    )
    review: ReviewSettings = Field(default_factory=ReviewSettings)


class GuardrailsSettings(BaseModel):
    """安全护栏配置。"""

    max_question_length: int = Field(default=2000, ge=1)
    max_history_messages: int = Field(default=8, ge=0, description="传入 LLM 的历史消息条数上限")
    prompt_injection_action: str = Field(
        default="reject", description="reject | log | sanitize",
    )


class ObservabilitySettings(BaseModel):
    """日志与指标配置。"""

    metrics_enabled: bool = True
    log_level: str = Field(default="INFO", description="DEBUG | INFO | WARNING | ERROR")


class ApiSettings(BaseModel):
    """HTTP 服务配置。"""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    allowed_origins: list[str] = Field(default_factory=lambda: ["*"])
    auth_token: str = Field(
        default="", description="写操作鉴权 token；空表示不启用"
    )


class AppSettings(BaseModel):
    """从所有来源合并出的根配置对象。

    extra="forbid"：YAML / 环境变量中出现未声明字段时直接报错，
    避免"配置文件写了但代码不读"的静默漂移。
    """

    model_config = ConfigDict(extra="forbid")

    # 部署环境是封闭集合：写错时必须在启动期就抛 ConfigurationError，
    # 而不是让 "dev" 与 "development" 在系统里同时合法却互不等价——
    # 后者只会在某天有人写下 `if app_env == "prod"` 时静默走错分支。
    # 默认值与仓库 config/settings.yaml、config/.env.example 保持一致。
    app_env: typing.Literal["development", "staging", "production"] = Field(
        default="development",
        description="部署环境：development | staging | production。经 /healthz 对外暴露。",
    )
    app_name: str = Field(
        default="enterprise-rag",
        description="应用名，可用 YAML app.name 或 APP_NAME 覆盖",
    )
    log_level: str = Field(default="INFO", description="DEBUG | INFO | WARNING | ERROR")

    model_chat: ModelChatSettings = Field(default_factory=ModelChatSettings)
    model_embedding: ModelEmbeddingSettings = Field(default_factory=ModelEmbeddingSettings)
    model_router: ModelRouterSettings = Field(default_factory=ModelRouterSettings)

    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    guardrails: GuardrailsSettings = Field(default_factory=GuardrailsSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    api: ApiSettings = Field(default_factory=ApiSettings)


# AppSettings 的顶层字段名集合。用于校验 RAG_ 环境变量的首段，
# 在 merge 之前就拦下拼写错误与控制变量，而不是等 extra="forbid" 报一个
# 指向假键的、难以定位的错误。
_TOP_LEVEL_FIELDS: frozenset[str] = frozenset(AppSettings.model_fields)


def load_settings(
    config_path: str | os.PathLike[str] | None = None,
    *,
    overrides: typing.Mapping[str, typing.Any] | None = None,
) -> AppSettings:
    """加载并合并配置。

    优先级：overrides > 环境变量 > YAML > 默认值。
    环境变量中 RAG_ 前缀风格最后合并，因此优先于 MODEL_CHAT_ 等扁平风格。
    """
    sources: list[dict[str, typing.Any]] = []

    yaml_path = _resolve_yaml_path(config_path)
    if yaml_path is not None:
        raw_yaml = _load_yaml_safely(yaml_path)
        sources.append(_normalize_yaml_config(raw_yaml))

    env_overrides = _normalize_env_config(os.environ)
    if env_overrides:
        sources.append(env_overrides)

    rag_overrides = _apply_environment(os.environ)
    if rag_overrides:
        sources.append(rag_overrides)

    if overrides:
        sources.append(dict(overrides))

    merged = _deep_merge({}, *sources)

    try:
        return AppSettings(**merged)
    except ValidationError as exc:
        raise ConfigurationError(f"配置校验失败: {exc}") from exc


def _resolve_yaml_path(config_path: str | os.PathLike[str] | None) -> Path | None:
    """按显式参数 → 环境变量 → 项目默认路径 → CWD 的顺序解析 YAML 路径。"""
    if config_path:
        candidate = Path(config_path).expanduser()
        if not candidate.exists():
            raise ConfigurationError(f"配置路径不存在: {candidate}")
        return candidate

    env_path = os.environ.get("RAG_CONFIG") or os.environ.get("APP_SETTINGS_YAML_FILE")
    if env_path:
        candidate = Path(env_path).expanduser()
        if not candidate.is_absolute():                    # 相对 RAG_CONFIG 相对仓库根解析
            candidate = Path(__file__).resolve().parents[2] / candidate
        if not candidate.exists():
            raise ConfigurationError(f"RAG_CONFIG 指定的文件不存在: {candidate}")
        return candidate

    # src/settings/settings.py → parents[2] 为仓库根。
    for root in (Path(__file__).resolve().parents[2], Path.cwd()):
        candidate = root / "config" / "settings.yaml"
        if candidate.exists():
            return candidate

    # 走到这里是"全项目零配置运行"：所有值取 pydantic 默认值。
    # 不抛异常（允许纯环境变量启动)
    logger.warning(
        "未找到 config/settings.yaml，全部使用内置默认值 | 搜索根=%s | 可通过 RAG_CONFIG 显式指定",
        Path(__file__).resolve().parents[2],
    )
    return None

def _load_yaml_safely(path: Path) -> dict[str, typing.Any]:
    """读取 YAML 文件；解析失败或顶层非 dict 时抛出 ConfigurationError。"""
    try:
        with path.open(encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"YAML 配置解析失败 | path={path} | error={exc}") from exc
    except OSError as exc:
        raise ConfigurationError(f"YAML 文件读取失败 | path={path} | error={exc}") from exc

    if not isinstance(document, dict):
        raise ConfigurationError(
            f"YAML 顶层必须是映射（dict），实际为 {type(document).__name__} | path={path}"
        )
    return document


def _normalize_yaml_config(raw: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """将 YAML 中的习惯写法（app, model.chat, security）归一化为 AppSettings 的扁平字段。"""
    result = dict(raw)

    app_cfg = result.pop("app", {})
    if app_cfg is None:
        app_cfg = {}
    elif not isinstance(app_cfg, dict):
        logger.warning("YAML 字段 app 不是映射，已忽略 | value=%r", app_cfg)
        app_cfg = {}
    if "name" in app_cfg:
        result.setdefault("app_name", app_cfg["name"])
    if "env" in app_cfg:
        result.setdefault("app_env", app_cfg["env"])
    api = result.setdefault("api", {})
    if "host" in app_cfg:
        api.setdefault("host", app_cfg["host"])
    if "port" in app_cfg:
        api.setdefault("port", app_cfg["port"])

    model_cfg = result.pop("model", {})
    if model_cfg is None:
        model_cfg = {}
    elif not isinstance(model_cfg, dict):
        logger.warning("YAML 字段 model 不是映射，已忽略 | value=%r", model_cfg)
        model_cfg = {}
    if "chat" in model_cfg:
        result.setdefault("model_chat", model_cfg["chat"])
    if "embedding" in model_cfg:
        result.setdefault("model_embedding", model_cfg["embedding"])

    security_cfg = result.pop("security", {})
    if security_cfg is None:
        security_cfg = {}
    elif not isinstance(security_cfg, dict):
        logger.warning("YAML 字段 security 不是映射，已忽略 | value=%r", security_cfg)
        security_cfg = {}
    if security_cfg:
        result.setdefault("guardrails", security_cfg)

    return result


def _normalize_env_config(env: typing.Mapping[str, str]) -> dict[str, typing.Any]:
    """将 .env 中的扁平键名映射到 AppSettings 的嵌套字段。"""
    result: dict[str, typing.Any] = {}

    def _set_nested(keys: list[str], value: typing.Any) -> None:
        cursor = result
        for k in keys[:-1]:
            cursor = cursor.setdefault(k, {})
        cursor[keys[-1]] = value

    for key, val in env.items():
        if key == "APP_ENV":
            _set_nested(["app_env"], val)
        elif key == "APP_NAME":
            _set_nested(["app_name"], val)
        elif key == "APP_LOG_LEVEL":
            _set_nested(["log_level"], val)
        elif key == "APP_HOST":
            _set_nested(["api", "host"], val)
        elif key == "APP_PORT":
            _set_nested(["api", "port"], _coerce_env_value(val))
        elif key.startswith("MODEL_CHAT_"):
            field = key[len("MODEL_CHAT_"):].lower()
            _set_nested(["model_chat", field], _coerce_env_value(val))
        elif key.startswith("MODEL_EMBED_"):
            field = key[len("MODEL_EMBED_"):].lower()
            _set_nested(["model_embedding", field], _coerce_env_value(val))
        elif key.startswith("RETRIEVAL_"):
            field = key[len("RETRIEVAL_"):].lower()
            if field.startswith("rerank_"):
                _set_nested(["retrieval", "rerank", field[7:]], _coerce_env_value(val))
            elif field.startswith("vector_store_"):
                _set_nested(["retrieval", "vector_store", field[13:]], _coerce_env_value(val))
            elif field.startswith("fusion_"):
                _set_nested(["retrieval", "fusion", field[7:]], _coerce_env_value(val))
            elif field.startswith("keyword_"):
                _set_nested(["retrieval", "keyword", field[8:]], _coerce_env_value(val))
            else:
                _set_nested(["retrieval", field], _coerce_env_value(val))
        elif key.startswith("AGENT_"):
            field = key[len("AGENT_"):].lower()
            if field == "allowed_tools":
                _set_nested(
                    ["agent", field],
                    [s.strip() for s in val.split(",") if s.strip()],
                )
            else:
                _set_nested(["agent", field], _coerce_env_value(val))
        elif key.startswith("SECURITY_"):
            field = key[len("SECURITY_"):].lower()
            _set_nested(["guardrails", field], _coerce_env_value(val))

    return result


# 加载器自身的控制变量，不是配置项。它们带 RAG_ 前缀，但绝不能被翻译进
# AppSettings——否则 RAG_CONFIG=config/settings.yaml 会被 split("__") 成段名
# "config"，凭空造出一个 AppSettings 不认识、又被 extra="forbid" 拒绝的顶层键，
# 启动直接报 ConfigurationError（配置路径越正常，反而越启动不了）。
_ENV_CONTROL_KEYS = frozenset({"RAG_CONFIG", "APP_SETTINGS_YAML_FILE"})


def _apply_environment(env: typing.Mapping[str, str]) -> dict[str, typing.Any]:
    """将 RAG_ 前缀的扁平环境变量翻译成 AppSettings 期望的嵌套结构。

    例如 RAG_MODEL_CHAT__API_KEY=sk-xxx 会变成
        {"model_chat": {"api_key": "sk-xxx"}}

    控制变量（RAG_CONFIG / APP_SETTINGS_YAML_FILE）在此跳过：它们已在
    _resolve_yaml_path 中消费过，不属于配置数据。
    """
    result: dict[str, typing.Any] = {}
    prefix = "RAG_"

    for key, raw in env.items():
        if key in _ENV_CONTROL_KEYS:
            continue
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].lower().split("__")
        if not parts[0]:
            continue
        # 首段必须是 AppSettings 真实存在的顶层字段，否则这个变量是误用
        # （例如 RAG_CONFIG 之类的控制变量、或拼写错误的段名）。
        # 静默塞进去只会在 _deep_merge 之后被 extra="forbid" 拒绝，
        # 报错信息指向 merged 里的假键，排查时极易误导。
        if parts[0] not in _TOP_LEVEL_FIELDS:
            logger.warning(
                "忽略无法映射到配置的 RAG_ 环境变量 | key=%s | 未知顶层段=%r", key, parts[0]
            )
            continue
        cursor: dict[str, typing.Any] = result
        for segment in parts[:-1]:
            nxt = cursor.setdefault(segment, {})
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[segment] = nxt
            cursor = nxt
        cursor[parts[-1]] = _coerce_env_value(raw)

    return result


def _coerce_env_value(value: str) -> typing.Any:
    """将字符串环境变量尽量还原为 Python 原生类型。"""
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        pass

    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [item.strip() for item in inner.split(",")]

    return value


def _deep_merge(
    base: dict[str, typing.Any], *overrides: dict[str, typing.Any],
) -> dict[str, typing.Any]:
    """递归合并且不修改 base；嵌套字典会逐层合并，非字典值直接覆盖。"""
    result = dict(base)
    for override in overrides:
        if not isinstance(override, dict):
            continue
        for key, value in override.items():
            existing = result.get(key)
            if isinstance(existing, dict) and isinstance(value, dict):
                result[key] = _deep_merge(existing, value)
            else:
                result[key] = value
    return result


__all__ = [
    "AgentSettings",
    "ApiSettings",
    "AppSettings",
    "ConfigurationError",
    "FusionSettings",
    "GuardrailsSettings",
    "IngestSettings",
    "KeywordSettings",
    "ModelChatSettings",
    "ModelEmbeddingSettings",
    "ModelRouterSettings",
    "ObservabilitySettings",
    "RerankSettings",
    "RetrievalSettings",
    "ReviewSettings",
    "VectorStoreSettings",
    "load_settings",
]
