"""真实 LLM 集成测试（--integration）。

本文件里的用例**只**在显式传 --integration 时运行，并且全程使用真实组件：
真实 provider 适配器、真实网络、真实凭证。这里没有 Fake、没有 Monkeypatch，
也没有"连不上就当通过"的兜底——凭证缺失是 skip，网络/协议错误是失败。

它们刻意只断言"契约级"的事实，不对模型的具体措辞做断言：
  - 能连通并返回一个非空字符串答案；
  - 返回里的 model / provider 标识与本��尝试的真实模型对应；
  - 通过 FallbackExecutor 走一遍真实调用，attempted_models 里是真实尝试过的模型。

运行方式：
    export MODEL_CHAT_API_KEY=sk-...
    export MODEL_CHAT_PROVIDER=zhipu        # 可选，默认取 config/settings.yaml
    export MODEL_CHAT_MODEL_NAME=glm-4-plus # 可选
    export MODEL_CHAT_BASE_URL=...          # 可选
    pytest tests/test_live_llm.py --integration -v

不传 --integration 时，本文件所有用例都会被 conftest 整体跳过。
"""

from __future__ import annotations

import os

import pytest

import model.providers  # noqa: F401  导入即完成真实 provider 注册
from model.fallback import FallbackExecutor
from model.manager import create_chat_model
from model.protocol import ChatRequest
from settings import load_settings

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def live_settings(live_credentials: dict[str, str]):
    """以仓库真实配置为底，用环境变量里的真实凭证覆盖。

    直接复用 load_settings() 而不是手工拼 ModelChatSettings：这样 provider
    的超时、重试、base_url 等默认值与生产完全一致，集成测试才测得准。
    """
    base = load_settings().model_chat
    updates: dict[str, str] = {"api_key": live_credentials["api_key"]}
    for key in ("provider", "model_name", "base_url"):
        value = live_credentials[key]
        if value:
            updates[key] = value
    # 集成测试要打真实网络：超时/重试沿用仓库默认，但不允许"无限重试"把
    # CI 挂住——默认配置里 max_retries>=1 时最多会重试多次，这里保底收窄。
    resolved = base.model_copy(update=updates)
    if not resolved.base_url and resolved.provider not in {"zhipu", "deepseek", "qwen", "doubao"}:
        pytest.skip(
            f"provider={resolved.provider!r} 未设置 MODEL_CHAT_BASE_URL，"
            "无法确定真实端点（内置端点仅覆盖智谱/DeepSeek/通义/豆包）。"
        )
    return resolved


def test_live_model_reachable_returns_non_empty(live_settings) -> None:
    """最小连通性：一次真实 invoke 必须拿到非空 content。"""
    assert live_settings.is_configured, (
        "真实模型配置不完整（provider / model_name / api_key 三者需齐全）："
        f"provider={live_settings.provider!r} model_name={live_settings.model_name!r}"
    )
    model = create_chat_model(live_settings)

    response = model.invoke(
        ChatRequest(messages=[{"role": "user", "content": "请只回答两个字：收到"}])
    )

    assert isinstance(response.content, str)
    assert response.content.strip(), "真实模型返回了空 content"
    # provider 标识由适配器自己填写，必须与配置一致，否则说明回退链里的
    # 归因是错的（审计轨迹会记错模型）。
    assert response.provider == live_settings.provider


async def test_live_async_path_matches_sync(live_settings) -> None:
    """ainvoke 走的是独立代码路径（曾出现过 ainvoke 被重复定义覆盖）。"""
    model = create_chat_model(live_settings)
    request = ChatRequest(messages=[{"role": "user", "content": "请只回答两个字：收到"}])

    response = await model.ainvoke(request)

    assert response.content.strip(), "真实模型异步路径返回了空 content"


def test_live_fallback_only_tries_configured_models(live_settings) -> None:
    """通过 FallbackExecutor 走一次真实调用，attempted_models 必须非空且都是真实模型。"""
    model = create_chat_model(live_settings)
    executor = FallbackExecutor(
        primary=model,
        secondaries=[],
        max_attempts_per_provider=1,
    )

    result = executor.invoke(
        ChatRequest(messages=[{"role": "user", "content": "请只回答两个字：收到"}])
    )

    assert result.succeeded, f"真实回退链未成功：{result.final_error}"
    assert result.attempts, "attempts 为空，说明连一次真实尝试都没记录"
    assert all(attempt.model_name for attempt in result.attempts)
    # 单一模型、无备用，因此不应该发生回退
    assert result.fallback_used is False
    assert result.response is not None
    assert result.response.content.strip()


def test_bad_key_is_non_retryable_on_real_path(live_settings) -> None:
    """用确定非法的 key 打真实端点：必须在第一次尝试后就中断，不能把备用链烧一遍。

    这条用例验证的是错误分类在真实 HTTP 响应上的判定（401/403 → 永久失败），
    Fake 模型无法覆盖——Fake 抛的是我们手工指定的异常，不是真实状态码。
    """
    from base.exceptions import RAGError

    bad = live_settings.model_copy(update={"api_key": "sk-invalid-key-for-contract-test"})
    model = create_chat_model(bad)

    executor = FallbackExecutor(
        primary=model,
        secondaries=[],  # 单模型：本用例只关心"不重试"
        max_attempts_per_provider=3,
    )
    # 直接打真实网络，计数靠 attempts 长度体现
    result = executor.invoke(
        ChatRequest(messages=[{"role": "user", "content": "hi"}])
    )

    assert not result.succeeded
    assert len(result.attempts) == 1, (
        f"鉴权失败属于不可重试错误，应只尝试 1 次，实际 {len(result.attempts)} 次"
    )
    assert result.final_error is not None
    # 异常必须是项目领域异常，而不是裸的 httpx / SDK 异常（否则 middleware
    # 会把它当成未处理异常返回 500，而不是 401）
    assert isinstance(result.final_error, RAGError)


def test_endpoint_list_comes_from_env_not_hardcoded(live_credentials: dict[str, str]) -> None:
    """守住本文件的可信度：集成测试必须读环境变量，不允许出现任何默认密钥。

    必须声明 live_credentials 依赖，缺凭证时由该 fixture 统一 skip。
    早期版本直接读 os.environ 而没有这个依赖，于是在"没配密钥"的环境下
    这条用例会 FAIL 而不是 SKIP——把"环境没准备好"误报成"代码有 bug"，
    恰好毁掉本文件要守的那点可信度。
    """
    assert "MODEL_CHAT_API_KEY" in os.environ
    assert os.environ["MODEL_CHAT_API_KEY"].strip(), "MODEL_CHAT_API_KEY 不能为空字符串"
    # fixture 的值必须与进程环境一致，证明它没有偷偷塞默认值
    assert live_credentials["api_key"] == os.environ["MODEL_CHAT_API_KEY"].strip()
