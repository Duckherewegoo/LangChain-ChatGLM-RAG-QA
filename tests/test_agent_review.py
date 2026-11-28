"""LangGraph 路径的 review 条件节点测试。

Fake 组件在文件内自定义，与 test_agent_harness.py 的 _StubModel 同一模式：
不依赖 conftest 或 _support 的跨文件 import，测试文件自包含可独立运行。
"""

from __future__ import annotations

import typing

from model.fallback import FallbackExecutor
from model.protocol import ChatRequest, ChatResponse
from rag.agent import (
    AgentDependencies,
    AgentRequest,
    AgentRunner,
    build_agent,
)
from rag.reviewer import AnswerReviewer, ReviewIssue, ReviewReport
from rag.tools import Guardrails, ToolRegistry
from settings import AgentSettings, GuardrailsSettings, ReviewSettings


class _ScriptedModel:
    """按调用轮次返回脚本化 ChatResponse 的模型。

    responses 是 FIFO 队列，invoke 时 pop(0)；每个元素对应一次 reason 轮次，
    review 重试会触发第二次 reason，正好消费第二个响应。
    """

    name = "scripted"
    model_name = "scripted-model"

    def __init__(self, contents: list[str]) -> None:
        self._responses = [
            ChatResponse(content=c, model="scripted-model", provider="fake")
            for c in contents
        ]
        self.calls: list[ChatRequest] = []

    def invoke(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        if not self._responses:
            raise RuntimeError("ScriptedModel 响应耗尽")
        return self._responses.pop(0)

    async def ainvoke(self, request: ChatRequest) -> ChatResponse:
        return self.invoke(request)

    def bind_tools(
        self, tools: typing.Sequence[dict[str, typing.Any]]
    ) -> "_ScriptedModel":
        return self


class _ScriptedReviewer(AnswerReviewer):
    """按调用次数返回脚本化 ReviewReport 的审核器。"""

    def __init__(self, reports: list[ReviewReport]) -> None:
        super().__init__(model=None)
        self._reports = list(reports)
        self.calls: list[tuple[str, str, list[dict[str, typing.Any]]]] = []

    def review(  # type: ignore[override]
        self,
        question: str,
        answer: str,
        evidence: typing.Sequence[dict[str, typing.Any]],
    ) -> ReviewReport:
        self.calls.append((question, answer, list(evidence)))
        if not self._reports:
            raise RuntimeError("ScriptedReviewer 报告耗尽")
        return self._reports.pop(0)


def _build_runner(
    *,
    model: _ScriptedModel,
    reviewer: AnswerReviewer | None,
    review_enabled: bool = True,
    max_retries: int = 1,
) -> AgentRunner:
    """构造 graph 路径的 AgentRunner。

    空 ToolRegistry 让模型收到空工具列表，首轮即产出最终答案，不进入
    tool_loop——review 测试不需要工具循环。rag_service 传 None：空
    ToolRegistry 下 _ReasonNode 不会访问它，仅为满足类型签名。
    """
    executor = FallbackExecutor(
        primary=model, secondaries=[], max_attempts_per_provider=1
    )
    dependencies = AgentDependencies(
        executor=executor,
        rag_service=None,  # type: ignore[arg-type]
        tool_registry=ToolRegistry(),
        guardrails=Guardrails(GuardrailsSettings(), agent_settings=AgentSettings()),
        agent_settings=AgentSettings(
            review=ReviewSettings(
                enabled=review_enabled, use_llm=False, max_retries=max_retries
            )
        ),
        guardrails_settings=GuardrailsSettings(),
        reviewer=reviewer,
    )
    return AgentRunner(build_agent(dependencies), dependencies)


def _approved() -> ReviewReport:
    return ReviewReport(approved=True, issues=[], summary="approved", strategy="fake")


def _blocking_retryable() -> ReviewReport:
    return ReviewReport(
        approved=False,
        issues=[
            ReviewIssue(
                code="citation_out_of_range",
                severity="blocking",
                message="引用了不存在的编号 [2]",
                suggestion="修正引用编号",
                retryable=True,
            )
        ],
        summary="引用越界",
        strategy="fake",
    )


def test_review_approved_passes_through() -> None:
    model = _ScriptedModel(["根据[1]，年假需提前5个工作日申请。"])
    reviewer = _ScriptedReviewer([_approved()])
    runner = _build_runner(model=model, reviewer=reviewer)

    response = runner.run(
        AgentRequest(question="如何申请年假？", tenant_id="tenant-a")
    )

    assert response.review_status == "approved"
    assert response.review_rounds == 0
    assert response.review is not None and response.review.approved
    assert response.stopped_reason == "completed"
    assert len(reviewer.calls) == 1


def test_review_rejected_then_retry_approved() -> None:
    model = _ScriptedModel(
        [
            "根据[2]，年假需提前5个工作日申请。",  # 越界，被拒
            "根据[1]，年假需提前5个工作日申请。",  # 修正，通过
        ]
    )
    reviewer = _ScriptedReviewer([_blocking_retryable(), _approved()])
    runner = _build_runner(model=model, reviewer=reviewer, max_retries=1)

    response = runner.run(
        AgentRequest(question="如何申请年假？", tenant_id="tenant-a")
    )

    assert response.review_rounds == 1
    assert response.review_status == "approved"
    assert len(reviewer.calls) == 2
    # 第二轮 reason 必须看到审核反馈注入的 system 消息
    second_messages = model.calls[1].messages
    assert any(
        "审核反馈" in str(m.get("content", "")) for m in second_messages
    )


def test_review_retry_exhausted_rejects() -> None:
    model = _ScriptedModel(
        [
            "根据[2]，年假需提前5个工作日申请。",
            "根据[2]，年假需提前5个工作日申请。",
        ]
    )
    reviewer = _ScriptedReviewer([_blocking_retryable(), _blocking_retryable()])
    runner = _build_runner(model=model, reviewer=reviewer, max_retries=1)

    response = runner.run(
        AgentRequest(question="如何申请年假？", tenant_id="tenant-a")
    )

    assert response.review_rounds == 1
    assert response.review_status == "rejected"
    assert response.stopped_reason == "review_rejected"
    assert "根据[2]" not in response.answer
    assert "未通过审核" in response.answer


def test_review_disabled_skips() -> None:
    model = _ScriptedModel(["根据[1]，年假需提前5个工作日申请。"])
    reviewer = _ScriptedReviewer([])
    runner = _build_runner(
        model=model, reviewer=reviewer, review_enabled=False
    )

    response = runner.run(
        AgentRequest(question="如何申请年假？", tenant_id="tenant-a")
    )

    assert response.review_status == "skipped"
    assert response.review is not None and response.review.strategy == "disabled"
    assert reviewer.calls == []
