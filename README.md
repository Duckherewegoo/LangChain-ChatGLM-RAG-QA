# 企业级 RAG 智能问答系统 — LangChain-ChatGLM-RAG-QA

基于 **LangChain + LangGraph** 构建的检索增强生成（RAG）服务，覆盖从文档摄入、混合检索、多模型路由到多角色协作审核的完整链路。重点在架构设计与可靠性工程，而非模型调参。

**版本** `0.3.1` ｜ **Python** `>=3.10, <3.15` ｜ **许可证** [GPL-3.0-or-later](LICENSE)

本项目是个人学习研究项目，用来把 RAG 系统按工程产品的方式拆开实现一遍：模型抽象、路由降级、检索管线、编排层、审核与可观测性各自成模块，并留下契约测试和 ADR 文档。标题里的「企业级」指工程化的做法，不代表生产可用承诺。

三条路径：`/v1/answer` 单轮检索 + 生成；`/v1/agent` 多角色黑板 + 审核重试；`/v1/agent/stream` LangGraph 图式 ReAct + 工具调用 + 审核重试。

______________________________________________________________________

## 🚀 快速开始

### 环境要求

| 项目 | 要求 |
|---|---|
| Python | `>=3.10, <3.15` |
| LLM | 一个可用的 API Key（支持 OpenAI 兼容协议即可） |
| 外部服务 | 无需额外部署，向量库默认 ChromaDB 本地持久化 |

### 1. 安装

```bash
git clone https://github.com/Duckherewegoo/LangChain-ChatGLM-RAG-QA.git
cd LangChain-ChatGLM-RAG-QA

# 核心依赖（含 pymupdf / pypdf / python-docx / docx2txt 等文档解析依赖，一并安装）
pip install -e .

# 如需使用 MCP 工具源
pip install -e ".[mcp]"

# 开发依赖（测试、lint、类型检查）
pip install -e ".[dev]"
```

### 2. 配置

复制 `config/settings.yaml`，设置四个环境变量：

```bash
export MODEL_CHAT_API_KEY="your-api-key"
export MODEL_CHAT_PROVIDER="zhipu"            # 或 deepseek / qwen / doubao / openai_compatible
export MODEL_CHAT_MODEL_NAME="glm-4-plus"
export MODEL_CHAT_BASE_URL="https://open.bigmodel.cn/api/paas/v4/"
```

### 3. 启动

```bash
enterprise-rag
```

默认监听 `0.0.0.0:8000`。也可以直接运行：

```bash
python -m src.base.main
```

______________________________________________________________________

## ⚙️ 配置说明

密钥走环境变量，不入仓；检索参数、嵌入模型、Agent 预算、安全策略等完整配置项见 `config/settings.yaml`（仓库已提供，直接复制使用即可）。

- 本项目**不依赖** MongoDB、Redis 等外部存储。若你看到的文档提到这些，那是其他项目的配置，与本仓库无关。向量库默认 ChromaDB 本地持久化，无需额外部署。
- 如果你选择用 `.env` 文件而不是 `export` 提供这些变量，请确保入口处已调用 `load_dotenv()` 加载该文件，否则环境变量对进程不可见。
- 扁平形式（`RETRIEVAL_FUSION_TYPE=rrf`、`RETRIEVAL_KEYWORD_ENABLED=true`）与双下划线形式（`RAG_RETRIEVAL__FUSION__TYPE=rrf`）都可用，均由 `tests/test_contract_regressions.py` 覆盖。带 `RAG_` 前缀的加载控制变量（`RAG_CONFIG`）不会被当成配置段。

### 完整配置项

| 变量 | 说明 | 默认值 / 备注 |
|---|---|---|
| `MODEL_CHAT_API_KEY` | LLM API 密钥 | **必填** |
| `MODEL_CHAT_PROVIDER` | 模型厂商 | `zhipu` / `deepseek` / `qwen` / `doubao` / `openai_compatible` |
| `MODEL_CHAT_MODEL_NAME` | 具体模型名 | 依厂商而定 |
| `MODEL_CHAT_BASE_URL` | API 接入地址 | OpenAI 兼容格式 |
| `RETRIEVAL_KEYWORD_ENABLED` | 是否开启 BM25 混合检索 | 默认 `false` |
| `RETRIEVAL_QUERY_REWRITE` | 查询改写策略 | `identity` / `expansion` / `llm` |
| 检索参数 | top-k、相似度阈值等 | 见 `config/settings.yaml` |
| 嵌入模型 | 向量化模型 | 见 `config/settings.yaml` |
| Agent 预算 | 最大步数、超时 | 见 `config/settings.yaml` |
| 安全策略 | 注入防护、白名单 | 见 `config/settings.yaml` |

______________________________________________________________________

## 🌐 调用示例

### 可用端点

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/answer` | 单轮检索 + 生成 |
| GET | `/v1/retrieve` | 纯检索（不生成） |
| POST | `/v1/agent` | 多角色编排（含审核） |
| POST | `/v1/agent/stream` | LangGraph 流式 Agent（SSE） |
| GET | `/v1/agent/{id}/trail` | 查询 Agent 审计轨迹（JSONL） |
| POST | `/v1/ingest` | 文档摄入 |
| DELETE | `/v1/documents/{id}` | 删除文档 |
| GET | `/healthz` | 存活探针 |
| GET | `/readyz` | 就绪探针（检查向量库） |
| GET | `/healthz/models` | 模型健康检查（真实 ping） |
| GET | `/metrics` | Prometheus 指标 |

`/v1/agent/stream` 的错误以 SSE error 事件返回，字段为 `error_code` + `message`；SSE 没有 HTTP status，不要按 `/v1/agent` 的 HTTP 错误码去解析。

### 示例

```bash
# Agent 对话（多角色审核）
curl -X POST http://localhost:8000/v1/agent \
  -H "Content-Type: application/json" \
  -d '{
    "question": "公司的年假政策是什么？",
    "tenant_id": "tenant_001"
  }'

# 单轮 RAG
curl -X POST http://localhost:8000/v1/answer \
  -H "Content-Type: application/json" \
  -d '{"question": "公司的年假政策是什么？", "tenant_id": "tenant_001"}'

# 健康检查
curl http://localhost:8000/healthz
curl http://localhost:8000/healthz/models

# Prometheus 指标
curl http://localhost:8000/metrics
```

`/v1/agent` 的响应：

```json
{
  "request_id": "req_...",
  "answer": "根据《员工手册》第 3.2 节，入职满一年可享 5 天年假……[1]",
  "citations": [
    {
      "index": 1,
      "source": "员工手册.pdf",
      "title": "员工手册",
      "page": 3
    }
  ],
  "tool_calls": [],
  "iterations": 1,
  "stopped_reason": "approved",
  "model": "glm-4-plus",
  "documents": [
    {
      "document_id": "...",
      "chunk_id": "...",
      "source": "员工手册.pdf",
      "title": "员工手册",
      "page": 3,
      "score": 0.87,
      "rerank_score": 0.91,
      "tenant_id": "tenant_001",
      "snippet": "入职满一年可享 5 天年假……"
    }
  ],
  "attempted_models": [],
  "fallback_used": false,
  "review_status": "approved",
  "review_rounds": 1,
  "review": {
    "approved": true,
    "issues": [],
    "summary": "答案有证据支撑，引用编号在范围内。",
    "model": "glm-4-plus",
    "strategy": "llm+rule"
  }
}
```

`tool_calls` 恒为空（orchestrator 不调工具）；`attempted_models` / `fallback_used` 在 `/v1/agent` 响应体里为默认值，因为 `OrchestratorResponse` 未透出这两字段，模型 fallback 尝试记录在审计 trail 中，未映射到响应体。审核拒绝时 `answer` 会被替换为安全拒答，不暴露草稿。

______________________________________________________________________

## 📊 能力矩阵

三条路径的能力并不相同：`/v1/agent/stream` 有 LangGraph、工具调用和答案审核；`/v1/agent` 有多角色黑板协作和审核重试。目前没有一条路径同时具备多角色黑板、LangGraph 和工具调用，这是架构演进过程中形成的状态。

| 能力 | `/v1/answer` | `/v1/agent` | `/v1/agent/stream` |
|---|---|---|---|
| 检索 + 生成 | ✅ | ✅ | ✅ |
| 答案审核（ReviewReport） | ❌ | **✅** | **✅** |
| 审核不通过重试 | ❌ | **✅** | **✅** |
| 多角色黑板编排（Retriever / Reasoner / Reviewer） | ❌ | **✅** | ❌ |
| LangGraph 状态机 | ❌ | ❌ | **✅** |
| 工具调用（含 MCP） | ❌ | ❌ | **✅** |
| 引用编号校验（`[n]` 越界） | ❌ | **✅**（规则审核） | **✅**（规则审核） |
| 引用完整性（chunk_id） | ✅ | ⚠️（citations 不含，documents 含） | ✅ |
| 审计轨迹 | ❌ | ✅ | ⚠️ 仅 SSE 进度；trail 不可查 |
| Fallback | ✅ | ✅ | ✅ |

- `/v1/answer`：单轮检索 + 生成，无审核
- `/v1/agent`：手写 retrieve → reason → review 循环 + 黑板通信，无 LangGraph
- `/v1/agent/stream`：LangGraph 图式 ReAct + 工具调用 + review 条件节点，审核不通过时携带反馈回到 reason 重试，流式输出

______________________________________________________________________

## 🎯 核心能力

| 模块 | 职责 |
|---|---|
| 多模型抽象层 | 用 `Protocol` + 工厂模式统一 `ChatModel`，屏蔽厂商差异，新增模型零改动接入 |
| 模型路由 + Fallback | 主备模型链、指数退避重试、错误分类，按优先级与错误类型自动切换 |
| LangGraph Agent Harness | 状态机实现 `reason → tool → reason` 工具循环，含预算守卫和审计轨迹 |
| Advanced RAG | 查询改写、BM25 + 向量混合检索、多策略融合、Cross-Encoder 重排 |
| 多角色协作 | Retriever / Reasoner / Reviewer / Orchestrator 分工，共享黑板通信 |
| 答案审核 | 语义审核与规则审核双轨降级，检测空答案、无证据、引用越界等硬红线 |
| MCP 协议 | 通过标准 stdio 协议接入外部工具 |
| 工程化能力 | 租户隔离、Prompt Injection 防护、结构化日志、Prometheus 指标、Pydantic 配置校验 |

各模块对应的文件见源码一览。

______________________________________________________________________

## 🏗️ 架构

请求进入 FastAPI 后分流到三个编排层，三层共用下方的共享层。

```mermaid
flowchart TB
    API["FastAPI Server"]
    SH["Shared layer"]
    API --> SVC["RAGService"]
    API --> ORCH["AgentOrchestrator"]
    API --> RUN["AgentRunner"]
    SVC --> SH
    ORCH --> SH
    RUN --> SH
```

| 端点 | 编排层 | 循环方式 | 审核 |
| --- | --- | --- | --- |
| `/v1/answer` | `RAGService` | 单轮检索 + 生成 | 无 |
| `/v1/agent` | `AgentOrchestrator` | 手写多角色流水线，内联循环（低延迟） | 审核重试 |
| `/v1/agent/stream` | `AgentRunner` | LangGraph `StateGraph`，为工具循环设计预算 | 审核重试 |

共享层包含 `RetrievalPipeline` / `FallbackExecutor` / `ModelRouter` / `VectorStore(Chroma)` / `ToolRegistry` / `AnswerReviewer` / `Guardrails` / `AgentAuditTrail` / `AgentTrailStore`。两条 Agent 路径共享 `AnswerReviewer` / `Guardrails` / `ToolRegistry` / `FallbackExecutor`，编排层分开。`review` 不通过且 `retryable` 时携带反馈回到 `reason`，重试预算由 `AgentSettings.review.max_retries` 控制：设为 N 时审核最多执行 N + 1 轮（首次 + N 次带反馈重试），`reasoner_declined`（无可用证据）时只审核一次。`review_status` 取值为 `approved` / `warning` / `rejected` / `skipped` / `not_applicable`，审核禁用时为 `skipped`（`strategy="disabled"`），有 `report.warnings` 时为 `warning`，拒绝且有 blocking 时为 `rejected`。

orchestrator 的两类失败处理不对称：检索失败是软失败，记录错误后继续，交 reasoner 走 `can_handle=False` 无证据拒答；推理失败是硬失败，抛 `AgentExecutionError` 中断流水线。

### 编排模型与黑板字段

`/v1/agent` 走手写 orchestrator，用 `Blackboard` 在 Retriever / Reasoner / Reviewer 之间传递状态；`/v1/agent/stream` 走 LangGraph，用 `AgentState`（pydantic model）+ 事件流，没有黑板、没有角色注册。两条路径的编排模型不同。

AgentOrchestrator 流水线：

```mermaid
flowchart LR
    R["retrieve"] --> Re["reason"] --> Rev["review"]
    Rev -->|"approved / not retryable / exhausted"| F["finalize"]
    Rev -->|"rejected + retryable"| Re
```

AgentRunner 图结构：

```mermaid
flowchart TB
    Re["reason"] -->|"tool_calls"| T["execute_tool"]
    Re -->|"no tool_calls"| Rev["review"]
    T -->|"tool results to messages"| Rev
    Rev -->|"approved / not retryable / exhausted"| F["finalize"]
    Rev -->|"rejected + retryable: clear final_answer, inject ReviewReport"| Re
```

黑板字段：

| 字段 | 类型 | 写入方 / 说明 |
| --- | --- | --- |
| `request_id` | `str` | 请求标识 |
| `original_question` | `str` | 原始问题 |
| `tenant_id` | `str` | 租户标识 |
| `evidence` | `list[dict]` | Retriever 写入（chunk 摘要，含 content） |
| `answer_draft` | `str \| None` | Reasoner 写入 |
| `review` | `ReviewReport \| None` | Reviewer 写入（类型标注为 Any 以避免循环导入） |
| `review_rounds` | `int` | 编排器记录审核轮次 |
| `roles_invoked` | `list[str]` | 编排器记录 |
| `errors` | `list[dict]` | 诊断用（`record_error` 写入） |
| `metadata` | `dict` | trail / reasoner_declined / reasoning_model / review_status |
| `answer` | `str \| None` | 预留字段，当前流水线不写 |

每个角色有独立的 `RoleDefinition`（frozen dataclass），声明 name / title / purpose / responsibilities / must_not / output_contract；`role.can_handle(blackboard)` 决定本轮是否参与，例如 RetrieverRole 在已有 `answer_draft` 时跳过，防重试阶段误跑。

最终答案不在黑板上：`_build_response` 从 `answer_draft` + `review` 合成 `OrchestratorResponse.answer`。`answer` 字段是预留的，当前不写入。

实现备注：`RetrieverRole.build_prompt` 当前未接入流水线，检索走 `RetrievalPipeline` 单查询；`OrchestratorRole` 只做声明，不参与 LLM 生成，实际执行的是 `ReasonerRole.build_prompt` 和 `ReviewerRole.build_prompt`。`must_not` 目前仅作为契约声明，尚未注入运行时提示，`output_contract` 会进入 orchestrator 的系统提示。`ReviewReport` 的类型标注是 `Any`，原因是避免 roles ↔ reviewer 循环导入。

______________________________________________________________________

## 🧪 开发与测试

### 测试

```bash
# 全量测试
pytest tests/ -v

# 按模块
pytest tests/test_orchestrator_e2e.py -v
pytest tests/test_pipeline.py -v
```

配置来自 `pyproject.toml`：`asyncio_mode = "auto"`，`testpaths = ["tests"]`，`addopts = "-ra --strict-markers"`，`pythonpath = ["src"]`。

测试策略：

- 所有测试使用**真实组件**，不 mock 内部逻辑
- LLM 调用使用可控的 `FakeModel`（实现 `ChatModel` 协议，走真实代码路径）
- 向量存储使用内存实现，避免测试依赖外部服务
- 覆盖模型路由、Fallback 降级、文档处理、检索隔离、工具白名单、预算守卫、Agent 审计、多角色编排等场景
- 端到端覆盖集中在 `tests/test_orchestrator_e2e.py`（orchestrator 路径）
- 跨文件契约（历史窗口、`additional_context`、回退链中断、`app_env` 取值、配置加载）由 `tests/test_contract_regressions.py` 覆盖，不依赖真实 LLM

### 代码规范

```bash
# ruff 检查
ruff check src/

# ruff 自动修复
ruff check src/ --fix

# 类型检查
pyright src/
```

代码风格遵循 PEP 8，采用 Python 3.10+ 语法（`X | None`、`list[X]`）。`chromadb`、`sentence_transformers`、`mcp` 的第三方导入已在 `pyproject.toml` 中配置 `ignore_missing_imports`。

______________________________________________________________________

## 🤝 Vibe-coding Workflow

本项目由 AI 和我协作完成：我负责核心思想、架构决策、人工审查，AI 负责大段代码实现。过程中总结出 AI 辅助编码的三类典型错误，以及对应的审查方法。

### 错误类型 1：单文件正确，跨文件错位

AI 写每个函数都正确，但组合起来错。典型案例（均已修复，保留作方法论示例）：

- `ChatRequest` 有 `tools` 字段，`_payload` 却读 `self._bound_tools`，Agent 的 tool calling 从未传给模型
- `ToolSpec` 是纯数据模型，`_wrap_spec` 却读 `spec.source`，每次工具调用都 `AttributeError`
- `fingerprint_embedder` 校验 dimension，`create_embedding_model` 却懒加载，`/readyz` 启动必崩
- `compute_document_id` 的 docstring 说"无论是否有 content 必须同一个"，实现却内容敏感，`/v1/ingest` 返回的 ID 用 DELETE 删 0 条
- `retrieve_knowledge` 的 `allowed_sources` 用并集而非交集，模型可以扩大权限
- `retrieve_knowledge` 的 `tenant_id` / `owner_id` 用 `setdefault`，模型可以跨租户访问

**审查方法**：不逐文件读，逐链路对照契约。画一条"输入 → 中间态 → 输出"的数据流，每个跳点检查"上游给了什么，下游假设什么"。

### 错误类型 2：注释承诺 > 实现

AI 写注释时倾向"描述意图"，实现时可能没跟上。至少 6 处 docstring 描述的断言与实现不符：

- `QueryRewrite.changed()` docstring 说"未产生扩展时视为未改变"，实现却 `return self.method != "identity"`
- (fixed)`reviewer` docstring 说"解析失败降级规则审核"，实现却不降级
- `collection_policy._safe` 注释说"截断保留唯一后缀"，实现却 off-by-one 输出 64 字符

**审查方法**：每个 docstring 都是一条断言。读代码时对照 docstring，不一致就是 bug，或者注释要改。

### 错误类型 3：配置声明 > 消费

AI 写 schema 时倾向"把可能用到的都写上"，handler 实现时只接一部分。典型例子：`max_history_messages` 曾长期只被 `/v1/answer` 读取，`/v1/agent/stream` 用模块常量 8；`additional_context` 被 schema 接收、handler 丢弃，而 HTTP 仍返回 200。前者已修复，后者现在由 `/v1/agent` 与 `/v1/agent/stream` 送入 Reasoner 系统提示，`/v1/answer` 单轮路径按设计不消费（schema 描述已注明）。`tests/test_contract_regressions.py` 锁住两条 Agent 路径的一致性。

**审查方法**：每个 `Field(...)` 都要有消费点。用 `grep -rn "field_name"` 确认至少有一处读它，否则删掉；同一个配置项被多条路径消费时，测试要断言各路径行为一致，而不只是各自能跑。

另有几处是"注释说未消费、实际已消费"的反向漂移，修文档即可：`RetrievedContext.truncated` 是融合截断的内部中间量，`score_threshold` / `hybrid_weight` / `rerank.top_k` / `keyword.top_k` 已从配置中删除。`use_case` 当前不参与路由（`/v1/answer` 仅出现在错误详情，`/v1/agent` 由 handler 丢弃）。

### 我从这个项目学到的方法

- **Import smoke test 是 CI 第一步**：批量重构后立刻跑 `python -c "import 所有模块"`，比单元测试更早暴露断裂
- **跨文件契约用"链路图"审，不用"文件列表"审**：`request.tools` 被忽略这类问题，逐文件永远发现不了
- **主动写 Known Gaps**：列出来的短板比藏起来的 bug 更值钱，它证明"你知道边界在哪"

______________________________________________________________________

## 💡 设计哲学

1. **依赖倒置** ：业务层只依赖 `ChatModel` Protocol，不耦合具体厂商 SDK
2. **开闭原则** ：新增模型 = 写一个 Adapter + 注册一行，不改调用方
3. **故障透明** ：所有异常（Python 内置 / 自定义 / SDK）都有明确映射和兜底策略
4. **审计可追溯** ：非流式 `/v1/agent` 路径的每次决策、工具调用、模型调用进入审计轨迹；流式路径只暴露 SSE 进度，完整 trail 待 P1-4 补齐
5. **安全默认** ：租户隔离强制生效、Prompt Injection 默认拒绝、工具白名单默认开启
6. **配置即代码** ：行为参数全部可配置，支持环境变量覆盖，无需改代码

______________________________________________________________________

## 🚧 已知限制

### 架构演进中

三条产品路径能力不齐。`/v1/agent/stream` 已接入 review 条件节点，但图路径的审核是单 Reviewer 调用，不是 orchestrator 的黑板多角色协作；两条路径共享 `AnswerReviewer` 与 `Guardrails`，编排层分开是延迟预算不同的取舍。

三条路径的端到端冒烟覆盖不完整，`/v1/answer` 与 `/v1/agent/stream` 缺少与 orchestrator 对等的 e2e 用例。

审计轨迹的写入点在 handler 层，不在 runner 层。只有非流式 `/v1/agent` 会 `trail_store.put(response.request_id, response.trail)`；`/v1/answer` 不写，`/v1/agent/stream` 也不写，它拿到的是 SSE 事件流而非完整 `AgentResponse`。修复方向是让 `AgentRunner.stream` 在终态事件中交出 trail（P1-4），而不是在 handler 层补写。`GET /v1/agent/{id}/trail` 查的是这批写入的 trail，需要审核结论做后续决策时应走非流式 `/v1/agent`。

引用编号校验依赖规则审核路径（`use_llm=False` 或 LLM 审核降级）；LLM 审核成功时由模型判断，确定性规则不执行。

流式路径的同步生成器桥接：`AgentRunner.stream` 当前是同步生成器，`/v1/agent/stream` 用 `asyncio.to_thread` 逐条拉取事件，把"计算下一条"丢到线程池，避免阻塞 uvicorn 事件循环。这是过渡方案；长期应把 stream 改为原生 async 生成器，去掉线程池往返。

### 设计边界

个人项目的刻意取舍，不是未完成项：

- **BM25 索引**：内存态，不持久化；首次构造时从 vector_store 全量回填，之后由 ingest 链路同步维护。全量回填在大库场景有内存压力，生产环境应改为后台对账任务。
- **健康检查**：`/healthz/models` 的深度检查会发起真实模型 ping，高频调用消耗配额；生产环境应加 TTL 缓存或限流。
- **鉴权**：读操作开放，写操作（`/v1/ingest`、`DELETE /v1/documents`）要求 `Authorization: Bearer <token>`，token 从环境变量注入、未配置时不启用。生产环境应替换为 OAuth2 + RBAC。

### 安全与摄入

- **摄入路径**：`/v1/ingest` 的 `body.path` 由调用方控制，未做路径白名单（`allowed_roots`）。写操作已有 Bearer token 鉴权；生产部署仍应限制可扫描根目录，避免读取进程可访问的任意路径
- **摄入健壮性**：`.jsonl` 文件加载路径使用 `json.load`，对 JSONL 格式会失败；`_load_text` 的 `OSError` 未转 `DocumentLoadError`，单个权限失败可能阻断批量
- **PDF 页码**：当前 PDF 解析不保留页码信息到 chunk 级，引用只到文档级

______________________________________________________________________

## 📁 项目结构

```text
LangChain-ChatGLM-RAG-QA/
├── config/                  # 主配置（密钥走环境变量，不入仓）
├── data/                    # 向量索引与原始文档（已排除，见 .gitignore）
├── docs/adr/                # ADR 架构文档
├── src/
│   ├── base/                # 入口、异常、可观测性
│   ├── api/                 # FastAPI 层
│   ├── model/               # 模型抽象层与厂商适配
│   ├── rag/                 # RAG 核心、编排、检索策略与工具源
│   ├── data_process/        # 文档摄入管线
│   └── settings/            # 配置管理（YAML + 环境变量）
├── tests/                   # 契约测试、编排 e2e、管线测试与策略对比测试
├── pyproject.toml
├── LICENSE
└── README.md
```

### 完整目录树

```text
LangChain-ChatGLM-RAG-QA/
├── config/
│   └── settings.yaml
├── data/
│   ├── index/
│   └── raw/
├── docs/
│   └── adr/
├── src/
│   ├── base/
│   │   ├── main.py
│   │   ├── exceptions.py
│   │   ├── observability.py
│   │   └── redaction.py
│   ├── api/
│   │   ├── server.py
│   │   ├── handlers.py
│   │   ├── middleware.py
│   │   └── schemas.py
│   ├── model/
│   │   ├── protocol.py
│   │   ├── manager.py
│   │   ├── router.py
│   │   ├── fallback.py
│   │   ├── health.py
│   │   ├── errors.py
│   │   ├── registry.py
│   │   ├── routing_types.py
│   │   ├── embedding.py
│   │   └── providers/
│   ├── rag/
│   │   ├── agent.py
│   │   ├── agent_events.py
│   │   ├── orchestrator.py
│   │   ├── retrieval.py
│   │   ├── reranker.py
│   │   ├── reviewer.py
│   │   ├── roles.py
│   │   ├── container.py
│   │   ├── service.py
│   │   ├── tools.py
│   │   ├── tool_types.py
│   │   ├── types.py
│   │   ├── vector_store.py
│   │   ├── collection_policy.py
│   │   ├── strategies/
│   │   └── tool_sources/
│   ├── data_process/
│   └── settings/
├── tests/
│   ├── ab_test/
│   │   ├── cases.py
│   │   ├── fakes.py
│   │   ├── __init__.py
│   │   ├── strategies.py
│   │   └── test_ab.py
│   ├── conftest.py
│   ├── _debug_settings.py
│   ├── __init__.py
│   ├── _support.py
│   ├── test_agent_harness.py
│   ├── test_agent_review.py
│   ├── test_auth.py
│   ├── test_contract_regressions.py
│   ├── test_keyword_backfill.py
│   ├── test_live_llm.py
│   ├── test_model_routing.py
│   ├── test_orchestrator_e2e.py
│   └── test_pipeline.py
├── pyproject.toml
├── LICENSE
└── README.md
```

完整测试文件列表见 `tests/`。

### 源码一览

| 层次 | 关键文件 | 职责 |
|---|---|---|
| 入口 | `src/base/main.py` | 启动 FastAPI 服务 |
| 横切 | `src/base/exceptions.py` | 异常体系（RAGError + 子类） |
| 横切 | `src/base/observability.py` | 日志 + 指标 + 请求上下文 |
| 横切 | `src/base/redaction.py` | 敏感信息脱敏（递归 + 子串匹配） |
| API | `src/api/server.py` | 应用工厂与路由注册 |
| API | `src/api/handlers.py` | 路由处理函数 |
| API | `src/api/middleware.py` | 全局异常处理 |
| API | `src/api/schemas.py` | 请求/响应模型 |
| 模型抽象 | `src/model/protocol.py` | `ChatModel` Protocol |
| 模型抽象 | `src/model/router.py` | 多模型路由 |
| 模型抽象 | `src/model/fallback.py` | Fallback 执行 |
| 模型抽象 | `src/model/health.py` | 健康检查 |
| 模型抽象 | `src/model/errors.py` | 错误分类 |
| 模型抽象 | `src/model/embedding.py` | 嵌入模型 |
| 厂商适配 | `src/model/providers/*.py` | 智谱 / DeepSeek / 通义 / 豆包 / 通用兼容 |
| RAG 核心 | `src/rag/agent.py` | LangGraph Harness |
| RAG 核心 | `src/rag/agent_events.py` | Agent 事件与审计轨迹 |
| RAG 核心 | `src/rag/orchestrator.py` | 多角色编排 |
| RAG 核心 | `src/rag/retrieval.py` | 检索管线 |
| RAG 核心 | `src/rag/reranker.py` | Cross-Encoder 重排 |
| RAG 核心 | `src/rag/reviewer.py` | 答案审核 |
| RAG 核心 | `src/rag/roles.py` | 角色定义与黑板 |
| RAG 核心 | `src/rag/container.py` | 依赖注入容器 |
| RAG 核心 | `src/rag/service.py` | 单轮 RAG 服务门面 |
| RAG 核心 | `src/rag/tools.py` | 工具注册与护栏 |
| RAG 核心 | `src/rag/vector_store.py` | 向量存储（ChromaDB） |
| RAG 核心 | `src/rag/collection_policy.py` | 集合隔离与指纹治理 |
| 检索策略 | `src/rag/strategies/*.py` | 查询改写 / 融合 / 混合检索 |
| 工具源 | `src/rag/tool_sources/*.py` | 本地工具 + MCP 工具 |
| 文档摄入 | `src/data_process/*.py` | 加载 / 分块 / 摄入管线 |
| 配置 | `src/settings/settings.py` | 配置管理（YAML + 环境变量） |

______________________________________________________________________

## 🗄️ 已废弃

- **已从配置中删除的项**：`score_threshold` / `hybrid_weight` / `rerank.top_k` / `keyword.top_k` 已从配置中删除，不要按旧注释去消费它们。
- **`/v1/agent/stream` 用模块常量 8 读取历史窗口、`additional_context` 被 handler 丢弃**：两处旧行为与修复见 Vibe-coding Workflow 的错误类型 3，由 `tests/test_contract_regressions.py` 锁住跨路径一致性。

______________________________________________________________________

## 📄 License

本项目以 **GNU GPL v3.0 或更高版本（GPL-3.0-or-later）** 发布，详见 [LICENSE](LICENSE)。

- 使用、复制、修改、分发本软件均须遵守 GPL v3 条款
- 修改后的源码在分发时**必须**以相同许可证开源
- 本软件按"原样"提供，**不附带任何担保**，作者不对使用后果承担责任
- 完整的权限、条件与免责声明以 [LICENSE](LICENSE) 文件为准
