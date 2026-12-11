# AI 智能体原型系统

一个基于 Python、LangChain 和 Flask 的中文对话应用。智能体可以查询当前时间、执行链式计算，并检索虚构的北辰差旅政策。网页显示工具调用、已验证的引用 ID 和本轮省略的历史问答数。实验数据和技术选型见 [API 测试报告](docs/api-test-report.md)。

## 本地启动

需要 Python 3.10 或更高版本。在解压后的 `ai-agent` 目录用 PowerShell 运行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

macOS 或 Linux 上将 `.\.venv\Scripts\python.exe` 换成 `./.venv/bin/python`。启动后打开 [本地应用](http://127.0.0.1:8000/)。如果端口被占用，可在启动命令后加 `--port 8001` 并访问对应端口。服务监听本机回环地址，按 `Ctrl+C` 停止。

### 本地演示

未设置 API 密钥时，应用默认使用本地规则演示。点击网页中的示例即可执行时间查询与计算。规则演示支持常见城市、IANA 时区、算术表达式，以及示例形式的组合任务。

| 输入 | 工具调用 |
| --- | --- |
| 纽约现在几点？ | `get_current_time` 读取 `America/New_York` 的当前时间 |
| 计算 (128 + 72) * 1.15 | `calculate` 返回 `230` |
| 查询伦敦当前的小时数（24 小时制），再乘以 3 并加上 7。 | 获取 `Europe/London` 的 `hour`，再将该整数代入算式 |

### 接入真实模型

千问使用系统环境或 `.env` 中的 `LLM_API_KEY`。项目模板中的 `LLM_BASE_URL` 和 `LLM_MODEL` 指向 DashScope 的 Chat Completions 兼容地址和 `qwen3.8-flash`，可以用同名变量覆盖。其他 OpenAI 兼容服务也可以通过 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL` 配置。这组变量优先，OpenAI 官方接口的默认模型为 `gpt-5.4-mini`。真实模式会向配置的模型服务发送问题、选中的历史和证据及本轮工具结果。 [LangChain ChatOpenAI 文档](https://docs.langchain.com/oss/python/integrations/chat/openai)

`AGENT_MODE=demo` 可强制本地演示，`AGENT_MODE=live` 要求已配置密钥。默认的 `auto` 根据是否存在密钥自动选择模式。

### 动态提示与检索

网页提供 `动态提示` 和 `动态提示 + RAG` 两种模式。API 另有实验用的 `baseline`。动态模式按任务选择约束，按完整问答计算上下文预算，并尝试找回与当前问题相关的早期对话。`AGENT_CONTEXT_WINDOW` 和 `AGENT_MAX_OUTPUT_TOKENS` 默认分别为 `16384` 和 `768`。未知模型的分词采用保守的 UTF-8 字节估算，服务返回的 `input_tokens` 和 `output_tokens` 用于记录实际用量。

RAG 使用 `knowledge/beichen.json`，只在显式北辰差旅问题中检索生效文档，最多取 3 条。无候选资料时在本地说明无法确认。候选资料存在时，应用校验模型的引用 ID，遇到无效引用会返回资料不足。尝试询问“北辰差旅：普通员工在云港的住宿费每晚上限是多少？”。

## 工具与执行流程

1. 网页将当前问题和最近 10 组完整问答交给 `POST /api/chat`。
2. 智能体用 LangChain `bind_tools` 将注册工具的 JSON Schema 随消息交给模型。模型可以直接回答，也可以返回一个或多个 `tool_calls`。
3. 智能体按工具名查找实现，用 Pydantic 校验参数。每次执行都生成带原始 `tool_call_id` 的 `ToolMessage`，其中包含 JSON 序列化的结果或错误。
4. 模型读取结果，可以继续调用工具或汇总答案。每轮最多执行 8 次工具调用。接口把最终答案和调用记录一起返回，网页按执行顺序展示。 [OpenAI 函数调用文档](https://developers.openai.com/api/docs/guides/function-calling)

| 工具 | 参数 | 返回 |
| --- | --- | --- |
| `get_current_time` | `timezone`，例如 `Asia/Shanghai` | ISO 8601 时间戳 `datetime` 及 `date`、`time`、`hour`、`minute`、`second` 等字段 |
| `calculate` | `expression`，例如 `(12 + 8) * 1.5` | 原表达式 `expression` 和十进制字符串 `result`。支持 `+ - * / % **`、括号和科学计数法。计算精度为 34 位有效数字 |

添加工具时，在 `agent_tools.py` 用 `@tool(args_schema=...)` 声明参数和函数，再加入 `BUILTIN_TOOLS`。返回值需可序列化为 JSON。工具注册表同时用于绑定 Schema 和查找执行函数。

## 接口与验证

`GET /api/config` 返回模式、模型名称、工具清单和任务示例。`POST /api/chat` 接收如下 JSON，其中 `history` 可省略。

```json
{"message": "查询伦敦当前的小时数（24 小时制），再乘以 3 并加上 7。", "history": []}
```

`strategy` 可选 `baseline`、`dynamic` 或 `rag`，默认 `rag`。成功响应包含 `answer`、`steps`、`mode`、`citations` 和 `diagnostics`。每条 `steps` 记录包含 `name`、`arguments`、`result` 和 `status`。诊断包含实际调用次数、服务返回的 Token 用量、选中来源、历史压缩数量和结果类型。接口错误返回 `error`，本轮执行中的错误也返回 `steps` 和 `diagnostics`。

执行以下命令运行接口回归验证。真实模式测试使用本地模拟的 Chat Completions 服务，覆盖函数 Schema、调用 ID、工具结果回传和依赖前一步结果的链式调用。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

在项目目录运行配对实验。`mock` 不使用云端模型，`live` 会调用已配置的模型。可通过 `--cases`、`--strategies`、`--rounds` 和 `--model-call-budget` 重跑指定对照。

```powershell
.\.venv\Scripts\python.exe -B api_experiments.py --mode mock --output mock-results.json
.\.venv\Scripts\python.exe -B api_experiments.py --mode live --context-window 4096 --reserved-output 512 --output live-results.json
```
