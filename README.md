# AI 智能体原型系统

一个基于 Python、LangChain 和 Flask 的中文对话应用。智能体可以查询当前时间、执行链式计算，并检索虚构的北辰差旅政策。网页显示工具调用、已验证的引用 ID 和本轮省略的历史问答数。实验数据和技术选型见 [API 测试报告](docs/api-test-report.md)。

从请求入口、工具执行和 RAG 读到前端与实验脚本，见 [逐文件代码指南](CODE_GUIDE.md)。源码中的中文注释说明各代码段的职责和设计取舍。

## 安装与启动

需要 Python 3.10 或更高版本。用 PowerShell 克隆仓库并安装依赖。如果已下载项目 ZIP，可以直接进入解压后的 `ai-agent` 目录，从创建虚拟环境开始。

```powershell
git clone https://github.com/awdlk/ai-.git
Set-Location ai-
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

macOS 或 Linux 上用 `cd ai-` 进入仓库，将 `.\.venv\Scripts\python.exe` 换成 `./.venv/bin/python`。以终端显示的访问地址为准，默认打开 [本地应用](http://127.0.0.1:8000/)。如果端口被占用，在启动命令后加 `--port 8001`。按 `Ctrl+C` 停止服务。

默认模式 `auto` 会根据是否配置密钥选择真实模型或本地演示。演示模式可以体验时间查询、计算和工具链。如果已经配置密钥，但这次只想演示，可在当前 PowerShell 设置 `$env:AGENT_MODE = 'demo'` 再启动。恢复自动选择时，将这一项设回 `auto` 或重新打开终端。

## 配置 API

### 千问 DashScope

如果已在系统环境变量中设置 `LLM_API_KEY`，重新打开 PowerShell 并启动项目即可。项目模板已经给出了 DashScope 的兼容接口和 `qwen3.8-flash` 模型。需要覆盖接口或模型时，可以设置 `LLM_BASE_URL` 和 `LLM_MODEL`。

也可以使用项目根目录的 `.env`。首次配置时复制模板，再在本机编辑。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

在 `.env` 中设置下列项目，把 `YOUR_DASHSCOPE_API_KEY` 替换为百炼控制台中与接口地区对应的密钥。

```dotenv
AGENT_MODE=live
LLM_API_KEY=YOUR_DASHSCOPE_API_KEY
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen3.8-flash
PORT=8787
```

保存后重启 `app.py`，按终端提示打开网页。按上述配置，地址为 [本地应用](http://127.0.0.1:8787/)。顶栏显示「LLM 模式」后，发送一道计算题确认模型可用。实际密钥请保存在系统环境或本地 `.env` 中，`.env` 已由 `.gitignore` 排除。

### OpenAI 及兼容服务

使用 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`。使用 OpenAI 官方接口时可省略地址，项目默认模型为 `gpt-5.4-mini`。自定义模型需支持 Chat Completions 和 Function Calling，地址填写服务的 API 基础路径，例如 `https://your-provider.example/v1`。

同名系统环境变量优先于 `.env`。如果同时设置了 `OPENAI_API_KEY` 和 `LLM_API_KEY`，项目优先使用 `OPENAI_*` 配置。真实模式会向配置的服务发送当前问题、选中的历史和证据，以及本轮工具结果。 [LangChain ChatOpenAI 文档](https://docs.langchain.com/oss/python/integrations/chat/openai)

## 使用网页

1. 打开对话工作台，点击示例或直接输入问题。按 `Enter` 发送，按 `Shift + Enter` 换行。
2. 时间查询和计算会显示工具调用次数。点击回复下方的调用按钮，或打开「工具调用记录」，查看按顺序执行的工具、参数和返回值。
3. 在「回复策略」中选择「动态提示 + RAG」后，可以在 LLM 模式提问北辰差旅示例。有依据的回复会显示「引用来源」。选择「动态提示」可体验同样的上下文管理策略。
4. 点击「新建对话」清空当前会话。收到历史省略提示时，可在当前问题里补上所需的早期信息。

| 试问 | 可以看到 |
| --- | --- |
| 纽约现在几点？ | `get_current_time` 查询 `America/New_York` |
| 计算 (128 + 72) * 1.15 | `calculate` 返回 `230` |
| 查询伦敦当前的小时数（24 小时制），再乘以 3 并加上 7。 | 先查询 `Europe/London`，再把返回的 `hour` 交给计算器 |
| 北辰差旅：普通员工在云港的住宿费每晚上限是多少？ | LLM + RAG 模式下查看 `560 元/晚` 及来源 `TRAVEL-01` |

## 动态提示与检索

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

`GET /api/config` 返回模式、模型名称、工具清单和任务示例。`POST /api/chat` 接收问题及可选的 `history`。在 PowerShell 直接验证接口时，把 `$agentUrl` 设为终端显示的本地地址。

```powershell
$agentUrl = 'http://127.0.0.1:8000'
Invoke-RestMethod -Uri "$agentUrl/api/config"
$json = @{ message = '计算 (128 + 72) * 1.15'; strategy = 'dynamic'; history = @() } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri "$agentUrl/api/chat" -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($json))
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

## 常见问题

| 现象 | 如何检查 |
| --- | --- |
| 网页显示「演示模式」 | 确认 `AGENT_MODE` 和密钥所用变量名。修改系统环境变量后重新打开终端，再启动项目 |
| 模型服务提示鉴权失败或模型不可用 | 确认密钥、接口地区和模型权限对应。若同时配置两组密钥，检查优先使用的 `OPENAI_*` 配置 |
| 浏览器无法打开网页 | 确认终端里的服务仍在运行，并按实际端口访问。默认是 `8000`，复制模板后通常是 `8787` |
| RAG 回复资料不足 | 检查是否使用 LLM 模式和「动态提示 + RAG」，并在问题中写明「北辰差旅」和适用城市 |
