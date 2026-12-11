"""Local Flask web app for the ReAct agent prototype."""

import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values, load_dotenv
from flask import Flask, jsonify, request
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from werkzeug.exceptions import RequestEntityTooLarge

from agent import AgentError, ReActAgent
from agent_tools import BUILTIN_TOOLS
from context_budget import ContextBudget
from demo_model import EXAMPLES, DemoModel
from prompting import DEFAULT_STRATEGY, STRATEGIES
from retrieval import KnowledgeBase

# 以源码目录定位环境文件和知识库，避免从其他目录启动时读错文件。
DEFAULT_MODEL = "gpt-5.4-mini"
PROJECT = Path(__file__).resolve().parent
# 函数调用使用固定的英文工具名，网页通过映射展示中文名称。
TOOL_LABELS = {"get_current_time": "时间查询", "calculate": "计算器"}
TOOL_DESCRIPTIONS = {
    "get_current_time": "按 IANA 时区查询当前日期和时间。",
    "calculate": "计算算术表达式，支持小数、括号、乘方和取余。",
}


def create_app() -> Flask:
    # 保留进程环境的优先级，允许通过终端或测试覆盖本地 .env。
    # 模板只提供通用接口地址与模型名，真实密钥只读已生效的环境变量。
    load_dotenv(PROJECT / ".env", override=False)
    defaults = dotenv_values(PROJECT / ".env.example") if (PROJECT / ".env.example").is_file() else {}
    mode = os.getenv("AGENT_MODE", "auto").strip().lower()
    standard_key = os.getenv("OPENAI_API_KEY", "").strip()
    api_key = standard_key or os.getenv("LLM_API_KEY", "").strip()
    # 自动模式允许在未配置密钥时体验本地流程，显式 live 缺少密钥则在启动时报错。
    if mode == "auto":
        mode = "live" if api_key else "demo"
    if mode not in {"demo", "live"}:
        raise ValueError("AGENT_MODE 必须填写 auto、demo 或 live。")
    if mode == "live" and not api_key:
        raise ValueError("真实模型模式需要配置 OPENAI_API_KEY 或 LLM_API_KEY。")

    max_output = int(os.getenv("AGENT_MAX_OUTPUT_TOKENS", "768"))
    context_window = int(os.getenv("AGENT_CONTEXT_WINDOW", "16384"))
    if mode == "live":
        # 先确定密钥所属的配置组，再读取该组的地址与模型，避免交叉使用凭据。
        if standard_key:
            model_name = os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_MODEL
            base_url = os.getenv("OPENAI_BASE_URL", "").strip() or "https://api.openai.com/v1"
        else:
            model_name = os.getenv("LLM_MODEL", "").strip() or defaults.get("LLM_MODEL")
            base_url = os.getenv("LLM_BASE_URL", "").strip() or defaults.get("LLM_BASE_URL")
            if not model_name or not base_url:
                raise ValueError("使用 LLM_API_KEY 时，请配置对应的 LLM_BASE_URL 和 LLM_MODEL。")
        # 在兼容层处理供应商的输出字段差异，执行器始终接收 LangChain 的消息结构。
        host = urlsplit(base_url).hostname or ""
        dashscope = host == "dashscope.aliyuncs.com" or host.endswith(".maas.aliyuncs.com")
        token_field = os.getenv("AGENT_OUTPUT_TOKEN_PARAM", "max_tokens" if dashscope else "max_completion_tokens")
        if token_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("AGENT_OUTPUT_TOKEN_PARAM 需填写 max_tokens 或 max_completion_tokens。")
        extra_body = {"max_tokens": max_output} if token_field == "max_tokens" else {}
        if dashscope and model_name.startswith("qwen3.8-"):
            extra_body["enable_thinking"] = False
        # 保留 Chat Completions 协议和明确的超时。重试由智能体判断，避免 SDK 隐式重复调用。
        model = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            use_responses_api=False,
            max_completion_tokens=max_output if token_field == "max_completion_tokens" else None,
            extra_body=extra_body or None,
            timeout=30,
            max_retries=0,
        )
    else:
        # 演示模型提供相同的调用接口，本地时间、计算工具和执行链可以继续复用。
        model_name = "本地规则演示"
        model = DemoModel()

    # 预算估算采用实际注册工具的 Schema。知识库在启动时读入，整次运行复用。
    budget = ContextBudget(model_name, context_window, max_output,
                           [convert_to_openai_tool(tool) for tool in BUILTIN_TOOLS])
    knowledge = KnowledgeBase.from_file(PROJECT / "knowledge" / "beichen.json")
    agent = ReActAgent(model, BUILTIN_TOOLS, budget, knowledge)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    app.json.ensure_ascii = False
    # 复制公共示例列表，避免测试重复创建应用时把线上示例追加多次。
    examples = list(EXAMPLES)
    if mode == "live":
        examples.append({"title": "核查差旅政策", "prompt": "北辰差旅：普通员工在云港的住宿费每晚上限是多少？", "tools": []})

    @app.get("/")
    def index():
        # 静态页面和配置、对话接口由同一服务提供，浏览器可用相对路径发请求。
        return app.send_static_file("index.html")

    @app.get("/api/config")
    def config():
        # 前端按后端实际能力绘制工具、策略和示例。此路由只读元数据。
        return jsonify(
            mode=mode, model=model_name, examples=examples, default_strategy=DEFAULT_STRATEGY,
            strategies=STRATEGIES, context_window=context_window, max_output_tokens=max_output,
            tools=[{"name": tool.name, "label": TOOL_LABELS.get(tool.name, tool.name),
                    "description": TOOL_DESCRIPTIONS.get(tool.name, tool.description)} for tool in BUILTIN_TOOLS],
        )

    @app.post("/api/chat")
    def chat():
        # 按媒体类型、JSON 结构和字段依次验证，让格式错误在调用模型前结束。
        if not request.is_json:
            return jsonify(error="请用 JSON 提交消息。"), 415
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="请求内容必须是 JSON 对象。"), 400

        question = body.get("message")
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            return jsonify(error="请输入 1 到 4000 个字符。"), 400
        strategy = body.get("strategy", DEFAULT_STRATEGY)
        if not isinstance(strategy, str) or strategy not in STRATEGIES:
            return jsonify(error="strategy 需填写 baseline、dynamic 或 rag。"), 400
        try:
            history = parse_history(body.get("history", []))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        # 把执行器的安全错误和已完成步骤一起返回，保留排障线索与统计。
        try:
            result = agent.run(question.strip(), history, strategy=strategy)
        except AgentError as exc:
            return jsonify(error=str(exc), steps=exc.steps, diagnostics=exc.diagnostics), exc.status_code
        return jsonify(**result, mode=mode)

    @app.errorhandler(RequestEntityTooLarge)
    def oversized_request(_error):
        # 保持超大请求的错误格式与其他 API 错误一致，方便前端统一显示。
        return jsonify(error="请求过大，请缩短消息。"), 413

    return app


def parse_history(history) -> list[HumanMessage | AIMessage]:
    # 浏览器仅提交完整的问答组，本轮系统指令和工具消息由服务端自行生成。
    if not isinstance(history, list) or len(history) > 20 or len(history) % 2:
        raise ValueError("历史记录需要包含最多 10 组完整问答。")

    messages = []
    for index, entry in enumerate(history):
        role, message_type = ("assistant", AIMessage) if index % 2 else ("user", HumanMessage)
        if not isinstance(entry, dict) or entry.get("role") != role:
            raise ValueError("历史记录需要按用户提问、助手回答的顺序提供。")
        content = entry.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > 8000:
            raise ValueError("历史消息需要包含 1 到 8000 个字符。")
        messages.append(message_type(content=content))
    return messages


if __name__ == "__main__":
    # 先加载 .env 再确定默认端口，命令行 --port 可以覆盖。服务仅监听本机回环地址。
    app = create_app()
    parser = argparse.ArgumentParser(description="启动本地 AI 智能体原型系统")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()
    app.run(host="127.0.0.1", port=args.port, debug=False)
