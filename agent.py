"""LangChain tool registration and bounded ReAct loop."""

import json
import logging
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from openai import (APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError,
                    NotFoundError, OpenAIError, PermissionDeniedError, RateLimitError)
from pydantic import ValidationError

from context_budget import ContextBudget, ContextLimitError
from prompting import DEFAULT_STRATEGY, NO_EVIDENCE, build_prompt
from retrieval import KnowledgeBase

# 基础提示约定工具、数据来源和依赖顺序，具体请求可在其上叠加任务策略。
SYSTEM_PROMPT = """你是一个中文对话助手。结合对话上下文回答问题，优先使用用户的语言。
当前日期、时间和时区信息由 get_current_time 查询，计算表达式由 calculate 执行。
把城市转换为 IANA 时区（北京用 Asia/Shanghai），地点不明确时向用户确认。
当后一步依赖前一步时，先调用前一个工具，等结果返回后，再从结果取值作为后续参数。
例如需要对某地当前的小时数做计算时，先查询时区，再将结果中的 hour 代入表达式。
工具出错时可以修正参数后重试，也可以如实告诉用户遇到的问题。不要编造工具结果。
完成后直接给出简洁、易读的答案。可以说明计算式和结果，不输出私有推理过程。
"""

MAX_TOOL_CALLS = 8
logger = logging.getLogger(__name__)


class AgentError(Exception):
    # 错误也携带当时的工具轨迹和诊断，让 Flask 可以沿用同一种响应结构。
    def __init__(self, message: str, steps: list[dict], diagnostics: dict, outcome: str, status_code: int = 502):
        super().__init__(message)
        self.steps = steps.copy()
        self.status_code = status_code
        self.diagnostics = {**diagnostics, "outcome": outcome}


class ReActAgent:
    def __init__(self, model, tools: Sequence[BaseTool], budget: ContextBudget, knowledge: KnowledgeBase):
        # 绑定与执行共用同一工具注册表，名称冲突在启动期发现。
        self.tools = {tool.name: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError("工具名称必须唯一。")
        # 分别构建完整工具、无工具和仅计算器的绑定，以便按任务缩小工具范围。
        self.model = model.bind_tools(list(self.tools.values()))
        self.model_without_tools = model
        self.model_calculator = model.bind_tools([self.tools["calculate"]]) if "calculate" in self.tools else model
        self.budget = budget
        self.knowledge = knowledge

    def run(self, message: str, history: Sequence[BaseMessage] = (), *, strategy: str = DEFAULT_STRATEGY) -> dict:
        # 每个请求单独保留用户可见的轨迹和送回模型的消息，避免串到其他会话。
        plan = build_prompt(SYSTEM_PROMPT, message, strategy, self.knowledge)
        system, question = SystemMessage(content=plan.text), HumanMessage(content=message)
        steps = []
        observations = []
        model = self.model
        enabled_tools = self.tools.keys()
        # 政策问答依赖授权资料，只有明确需要计算时才开放计算器。
        if plan.route == "knowledge":
            if plan.allow_calculation and "calculate" in self.tools:
                model, enabled_tools = self.model_calculator, ("calculate",)
            else:
                model, enabled_tools = self.model_without_tools, ()
        # 模型用量起初为空，以区分供应商未报告和确实为零。
        diagnostics = {
            "strategy": strategy, "route": plan.route, "model_calls": 0,
            "usage_calls": 0, "input_tokens": None, "output_tokens": None,
            "history_dropped": 0, "estimated_input_tokens": None, "provider_context_retries": 0,
            "sources": [{"id": doc["id"], "title": doc["title"]} for doc in plan.documents],
            "enabled_tools": list(enabled_tools),
        }
        # 缺少授权证据时由服务直接给出答复，避免无依据生成和不必要的上游调用。
        if plan.grounded and not plan.documents:
            diagnostics["outcome"] = "insufficient_evidence"
            return {"answer": NO_EVIDENCE, "steps": steps, "citations": [], "diagnostics": diagnostics}

        active_history = history
        while True:
            # 工具结果会逐轮增长，发送下一批消息前要重新计算预算。
            try:
                messages, budget_stats = self.budget.plan(system, active_history, question, observations,
                                                         trim_history=strategy != "baseline")
            except ContextLimitError as exc:
                budget_stats = exc.stats
                if strategy != "baseline":
                    record_budget(diagnostics, budget_stats, len(history) // 2)
                    raise AgentError(str(exc), steps, diagnostics, "context_budget", 413) from exc
                # 对照组保留原始历史，供实验对比使用。
                messages = [system, *active_history, question, *observations]
            record_budget(diagnostics, budget_stats, len(history) // 2)
            diagnostics["model_calls"] += 1
            # 按常见失败类型映射状态码和可操作的错误信息，避免原样回传上游异常详情。
            try:
                response = model.invoke(messages)
            except APITimeoutError as exc:
                raise AgentError("模型响应超时，请重试。", steps, diagnostics, "timeout", 504) from exc
            except (AuthenticationError, PermissionDeniedError) as exc:
                diagnostics["provider_status"] = exc.status_code
                raise AgentError("模型服务鉴权失败，请检查密钥、地区和模型权限。", steps, diagnostics, "auth") from exc
            except RateLimitError as exc:
                diagnostics["provider_status"] = exc.status_code
                raise AgentError("模型服务调用受限，请检查额度或稍后重试。", steps, diagnostics, "rate_limit", 429) from exc
            except APIConnectionError as exc:
                raise AgentError("无法连接模型服务，请检查接口地址和网络。", steps, diagnostics, "connection") from exc
            except APIStatusError as exc:
                diagnostics["provider_status"] = exc.status_code
                if is_provider_context_error(exc):
                    # 只对仍带历史的优化路径重试一次，本轮问题和工具观察完整保留。
                    if strategy != "baseline" and budget_stats["kept_history_turns"] and not diagnostics["provider_context_retries"]:
                        active_history = ()
                        diagnostics["provider_context_retries"] = 1
                        continue
                    raise AgentError("模型服务拒绝当前上下文长度，请缩短问题或分步查询。",
                                     steps, diagnostics, "provider_context", 413) from exc
                if isinstance(exc, NotFoundError) or exc.status_code in (400, 422):
                    raise AgentError("模型服务拒绝请求，请检查模型名、兼容参数和工具支持。",
                                     steps, diagnostics, "provider_config") from exc
                raise AgentError("模型服务返回错误，请稍后重试。", steps, diagnostics, "provider_error") from exc
            except (OpenAIError, ValidationError) as exc:
                raise AgentError("模型服务未返回可用响应。", steps, diagnostics, "provider_error") from exc

            if not isinstance(response, AIMessage):
                raise AgentError("模型返回了无法识别的消息。", steps, diagnostics, "model_protocol")

            # 一次用户请求可触发多个模型轮次，供应商实际报告的用量按轮累加。
            if response.usage_metadata:
                diagnostics["usage_calls"] += 1
                for key in ("input_tokens", "output_tokens"):
                    diagnostics[key] = (diagnostics[key] or 0) + response.usage_metadata[key]

            if response.response_metadata.get("finish_reason") == "length":
                raise AgentError("模型响应已达到输出上限，请分步提问。", steps, diagnostics, "model_output_limit")

            # 参数无效的请求也要考虑，模型可能需要明确的错误结果才能修复参数。
            calls = [(call, False) for call in response.tool_calls]
            calls.extend((call, True) for call in response.invalid_tool_calls)
            if not calls:
                # 模型结束工具链时才提取文本，并按该请求的提示计划校验引用与证据来源。
                answer = response.text.strip()
                if not answer:
                    raise AgentError("模型未返回可显示的答案，请重试。", steps, diagnostics, "model_protocol")
                answer, citations, outcome = plan.validate(answer)
                diagnostics["outcome"] = outcome
                return {"answer": answer, "steps": steps, "citations": citations, "diagnostics": diagnostics}

            # 先检查整批调用数与 ID，再执行任何一步，避免协议异常时只做了半批步骤。
            if len(steps) + len(calls) > MAX_TOOL_CALLS:
                raise AgentError(f"本轮已达到 {MAX_TOOL_CALLS} 次工具调用的上限，请缩小问题范围。",
                                 steps, diagnostics, "tool_limit")

            call_ids = [call.get("id") for call, _ in calls]
            if not all(call_ids) or len(set(call_ids)) != len(call_ids):
                raise AgentError("模型返回的工具调用缺少有效标识。", steps, diagnostics, "model_protocol")

            # LangChain 分开解析有效与无效调用，按供应商原顺序还原展示和执行。
            raw_calls = response.additional_kwargs.get("tool_calls") or []
            positions = {call.get("id"): index for index, call in enumerate(raw_calls)}
            calls.sort(key=lambda item: positions.get(item[0]["id"], len(positions)))
            observations.append(response)
            for call, malformed in calls:
                name = call.get("name") or "unknown"
                arguments = {"raw": call.get("args")} if malformed else call["args"]
                result, status = (self.execute(name, arguments, malformed) if name in enabled_tools
                                  else ({"error": "当前问题未启用该工具。"}, "error"))
                steps.append({"name": name, "arguments": arguments, "result": result, "status": status})
                # 工具结果用 ID 关联到原调用，下一轮可据此进行后续计算或纠正参数。
                observations.append(ToolMessage(
                    content=json.dumps(result, ensure_ascii=False, allow_nan=False),
                    tool_call_id=call["id"],
                    name=name,
                    status=status,
                ))

    def execute(self, name: str, arguments: dict, malformed: bool) -> tuple[dict, str]:
        # 参数无法解析时不进入工具。有效 JSON 也需要在调用时通过 Pydantic 校验。
        if malformed:
            return {"error": "工具参数需要是有效的 JSON 对象。"}, "error"
        if name not in self.tools:
            return {"error": "找不到该工具，请使用已注册的工具。"}, "error"

        try:
            value = self.tools[name].invoke(arguments)
        except ValidationError as exc:
            fields = [".".join(map(str, error["loc"])) for error in exc.errors()]
            return {"error": f"工具参数校验失败，请检查 {', '.join(fields)}。"}, "error"
        except (ToolException, ValueError) as exc:
            return {"error": str(exc)}, "error"
        except Exception as exc:
            # 未预期异常仅记录工具和异常类型，对外返回可读的失败提示。
            logger.warning("Tool %s failed (%s)", name, type(exc).__name__)
            return {"error": "工具执行失败，请检查输入后重试。"}, "error"

        # 统一为对象并验证可序列化，再把同一结果交给 API 和模型。
        result = value if isinstance(value, dict) else {"value": value}
        try:
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError):
            return {"error": "工具结果无法转换为 JSON。"}, "error"
        return result, "success"


def record_budget(diagnostics: dict, stats: dict, total_turns: int) -> None:
    # 以外部提交的原始轮数为基准，重试清空历史后仍能正确展示此次省略量。
    diagnostics["history_dropped"] = total_turns - stats["kept_history_turns"]
    diagnostics["estimated_input_tokens"] = stats["estimated_input_tokens"]
    diagnostics["context"] = stats


def is_provider_context_error(error: APIStatusError) -> bool:
    # 用状态码缩小范围，再匹配约定的错误代码与兼容服务常用措辞。
    if error.status_code not in (400, 413, 422):
        return False
    message = str(error.message).lower()
    return error.code == "context_length_exceeded" or any(fragment in message for fragment in (
        "maximum context length", "context length exceeded", "input token length",
        "input length exceeds", "too many tokens", "maximum input length", "range of input length",
    ))
