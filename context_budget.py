"""Conservative request budgeting for complete historical turns and tool observations."""

import json
import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache

import tiktoken
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage


class ContextLimitError(ValueError):
    def __init__(self, stats: dict):
        super().__init__("当前问题、系统提示或本轮工具结果超出可用上下文，请缩短问题或分步查询。")
        # 保留失败时的估算值，调用方才能说明是历史太长还是固定内容已经超限。
        self.stats = stats


@lru_cache(maxsize=16)
def _encoding_for_model(model: str) -> tiktoken.Encoding | None:
    # 同一模型重复使用解析结果。兼容服务的模型名或分词资源不可用时，允许改用字节估算。
    try:
        return tiktoken.encoding_for_model(model)
    except (KeyError, OSError, ValueError):
        return None


def _compact_json(value) -> str:
    # 以紧凑的 Unicode JSON 估算结构化字段，避免额外空格和转义人为增大计数。
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


_TERM_RUN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9][a-z0-9_-]+")
_COMMON_TERMS = {
    "多少", "告诉", "关于", "回答", "刚才", "请问", "什么", "是否", "我们", "一下", "之前",
    "and", "are", "about", "please", "that", "the", "this", "was", "what", "when", "you",
}


def _terms(text: str) -> set[str]:
    terms = set()
    # 英文标识符按词提取，汉字按相邻两字提取。去掉常见问句用词后再判断相关性。
    for run in _TERM_RUN.findall(unicodedata.normalize("NFKC", text).casefold()):
        if "\u3400" <= run[0] <= "\u9fff":
            terms.update(run[i:i + 2] for i in range(len(run) - 1))
        else:
            terms.add(run)
    return terms - _COMMON_TERMS


class ContextBudget:
    def __init__(
        self,
        model: str,
        context_window: int,
        reserved_output: int,
        tool_schemas: Sequence[dict] = (),
        *,
        safety_tokens: int = 128,
    ):
        # 输出预留和安全余量先从总窗口扣除，避免输入占满窗口后没有生成空间。
        if reserved_output < 1 or safety_tokens < 0 or context_window <= reserved_output + safety_tokens:
            raise ValueError("上下文预算必须大于输出预留和安全余量之和。")
        self.encoding = _encoding_for_model(model)
        self.context_window = context_window
        self.reserved_output = reserved_output
        self.safety_tokens = safety_tokens
        self.input_limit = context_window - reserved_output - safety_tokens
        # 为工具参数定义也预留空间。这里一次性计入构建时传入的 Schema，包含少量结构开销。
        self.tool_schema_tokens = self.count_text(_compact_json(list(tool_schemas))) + 8 if tool_schemas else 0

    def count_text(self, text: str) -> int:
        if self.encoding is not None:
            return len(self.encoding.encode_ordinary(text))
        # 缺少适用分词器时以字节数作保守估计，其结果可能高于服务商报告的令牌数。
        return len(text.encode("utf-8", errors="surrogatepass"))

    def count_message(self, message: BaseMessage) -> int:
        # 角色、名称、调用参数和关联 ID 都会占用输入，不能只数用户看到的文本。
        payload = {"role": message.type, "content": message.content}
        if message.name:
            payload["name"] = message.name
        if isinstance(message, AIMessage):
            raw_calls = message.additional_kwargs.get("tool_calls")
            if raw_calls:
                payload["tool_calls"] = raw_calls
            elif message.tool_calls or message.invalid_tool_calls:
                # 演示或兼容模型可能只提供标准化数据。按协议形状重建，失败调用的原始参数也纳入估算。
                payload["tool_calls"] = [
                    {
                        "id": call.get("id"),
                        "type": "function",
                        "function": {
                            "name": call.get("name"),
                            "arguments": (
                                call.get("args") if isinstance(call.get("args"), str)
                                else _compact_json(call.get("args"))
                            ),
                        },
                    }
                    for call in (*message.tool_calls, *message.invalid_tool_calls)
                ]
        if isinstance(message, ToolMessage):
            payload["tool_call_id"] = message.tool_call_id
        # 常数是消息包装开销的近似值，服务商统计由主循环另行记录。
        return self.count_text(_compact_json(payload)) + 4

    def plan(
        self,
        system: SystemMessage,
        history: Sequence[BaseMessage],
        current: HumanMessage,
        observations: Sequence[BaseMessage] = (),
        *,
        trim_history: bool = True,
    ) -> tuple[list[BaseMessage], dict]:
        # 以完整问答作为删除单位。系统提示、当前问题和本轮工具往返必须一起保留。
        if len(history) % 2:
            raise ValueError("上下文预算需要成对的历史问答。")
        pairs = list(zip(history[::2], history[1::2]))
        pair_sizes = [sum(self.count_message(message) for message in pair) for pair in pairs]
        required = (
            self.tool_schema_tokens + 3
            + sum(self.count_message(message) for message in (system, current, *observations))
        )
        untrimmed = required + sum(pair_sizes)
        # 先记录完整输入，让调用方能对照预算前后的大小，并检查是否曾找回旧轮次。
        stats = {
            "strategy": self.encoding.name if self.encoding is not None else "utf8-bytes",
            "context_window": self.context_window,
            "reserved_output_tokens": self.reserved_output,
            "safety_tokens": self.safety_tokens,
            "tool_schema_tokens": self.tool_schema_tokens,
            "input_limit_tokens": self.input_limit,
            "fixed_input_tokens": required,
            "untrimmed_input_tokens": untrimmed,
            "estimated_input_tokens": untrimmed,
            "kept_history_turns": len(pairs),
            "dropped_history_turns": 0,
            "recalled_history_turns": 0,
        }
        # 能直接装下时沿用原顺序。禁用裁剪的对照策略在超限时交由上层决定是否送出完整输入。
        if untrimmed <= self.input_limit or not trim_history:
            if untrimmed > self.input_limit:
                raise ContextLimitError(stats)
            return [system, *history, current, *observations], stats
        if required > self.input_limit:
            stats.update(estimated_input_tokens=required, kept_history_turns=0, dropped_history_turns=len(pairs))
            raise ContextLimitError(stats)

        remaining = self.input_limit - required
        selected = set()
        newest = len(pairs) - 1
        # 最近一轮优先是因为追问通常承接上一句。装不下时仍允许挑选更短的轮次。
        if pair_sizes[newest] <= remaining:
            selected.add(newest)
            remaining -= pair_sizes[newest]

        # 另外为一组更早的相关问答留机会，避免纯按时间裁剪丢掉最初给出的口令等关键信息。
        query_terms = _terms(current.text)
        candidates = []
        for index, pair in enumerate(pairs[:-2]):
            if pair_sizes[index] <= remaining:
                overlap = query_terms & (_terms(pair[0].text) | _terms(pair[1].text))
                # 一个标识符命中或两个中文二字词命中即可入选，弱匹配不占据找回名额。
                score = sum(1 if "\u3400" <= term[0] <= "\u9fff" else 2 for term in overlap)
                if score >= 2:
                    candidates.append((score, index))
        if candidates:
            # 元组先比较匹配分，分数相同时取较新的轮次。
            _, recalled = max(candidates)
            selected.add(recalled)
            remaining -= pair_sizes[recalled]

        # 再用剩余空间补充近期问答，最终恢复时间顺序，避免把找回的旧回答当作最新事实。
        for index in range(newest, -1, -1):
            if index not in selected and pair_sizes[index] <= remaining:
                selected.add(index)
                remaining -= pair_sizes[index]

        kept = [message for index in sorted(selected) for message in pairs[index]]
        stats.update(
            estimated_input_tokens=self.input_limit - remaining,
            kept_history_turns=len(selected),
            dropped_history_turns=len(pairs) - len(selected),
            recalled_history_turns=int(bool(candidates)),
        )
        return [system, *kept, current, *observations], stats
