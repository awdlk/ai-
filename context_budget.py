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
        self.stats = stats


@lru_cache(maxsize=16)
def _encoding_for_model(model: str) -> tiktoken.Encoding | None:
    try:
        return tiktoken.encoding_for_model(model)
    except (KeyError, OSError, ValueError):
        return None


def _compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


_TERM_RUN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9][a-z0-9_-]+")
_COMMON_TERMS = {
    "多少", "告诉", "关于", "回答", "刚才", "请问", "什么", "是否", "我们", "一下", "之前",
    "and", "are", "about", "please", "that", "the", "this", "was", "what", "when", "you",
}


def _terms(text: str) -> set[str]:
    terms = set()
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
        if reserved_output < 1 or safety_tokens < 0 or context_window <= reserved_output + safety_tokens:
            raise ValueError("上下文预算必须大于输出预留和安全余量之和。")
        self.encoding = _encoding_for_model(model)
        self.context_window = context_window
        self.reserved_output = reserved_output
        self.safety_tokens = safety_tokens
        self.input_limit = context_window - reserved_output - safety_tokens
        self.tool_schema_tokens = self.count_text(_compact_json(list(tool_schemas))) + 8 if tool_schemas else 0

    def count_text(self, text: str) -> int:
        if self.encoding is not None:
            return len(self.encoding.encode_ordinary(text))
        return len(text.encode("utf-8", errors="surrogatepass"))

    def count_message(self, message: BaseMessage) -> int:
        payload = {"role": message.type, "content": message.content}
        if message.name:
            payload["name"] = message.name
        if isinstance(message, AIMessage):
            raw_calls = message.additional_kwargs.get("tool_calls")
            if raw_calls:
                payload["tool_calls"] = raw_calls
            elif message.tool_calls or message.invalid_tool_calls:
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
        if len(history) % 2:
            raise ValueError("上下文预算需要成对的历史问答。")
        pairs = list(zip(history[::2], history[1::2]))
        pair_sizes = [sum(self.count_message(message) for message in pair) for pair in pairs]
        required = (
            self.tool_schema_tokens + 3
            + sum(self.count_message(message) for message in (system, current, *observations))
        )
        untrimmed = required + sum(pair_sizes)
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
        if pair_sizes[newest] <= remaining:
            selected.add(newest)
            remaining -= pair_sizes[newest]

        # Recall one much older turn when its wording overlaps the current question.
        query_terms = _terms(current.text)
        candidates = []
        for index, pair in enumerate(pairs[:-2]):
            if pair_sizes[index] <= remaining:
                overlap = query_terms & (_terms(pair[0].text) | _terms(pair[1].text))
                score = sum(1 if "\u3400" <= term[0] <= "\u9fff" else 2 for term in overlap)
                if score >= 2:
                    candidates.append((score, index))
        if candidates:
            _, recalled = max(candidates)
            selected.add(recalled)
            remaining -= pair_sizes[recalled]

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
