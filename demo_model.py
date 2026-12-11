"""Offline model substitute for exercising the same tool loop without an API key."""

import json
import re
import unicodedata

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# 示例与本地规则配套，让用户能复现单次工具调用和有依赖的连续调用。
EXAMPLES = [
    {"title": "查询世界时间", "prompt": "纽约现在几点？", "tools": ["get_current_time"]},
    {"title": "计算表达式", "prompt": "计算 (128 + 72) * 1.15", "tools": ["calculate"]},
    {
        "title": "运行组合任务",
        "prompt": "查询伦敦当前的小时数（24 小时制），再乘以 3 并加上 7。",
        "tools": ["get_current_time", "calculate"],
    },
]

# 名称映射覆盖常见城市，也可直接输入 IANA 时区，由实际工具验证名称。
CITY_ZONES = {
    "北京": "Asia/Shanghai", "上海": "Asia/Shanghai", "伦敦": "Europe/London",
    "纽约": "America/New_York", "东京": "Asia/Tokyo", "巴黎": "Europe/Paris",
    "洛杉矶": "America/Los_Angeles", "新加坡": "Asia/Singapore", "悉尼": "Australia/Sydney",
    "香港": "Asia/Hong_Kong", "首尔": "Asia/Seoul", "迪拜": "Asia/Dubai",
}
IANA_ZONE = re.compile(r"\b[A-Za-z_+-]+(?:/[A-Za-z0-9_+-]+)+\b|\bUTC\b", re.IGNORECASE)
TIME_QUERY = re.compile(r"几点|时间|日期|时区|小时数|time\b", re.IGNORECASE)
EXPRESSION = re.compile(r"(?:(?:请)?计算\s*[:：]?\s*)?([0-9eE+\-*/%().\s^×÷−]+)[？?。=]*")
# 组合演示只提取一个乘数和其后的可选偏移值，计算交给真实计算器。
HOUR_MULTIPLIER = re.compile(r"(?:乘以|乘|×|\*|乘上)\s*(-?\d+(?:\.\d+)?)")
HOUR_OFFSET = re.compile(r"(加上?|减去?|\+|-)\s*(\d+(?:\.\d+)?)")


class DemoModel:
    def bind_tools(self, tools):
        # 对齐 LangChain 模型接口，主循环可以复用同一流程。工具名称和参数仍由主循环验证。
        return self

    def invoke(self, messages):
        # 从末尾定位当前问题。只查看这条问题之后收到的结果，避免误用上一轮工具输出。
        latest = next(index for index in range(len(messages) - 1, -1, -1)
                      if isinstance(messages[index], HumanMessage))
        prompt = unicodedata.normalize("NFKC", str(messages[latest].content)).strip()
        observations = [message for message in messages[latest + 1:] if isinstance(message, ToolMessage)]

        # 有观察值时优先消费它。错误结束演示，成功后根据工具类型决定总结还是请求下一个工具。
        if observations:
            result = json.loads(observations[-1].content)
            if "error" in result:
                return AIMessage(content=f"工具返回错误：{result['error']}")
            if observations[-1].name == "calculate":
                calculation = f"{result['expression']} = {result['result']}。"
                if len(observations) > 1:
                    time = json.loads(observations[0].content)
                    calculation = (f"{time['timezone']} 当前时间为 {time['time']}，"
                                   f"24 小时制的小时数是 {time['hour']}。\n{calculation}")
                return AIMessage(content=calculation)

            multiplier = HOUR_MULTIPLIER.search(prompt)
            if "小时" in prompt and multiplier:
                # 必须从时区工具结果取小时，不按文本猜测时间，也不在这个替身内执行算术。
                expression = f"{result['hour']} * {multiplier[1]}"
                if offset := HOUR_OFFSET.search(prompt, multiplier.end()):
                    operator = "-" if offset[1].startswith(("减", "-")) else "+"
                    expression += f" {operator} {offset[2]}"
                return tool_call("calculate", {"expression": expression}, 2)
            return AIMessage(content=f"{result['timezone']} 当前时间为 {result['date']} {result['time']}。")

        # 首轮优先完整匹配算式，含除号的输入也按计算题进入工具流程。
        if (expression := EXPRESSION.fullmatch(prompt)) and any(char.isdecimal() for char in expression[1]):
            return tool_call("calculate", {"expression": expression[1].strip()}, 1)

        # 明写的时区优先于城市别名。仅有时间意图时询问地点，避免替用户猜测。
        zone = IANA_ZONE.search(prompt)
        timezone = zone[0] if zone else next((zone for city, zone in CITY_ZONES.items() if city in prompt), None)
        if timezone or TIME_QUERY.search(prompt):
            if not timezone:
                return AIMessage(content="请指定城市或 IANA 时区，例如北京、伦敦或 Asia/Tokyo。")
            if timezone.lower() == "utc":
                timezone = "UTC"
            return tool_call("get_current_time", {"timezone": timezone}, 1)

        return AIMessage(content="当前为本地规则演示。试试“纽约现在几点？”、“计算 12 * (3 + 2)”，或选择组合任务。")


def tool_call(name: str, arguments: dict, position: int) -> AIMessage:
    # 生成与真实模型一致的调用消息形状，当前位置决定可供追踪的稳定调用 ID。
    return AIMessage(content="", tool_calls=[{"name": name, "args": arguments, "id": f"demo_{position}"}])
