"""Offline model substitute for exercising the same tool loop without an API key."""

import json
import re
import unicodedata

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

EXAMPLES = [
    {"title": "查询世界时间", "prompt": "纽约现在几点？", "tools": ["get_current_time"]},
    {"title": "计算表达式", "prompt": "计算 (128 + 72) * 1.15", "tools": ["calculate"]},
    {
        "title": "运行组合任务",
        "prompt": "查询伦敦当前的小时数（24 小时制），再乘以 3 并加上 7。",
        "tools": ["get_current_time", "calculate"],
    },
]

CITY_ZONES = {
    "北京": "Asia/Shanghai", "上海": "Asia/Shanghai", "伦敦": "Europe/London",
    "纽约": "America/New_York", "东京": "Asia/Tokyo", "巴黎": "Europe/Paris",
    "洛杉矶": "America/Los_Angeles", "新加坡": "Asia/Singapore", "悉尼": "Australia/Sydney",
    "香港": "Asia/Hong_Kong", "首尔": "Asia/Seoul", "迪拜": "Asia/Dubai",
}
IANA_ZONE = re.compile(r"\b[A-Za-z_+-]+(?:/[A-Za-z0-9_+-]+)+\b|\bUTC\b", re.IGNORECASE)
TIME_QUERY = re.compile(r"几点|时间|日期|时区|小时数|time\b", re.IGNORECASE)
EXPRESSION = re.compile(r"(?:(?:请)?计算\s*[:：]?\s*)?([0-9eE+\-*/%().\s^×÷−]+)[？?。=]*")
HOUR_MULTIPLIER = re.compile(r"(?:乘以|乘|×|\*|乘上)\s*(-?\d+(?:\.\d+)?)")
HOUR_OFFSET = re.compile(r"(加上?|减去?|\+|-)\s*(\d+(?:\.\d+)?)")


class DemoModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        latest = next(index for index in range(len(messages) - 1, -1, -1)
                      if isinstance(messages[index], HumanMessage))
        prompt = unicodedata.normalize("NFKC", str(messages[latest].content)).strip()
        observations = [message for message in messages[latest + 1:] if isinstance(message, ToolMessage)]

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
                expression = f"{result['hour']} * {multiplier[1]}"
                if offset := HOUR_OFFSET.search(prompt, multiplier.end()):
                    operator = "-" if offset[1].startswith(("减", "-")) else "+"
                    expression += f" {operator} {offset[2]}"
                return tool_call("calculate", {"expression": expression}, 2)
            return AIMessage(content=f"{result['timezone']} 当前时间为 {result['date']} {result['time']}。")

        # Check arithmetic first so an expression such as 128/72 stays a calculation.
        if (expression := EXPRESSION.fullmatch(prompt)) and any(char.isdecimal() for char in expression[1]):
            return tool_call("calculate", {"expression": expression[1].strip()}, 1)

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
    return AIMessage(content="", tool_calls=[{"name": name, "args": arguments, "id": f"demo_{position}"}])
