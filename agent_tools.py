"""The tools registered with the conversation agent."""

import ast
import operator
import re
from datetime import datetime
from decimal import Context, Decimal, DecimalException, Underflow, localcontext
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field


class TimeArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    timezone: str = Field(
        min_length=1,
        max_length=80,
        description="IANA 时区名称，例如 Asia/Shanghai、Europe/London 或 UTC。",
    )


class CalculatorArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    expression: str = Field(
        min_length=1,
        max_length=160,
        description="数值表达式，支持括号、+、-、*、/、% 和 **（整数指数）。",
    )


@tool(args_schema=TimeArguments)
def get_current_time(timezone: str) -> dict[str, str | int]:
    """查询指定时区的当前日期、时间和时分秒。返回的数字字段可用于后续计算。"""
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ValueError("无法识别该时区，请使用 Asia/Shanghai 等 IANA 时区名称。") from error

    now = datetime.now(zone).replace(microsecond=0)
    return {
        "timezone": timezone,
        "datetime": now.isoformat(timespec="seconds"),
        "date": now.date().isoformat(),
        "time": now.time().isoformat(timespec="seconds"),
        "hour": now.hour,
        "minute": now.minute,
        "second": now.second,
    }


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SYMBOLS = str.maketrans(
    "０１２３４５６７８９．＋－＊／％（）×÷−",
    "0123456789.+-*/%()*/-",
)
_CALCULATION_CONTEXT = Context(prec=34, Emin=-100, Emax=100)
_CALCULATION_CONTEXT.traps[Underflow] = True


def _evaluate(node: ast.AST, expression: str) -> Decimal:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(expression, node)
        return +Decimal(literal)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, expression)
        return -value if isinstance(node.op, ast.USub) else value

    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left = _evaluate(node.left, expression)
        right = _evaluate(node.right, expression)
        if isinstance(node.op, ast.Pow):
            if right != right.to_integral_value() or abs(right) > 100:
                raise ValueError("指数必须是 −100 到 100 之间的整数。")
            if left.is_zero() and right < 0:
                raise ValueError("0 不能取负数次幂。")
        if isinstance(node.op, (ast.Div, ast.Mod)) and right.is_zero():
            raise ValueError("除数不能为 0。")
        return _OPERATORS[type(node.op)](left, right)

    raise ValueError("仅支持数字、括号和 +、-、*、/、%、** 运算。")


@tool(args_schema=CalculatorArguments)
def calculate(expression: str) -> dict[str, str]:
    """计算基础四则运算、余数及整数次幂，返回十进制结果。"""
    normalized = expression.translate(_SYMBOLS).replace("^", "**").strip()
    if not re.fullmatch(r"[0-9eE.+*/%()\s-]+", normalized):
        raise ValueError("仅支持数字、括号和 +、-、*、/、%、** 运算。")

    try:
        syntax = ast.parse(normalized, mode="eval")
    except SyntaxError as error:
        raise ValueError("表达式格式不正确，请检查数字、运算符和括号。") from error

    if sum(1 for _ in ast.walk(syntax)) > 65:
        raise ValueError("表达式过于复杂，请分步计算。")

    try:
        with localcontext(_CALCULATION_CONTEXT):
            result = _evaluate(syntax.body, normalized)
    except DecimalException as error:
        raise ValueError("计算无定义或数值超出可计算范围。") from error

    decimal_text = format(result, "f") if result else "0"
    if "." in decimal_text:
        decimal_text = decimal_text.rstrip("0").rstrip(".")
    return {"expression": expression, "result": decimal_text}


BUILTIN_TOOLS = (get_current_time, calculate)
