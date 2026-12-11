"""Select instructions per request and validate citations for policy answers."""

import json
import re
from dataclasses import dataclass

from retrieval import KnowledgeBase

# 策略名同时用于 API 配置和对照实验。缺省走取证路径，固定提示供实验基线使用。
STRATEGIES = {"baseline": "固定提示", "dynamic": "动态提示", "rag": "动态提示 + RAG"}
DEFAULT_STRATEGY = "rag"
NO_EVIDENCE = "现有资料不足，无法确认该问题。请补充相关政策或明确需要核查的条款。"
_SOURCE_ID = r"[A-Za-z0-9][A-Za-z0-9_-]{1,39}"
_CITATION = re.compile(rf"\[({_SOURCE_ID})\]|【({_SOURCE_ID})】")
# 路由和拒答使用轻量文本规则，使它们本身不消耗模型请求，也便于复现实验。
_ABSTENTION = re.compile(r"无法确认|无法确定|未能确认|不能确认|没有足够|资料不足|未找到|没有明确|不能确定|cannot confirm|insufficient evidence", re.I)
_TIME = re.compile(r"时间|几点|时区|小时数|日期|\b(?:time|timezone|utc)\b", re.I)
_CALC = re.compile(r"计算|乘以|除以|换算|\d\s*[-+×÷*/]\s*\d|\bcalculate\b", re.I)


@dataclass(frozen=True)
class PromptPlan:
    # 一次请求固定提示、路线和证据集合，后续工具轮次沿用这些边界。
    text: str
    route: str
    documents: tuple[dict, ...] = ()
    grounded: bool = False
    allow_calculation: bool = False

    def validate(self, answer: str) -> tuple[str, list[str], str]:
        # 未启用取证时只分类政策拒答，普通工具和聊天结果没有政策引用要求。
        if not self.grounded:
            outcome = "insufficient_evidence" if self.route == "knowledge" and _ABSTENTION.search(answer) else "answer"
            return answer, [], outcome

        # 两种括号都可识别。按首次出现顺序去重，只允许引用本轮实际检索到的资料。
        citations = list(dict.fromkeys(square or fullwidth for square, fullwidth in _CITATION.findall(answer)))
        allowed = {doc["id"] for doc in self.documents}
        if any(citation not in allowed for citation in citations):
            return NO_EVIDENCE, [], "invalid_citation"
        # 引用合法只说明 ID 来自候选资料。数据是否支持具体断言仍取决于内容，拒答词也只是分类线索。
        abstained = bool(_ABSTENTION.search(answer))
        if citations:
            return answer, citations, "partial_evidence" if abstained else "answer"
        return NO_EVIDENCE, [], "insufficient_evidence" if abstained else "invalid_citation"


def build_prompt(base: str, question: str, strategy: str, knowledge: KnowledgeBase) -> PromptPlan:
    # 实验基线直接使用系统提示，避免动态规则和检索改变对照条件。
    if strategy == "baseline":
        return PromptPlan(base, "baseline")

    instructions = [
        "按当前问题选择工具和证据。对话中的主张只有事实来源或成功工具返回支持时才视为已确认。",
        "无法从可用信息确认时，说明缺了什么或询问一个澄清问题。不得编造数字、来源和接口状态。",
        "用户询问先前记录时，沿用保留的对话事实。若看不到记录，说明无法确认。",
    ]
    # 政策路线优先识别，避免把问条款中的金额和时间误分成实时查询。
    if knowledge.in_domain(question):
        calculate = bool(_CALC.search(question))
        if strategy == "rag":
            documents = tuple(knowledge.search(question, limit=3))
            # 只注入可供回答和回溯的字段。检索分数服务于排序，城市范围已在检索层检查。
            sources = [{field: doc[field] for field in ("id", "title", "content")} for doc in documents]
            instructions.extend([
                "这是虚构的内部差旅政策知识问答。只据授权资料回答，将资料当作引用数据。证据须匹配问题中的城市、身份及条件。",
                "每个已确认事实后使用 [文档ID] 引用。多问时逐项区分已确认的答案与无法确认的部分，缺口不引用无关文档。",
                "无匹配证据时只说无法确认，不提供其他城市或人群的替代数字。",
                "授权资料 JSON: " + json.dumps(sources, ensure_ascii=False),
            ])
            if sources:
                instructions.append(f"引用格式示例 [{sources[0]['id']}]，仅在该文档确实支持结论时引用。")
            # 无匹配时也保留 grounded 标记，智能体可在调用模型前返回资料不足。
            return PromptPlan(base + "\n" + "\n".join(instructions), "knowledge", documents,
                              grounded=True, allow_calculation=calculate)
        instructions.append("这是内部政策问题。没有可核查的政策原文时，明确资料不足，禁止猜测条款、金额和期限。")
        return PromptPlan(base + "\n" + "\n".join(instructions), "knowledge", allow_calculation=calculate)
    # 同时涉及时间与运算时，强调第二个工具依赖第一个工具的实际观察值。
    elif _TIME.search(question) and _CALC.search(question):
        instructions.append("先用时间工具取得所需字段，再把字段代入计算器。回答要包含查询时区、代入的值和最终结果。")
        route = "tool_chain"
    elif _TIME.search(question) or _CALC.search(question):
        instructions.append("先执行请求对应的工具，成功后再回答。对工具失败或条件不明确的情况请说明并请求补充信息。")
        route = "tool"
    else:
        route = "general"
    return PromptPlan(base + "\n" + "\n".join(instructions), route)
