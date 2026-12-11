"""Regression checks for RAG evidence outcomes."""

import unittest
from pathlib import Path

from prompting import NO_EVIDENCE, build_prompt
from retrieval import KnowledgeBase


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.knowledge = KnowledgeBase.from_file(Path(__file__).parent.parent / "knowledge" / "beichen.json")

    def test_preserves_supported_part_of_a_mixed_question(self):
        plan = build_prompt("base", "北辰差旅：云港的住宿费上限以及宠物寄养补贴是多少？", "rag", self.knowledge)
        model_answer = "住宿上限为 560 元/晚 [TRAVEL-01]。宠物寄养补贴无法确认。"
        self.assertEqual(plan.validate(model_answer), (model_answer, ["TRAVEL-01"], "partial_evidence"))

    def test_rejects_a_citation_outside_retrieved_documents(self):
        plan = build_prompt("base", "北辰差旅：云港住宿费上限是多少？", "rag", self.knowledge)
        self.assertNotIn("TRAVEL-06", {doc["id"] for doc in plan.documents})
        self.assertEqual(plan.validate("上限 450 元 [TRAVEL-06]。"), (NO_EVIDENCE, [], "invalid_citation"))

    def test_accepts_fullwidth_citation_with_the_same_source_id(self):
        plan = build_prompt("base", "北辰差旅：云港住宿费上限是多少？", "rag", self.knowledge)
        answer = "住宿上限为每晚 560 元【TRAVEL-01】。"
        self.assertEqual(plan.validate(answer), (answer, ["TRAVEL-01"], "answer"))

    def test_uses_current_document_and_constrains_no_evidence(self):
        matching = build_prompt("base", "北辰差旅：普通员工在云港的住宿费每晚上限是多少？", "rag", self.knowledge)
        missing = build_prompt("base", "北辰差旅有宠物寄养补贴吗？", "rag", self.knowledge)
        self.assertIn("560 元", matching.text)
        self.assertNotIn("450 元", matching.text)
        self.assertTrue(missing.grounded)
        self.assertFalse(missing.documents)

    def test_excludes_city_specific_document_without_its_city(self):
        mismatch = build_prompt("base", "北辰差旅：普通员工在雪湾的住宿费每晚上限是多少？", "rag", self.knowledge)
        self.assertFalse(mismatch.documents)
        english = build_prompt("base", "What is Beichen's hotel cap in Yungang?", "rag", self.knowledge)
        self.assertEqual([doc["id"] for doc in english.documents], ["TRAVEL-01"])
