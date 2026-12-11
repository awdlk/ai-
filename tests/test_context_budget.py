"""Check context budgeting without a provider request."""

import unittest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from context_budget import ContextBudget, ContextLimitError


class ContextBudgetTests(unittest.TestCase):
    def setUp(self):
        self.budget = ContextBudget("unmapped-model-for-test", 1400, 120, [{"name": "calculate"}])
        self.system = SystemMessage(content="按历史记录回答问题。")
        self.question = HumanMessage(content="苍鹭演练启动口令是多少？")
        self.old_turn = [
            HumanMessage(content="请记住苍鹭演练启动口令 K8R-042。"),
            AIMessage(content="苍鹭演练口令是 K8R-042。"),
        ]
        self.latest_turn = [HumanMessage(content="昨天有雨。"), AIMessage(content="收到了。")]

    def test_compacts_by_complete_turn_and_recalls_an_older_fact(self):
        filler = [
            HumanMessage(content="不相关的叙述。" * 100),
            AIMessage(content="不相关的回复。" * 100),
        ]
        call = AIMessage(content="", tool_calls=[
            {"name": "calculate", "id": "call_one", "args": {"expression": "2 + 3"}},
        ])
        observation = ToolMessage(content='{"result":"5"}', tool_call_id="call_one")
        packed, stats = self.budget.plan(
            self.system, [*self.old_turn, *filler, *self.latest_turn], self.question, (call, observation),
        )

        self.assertEqual(packed, [self.system, *self.old_turn, *self.latest_turn, self.question, call, observation])
        self.assertEqual(stats["strategy"], "utf8-bytes")
        self.assertEqual(stats["kept_history_turns"], 2)
        self.assertEqual(stats["dropped_history_turns"], 1)
        self.assertEqual(stats["recalled_history_turns"], 1)
        self.assertGreater(stats["tool_schema_tokens"], 0)
        self.assertLessEqual(stats["estimated_input_tokens"], stats["input_limit_tokens"])

    def test_rejects_overlong_fixed_request_without_removing_observations(self):
        observation = ToolMessage(content="工具返回。" * 200, tool_call_id="call_big")
        with self.assertRaises(ContextLimitError) as caught:
            self.budget.plan(self.system, self.old_turn, self.question, (observation,))
        stats = caught.exception.stats
        self.assertEqual(stats["kept_history_turns"], 0)
        self.assertGreater(stats["fixed_input_tokens"], stats["input_limit_tokens"])

    def test_guarded_baseline_preserves_history_instead_of_silently_trimming(self):
        history = [HumanMessage(content="背景文字。" * 150), AIMessage(content="记录。")]
        with self.assertRaises(ContextLimitError) as caught:
            self.budget.plan(self.system, history, self.question, trim_history=False)
        self.assertEqual(caught.exception.stats["dropped_history_turns"], 0)
        self.assertGreater(
            caught.exception.stats["untrimmed_input_tokens"], caught.exception.stats["input_limit_tokens"],
        )
