import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import koboldcpp


class ReasoningControlTests(unittest.TestCase):
    def setUp(self):
        self.saved_args = koboldcpp.args
        koboldcpp.args = SimpleNamespace(defaultgenamt=512)

    def tearDown(self):
        koboldcpp.args = self.saved_args

    def test_responses_reasoning_effort(self):
        genparams = {"input": "hi", "reasoning": {"effort": "high", "summary": "auto"}}
        koboldcpp.transform_genparams(genparams, 8, False)
        self.assertEqual(genparams["reasoning_effort"], "high")

    def test_responses_flat_reasoning_effort_wins(self):
        genparams = {"input": "hi", "reasoning_effort": "low", "reasoning": {"effort": "high"}}
        koboldcpp.transform_genparams(genparams, 8, False)
        self.assertEqual(genparams["reasoning_effort"], "low")

    def test_responses_without_effort(self):
        for reasoning in (None, {}, {"effort": None}, "high"):
            genparams = {"input": "hi", "reasoning": reasoning}
            koboldcpp.transform_genparams(genparams, 8, False)
            self.assertNotIn("reasoning_effort", genparams)

    def test_anthropic_thinking_budget(self):
        genparams = {"max_tokens": 4096, "messages": [{"role": "user", "content": "hi"}],
                     "thinking": {"type": "enabled", "budget_tokens": 1024}}
        koboldcpp.transform_genparams(genparams, 9, False)
        self.assertEqual(genparams["thinking_budget_tokens"], 1024)

    def test_anthropic_thinking_disabled(self):
        genparams = {"max_tokens": 4096, "messages": [{"role": "user", "content": "hi"}],
                     "thinking": {"type": "disabled"}}
        koboldcpp.transform_genparams(genparams, 9, False)
        self.assertEqual(genparams["thinking_budget_tokens"], 0)

    def test_anthropic_thinking_left_alone(self):
        for thinking in (None, {}, {"type": "adaptive"}, {"type": "enabled"}, {"type": "enabled", "budget_tokens": "x"}):
            genparams = {"max_tokens": 4096, "messages": [{"role": "user", "content": "hi"}], "thinking": thinking}
            koboldcpp.transform_genparams(genparams, 9, False)
            self.assertNotIn("thinking_budget_tokens", genparams)

    def test_anthropic_explicit_budget_wins(self):
        genparams = {"max_tokens": 4096, "messages": [{"role": "user", "content": "hi"}],
                     "thinking_budget_tokens": 200, "thinking": {"type": "enabled", "budget_tokens": 1024}}
        koboldcpp.transform_genparams(genparams, 9, False)
        self.assertEqual(genparams["thinking_budget_tokens"], 200)


if __name__ == "__main__":
    unittest.main()
