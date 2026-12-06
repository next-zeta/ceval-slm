#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""组合模板与评分入口的一致性测试（不加载模型）。"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompts import (  # noqa: E402
    FEWSHOT_STRICT_HEADER, build_prompt, format_example, template_signature, TEMPLATE_NAMES,
)
from run_eval import evaluate_rows, load_config  # noqa: E402


class ComboTemplateTests(unittest.TestCase):
    item = {
        "subject": "fixture", "qid": 0, "question": "示例题", "answer": "C",
        "options": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"},
    }
    shots = [
        {"subject": "fixture", "qid": 90, "question": "示例一", "answer": "B",
         "options": {"A": "1", "B": "2", "C": "3", "D": "4"}},
        {"subject": "fixture", "qid": 91, "question": "示例二", "answer": "D",
         "options": {"A": "a", "B": "b", "C": "c", "D": "d"}},
    ]

    def test_template_registered(self):
        self.assertIn("fewshot_strict", TEMPLATE_NAMES)
        self.assertNotEqual(template_signature("fewshot_strict"), template_signature("fewshot"))
        self.assertEqual(template_signature("fewshot_strict"), template_signature("strict_fmt"))

    def test_prompt_contains_contract_and_examples(self):
        prompt = build_prompt(self.item, "fewshot_strict", self.shots)
        self.assertTrue(prompt.startswith(FEWSHOT_STRICT_HEADER))
        for index, shot in enumerate(self.shots, start=1):
            self.assertIn(format_example(shot, index), prompt)
        self.assertTrue(prompt.rstrip().endswith("答案："))
        self.assertLess(prompt.index("示例一"), prompt.index("示例题"))

    def test_shot_template_requires_shots(self):
        with self.assertRaises(SystemExit):
            load_config(None, {"template": "fewshot_strict", "fewshot_k": 0})
        cfg = load_config(None, {"template": "fewshot_strict", "fewshot_k": 2})
        self.assertEqual(cfg["template"], "fewshot_strict")

    def test_evaluation_records_combo_template(self):
        sample = {"text_for_parsing": "答案：C", "output_tokens": 3, "prompt_tokens": 10, "truncated": False}
        with patch("run_eval.render_chat", side_effect=lambda tokenizer, prompt: prompt), \
                patch("run_eval.generate_samples", return_value=([sample], 0.1)):
            cfg = load_config(None, {"template": "fewshot_strict", "fewshot_k": 2})
            pool = {"fixture": self.shots}
            row = next(evaluate_rows([self.item], pool, cfg, None, None, None, None))
        self.assertEqual(row["template"], "fewshot_strict")
        self.assertEqual(row["extracted"], "C")
        self.assertTrue(row["correct"])
        self.assertIn(format_example(self.shots[0], 1), row["prompt"])


if __name__ == "__main__":
    unittest.main()