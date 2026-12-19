# -*- coding: utf-8 -*-
"""tests/test_history_record.py —— 提问记录（history 列表元素）单元测试

覆盖内容 1（2）“用户交互”中“将用户所有提问记录存入列表”的要求：
    · 每轮提问生成一条记录，包含问题、关键词、类别、匹配问题、匹配度、答案等字段；
    · 记录按提问顺序追加，序号连续，同一问题多次提问会保存多条记录；
    · 未匹配的问题也会被记录（matched=False，matched_question=None，答案为兜底话术）；
    · 记录可以直接 JSON 序列化（用于保存为 data/qa_history.json）。
"""

import json
import os
import sys
import unittest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from app import make_history_record
from matcher import FALLBACK_ANSWER, match_question


def build_history(questions):
    """模拟界面的提问过程：逐条追加到 history 列表。"""
    history = []
    for i, text in enumerate(questions, start=1):
        history.append(make_history_record(i, match_question(text)))
    return history


class TestHistoryRecord(unittest.TestCase):
    def test_record_fields_for_matched_question(self):
        rec = make_history_record(1, match_question("AI是什么"))
        self.assertEqual(rec["index"], 1)
        self.assertEqual(rec["question"], "AI是什么")
        self.assertEqual(rec["keywords"], ["人工智能", "是什么"])
        self.assertIn("基础概念", rec["categories"])
        self.assertTrue(rec["matched"])
        self.assertEqual(rec["matched_question"], "什么是人工智能？")
        self.assertEqual(rec["overlap"], ["人工智能", "是什么"])
        self.assertEqual(rec["score"], 2)
        self.assertIsInstance(rec["answer"], str)
        self.assertRegex(rec["time"], r"^\d{2}:\d{2}:\d{2}$")

    def test_record_fields_for_unmatched_question(self):
        rec = make_history_record(2, match_question("今天天气怎么样？"))
        self.assertEqual(rec["index"], 2)
        self.assertFalse(rec["matched"])
        self.assertIsNone(rec["matched_question"])
        self.assertEqual(rec["score"], 0)
        self.assertEqual(rec["overlap"], [])
        self.assertEqual(rec["answer"], FALLBACK_ANSWER)

    def test_history_list_keeps_order_and_matched_flag(self):
        history = build_history(["AI是什么", "什么是区块链？", "机器学习和深度学习的区别"])
        self.assertEqual([r["index"] for r in history], [1, 2, 3])
        self.assertEqual([r["matched"] for r in history], [True, False, True])
        self.assertEqual(history[2]["matched_question"], "机器学习和深度学习的区别是什么？")

    def test_repeated_question_creates_multiple_records(self):
        """同一问题多次提问，每条都独立保存在列表中"""
        history = build_history(["什么是深度学习？", "什么是深度学习？"])
        self.assertEqual(len(history), 2)
        self.assertEqual([r["index"] for r in history], [1, 2])
        self.assertEqual(history[0]["answer"], history[1]["answer"])
        self.assertIsNot(history[0], history[1])

    def test_records_are_json_serializable(self):
        history = build_history(["监督学习和无监督学习的区别", "今天天气怎么样？"])
        text = json.dumps(history, ensure_ascii=False)
        loaded = json.loads(text)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["matched_question"], "监督学习和无监督学习的区别是什么？")
        self.assertEqual(loaded[1]["answer"], FALLBACK_ANSWER)


if __name__ == "__main__":
    unittest.main()
