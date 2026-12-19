# -*- coding: utf-8 -*-
"""tests/test_matcher.py —— 匹配模块（matcher.py）单元测试

覆盖内容 1（3）“问答匹配”的各项要求：
    · 关键词提取：转为集合、自动去重、最长优先、英文词边界、英文缩写归一化；
    · 交集匹配：交集元素最多的问题为最佳匹配，返回对应答案；
    · 意图词不能单独促成匹配；
    · 分类优化：先定类别缩小候选范围；
    · 未匹配时返回“抱歉，未找到相关答案，请尝试其他问题”。
"""

import os
import sys
import unittest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from knowledge_base import KNOWLEDGE_BASE, QUESTION_KEYWORDS
from matcher import (
    FALLBACK_ANSWER, _best_in, detect_category, extract_keywords, match_question,
)

RESULT_FIELDS = [
    "question", "user_keywords", "category_hits", "categories", "candidates",
    "searched_all", "matched", "best_question", "answer", "overlap", "score",
    "coverage", "all_scores",
]


class TestExtractKeywords(unittest.TestCase):
    def test_basic_chinese_question(self):
        self.assertEqual(extract_keywords("什么是人工智能？"), {"人工智能"})

    def test_result_is_a_set(self):
        self.assertIsInstance(extract_keywords("什么是深度学习"), set)

    def test_duplicate_words_are_deduplicated(self):
        """重复出现的关键词在集合中只保留一个"""
        self.assertEqual(extract_keywords("深度学习与深度学习"), {"深度学习"})

    def test_alias_is_normalized(self):
        """英文缩写归一化为标准关键词"""
        self.assertEqual(extract_keywords("AI是什么"), {"人工智能", "是什么"})
        self.assertEqual(extract_keywords("NLP"), {"自然语言处理"})
        self.assertEqual(extract_keywords("ml和dl"), {"机器学习", "深度学习"})

    def test_english_word_boundary(self):
        """英文按单词边界匹配：train 里的 ai 不算“人工智能”"""
        self.assertEqual(extract_keywords("train the model"), set())
        self.assertEqual(extract_keywords("ai助手"), {"人工智能"})

    def test_case_insensitive(self):
        self.assertEqual(extract_keywords("PYTHON"), {"python"})
        self.assertEqual(extract_keywords("python"), {"python"})

    def test_longest_match_keeps_compound_word(self):
        """最长优先：“无监督学习”不会被拆成“监督学习”"""
        self.assertEqual(extract_keywords("无监督学习"), {"无监督学习"})
        self.assertEqual(extract_keywords("监督学习和无监督学习的区别"),
                         {"监督学习", "无监督学习", "区别"})

    def test_empty_and_unrelated_input(self):
        self.assertEqual(extract_keywords(""), set())
        self.assertEqual(extract_keywords("   "), set())
        self.assertEqual(extract_keywords("什么是区块链？"), set())


class TestDetectCategory(unittest.TestCase):
    def test_detect_single_category(self):
        r = detect_category(extract_keywords("Python在人工智能中的作用"))
        self.assertEqual(r["cats"], ["技术应用"])
        self.assertIn("python", r["hits"]["技术应用"])

    def test_no_category_hit(self):
        r = detect_category(extract_keywords("今天天气怎么样？"))
        self.assertEqual(r["max_hit"], 0)
        self.assertEqual(r["cats"], [])


class TestMatchQuestion(unittest.TestCase):
    def test_every_question_matches_itself(self):
        """知识库中每个问题提问自身都应匹配到自身并返回原答案"""
        for q in KNOWLEDGE_BASE:
            with self.subTest(question=q):
                r = match_question(q)
                self.assertTrue(r["matched"])
                self.assertEqual(r["best_question"], q)
                self.assertEqual(r["answer"], KNOWLEDGE_BASE[q])

    def test_paraphrases_match_expected_question(self):
        """多种自然问法（含英文缩写、省略问法）应匹配到正确问题"""
        cases = {
            "AI是什么": "什么是人工智能？",
            "ML是什么": "什么是机器学习？",
            "DL是什么": "什么是深度学习？",
            "什么是NLP": "什么是自然语言处理？",
            "机器学习和深度学习的区别": "机器学习和深度学习的区别是什么？",
            "监督学习和无监督学习的区别": "监督学习和无监督学习的区别是什么？",
            "Python在人工智能中的作用": "Python在人工智能中的作用？",
            "人工智能有哪些典型应用": "人工智能有哪些典型应用？",
            "典型应用场景": "人工智能有哪些典型应用？",
            "人工智能会带来哪些伦理问题": "人工智能会带来哪些伦理问题？",
            "大模型是什么": "什么是大模型？",
            "神经网络原理": "神经网络的基本原理是什么？",
            "强化学习": "什么是强化学习？",
            "图灵测试": "什么是图灵测试？",
            "计算机视觉": "什么是计算机视觉？",
            "人工智能有哪些常用的开发框架": "人工智能有哪些常用的开发框架？",
            "训练为什么需要大量数据": "人工智能训练为什么需要大量数据？",
            "人工智能的发展面临哪些挑战": "人工智能的发展面临哪些挑战？",
            "人工智能的发展经历了哪几个阶段": "人工智能的发展经历了哪几个阶段？",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                r = match_question(text)
                self.assertTrue(r["matched"])
                self.assertEqual(r["best_question"], expected)

    def test_score_is_overlap_size(self):
        """匹配度等于用户关键词集合与最佳问题关键词集合的交集元素个数"""
        r = match_question("机器学习和深度学习的区别")
        best_kw = QUESTION_KEYWORDS[r["best_question"]]
        self.assertEqual(r["overlap"], r["user_keywords"] & best_kw)
        self.assertEqual(r["score"], len(r["overlap"]))
        self.assertEqual(r["score"], 3)
        self.assertAlmostEqual(r["coverage"], r["score"] / len(best_kw))

    def test_highest_overlap_wins(self):
        """交集最大的问题胜出：对比类问法不能匹配到单概念问题"""
        r = match_question("机器学习和深度学习的区别")
        scores = r["all_scores"]
        self.assertEqual(scores["机器学习和深度学习的区别是什么？"], 3)
        self.assertEqual(scores["什么是机器学习？"], 1)
        self.assertEqual(scores["什么是深度学习？"], 1)
        self.assertEqual(r["score"], max(scores.values()))

    def test_category_optimization_reduces_candidates(self):
        """分类优化：先锁定“机器学习”类别，只在 8 题内比较（全库 18 题）"""
        r = match_question("机器学习和深度学习的区别")
        self.assertEqual(r["categories"], ["机器学习"])
        self.assertEqual(r["candidates"], 8)
        self.assertLess(r["candidates"], len(KNOWLEDGE_BASE))
        self.assertFalse(r["searched_all"])

    def test_intent_words_alone_cannot_match(self):
        """只有“是什么”这类意图词、没有主题关键词时不算匹配"""
        r = match_question("是什么")
        self.assertIn("是什么", r["user_keywords"])
        self.assertFalse(r["matched"])
        self.assertEqual(r["answer"], FALLBACK_ANSWER)

    def test_fallback_for_unrelated_questions(self):
        for text in ["今天天气怎么样？", "什么是区块链？", "帮我写一首诗", "CNN", ""]:
            with self.subTest(text=text):
                r = match_question(text)
                self.assertFalse(r["matched"])
                self.assertIsNone(r["best_question"])
                self.assertEqual(r["score"], 0)
                self.assertEqual(r["overlap"], set())
                self.assertEqual(r["answer"], FALLBACK_ANSWER)
                self.assertEqual(r["answer"], "抱歉，未找到相关答案，请尝试其他问题")

    def test_result_contains_all_fields(self):
        r = match_question("什么是深度学习？")
        for field in RESULT_FIELDS:
            with self.subTest(field=field):
                self.assertIn(field, r)

    def test_best_in_requires_topic_keyword(self):
        """_best_in：交集里只有意图词时应返回 None"""
        self.assertIsNone(_best_in({"是什么", "哪些"}, ["什么是深度学习？"]))
        hit = _best_in({"深度学习", "是什么"}, ["什么是机器学习？", "什么是深度学习？"])
        self.assertEqual(hit["question"], "什么是深度学习？")


if __name__ == "__main__":
    unittest.main()
