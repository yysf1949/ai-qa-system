# -*- coding: utf-8 -*-
"""tests/test_knowledge_base.py —— 知识库模块（knowledge_base.py）单元测试

覆盖内容 1（1）“构建知识库”的各项要求：
    · 15~20 个问题，以“问题”为键、“答案”为值存入字典；
    · 每个问题的核心关键词存入集合（frozenset）并去重；
    · 按关键词分为 4 个类别，类别关键词集合不含意图词；
    · 查询辅助函数（get_answer / questions_by_category / keyword_stats）行为正确。
"""

import os
import sys
import unittest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from knowledge_base import (
    ALIASES, ALL_KEYWORDS, CATEGORIES, CATEGORY_KEYWORDS, CATEGORY_OF, INTENT_WORDS,
    KNOWLEDGE_BASE, QUESTION_KEYWORDS, get_answer, get_questions, keyword_stats,
    questions_by_category,
)


class TestKnowledgeBase(unittest.TestCase):
    def test_question_count_in_required_range(self):
        """知识库应包含 15~20 个问题（实际 18 个）"""
        self.assertGreaterEqual(len(KNOWLEDGE_BASE), 15)
        self.assertLessEqual(len(KNOWLEDGE_BASE), 20)

    def test_question_and_answer_are_non_empty_strings(self):
        """每个问题都是非空字符串，答案是有实际内容的文字"""
        for q, a in KNOWLEDGE_BASE.items():
            with self.subTest(question=q):
                self.assertIsInstance(q, str)
                self.assertTrue(q.strip())
                self.assertIsInstance(a, str)
                self.assertGreater(len(a.strip()), 20)

    def test_every_question_has_keyword_set(self):
        """每个问题都有对应的核心关键词集合（frozenset，非空）"""
        self.assertEqual(set(QUESTION_KEYWORDS), set(KNOWLEDGE_BASE))
        for q, kws in QUESTION_KEYWORDS.items():
            with self.subTest(question=q):
                self.assertIsInstance(kws, frozenset)
                self.assertGreaterEqual(len(kws), 1)

    def test_all_keywords_is_deduplicated_union(self):
        """ALL_KEYWORDS 是全部问题关键词的并集，且集合自动去重"""
        union = set().union(*QUESTION_KEYWORDS.values())
        self.assertEqual(ALL_KEYWORDS, frozenset(union))
        self.assertEqual(len(ALL_KEYWORDS), len(union))
        self.assertLess(len(ALL_KEYWORDS), sum(len(v) for v in QUESTION_KEYWORDS.values()))

    def test_categories_cover_all_questions(self):
        """每个问题都归属某一类别，且类别都在 CATEGORIES 中"""
        self.assertEqual(set(CATEGORY_OF), set(KNOWLEDGE_BASE))
        for q, c in CATEGORY_OF.items():
            with self.subTest(question=q):
                self.assertIn(c, CATEGORIES)

    def test_questions_by_category_partition(self):
        """按类别分组后不重不漏，正好覆盖全部问题"""
        grouped = questions_by_category()
        self.assertEqual(list(grouped), CATEGORIES)
        all_q = [q for qs in grouped.values() for q in qs]
        self.assertEqual(len(all_q), len(KNOWLEDGE_BASE))
        self.assertEqual(set(all_q), set(KNOWLEDGE_BASE))

    def test_category_keywords_exclude_intent_words(self):
        """类别关键词集合只保留主题词，不包含“是什么/哪些”等意图词"""
        for c, kws in CATEGORY_KEYWORDS.items():
            with self.subTest(category=c):
                self.assertTrue(kws)
                self.assertEqual(kws & INTENT_WORDS, frozenset())

    def test_category_keywords_cover_member_keywords(self):
        """问题去掉意图词后的关键词都应包含在其所属类别的关键词集合中"""
        for q, c in CATEGORY_OF.items():
            with self.subTest(question=q):
                self.assertTrue((QUESTION_KEYWORDS[q] - INTENT_WORDS) <= CATEGORY_KEYWORDS[c])

    def test_get_answer(self):
        """get_answer 按键返回答案；不存在的问题返回 None"""
        q = "什么是人工智能？"
        self.assertEqual(get_answer(q), KNOWLEDGE_BASE[q])
        self.assertIsNone(get_answer("什么是区块链？"))

    def test_get_questions_preserves_order(self):
        self.assertEqual(get_questions(), list(KNOWLEDGE_BASE.keys()))

    def test_keyword_stats_consistency(self):
        """统计信息与知识库、类别集合保持一致"""
        st = keyword_stats()
        self.assertEqual(st["问题数"], len(KNOWLEDGE_BASE))
        self.assertEqual(st["类别数"], len(CATEGORIES))
        self.assertEqual(st["意图词数"], len(INTENT_WORDS))
        self.assertEqual(st["去重后关键词数"], len(ALL_KEYWORDS))
        self.assertEqual(sum(st["各类别问题数"].values()), len(KNOWLEDGE_BASE))
        self.assertEqual(sum(st["各类别关键词数"].values()),
                         sum(len(v) for v in CATEGORY_KEYWORDS.values()))

    def test_aliases_point_to_real_keywords(self):
        """英文缩写都映射到知识库中真实存在的关键词"""
        for abbr, word in ALIASES.items():
            with self.subTest(alias=abbr):
                self.assertIn(word, ALL_KEYWORDS)


if __name__ == "__main__":
    unittest.main()
