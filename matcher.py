# -*- coding: utf-8 -*-
"""
matcher.py —— 第三次实验 内容 1（3）：关键词提取与问答匹配

核心思路：
    1. extract_keywords(text)：基于知识库关键词词表对用户问题进行“最长优先、不重叠”的匹配，
       把用户问题转换为关键词集合（英文缩写先归一化，如 AI → 人工智能）；
    2. 分类优化：用用户关键词集合与各类别的主题关键词集合求交集，先判断问题属于哪个（些）类别，
       只在候选类别的问题中匹配，减少比较次数；若候选类别内没有匹配到，再回退到全部问题中匹配；
    3. 匹配打分：对每个候选问题，计算“用户关键词集合 ∩ 问题核心关键词集合”，交集元素个数
       即为匹配度，取匹配度最高的问题返回其答案；交集为空（或交集中只有“是什么”“区别”
       这类意图词、没有主题关键词）则视为未匹配，返回固定的兜底话术。
"""

import re

from knowledge_base import (
    ALIASES, ALL_KEYWORDS, CATEGORY_KEYWORDS, CATEGORIES, INTENT_WORDS,
    KNOWLEDGE_BASE, QUESTION_KEYWORDS, get_questions, questions_by_category,
)

# 兜底回答（未匹配到任何问题时返回）
FALLBACK_ANSWER = "抱歉，未找到相关答案，请尝试其他问题"

# 关键词词表：全部核心关键词 + 意图词 + 英文别名，按长度从长到短排列，保证“最长优先”
_VOCAB = sorted(set(ALL_KEYWORDS) | set(INTENT_WORDS) | set(ALIASES), key=len, reverse=True)


# ======================================================================
# 一、关键词提取
# ======================================================================
def extract_keywords(text):
    """从输入文本中提取关键词并转换为集合（set，自动去重）。

    规则：
        1. 先统一转为小写；
        2. 按词表长度从长到短扫描：若词 w 出现在文本中且未被更长的词占用，
           则把 w 加入结果并标记其占用的字符区间（保证“无监督学习”不会被拆成“监督学习”）；
        3. 英文词按“单词边界”匹配（避免把 train 中的 ai 误判为人工智能）；
        4. 英文缩写按 ALIASES 归一化为标准关键词（如 ai → 人工智能）。
    """
    s = text.strip().lower()
    used = [False] * len(s)          # 标记已被更长关键词占用的字符位置
    found = set()
    for w in _VOCAB:
        if w.isascii():
            pattern = r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])"
            for m in re.finditer(pattern, s):
                span = range(m.start(), m.end())
                if any(used[i] for i in span):
                    continue
                for i in span:
                    used[i] = True
                found.add(ALIASES.get(w, w))
        else:
            start = 0
            while True:
                idx = s.find(w, start)
                if idx < 0:
                    break
                span = range(idx, idx + len(w))
                if not any(used[i] for i in span):
                    for i in span:
                        used[i] = True
                    found.add(w)
                start = idx + 1
    return found


# ======================================================================
# 二、分类判断与匹配打分
# ======================================================================
def detect_category(user_keywords):
    """判断用户问题可能属于哪些类别。

    返回字典：
        hits   —— {类别: 命中的类别关键词集合}
        max_hit—— 最大命中数（0 表示没有命中任何类别关键词）
        cats   —— 命中数达到 max_hit 的类别列表（可能有并列）
    """
    hits = {c: (user_keywords & CATEGORY_KEYWORDS[c]) for c in CATEGORIES}
    max_hit = max(len(v) for v in hits.values())
    cats = [c for c in CATEGORIES if len(hits[c]) == max_hit and max_hit > 0] if max_hit else []
    return {"hits": hits, "max_hit": max_hit, "cats": cats}


def _best_in(user_keywords, questions):
    """在给定的候选问题列表中找出与用户关键词交集最大的问题。

    打分规则：
        ① 交集元素个数（匹配度）越多越好；
        ② 交集必须包含至少一个“主题关键词”（非意图词），否则视为无效匹配；
        ③ 匹配度相同时，优先选交集占该问题关键词比例（覆盖率）更高的；
        ④ 仍相同则按知识库原有顺序取先出现的问题。
    返回 None 或包含 question / overlap / score / coverage 的字典。
    """
    best = None
    for idx, q in enumerate(questions):
        qkw = QUESTION_KEYWORDS[q]
        inter = user_keywords & qkw
        if not inter or not (inter - INTENT_WORDS):
            continue                       # 没有交集，或交集里只有意图词 → 不算匹配
        score = len(inter)
        key = (score, score / len(qkw), -idx)
        if best is None or key > best["key"]:
            best = {"question": q, "overlap": inter, "score": score,
                    "coverage": score / len(qkw), "key": key}
    return best


def match_question(user_question):
    """对用户问题执行“提取关键词 → 分类 → 集合求交集 → 取匹配度最高”的完整匹配。

    返回字典包含：
        question       用户原始问题
        user_keywords  用户问题关键词集合
        category_hits  各类别命中的关键词（用于展示分类依据）
        categories     本次使用的候选类别（可能为空，表示直接全库匹配）
        candidates     实际参与匹配的候选问题数量
        searched_all   是否在候选类别未命中后回退到全库匹配
        matched        是否匹配成功
        best_question  匹配到的问题（未匹配为 None）
        answer         回答（未匹配为 FALLBACK_ANSWER）
        overlap        用户关键词与最佳问题关键词的交集
        score          匹配度（交集元素个数，未匹配为 0）
        coverage       交集占最佳问题关键词的比例
        all_scores     各候选问题的交集大小（用于分析与展示）
    """
    user_kw = extract_keywords(user_question)
    detector = detect_category(user_kw)
    result = {
        "question": user_question,
        "user_keywords": user_kw,
        "category_hits": detector["hits"],
        "categories": detector["cats"],
        "candidates": 0,
        "searched_all": False,
        "matched": False,
        "best_question": None,
        "answer": FALLBACK_ANSWER,
        "overlap": set(),
        "score": 0,
        "coverage": 0.0,
        "all_scores": {},
    }
    if not user_kw:
        return result

    # 第一步：在命中类别的问题中匹配（分类优化，缩小候选范围）
    grouped = questions_by_category()
    if detector["cats"]:
        pool = [q for q in get_questions() if any(q in grouped[c] for c in detector["cats"])]
    else:
        pool = get_questions()
    result["candidates"] = len(pool)
    best = _best_in(user_kw, pool)

    # 第二步：若分类候选中没有匹配到，则回退到全部问题中再匹配一次，保证不漏答
    if best is None and detector["cats"] and len(pool) < len(KNOWLEDGE_BASE):
        result["searched_all"] = True
        pool = get_questions()
        result["candidates"] = len(pool)
        best = _best_in(user_kw, pool)

    result["all_scores"] = {
        q: len(user_kw & QUESTION_KEYWORDS[q]) for q in pool
    }
    if best is not None:
        result.update({
            "matched": True,
            "best_question": best["question"],
            "answer": KNOWLEDGE_BASE[best["question"]],
            "overlap": best["overlap"],
            "score": best["score"],
            "coverage": best["coverage"],
        })
    return result


if __name__ == "__main__":
    for text in ["什么是人工智能？", "AI是什么", "机器学习和深度学习的区别",
                 "Python在人工智能中的作用", "监督学习和无监督学习的区别",
                 "人工智能有哪些典型应用", "人工智能会带来哪些伦理问题",
                 "今天天气怎么样？", "什么是区块链？"]:
        r = match_question(text)
        print("问：%s" % text)
        print("    关键词集合：%s" % ("{" + "，".join(sorted(r["user_keywords"])) + "}"))
        print("    类别命中：%s" % {c: sorted(v) for c, v in r["category_hits"].items() if v})
        print("    匹配：%s  匹配度=%d  交集=%s" % (
            r["best_question"] if r["matched"] else "未匹配",
            r["score"], "{" + "，".join(sorted(r["overlap"])) + "}"))
        print()
