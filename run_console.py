# -*- coding: utf-8 -*-
"""
run_console.py —— 第三次实验 命令行演示（用于运行结果截图与快速自测）

用法：
    python run_console.py --part 1   # 知识库总览：18 个问题、4 个类别、关键词集合
    python run_console.py --part 2   # 匹配模块自测：9 句问法的关键词、类别与匹配结果
    python run_console.py --part 3   # 全量单元测试：python -m unittest discover -s tests
    python run_console.py --part 4   # 单元测试明细：tests.test_knowledge_base（-v）
    python run_console.py --part 5   # 单元测试明细：tests.test_matcher.TestMatchQuestion（-v）
    python run_console.py --part 6   # 单元测试明细：tests.test_history_record（-v）
"""

import argparse
import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import knowledge_base as kb
import matcher as mt


def part_kb():
    st = kb.keyword_stats()
    print("知识库共 %d 个问题，分为 %d 个类别" % (st["问题数"], st["类别数"]))
    for c, qs in kb.questions_by_category().items():
        print("[%s] %d 个问题  类别关键词 %d 个" % (c, len(qs), len(kb.CATEGORY_KEYWORDS[c])))
        for q in qs:
            print("    %s" % q)
    print("全部核心关键词（去重后共 %d 个）：" % st["去重后关键词数"])
    print("   ", "、".join(sorted(kb.ALL_KEYWORDS)))


def part_matcher():
    for text in ["什么是人工智能？", "AI是什么", "机器学习和深度学习的区别",
                 "Python在人工智能中的作用", "监督学习和无监督学习的区别",
                 "人工智能有哪些典型应用", "人工智能会带来哪些伦理问题",
                 "今天天气怎么样？", "什么是区块链？"]:
        r = mt.match_question(text)
        kws = "{" + "，".join(sorted(r["user_keywords"])) + "}"
        print("问：%s" % text)
        print("    关键词集合：%s（%d 个）" % (kws, len(r["user_keywords"])))
        if r["categories"]:
            hit = r["category_hits"][r["categories"][0]]
            print("    类别判断：%s（类内命中：%s）" % ("、".join(r["categories"]), "、".join(sorted(hit))))
        elif any(r["category_hits"].values()):
            print("    类别判断：未锁定类别")
        else:
            print("    类别判断：未命中任何类别")
        print("    匹配结果：%s  匹配度=%d  交集=%s" % (
            r["best_question"] if r["matched"] else "未匹配",
            r["score"], "{" + "，".join(sorted(r["overlap"])) + "}"))
        print()


def _run_tests(names=(), verbosity=1, cmd_hint=""):
    if cmd_hint:
        print("$ " + cmd_hint)
        print()
    loader = unittest.TestLoader()
    if names:
        suite = loader.loadTestsFromNames(names)
    else:
        suite = loader.discover(os.path.join(BASE_DIR, "tests"), top_level_dir=BASE_DIR)
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    print()
    print("小结：共运行 %d 个用例，失败 %d 个，错误 %d 个 → %s" % (
        result.testsRun, len(result.failures), len(result.errors),
        "全部通过（OK）" if result.wasSuccessful() else "存在失败"))
    return result.wasSuccessful()


def part_test_all():
    _run_tests(verbosity=1, cmd_hint="python -m unittest discover -s tests")


def part_test_kb():
    _run_tests(["tests.test_knowledge_base"], verbosity=2,
               cmd_hint="python -m unittest tests.test_knowledge_base -v")


def part_test_match():
    _run_tests(["tests.test_matcher.TestMatchQuestion"], verbosity=2,
               cmd_hint="python -m unittest tests.test_matcher.TestMatchQuestion -v")


def part_test_history():
    _run_tests(["tests.test_history_record"], verbosity=2,
               cmd_hint="python -m unittest tests.test_history_record -v")


PARTS = {
    "1": part_kb,
    "2": part_matcher,
    "3": part_test_all,
    "4": part_test_kb,
    "5": part_test_match,
    "6": part_test_history,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS.keys()), default=None)
    parser.add_argument("--hold", action="store_true", help="运行结束后保持窗口不关闭（用于截图）")
    parser.add_argument("--title", default=None, help="设置控制台窗口标题与大小（用于截图）")
    args = parser.parse_args()
    if args.title:
        import ctypes
        title_name, _, lines = args.title.partition(":")
        lines = int(lines) if lines.isdigit() else 44
        os.system("mode con cols=122 lines=%d" % lines)
        ctypes.windll.kernel32.SetConsoleTitleW(title_name)
    if args.part:
        PARTS[args.part]()
    if args.hold:
        try:
            input()
        except EOFError:
            pass


if __name__ == "__main__":
    main()
