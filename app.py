# -*- coding: utf-8 -*-
"""
app.py —— 第三次实验 内容 1（2）：小型人工智能基础问答系统（可视化交互界面）

界面分为三栏：
    左栏  知识库：按 4 个类别浏览 18 个问题，点击问题可预览答案与核心关键词；
    中栏  对话区：提示用户输入问题，支持多次提问，直到输入“退出”结束，
                  每一轮提问都会追加到内存列表 self.history（提问记录）中；
    右栏  匹配过程：实时展示最近一次提问的关键词集合、类别判断、候选范围、
                  交集打分与匹配结论，便于观察“集合求交集、取交集最大”的过程。

运行方式：
    python app.py                 # 打开交互界面
    python app.py --demo          # 自动演示 5 轮提问（用于截图）
    python app.py --demo-exit     # 自动演示 5 轮提问并输入“退出”结束会话（用于截图）
"""

import argparse
import json
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from knowledge_base import (
    CATEGORIES, CATEGORY_KEYWORDS, KNOWLEDGE_BASE, QUESTION_KEYWORDS,
    keyword_stats, questions_by_category,
)
from matcher import FALLBACK_ANSWER, match_question

TITLE = "小型人工智能基础问答系统 —— 《软件开发技术基础》第三次实验"
EXIT_WORDS = {"退出", "exit", "quit", "q"}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
HISTORY_PATH = os.path.join(DATA_DIR, "qa_history.json")

# 自动演示用的问题序列（覆盖简明问法、完整问法、兜底问法）
DEMO_QUESTIONS = [
    "AI是什么",
    "机器学习和深度学习的区别",
    "监督学习和无监督学习的区别",
    "今天天气怎么样？",
    "人工智能有哪些典型应用",
]

FONT = ("Microsoft YaHei UI", 10)
FONT_BOLD = ("Microsoft YaHei UI", 10, "bold")
FONT_SMALL = ("Microsoft YaHei UI", 9)
MONO = ("Consolas", 10)
MONO_SMALL = ("Consolas", 9)

BG = "#F2F4F8"
PANEL_BG = "#FFFFFF"
NAVY = "#1F4E79"
BLUE = "#2E86C1"
GREEN = "#1E8449"
RED = "#C0392B"
GRAY = "#7F8C8D"
PURPLE = "#7D3C98"
TEXT = "#1E1E1E"

NOTEBOOK = "①②③④⑤⑥⑦⑧⑨"


def fmt_set(s):
    """把集合格式化为 {a，b} 形式；空集显示为 ∅。"""
    if not s:
        return "∅"
    return "{" + "，".join(sorted(s)) + "}"


def make_history_record(index, result):
    """根据一次匹配结果生成一条提问记录（存入 history 列表的字典）。

    参数：
        index  —— 提问序号（从 1 开始）
        result —— match_question() 返回的匹配结果字典
    返回：
        可直接 JSON 序列化的提问记录字典
    """
    return {
        "index": index,
        "time": time.strftime("%H:%M:%S"),
        "question": result["question"],
        "keywords": sorted(result["user_keywords"]),
        "categories": list(result["categories"]),
        "candidates": result["candidates"],
        "searched_all": result["searched_all"],
        "matched": result["matched"],
        "matched_question": result["best_question"],
        "overlap": sorted(result["overlap"]),
        "score": result["score"],
        "coverage": round(result["coverage"], 4),
        "answer": result["answer"],
    }


class QAApp:
    def __init__(self, root):
        self.root = root
        self.history = []          # 提问记录列表：每轮提问追加一条字典
        self.finished = False      # 会话是否已结束
        self.demo_mode = False     # 演示模式（不弹出模态对话框）
        self.iid_text = {}         # 知识库树结点 iid -> 问题/类别文本

        root.title(TITLE)
        root.geometry("1500x900+30+20")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_header()
        self._build_body()
        self._build_status()
        self._fill_tree()
        self._chat_welcome()

    # ------------------------------------------------------------------
    # 界面搭建
    # ------------------------------------------------------------------
    def _build_header(self):
        bar = tk.Frame(self.root, bg=NAVY, height=76)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        tk.Label(bar, text="小型人工智能基础问答系统", bg=NAVY, fg="white",
                 font=("Microsoft YaHei UI", 19, "bold")).place(x=24, y=12)
        tk.Label(bar, text="知识库问答 ｜ 关键词集合求交集 ｜ 分类优化 ｜ 提问记录 ｜ Git 版本管理 ｜ 单元测试",
                 bg=NAVY, fg="#BDD7EE", font=("Microsoft YaHei UI", 10)).place(x=26, y=48)

    def _build_body(self):
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=10)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.columnconfigure(2, weight=0)
        self._build_left(body)
        self._build_mid(body)
        self._build_right(body)

    def _build_left(self, parent):
        wrap = tk.Frame(parent, bg=BG, width=342, height=728)
        wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        wrap.grid_propagate(False)
        wrap.pack_propagate(False)

        # --- 知识库浏览 ---
        box = tk.LabelFrame(wrap, text=" 知识库（18 个问题 · 4 个类别） ", bg=PANEL_BG, fg=NAVY,
                            font=FONT_BOLD, padx=6, pady=6)
        box.pack(fill="both", expand=True)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("KB.Treeview", font=FONT, rowheight=27, background="white",
                        fieldbackground="white", foreground=TEXT, borderwidth=0)
        style.map("KB.Treeview", background=[("selected", "#D6EAF8")],
                  foreground=[("selected", NAVY)])
        self.tree = ttk.Treeview(box, style="KB.Treeview", show="tree",
                                 selectmode="browse", height=13)
        self.tree.tag_configure("cat", font=FONT_BOLD, foreground=NAVY)
        self.tree.tag_configure("q", font=FONT, foreground=TEXT)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # --- 答案 / 类别预览 ---
        tk.Label(wrap, text="答案预览（点击左侧问题或类别查看）", bg=BG, fg=GRAY,
                 font=FONT_SMALL).pack(anchor="w", pady=(8, 2))
        self.preview = tk.Text(wrap, height=9, font=FONT, wrap="word", bg=PANEL_BG,
                               fg=TEXT, relief="solid", bd=1, padx=8, pady=6,
                               spacing1=2, spacing3=4, state="disabled")
        self.preview.tag_configure("q", font=FONT_BOLD, foreground=NAVY)
        self.preview.tag_configure("kw", font=MONO_SMALL, foreground=GREEN)
        self.preview.tag_configure("dim", foreground=GRAY, font=FONT_SMALL)
        self.preview.pack(fill="x")

        # --- 统计 ---
        st = keyword_stats()
        stat_txt = ("核心关键词 %d 个（去重后） ｜ 意图词 %d 个\n"
                    "类别关键词：" % (st["去重后关键词数"], st["意图词数"])
                    + "  ".join("%s %d" % (c, n) for c, n in st["各类别关键词数"].items()))
        tk.Label(wrap, text=stat_txt, bg=BG, fg=GRAY, font=FONT_SMALL,
                 justify="left").pack(anchor="w", pady=(6, 0))

    def _build_mid(self, parent):
        box = tk.LabelFrame(parent, text=" 对话区 —— 输入问题后按回车或点击“提问”，输入“退出”结束 ",
                            bg=PANEL_BG, fg=NAVY, font=FONT_BOLD, padx=6, pady=6)
        box.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)

        self.chat = ScrolledText(box, font=FONT, wrap="char", bg="#FBFCFE", fg=TEXT,
                                 relief="solid", bd=1, padx=10, pady=8, state="disabled")
        self.chat.grid(row=0, column=0, sticky="nsew")
        self.chat.tag_configure("user", font=("Microsoft YaHei UI", 11, "bold"), foreground=NAVY,
                                spacing1=10, spacing3=2)
        self.chat.tag_configure("meta", font=("Microsoft YaHei UI", 9), foreground="#6B7A8A",
                                lmargin1=26, lmargin2=26, spacing1=2, spacing3=4)
        self.chat.tag_configure("answer", font=("Microsoft YaHei UI", 10), foreground=TEXT,
                                lmargin1=26, lmargin2=26, spacing1=1, spacing3=8, rmargin=6)
        self.chat.tag_configure("fallback", font=("Microsoft YaHei UI", 10, "bold"), foreground=RED,
                                lmargin1=26, lmargin2=26, spacing3=8)
        self.chat.tag_configure("hit", foreground=GREEN)
        self.chat.tag_configure("end", font=("Microsoft YaHei UI", 10, "bold"), foreground=PURPLE,
                                spacing1=12, lmargin1=4)
        self.chat.tag_configure("enditem", font=FONT_SMALL, foreground=TEXT, lmargin1=22, lmargin2=22)
        self.chat.tag_configure("enddim", font=FONT_SMALL, foreground=GRAY, lmargin1=22, lmargin2=22)
        self.chat.tag_configure("welcome", font=FONT, foreground=GRAY, spacing1=6, spacing3=6)

        bottom = tk.Frame(box, bg=PANEL_BG)
        bottom.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        bottom.columnconfigure(0, weight=1)
        self.entry = tk.Entry(bottom, font=("Microsoft YaHei UI", 12), relief="solid", bd=1,
                              bg="white", fg=TEXT, insertbackground=NAVY)
        self.entry.grid(row=0, column=0, sticky="ew", ipady=7, padx=(0, 8))
        self.entry.bind("<Return>", self._on_enter)
        self.btn_send = tk.Button(bottom, text="提  问", font=FONT_BOLD, bg=BLUE, fg="white",
                                  activebackground=NAVY, activeforeground="white", relief="flat",
                                  padx=20, pady=7, cursor="hand2", command=self._submit)
        self.btn_send.grid(row=0, column=1, padx=(0, 8))
        self.btn_exit = tk.Button(bottom, text="退  出", font=FONT_BOLD, bg="#EFEFEF", fg=RED,
                                  activebackground="#E0E0E0", activeforeground=RED, relief="flat",
                                  padx=20, pady=7, cursor="hand2", command=lambda: self._exit_app("用户点击“退出”按钮"))
        self.btn_exit.grid(row=0, column=2)

        tk.Label(box, text="提示：可输入“AI是什么”“机器学习和深度学习的区别”等自然问法；输入“退出”结束会话并汇总提问记录。",
                 bg=PANEL_BG, fg=GRAY, font=FONT_SMALL, wraplength=580,
                 justify="left").grid(row=2, column=0, sticky="w", pady=(5, 0))

    def _build_right(self, parent):
        wrap = tk.Frame(parent, bg=BG, width=468, height=728)
        wrap.grid(row=0, column=2, sticky="nsew")
        wrap.grid_propagate(False)
        wrap.pack_propagate(False)

        box = tk.LabelFrame(wrap, text=" 匹配过程（最近一次提问） ", bg=PANEL_BG, fg=NAVY,
                            font=FONT_BOLD, padx=6, pady=6)
        box.pack(fill="both", expand=True)
        self.detail = tk.Text(box, font=MONO, wrap="word", bg="#FBFCFE", fg=TEXT,
                              relief="solid", bd=1, padx=10, pady=8, state="disabled")
        self.detail.pack(fill="both", expand=True)
        self.detail.tag_configure("h", font=("Microsoft YaHei UI", 11, "bold"), foreground=NAVY,
                                  spacing1=2, spacing3=6)
        self.detail.tag_configure("sep", foreground="#BDC3C7", font=("Consolas", 9))
        self.detail.tag_configure("k", font=("Microsoft YaHei UI", 10, "bold"), foreground=BLUE,
                                  spacing1=10, spacing3=2)
        self.detail.tag_configure("body", font=("Microsoft YaHei UI", 10), foreground=TEXT,
                                  lmargin1=16, lmargin2=16, spacing1=2)
        self.detail.tag_configure("mono", font=("Consolas", 10), foreground=TEXT,
                                  lmargin1=16, lmargin2=16, spacing1=2)
        self.detail.tag_configure("dim", font=("Microsoft YaHei UI", 9), foreground=GRAY,
                                  lmargin1=16, lmargin2=16)
        self.detail.tag_configure("ok", font=("Microsoft YaHei UI", 10, "bold"), foreground=GREEN,
                                  lmargin1=16, lmargin2=16)
        self.detail.tag_configure("bad", font=("Microsoft YaHei UI", 10, "bold"), foreground=RED,
                                  lmargin1=16, lmargin2=16)

    def _build_status(self):
        bar = tk.Frame(self.root, bg="#E4E9F0", height=34)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self.status = tk.Label(bar, text="", bg="#E4E9F0", fg="#34495E", font=FONT)
        self.status.pack(side="left", padx=14)
        tk.Label(bar, text="Python · Tkinter ｜ knowledge_base.py + matcher.py + app.py",
                 bg="#E4E9F0", fg=GRAY, font=FONT_SMALL).pack(side="right", padx=14)
        self._update_status()

    # ------------------------------------------------------------------
    # 知识库树与预览
    # ------------------------------------------------------------------
    def _fill_tree(self):
        grouped = questions_by_category()
        for ci, cat in enumerate(CATEGORIES):
            cid = "c%d" % ci
            self.iid_text[cid] = cat
            self.tree.insert("", "end", iid=cid, text=" %s（%d）" % (cat, len(grouped[cat])),
                             tags=("cat",), open=True)
            for qi, q in enumerate(grouped[cat]):
                qid = "q%d_%d" % (ci, qi)
                self.iid_text[qid] = q
                short = q if len(q) <= 18 else q[:17] + "…"
                self.tree.insert(cid, "end", iid=qid, text="  " + short, tags=("q",))
        self.iid_text["__kb__"] = "__kb__"

    def _set_preview(self, parts):
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        for text, tag in parts:
            self.preview.insert("end", text, tag)
        self.preview.configure(state="disabled")

    def _on_tree_select(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        text = self.iid_text.get(sel[0], "")
        grouped = questions_by_category()
        if text in grouped:
            kws = CATEGORY_KEYWORDS[text]
            self._set_preview([
                ("【类别】%s（%d 个问题）\n" % (text, len(grouped[text])), "q"),
                ("类别关键词：" + "、".join(sorted(kws)) + "\n", "kw"),
                ("\n" + "\n".join("· " + q for q in grouped[text]), "dim"),
            ])
        elif text in KNOWLEDGE_BASE:
            kws = QUESTION_KEYWORDS[text]
            self._set_preview([
                ("问：" + text + "\n", "q"),
                ("关键词：" + "、".join(sorted(kws)) + "\n\n", "kw"),
                (KNOWLEDGE_BASE[text], None),
            ])

    def _select_question(self, question):
        """在知识库树中定位并选中某个问题（用于与对话区联动）。"""
        for iid, text in self.iid_text.items():
            if text == question and iid.startswith("q"):
                self.tree.selection_set(iid)
                self.tree.see(iid)
                return

    # ------------------------------------------------------------------
    # 对话区输出
    # ------------------------------------------------------------------
    def _chat_write(self, parts):
        self.chat.configure(state="normal")
        for text, tag in parts:
            self.chat.insert("end", text, tag or ())
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _chat_welcome(self):
        self._chat_write([
            ("欢迎使用小型人工智能基础问答系统！\n", "welcome"),
            ("· 知识库共 %d 个 AI 基础问题，分为 %s 四个类别；\n" % (len(KNOWLEDGE_BASE), "、".join(CATEGORIES)), "welcome"),
            ("· 直接输入问题即可提问，系统提取关键词集合与知识库问题求交集，取交集最多者为最佳匹配；\n", "welcome"),
            ("· 未匹配到任何问题时返回固定话术：“%s”；\n" % FALLBACK_ANSWER, "welcome"),
            ("· 输入“退出”结束会话，所有提问记录保存在列表 history 中并在结束时汇总。\n", "welcome"),
        ])

    # ------------------------------------------------------------------
    # 提问与匹配
    # ------------------------------------------------------------------
    def _on_enter(self, _event=None):
        self._submit()
        return "break"

    def _submit(self):
        if self.finished:
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        if text.rstrip("。.！!？? ") in EXIT_WORDS or text in EXIT_WORDS:
            self._exit_app("用户输入“%s”" % text)
            return

        r = match_question(text)
        index = len(self.history) + 1
        record = make_history_record(index, r)
        self.history.append(record)          # ← 用户所有提问记录存入列表

        # --- 对话区：用户问题 + 匹配摘要 + 答案 ---
        if r["matched"]:
            cat_txt = "、".join(r["categories"]) if r["categories"] else "未命中类别"
            meta = "关键词 %s ｜ 类别 %s ｜ 候选 %d 题 ｜ 匹配度 %d" % (
                fmt_set(r["user_keywords"]), cat_txt, r["candidates"], r["score"])
            if r["searched_all"]:
                meta += "（类内未命中，已回退全库）"
            self._chat_write([
                ("第 %d 问　你：" % index, "user"), (text + "\n", "user"),
                (meta + "\n", "meta"),
                ("答：", ("answer", "hit")), (r["answer"] + "\n", "answer"),
            ])
            self._select_question(r["best_question"])
        else:
            meta = "关键词 %s ｜ 未命中类别 ｜ 候选 %d 题 ｜ 匹配度 0" % (
                fmt_set(r["user_keywords"]), r["candidates"])
            self._chat_write([
                ("第 %d 问　你：" % index, "user"), (text + "\n", "user"),
                (meta + "\n", "meta"),
                ("答：" + FALLBACK_ANSWER + "\n", "fallback"),
            ])
        self._show_detail(r)
        self._update_status()

    # ------------------------------------------------------------------
    # 右栏：匹配过程
    # ------------------------------------------------------------------
    def _show_detail(self, r):
        parts = []
        add = lambda t, tag="body": parts.append((t, tag))
        add("用户问题：" + r["question"], "h")
        add("─" * 40 + "\n", "sep")

        ukw = r["user_keywords"]
        add(NOTEBOOK[0] + " 提取关键词（转换为集合）\n", "k")
        add("集合 " + fmt_set(ukw) + "  共 %d 个\n" % len(ukw), "mono")
        if not ukw:
            add("未识别到知识库词表中的任何关键词\n", "dim")

        add(NOTEBOOK[1] + " 按关键词判断类别\n", "k")
        hits = {c: v for c, v in r["category_hits"].items() if v}
        if hits:
            for c in r["categories"]:
                add("%s：命中 %d 个 → %s\n" % (c, len(hits[c]), "、".join(sorted(hits[c]))), "mono")
            others = [c for c in hits if c not in r["categories"]]
            if others:
                add("（其余类别也各有命中：" + "；".join("%s %d 个" % (c, len(hits[c])) for c in others)
                    + "，取命中数最多的类别作为候选）\n", "dim")
        else:
            add("没有命中任何类别的主题关键词\n", "dim")

        add(NOTEBOOK[2] + " 确定候选范围（分类优化）\n", "k")
        grouped = questions_by_category()
        pool_n = sum(len(grouped[c]) for c in r["categories"]) if r["categories"] else len(KNOWLEDGE_BASE)
        total = len(KNOWLEDGE_BASE)
        if r["searched_all"]:
            add("类内 %d 题未匹配 → 回退到全库 %d 题再次匹配\n" % (pool_n, total), "mono")
        elif r["categories"]:
            add("只在 %s 的 %d 题中比较（全库 %d 题，少比较 %d 题）\n" % (
                "、".join(r["categories"]), pool_n, total, total - pool_n), "mono")
        else:
            add("未锁定类别，全库 %d 题逐一比较\n" % total, "mono")

        add(NOTEBOOK[3] + " 与各问题关键词集合求交集（取前 3 名）\n", "k")
        ranked = sorted(((q, s) for q, s in r["all_scores"].items() if s > 0),
                        key=lambda x: (-x[1], x[0]))[:3]
        if ranked:
            for q, s in ranked:
                inter = ukw & QUESTION_KEYWORDS[q]
                add("[%d] ∩ %s\n" % (s, q), "mono")
                add("     %s\n" % "、".join(sorted(inter)), "dim")
        else:
            add("所有候选问题的交集均为空\n", "dim")

        add(NOTEBOOK[4] + " 匹配结论\n", "k")
        if r["matched"]:
            add("命中问题：%s\n" % r["best_question"], "ok")
            add("交集 %s  匹配度 %d  覆盖率 %.0f%%\n" % (
                fmt_set(r["overlap"]), r["score"], r["coverage"] * 100), "ok")
        else:
            add("未匹配：交集为空或仅含“是什么/区别”等意图词\n", "bad")
            add("返回兜底话术：“%s”\n" % FALLBACK_ANSWER, "bad")
        add("\n" + NOTEBOOK[5] + " 返回答案\n", "k")
        add(r["answer"] + "\n", "body")

        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        for text, tag in parts:
            self.detail.insert("end", text, tag)
        self.detail.configure(state="disabled")

    # ------------------------------------------------------------------
    # 状态栏 / 退出 / 记录保存
    # ------------------------------------------------------------------
    def _update_status(self):
        n = len(self.history)
        hit = sum(1 for r in self.history if r["matched"])
        miss = n - hit
        self.status.configure(
            text="已提问 %d 次 ｜ 命中 %d 次 ｜ 未匹配 %d 次 ｜ 提问记录列表 history：%d 条 ｜ 知识库：%d 问 / %d 类"
                 % (n, hit, miss, n, len(KNOWLEDGE_BASE), len(CATEGORIES)))

    def save_history(self, path=HISTORY_PATH):
        """把提问记录列表写入 JSON 文件，便于查看与测试。"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total": len(self.history),
            "matched": sum(1 for r in self.history if r["matched"]),
            "unmatched": sum(1 for r in self.history if not r["matched"]),
            "history": self.history,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    def _exit_app(self, reason):
        if self.finished:
            return
        self.finished = True
        n = len(self.history)
        hit = sum(1 for r in self.history if r["matched"])
        miss = n - hit

        parts = [("──────── 会话结束（%s）────────\n" % reason, "end"),
                 ("共提问 %d 次：命中 %d 次，未匹配 %d 次。提问记录列表 history 共 %d 条：\n" % (n, hit, miss, n), "end")]
        if n == 0:
            parts.append(("（本次会话没有提问记录）\n", "enddim"))
        for r in self.history:
            if r["matched"]:
                parts.append(("[%d] %s  →  %s（匹配度 %d）\n" % (r["index"], r["question"], r["matched_question"], r["score"]), "enditem"))
            else:
                parts.append(("[%d] %s  →  未匹配，返回兜底话术\n" % (r["index"], r["question"]), "enditem"))
        parts.append(("提问记录已保存到 data/qa_history.json，感谢使用，再见！\n", "enddim"))
        self._chat_write(parts)

        path = self.save_history()
        self.entry.configure(state="disabled")
        self.btn_send.configure(state="disabled")
        self.btn_exit.configure(state="disabled")
        self.status.configure(text="会话已结束 ｜ 共提问 %d 次（命中 %d，未匹配 %d）｜ 提问记录已保存：%s（%d 条）"
                                   % (n, hit, miss, os.path.relpath(path, BASE_DIR), n))

        if not self.demo_mode:
            summary = "本次会话共提问 %d 次：命中 %d 次，未匹配 %d 次。\n提问记录（%d 条）已保存到 data/qa_history.json。" % (n, hit, miss, n)
            messagebox.showinfo("会话结束", summary, parent=self.root)
            self.root.destroy()

    def _on_close(self):
        if not self.finished:
            self.save_history()
        self.root.destroy()

    # ------------------------------------------------------------------
    # 自动演示（用于截图）
    # ------------------------------------------------------------------
    def run_demo(self, with_exit=False, first_delay=750, delay=950):
        steps = list(DEMO_QUESTIONS) + (["退出"] if with_exit else [])

        def step(i):
            if i >= len(steps) or self.finished:
                return
            q = steps[i]
            self.entry.configure(state="normal")
            self.entry.delete(0, "end")
            self.entry.insert(0, q)
            self._submit()
            self.root.after(delay, lambda: step(i + 1))

        self.root.after(first_delay, lambda: step(0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="自动演示 5 轮提问后停住（截图用）")
    parser.add_argument("--demo-exit", action="store_true", help="自动演示 5 轮提问并输入“退出”")
    args = parser.parse_args()

    root = tk.Tk()
    app = QAApp(root)
    app.demo_mode = bool(args.demo or args.demo_exit)
    if args.demo:
        app.run_demo(with_exit=False)
    elif args.demo_exit:
        app.run_demo(with_exit=True)
    else:
        app.entry.focus_set()
    root.mainloop()


if __name__ == "__main__":
    main()
