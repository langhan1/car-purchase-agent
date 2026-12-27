import json
import os

# 从 mini_02_search 复用检索函数和实时词表
# search_kb(query) 返回 (scored, passed)
# realtime_words 是实时意图词列表
from mini_02_search import search_kb, realtime_words

# 当前文件所在目录，用于拼测试集路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 评测问题文件路径
EVAL_FILE = os.path.join(BASE_DIR, "eval_questions.json")


def load_questions(path=EVAL_FILE):
    """读测试集（字段：q / type / expect；type 可为 kb / web / negative）"""
    # 如果测试集不存在，直接报错提示先运行 eval_rag.py
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到测试集：{path}，请先运行 eval_rag.py 生成")

    # 读取 JSON 文件，返回列表
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate(questions):
    # 知识库问题总数（type == "kb"）
    kb_total = sum(1 for x in questions if x["type"] == "kb")

    # 负样本总数（type == "negative"）：知识库不该命中的问题
    neg_total = sum(1 for x in questions if x["type"] == "negative")

    # 命中数、实时词兜底数、低分兜底数
    kb_hit = rt_fallback = low_fallback = 0

    # 负样本正确被兜底数、负样本误过阈值数
    neg_ok = neg_false_pass = 0

    # 每条问题的明细，最后打印用
    details = []

    for item in questions:
        q = item["q"]              # 问题文本
        typ = item.get("type", "kb")  # 类型：kb / web / negative
        expect = item.get("expect", [])  # 期望关键词

        # 用 mini_02 的检索函数：先实时词拦截，再向量检索 + 0.55 过滤
        scored, passed = search_kb(q)

        # 1) 判断兜底原因：实时词优先，其次没过阈值
        if any(w in q for w in realtime_words):
            reason = "实时词兜底"
            rt_fallback += 1
        elif not passed:
            reason = "低分兜底"
            low_fallback += 1
        else:
            reason = ""

        # 2) 命中/负样本判断
        hit = False

        if typ == "kb":
            # 知识库问题：过阈值片段里是否包含全部期望关键词
            if passed:
                text = "\n".join(doc.page_content for doc, _ in passed)
                hit = all(k in text for k in expect) if expect else False
                if hit:
                    kb_hit += 1

        elif typ == "negative":
            # 负样本：知识库不该返回结果
            if not passed:
                neg_ok += 1
            else:
                neg_false_pass += 1

        # 取 top-1 相似度分数，保留 3 位小数；没有结果就是 None
        top1 = round(float(scored[0][1]), 3) if scored else None

        # 明细：问题、类型、top1、过阈值条数、兜底原因、是否命中
        details.append((q, typ, top1, len(passed), reason, hit))

    # 汇总统计
    stats = {
        "kb_total": kb_total,               # 知识库问题总数
        "kb_hit": kb_hit,                   # 知识库命中数
        "fallback": rt_fallback + low_fallback,  # 总兜底数
        "rt_fallback": rt_fallback,         # 实时词兜底数
        "low_fallback": low_fallback,       # 低分兜底数
        "neg_total": neg_total,             # 负样本总数
        "neg_ok": neg_ok,                   # 负样本正确兜底数
        "neg_false_pass": neg_false_pass,   # 负样本误过阈值数
        "total": len(questions),            # 总问题数
    }

    return stats, details


if __name__ == "__main__":
    # 1. 读取测试集
    questions = load_questions()

    # 2. 执行评测
    stats, details = evaluate(questions)

    # 3. 打印逐条结果
    print("=== 逐条结果 ===")
    for q, typ, top1, n, reason, hit in details:
        # 有兜底原因就打印原因；否则打印命中/未覆盖
        tag = reason or ("命中" if hit else "未覆盖")
        print(f"{q} | {typ} | top1={top1} | 过阈值={n} | {tag}")

    # 4. 打印汇总统计
    print("\n=== 统计 ===")
    print(f"知识库命中：{stats['kb_hit']}/{stats['kb_total']} = {stats['kb_hit']/stats['kb_total']:.1%}")
    print(f"触发联网兜底：{stats['fallback']}/{stats['total']} = {stats['fallback']/stats['total']:.1%}")
    print(f"  ├ 实时词兜底：{stats['rt_fallback']}")
    print(f"  └ 低分兜底：{stats['low_fallback']}")

    # 如果有负样本，打印负样本统计
    if stats["neg_total"]:
        print(f"负样本被兜底：{stats['neg_ok']}/{stats['neg_total']}；误过阈值：{stats['neg_false_pass']}")