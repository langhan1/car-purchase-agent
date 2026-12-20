
import json
import os

from mini_02_search import search_kb, realtime_words

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_FILE = os.path.join(BASE_DIR, "eval_questions.json")


def load_questions(path=EVAL_FILE):
    """读测试集（字段：q / type / expect；type 可为 kb / web / negative）"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到测试集：{path}，请先运行 eval_rag.py 生成")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate(questions):
    kb_total = sum(1 for x in questions if x["type"] == "kb")
    neg_total = sum(1 for x in questions if x["type"] == "negative")

    kb_hit = rt_fallback = low_fallback = 0
    neg_ok = neg_false_pass = 0
    details = []

    for item in questions:
        q = item["q"]
        typ = item.get("type", "kb")
        expect = item.get("expect", [])

        scored, passed = search_kb(q)

        # 1) 兜底原因：实时词优先，其次没过阈值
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
            if passed:
                text = "\n".join(doc.page_content for doc, _ in passed)
                hit = all(k in text for k in expect) if expect else False
                if hit:
                    kb_hit += 1
        elif typ == "negative":
            if not passed:
                neg_ok += 1
            else:
                neg_false_pass += 1

        top1 = round(float(scored[0][1]), 3) if scored else None
        details.append((q, typ, top1, len(passed), reason, hit))

    stats = {
        "kb_total": kb_total,
        "kb_hit": kb_hit,
        "fallback": rt_fallback + low_fallback,
        "rt_fallback": rt_fallback,
        "low_fallback": low_fallback,
        "neg_total": neg_total,
        "neg_ok": neg_ok,
        "neg_false_pass": neg_false_pass,
        "total": len(questions),
    }
    return stats, details


if __name__ == "__main__":
    questions = load_questions()
    stats, details = evaluate(questions)

    print("=== 逐条结果 ===")
    for q, typ, top1, n, reason, hit in details:
        tag = reason or ("命中" if hit else "未覆盖")
        print(f"{q} | {typ} | top1={top1} | 过阈值={n} | {tag}")

    print("\n=== 统计 ===")
    print(f"知识库命中：{stats['kb_hit']}/{stats['kb_total']} = {stats['kb_hit']/stats['kb_total']:.1%}")
    print(f"触发联网兜底：{stats['fallback']}/{stats['total']} = {stats['fallback']/stats['total']:.1%}")
    print(f"  ├ 实时词兜底：{stats['rt_fallback']}")
    print(f"  └ 低分兜底：{stats['low_fallback']}")
    if stats["neg_total"]:
        print(f"负样本被兜底：{stats['neg_ok']}/{stats['neg_total']}；误过阈值：{stats['neg_false_pass']}")