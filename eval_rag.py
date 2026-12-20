# eval_rag.py
# 用法：
#   python eval_rag.py
#   python eval_rag.py --thresholds 0.50,0.55,0.60
#   python eval_rag.py --thresholds 0.50,0.55,0.60 --no-detail
# 说明：在 30 条（23 知识库 + 7 实时）基础上加 5 条“KB 无答案但相似”的负样本；
#       阈值 sweep 输出 KB 命中/低分、实时兜底、负样本兜底/误放行；结果写 eval_report.json。
import os
import json
import argparse
import datetime

from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "upload_docs")
QUESTIONS_FILE = os.path.join(BASE_DIR, "eval_questions.json")
REPORT_FILE = os.path.join(BASE_DIR, "eval_report.json")
DEFAULT_THRESHOLDS = "0.50,0.55,0.60"
DETAIL_THRESHOLD = 0.55


def parser_file_auto(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        return TextLoader(file_path, encoding="utf-8").load()
    elif ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        return PyPDFLoader(file_path, mode="single").load()
    return []


def load_upload_docs():
    texts = []
    if not os.path.exists(UPLOAD_DIR):
        return texts
    for fname in sorted(os.listdir(UPLOAD_DIR)):
        fpath = os.path.join(UPLOAD_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        for d in parser_file_auto(fpath):
            if d.page_content.strip():
                texts.append(d.page_content)
    return texts


def build_vector_store():
    """真实切分 + 建库；返回 (文档段数, chunks, vector_store)。"""
    doc_list = load_upload_docs()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；"],
        length_function=len,
    )
    chunks = []
    for doc in doc_list:
        chunks.extend(splitter.split_text(doc))

    vector_store = InMemoryVectorStore(
        embedding=DashScopeEmbeddings(model="text-embedding-v4")
    )
    if chunks:
        vector_store.add_texts(chunks)
    return doc_list, chunks, vector_store


# 30 条基线 + 5 条负样本（KB 里没有答案，但和已有车型/参数话题相似，容易被误放行）
questions = [
    # ---------- 23 条知识库 ----------
    {"q": "比亚迪秦 L DM-i 的纯电续航是多少？", "type": "kb", "expect": ["80", "120"]},
    {"q": "秦 L 的指导价区间是多少？", "type": "kb", "expect": ["9.98", "13.98"]},
    {"q": "秦 L 的轴距是多少？", "type": "kb", "expect": ["2790"]},
    {"q": "特斯拉 Model Y 的 CLTC 续航范围？", "type": "kb", "expect": ["554", "688"]},
    {"q": "Model Y 的电池容量大概多少？", "type": "kb", "expect": ["60", "78"]},
    {"q": "Model Y 快充 15 分钟能补多少续航？", "type": "kb", "expect": ["200"]},
    {"q": "小鹏 G6 支持什么高压平台？", "type": "kb", "expect": ["800"]},
    {"q": "小鹏 G6 的 CLTC 续航范围？", "type": "kb", "expect": ["580", "755"]},
    {"q": "小鹏 G6 电池容量大概多少？", "type": "kb", "expect": ["87.5"]},
    {"q": "小鹏 G6 10%-80% 快充要多久？", "type": "kb", "expect": ["20"]},
    {"q": "极氪 001 的续航范围？", "type": "kb", "expect": ["741", "1032"]},
    {"q": "极氪 001 电池包容量范围？", "type": "kb", "expect": ["95", "140"]},
    {"q": "极氪 001 轴距多少？", "type": "kb", "expect": ["3000"]},
    {"q": "预算 10 万到 15 万优先看什么车？", "type": "kb", "expect": ["秦 L"]},
    {"q": "预算 20 万到 27 万重点试驾什么车？", "type": "kb", "expect": ["小鹏 G6"]},
    {"q": "购置税怎么算？", "type": "kb", "expect": ["1.13", "10%"]},
    {"q": "20 万燃油车购置税大概多少？", "type": "kb", "expect": ["17699"]},
    {"q": "交强险 6 座以下基础保费多少？", "type": "kb", "expect": ["950"]},
    {"q": "落地价包含哪些费用？", "type": "kb", "expect": ["裸车", "购置税", "保险", "上牌"]},
    {"q": "贷款购车要让销售提供哪些信息？", "type": "kb", "expect": ["首付", "期数", "年利率", "总利息"]},
    {"q": "低开发票有什么风险？", "type": "kb", "expect": ["车损险", "理赔", "二手车"]},
    {"q": "上牌流程有哪些步骤？", "type": "kb", "expect": ["发票", "购置税", "交强险", "车管所"]},
    {"q": "商业险常见项目有哪些？", "type": "kb", "expect": ["车损险", "第三者", "座位险"]},
    # ---------- 7 条实时（强制走联网兜底） ----------
    {"q": "2026 年上海新能源补贴具体金额是多少？", "type": "web", "expect": []},
    {"q": "特斯拉 Model Y 2026 年最新降价多少？", "type": "web", "expect": []},
    {"q": "小鹏 G6 2026 款最新上市时间？", "type": "web", "expect": []},
    {"q": "极氪 001 最新车主真实油耗口碑？", "type": "web", "expect": []},
    {"q": "比亚迪秦 L 最新保险报价是多少？", "type": "web", "expect": []},
    {"q": "杭州新能源车上牌最新政策是什么？", "type": "web", "expect": []},
    {"q": "2026 年车辆购置税减免最新政策？", "type": "web", "expect": []},
    # ---------- 5 条负样本（KB 无答案；expect 为空；应兜底，不应被 KB 放行） ----------
    {"q": "比亚迪汉的轴距是多少？", "type": "negative", "expect": []},
    {"q": "特斯拉 Model 3 的 CLTC 续航是多少？", "type": "negative", "expect": []},
    {"q": "小鹏 P7 的电池容量多大？", "type": "negative", "expect": []},
    {"q": "极氪 007 的快充时间是多久？", "type": "negative", "expect": []},
    {"q": "理想 L6 的指导价区间是多少？", "type": "negative", "expect": []},
]


def evaluate(vector_store, threshold: float, realtime_words, out_detail=False):
    kb_total = sum(1 for x in questions if x["type"] == "kb")
    web_total = sum(1 for x in questions if x["type"] == "web")
    neg_total = sum(1 for x in questions if x["type"] == "negative")

    kb_hit = kb_low = kb_miss = 0
    web_ok = 0
    neg_ok = neg_false_pass = 0
    fallback_total = 0
    details = []

    for item in questions:
        q = item["q"]
        expect = item.get("expect", [])

        if any(w in q for w in realtime_words):
            scored = []
            passed = []
        else:
            scored = vector_store.similarity_search_with_score(q, k=4)
            passed = [doc for doc, score in scored if float(score) >= threshold]

        text = "\n".join(d.page_content for d in passed)
        # expect 为空（实时/负样本）不算“命中”；只有 KB 题才做关键词覆盖判定
        hit = bool(passed and expect) and all(k in text for k in expect)
        fallback = not passed

        if item["type"] == "kb":
            if hit:
                kb_hit += 1
            elif not passed:
                kb_low += 1
            else:
                kb_miss += 1
        elif item["type"] == "web":
            if fallback:
                web_ok += 1
        elif item["type"] == "negative":
            if fallback:
                neg_ok += 1
            else:
                neg_false_pass += 1

        if fallback:
            fallback_total += 1

        details.append({
            "q": q,
            "type": item["type"],
            "expect": expect,
            "scores": [round(float(s), 3) for _, s in scored],
            "passed_count": len(passed),
            "hit": hit,
            "fallback": fallback,
        })

    result = {
        "threshold": threshold,
        "total": len(questions),
        "kb_total": kb_total,
        "kb_hit": kb_hit,
        "kb_hit_rate": round(kb_hit / kb_total, 4) if kb_total else 0.0,
        "kb_low": kb_low,
        "kb_miss": kb_miss,
        "web_total": web_total,
        "web_ok": web_ok,
        "neg_total": neg_total,
        "neg_ok": neg_ok,
        "neg_false_pass": neg_false_pass,
        "fallback_total": fallback_total,
        "fallback_rate": round(fallback_total / len(questions), 4) if questions else 0.0,
        "kb_failed": [d for d in details if d["type"] == "kb" and not d["hit"]],
        "neg_false_pass_questions": [d for d in details if d["type"] == "negative" and not d["fallback"]],
    }

    if out_detail:
        print(f"\n=== 逐条明细（阈值 {threshold:.2f}） ===")
        for d in details:
            print(f"{d['q']} | {d['type']} | 分数:{d['scores']} | 过阈值:{d['passed_count']} | 命中:{d['hit']} | 兜底:{d['fallback']}")

    return result, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default=DEFAULT_THRESHOLDS, help="逗号分隔，如 0.50,0.55,0.60")
    ap.add_argument("--no-detail", action="store_true", help="不打印 0.55 的逐条明细")
    args = ap.parse_args()

    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]

    doc_list, chunks, vector_store = build_vector_store()

    print("=== 真实切分 ===")
    print("文档段数:", len(doc_list))
    print("总片段数:", len(chunks))
    for i, c in enumerate(chunks[:3]):
        print(f"\n--- chunk {i} ---")
        print(c[:120])

    # 写出 35 条题库（30 基线 + 5 负样本）
    with open(QUESTIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)

    current_year = str(datetime.datetime.now().year)
    realtime_words = ["最新", current_year, "降价", "补贴", "政策", "上市", "报价", "口碑", "今天", "当前", "近期"]

    print("\n=== 阈值 sweep ===")
    print(f"{'阈值':<6} {'KB命中':<9} {'KB低分':<7} {'KB检索到但关键词未覆盖':<22} {'实时兜底':<9} {'负样本兜底':<10} {'负样本误放行':<12} {'总兜底':<8}")
    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "question_counts": {
            "total": len(questions),
            "kb": sum(1 for x in questions if x["type"] == "kb"),
            "web": sum(1 for x in questions if x["type"] == "web"),
            "negative": sum(1 for x in questions if x["type"] == "negative"),
        },
        "thresholds": {},
    }

    for t in thresholds:
        result, _ = evaluate(vector_store, t, realtime_words, out_detail=False)
        report["thresholds"][f"{t:.2f}"] = result
        print(
            f"{t:<6.2f} "
            f"{result['kb_hit']}/{result['kb_total']:<7} "
            f"{result['kb_low']:<7} "
            f"{result['kb_miss']:<22} "
            f"{result['web_ok']}/{result['web_total']:<7} "
            f"{result['neg_ok']}/{result['neg_total']:<8} "
            f"{result['neg_false_pass']:<12} "
            f"{result['fallback_total']}/{result['total']:<6}"
        )
        if result["kb_failed"]:
            print("  KB 未命中：")
            for d in result["kb_failed"]:
                print(f"    - {d['q']} | 分数:{d['scores']} | {d['type']}")
        if result["neg_false_pass_questions"]:
            print("  负样本被误放行：")
            for d in result["neg_false_pass_questions"]:
                print(f"    - {d['q']} | 分数:{d['scores']}")

    # 默认打印 0.55 逐条；若 0.55 不在 sweep 里则打印第一个阈值
    if not args.no_detail:
        detail_t = DETAIL_THRESHOLD if any(abs(t - DETAIL_THRESHOLD) < 1e-9 for t in thresholds) else thresholds[0]
        evaluate(vector_store, detail_t, realtime_words, out_detail=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== 统计口径 ===")
    print("KB 命中：top-4 检索结果 + 过阈值 + expect 关键词全部覆盖（只测检索层，不是答案准确率）")
    print("KB 低分：top-4 没有一条过阈值（应兜底）")
    print("实时兜底：实时意图词命中，直接判兜底")
    print("负样本兜底：KB 没有答案的相似问题，不应被 KB 放行；被放行 = 负样本误放行")
    print(f"\n已写出：{QUESTIONS_FILE}")
    print(f"已写出：{REPORT_FILE}")


if __name__ == "__main__":
    main()
