# eval_rag.py
import os
import json
import datetime
from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "upload_docs")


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


# 1. 真实切分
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

print("=== 真实切分 ===")
print("文档段数:", len(doc_list))
print("总片段数:", len(chunks))
for i, c in enumerate(chunks[:3]):
    print(f"\n--- chunk {i} ---")
    print(c[:120])

# 2. 建向量库
vector_store = InMemoryVectorStore(embedding=DashScopeEmbeddings(model="text-embedding-v4"))
if chunks:
    vector_store.add_texts(chunks)

# 3. 30 条测试集
questions = [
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
    {"q": "2026 年上海新能源补贴具体金额是多少？", "type": "web", "expect": []},
    {"q": "特斯拉 Model Y 2026 年最新降价多少？", "type": "web", "expect": []},
    {"q": "小鹏 G6 2026 款最新上市时间？", "type": "web", "expect": []},
    {"q": "极氪 001 最新车主真实油耗口碑？", "type": "web", "expect": []},
    {"q": "比亚迪秦 L 最新保险报价是多少？", "type": "web", "expect": []},
    {"q": "杭州新能源车上牌最新政策是什么？", "type": "web", "expect": []},
    {"q": "2026 年车辆购置税减免最新政策？", "type": "web", "expect": []}
]

with open(os.path.join(BASE_DIR, "eval_questions.json"), "w", encoding="utf-8") as f:
    json.dump(questions, f, ensure_ascii=False, indent=2)

# 4. 检索统计（与项目一致：0.55 阈值 + 实时意图词兜底）
kb_total = sum(1 for x in questions if x["type"] == "kb")
kb_hit = 0
web_trigger = 0

current_year = str(datetime.datetime.now().year)
realtime_words = ["最新", current_year, "降价", "补贴", "政策", "上市", "报价", "口碑", "今天", "当前", "近期"]

print("\n=== 检索结果（阈值 0.55 + 实时词兜底）===")
for item in questions:
    q = item["q"]

    if any(w in q for w in realtime_words):
        scored = []
        passed = []
    else:
        scored = vector_store.similarity_search_with_score(q, k=4)
        passed = [doc for doc, score in scored if float(score) >= 0.55]

    hit = False
    if passed:
        text = "\n".join(d.page_content for d in passed)
        hit = all(k in text for k in item["expect"]) if item["expect"] else True

    if item["type"] == "kb" and hit:
        kb_hit += 1
    if not passed:
        web_trigger += 1

    scores = [round(float(s), 3) for _, s in scored]
    print(f"{q} | 分数:{scores} | 过阈值:{len(passed)} 命中:{hit}")

print("\n=== 统计 ===")
print(f"知识库命中：{kb_hit}/{kb_total} = {kb_hit/kb_total:.1%}")
print(f"触发联网兜底：{web_trigger}/{len(questions)} = {web_trigger/len(questions):.1%}")