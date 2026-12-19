from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from mini_01_split import build_chunks
import datetime

text, chunks = build_chunks(300, 50)

store = InMemoryVectorStore(
    embedding=DashScopeEmbeddings(model="text-embedding-v4")
)
store.add_texts(chunks)

current_year = str(datetime.datetime.now().year)
realtime_words = [
    "最新", current_year, "降价", "补贴", "政策",
    "上市", "报价", "口碑", "今天", "当前", "近期",
]


def search_kb(query: str):
    if any(w in query for w in realtime_words):
        print("实时词拦截，触发联网兜底")
        return [], []
    scored = store.similarity_search_with_score(query, k=4)
    passed = [(doc, float(s)) for doc, s in scored if float(s) >= 0.55]
    return scored, passed


if __name__ == "__main__":
    q = "比亚迪秦L纯电续航是多少"
    scored, passed = search_kb(q)
    print("分数:", [round(s, 3) for _, s in scored])
    print("过阈值:", len(passed))