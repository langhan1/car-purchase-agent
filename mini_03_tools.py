from langchain_core.tools import tool
from mini_02_search import search_kb
@tool
def search_car_knowledge(query: str) -> str:
    """知识库检索工具（首选）：查询车型信息和购车知识。
    车型参数、购车攻略、预算推荐时优先使用本工具。
    """
    scored, passed = search_kb(query)
    if not passed:
        return "知识库中未检索到相关内容。请改用联网搜索工具。"
    res = "\n".join(doc.page_content for doc, s in passed)
    return f"以下是知识库检索到的参考资料：\n{res}"

@tool
def calculate_purchase_cost(price_wan: float, is_new_energy: bool = False, loan: bool = False) -> str:
    """购车落地费用计算工具：燃油购置税10%，新能源减半5%（上限1.5万），含保险、上牌费"""
    price = price_wan * 10000
    if is_new_energy:
        tax = min(price / 1.13 * 0.10 * 0.5, 15000)
        tax_note = "新能源车购置税减半（5%），减税上限1.5万元（2026-2027政策）"
    else:
        tax = price / 1.13 * 0.10
        tax_note = "燃油车购置税 = 裸车价÷1.13×10%"
    insurance = 4000 + price * 0.015
    total = price + tax + insurance + 500
    return f"落地价约{total/10000:.2f}万元"

if __name__ == "__main__":
    # 验证工具能被 Agent 识别的关键属性
    for t in [search_car_knowledge, calculate_purchase_cost]:
        print(f"工具名: {t.name}")
        print(f"参数: {t.args}")
        print("---")

    # 用 .invoke 调用（Agent 内部就是这么调的）
    print("\n检索工具输出:")
    print(search_car_knowledge.invoke({"query": "比亚迪秦 L 纯电续航是多少？"}))
    print("\n费用工具输出:")
    print(calculate_purchase_cost.invoke({"price_wan": 12.5, "is_new_energy": True}))
