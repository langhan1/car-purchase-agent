import os
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from mini_03_tools import search_car_knowledge, calculate_purchase_cost
model=ChatOpenAI(
    model="deepseek-v4.1-flash-1214",
    base_url="https://ws-w4145t1kjt4872fs.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)
agent=create_agent(
    model=model,
    tools=[search_car_knowledge,calculate_purchase_cost],
    system_prompt="你是购车顾问，先查知识库，没有再联网搜索"
)
res=agent.invoke({
    'messages':[
        {'role':'user','content':"比亚迪秦多少钱"}
    ]
})
for i, m in enumerate(res["messages"]):
    print(f"\n[{i}] {m.__class__.__name__}: {str(m.content)[:150]}")
    if getattr(m, "tool_calls", None):
        for tc in m.tool_calls:
            print(f"     → 调用工具: {tc.get('name')} 参数: {tc.get('args')}")

print("\n=== 最终回答 ===\n", res["messages"][-1].content)