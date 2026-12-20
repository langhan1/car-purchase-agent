# -*- coding: utf-8 -*-
# mini_05_mcp.py —— 常驻事件循环 + MCP 联网搜索
# 对应主项目：get_async_loop() / run_async() / build_mcp_tools()
import os
import asyncio
import threading

from dotenv import load_dotenv
load_dotenv()

from langchain_mcp_adapters.client import MultiServerMCPClient

# MCP 配置：远程 WebSearch 工具，鉴权复用 DASHSCOPE_API_KEY
MCP_CONFIG = {
    "联网搜索": {
        "url": "https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp",
        "transport": "streamable_http",
        "headers": {"Authorization": "Bearer " + os.environ.get("DASHSCOPE_API_KEY", "")},
    },
}

# ---- 常驻事件循环：解决 "Event loop is closed" ----
# asyncio.run() 每次调用完关闭循环，但 MCP 工具连接绑在旧循环上；
# 常驻循环 + 后台线程让连接始终活着，同步线程用 run_coroutine_threadsafe 提交协程。
_loop = asyncio.new_event_loop()
def _run_loop():
    asyncio.set_event_loop(_loop)
    _loop.run_forever()
threading.Thread(target=_run_loop, daemon=True).start()
def run_async(coro):
    """同步线程 → 常驻事件循环的桥接：提交协程并阻塞等结果"""
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()

# ---- 对应主项目 build_mcp_tools()：连接失败时返回空列表，不影响知识库 ----
async def _get_tools():
    client = MultiServerMCPClient(MCP_CONFIG)
    return await client.get_tools()

def build_mcp_tools():
    if not os.environ.get("DASHSCOPE_API_KEY"):
        print("未设置 DASHSCOPE_API_KEY，跳过 MCP")
        return []
    try:
        return run_async(_get_tools())
    except Exception as e:
        print("MCP 连接失败（不影响知识库功能）：", e)
        return []


# ---- 一次完整流程：连 MCP -> 拿工具 -> 看参数 -> 调用 ----
async def web_search_demo(query: str):
    client = MultiServerMCPClient(MCP_CONFIG)
    tools = await client.get_tools()

    print("=== MCP 工具列表 ===")
    for t in tools:
        print("- 名称:", t.name)
        print("  描述:", (t.description or "")[:100].replace("\n", " "))
        print("  参数:", getattr(t, "args", None))

    if not tools:
        print("没有拿到工具：检查 DASHSCOPE_API_KEY、网络或 MCP 地址")
        return None

    # 远程 WebSearch 工具的参数名通常是 query；
    # 如报参数错误，按上面打印的“参数”字段调整。
    tool = tools[0]
    try:
        result = await tool.ainvoke({"query": query})
    except Exception as e:
        print("调用失败：", e)
        print("请按上面“参数”打印的字段名调整 ainvoke({...})")
        return None

    print("=== 调用结果 ===")
    print(result)
    return result


if __name__ == "__main__":
    # 单独运行：python mini_05_mcp.py
    question = "2026年新能源汽车补贴政策"
    run_async(web_search_demo(question))