# -*- coding: utf-8 -*-
"""
==================================================================
汇总项目：LangChain + RAG + Agent —— 汽车购置推荐智能助手
==================================================================
技术栈：
    1. LangChain      ：与大模型交互（ChatOpenAI + 提示词 + 工具）
    2. RAG            ：读取 upload_docs 文件夹中的知识库文件
                        （加载器 -> 文本分块 -> 向量库 -> 检索）
    3. Agent 智能体    ：create_agent 绑定工具
                        （知识检索 / 购车费用计算 / 时间查询 / MCP联网搜索）
                        检索策略：优先搜索知识库，知识库没有相关内容时才联网搜索
    4. MCP 联网搜索    ：MultiServerMCPClient 连接远程 WebSearch 工具
    5. Streamlit      ：页面搭建（左侧会话管理 + 右侧聊天）
    6. 记忆           ：st.session_state 缓存对话列表 + JSON 会话持久化
    7. 来源标注       ：回答用到知识库显示“内容来自知识库”，用到联网显示“内容来自网络”

运行前准备：
    1. 安装包：
       pip install langchain langchain-community langchain-openai dashscope
                   langchain-text-splitters langchain-mcp-adapters mcp streamlit pypdf
                   -i https://pypi.tuna.tsinghua.edu.cn/simple
    2. 配置环境变量：
       DASHSCOPE_API_KEY = 你的key值
    3. 运行方式：
       streamlit run 汽车项目.py
==================================================================
"""
import os
import json
import asyncio
import datetime
import threading

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain.tools import tool


# ==================================================================
# 一、基本配置
# ==================================================================
BASE_URL = "https://ws-w4145t1kjt4872fs.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "deepseek-v4.1-flash-1214"

model = ChatOpenAI(
    model=MODEL_NAME,
    base_url=BASE_URL,
    api_key=os.environ.get("DASHSCOPE_API_KEY", ""),
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(BASE_DIR, "upload_docs")

MCP_CONFIG = {
    "联网搜索": {
        "url": "https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp",
        "transport": "streamable_http",
        "headers": {"Authorization": "Bearer " + os.environ.get("DASHSCOPE_API_KEY", "")},
    },
}


# ==================================================================
# 一.5、常驻事件循环
# ==================================================================
@st.cache_resource(show_spinner=False)
def get_async_loop():
    loop = asyncio.new_event_loop()

    def _run_loop():
        asyncio.set_event_loop(loop)
        loop.run_forever()

    threading.Thread(target=_run_loop, daemon=True).start()
    return loop


def run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, get_async_loop()).result()


# ==================================================================
# 二、RAG 索引
# ==================================================================
def parser_file_auto(file_path: str) -> list:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
        return loader.load()
    elif ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file_path, mode="single")
        return loader.load()
    else:
        return []


def load_upload_docs() -> list:
    texts = []
    if not os.path.exists(UPLOAD_DIR):
        os.makedirs(UPLOAD_DIR)
        return texts
    for fname in sorted(os.listdir(UPLOAD_DIR)):
        fpath = os.path.join(UPLOAD_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        docs = parser_file_auto(fpath)
        for d in docs:
            if d.page_content.strip():
                texts.append(d.page_content)
    return texts


@st.cache_resource(show_spinner="正在读取知识库文件并构建向量索引...")
def build_vector_store():
    doc_list = load_upload_docs()
    if not doc_list:
        st.sidebar.warning("upload_docs 文件夹中没有知识库文件，请放入 车型参数.txt / 购车攻略.pdf 等资料！")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；"],
        length_function=len,
    )
    all_chunks = []
    for doc in doc_list:
        all_chunks.extend(text_splitter.split_text(doc))

    vector_store = InMemoryVectorStore(
        embedding=DashScopeEmbeddings(model="text-embedding-v4")
    )
    if all_chunks:
        vector_store.add_texts(all_chunks)
    return vector_store


# ==================================================================
# 三、Agent 工具
# ==================================================================
@tool
def search_car_knowledge(query: str) -> str:
    """知识库检索工具（首选）：查询车型信息和购车知识
    车型资料：品牌、指导价、能耗、续航、亮点、适合人群
    攻略知识：如何选车、新能源vs燃油、购置税、保值率、避坑建议、不同预算推荐
    Args:
        query: 想查询的内容，例如"秦PLUS DM-i 参数"、"15万家用SUV推荐"、"购置税怎么算"
    Returns:
        返回知识库中检索到的相关资料；如果返回"知识库中未检索到相关内容"，才需要改用联网搜索工具
    """
    current_year = str(datetime.datetime.now().year)
    realtime_words = ["最新", current_year, "降价", "补贴", "政策", "上市", "报价", "口碑", "今天", "当前", "近期"]
    if any(w in query for w in realtime_words):
        return "知识库中未检索到相关内容。请改用联网搜索工具查询最新信息，并在回答末尾标注（信息来源：网络）。"

    vector_store = build_vector_store()
    scored = vector_store.similarity_search_with_score(query, k=4)
    threshold = 0.55
    passed = [doc for doc, score in scored if float(score) >= threshold]

    if not passed:
        return "知识库中未检索到相关内容。请改用联网搜索工具查询最新信息，并在回答末尾标注（信息来源：网络）。"

    res_doc = "\n".join(doc.page_content for doc in passed)
    return f"以下是知识库检索到的参考资料：\n{res_doc}"


@tool
def calculate_purchase_cost(price_wan: float, is_new_energy: bool = False, loan: bool = False) -> str:
    """购车落地费用计算工具：根据裸车价计算购置税、保险、全款落地价；贷款时另算首付和月供
    Args:
        price_wan: 裸车价，单位：万元，例如 12.5
        is_new_energy: 是否新能源车（纯电/插混/增程 True 免购置税；燃油车 False）
        loan: 是否贷款购车（True 按首付30%、3年期、年化利率4%估算）
    Returns:
        返回落地费用明细字符串
    """
    price = price_wan * 10000
    if is_new_energy:
        tax = min(price / 1.13 * 0.10 * 0.5, 15000)
        tax_note = "新能源车购置税减半（5%），减税上限1.5万元（2026-2027政策）"
    else:
        tax = price / 1.13 * 0.10
        tax_note = "燃油车购置税 = 裸车价÷1.13×10%"

    insurance = 4000 + price * 0.015
    license_fee = 500
    total = price + tax + insurance + license_fee

    msg = (f"裸车价：{price/10000:.2f}万元\n"
           f"购置税：{tax:.0f}元（{tax_note}）\n"
           f"保险(首年全险估算)：{insurance:.0f}元\n"
           f"上牌费：{license_fee}元\n"
           f"全款落地价：约{total/10000:.2f}万元")
    if loan:
        down_payment = price * 0.3
        loan_amount = price - down_payment
        months, rate = 36, 0.04
        monthly = loan_amount * (rate/12) * (1+rate/12)**months / ((1+rate/12)**months - 1)
        msg += (f"\n【贷款方案】首付30%：{down_payment/10000:.2f}万元，"
                f"贷款{loan_amount/10000:.2f}万元，3年期月供约{monthly:.0f}元，"
                f"利息总额约{monthly*months - loan_amount:.0f}元")
    return msg


@tool
def get_time(query_type: str = "current") -> str:
    """获取时间相关的信息（判断月底/季度末优惠时机时有用）
    Args:
        query_type: 查询参数
        "current":当前的时间
        "date":今天的日期
        "weekday":星期几
    Returns:
        返回的是时间信息字符串
    """
    now = datetime.datetime.now()
    if query_type == "current":
        return now.strftime("当前时间：%Y年%m月%d日 %H:%M:%S")
    elif query_type == "date":
        return now.strftime("今天是：%Y年%m月%d日")
    elif query_type == "weekday":
        weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        return f"今天是{weekdays[now.weekday()]}"
    else:
        return "不支持的查询类型"



@st.cache_resource(show_spinner="正在连接联网搜索工具（MCP）...")
def build_mcp_tools():
    if not os.environ.get("DASHSCOPE_API_KEY"):
        return []

    import time
    t0 = time.time()
    print("[计时] before MCP get_tools")

    async def _get_tools():
        client = MultiServerMCPClient(MCP_CONFIG)
        return await client.get_tools()

    try:
        tools = run_async(_get_tools())
        print("[计时] after MCP get_tools 用时:", round(time.time() - t0, 2), "秒")
        return tools
    except Exception as e:
        print("[计时] MCP 失败，用时:", round(time.time() - t0, 2), "秒", e)
        st.sidebar.warning(f"联网搜索工具连接失败（不影响知识库功能）：{e}")
        return []


SYSTEM_PROMPT = """
【身份】
你是汽车购置推荐顾问“购车小助手”。

【检索与工具规则，必须严格执行】
1. 先调用 search_car_knowledge 一次，拿到结果后直接使用，不要重复调用同一个查询。
2. 只有 search_car_knowledge 返回“知识库中未检索到相关内容”时，才允许调用联网搜索工具。
3. 知识库已返回“80 km / 120 km”等明确参数时，禁止联网搜索。
4. 只有用户明确给出裸车价、并询问落地价/月供时，才调用 calculate_purchase_cost；不要主动对多个指导价批量计算。
5. 每次回答最多调用 1 次知识库 + 1 次费用工具；非必要不联网。

【回答要求】
- 参数必须来自知识库或联网工具结果
- 费用必须来自 calculate_purchase_cost
- 来源末尾标注（信息来源：知识库/网络）
"""

@st.cache_resource(show_spinner="正在创建智能体...")
def build_agent():
    mcp_tools = build_mcp_tools()
    local_tools = [search_car_knowledge, calculate_purchase_cost, get_time]
    agent = create_agent(
        model=model,
        tools=local_tools + mcp_tools,
        system_prompt=SYSTEM_PROMPT,
    )
    web_tool_names = [t.name for t in mcp_tools]
    return agent, web_tool_names


def ask_agent(history_messages: list):
    import time

    t0 = time.time()
    agent, web_tool_names = build_agent()
    print("[计时] build_agent 用时:", round(time.time() - t0, 2), "秒")

    async def _run():
        return await agent.ainvoke({"messages": history_messages})

    t1 = time.time()
    print("[计时] before agent.ainvoke")
    res = run_async(_run())
    print("[计时] after agent.ainvoke 用时:", round(time.time() - t1, 2), "秒")

    # 记录每个 tool_call_id 对应的工具名
    call_id_to_name = {}
    for m in res["messages"]:
        for tc in (getattr(m, "tool_calls", None) or []):
            call_id = tc.get("id")
            name = tc.get("name", "")
            if call_id:
                call_id_to_name[call_id] = name

    kb_returned = False
    web_returned = False

    for m in res["messages"]:
        if m.__class__.__name__ == "ToolMessage":
            content = str(getattr(m, "content", "")).strip()
            tool_call_id = getattr(m, "tool_call_id", "")
            name = getattr(m, "name", "") or call_id_to_name.get(tool_call_id, "")

            print(
                "[ToolMessage]",
                "name=", name,
                "tool_call_id=", tool_call_id,
                "content=", content[:80],
            )

            if name == "search_car_knowledge":
                if (
                    content
                    and "未检索到" not in content
                    and "未找到" not in content
                    and "知识库无" not in content
                ):
                    kb_returned = True
            elif name in web_tool_names:
                if content:
                    web_returned = True

    sources = []
    if kb_returned:
        sources.append("知识库")
    if web_returned:
        sources.append("网络")

    return res["messages"][-1].content, sources
def source_label(sources: list) -> str:
    parts = []
    for s in sources:
        if s == "知识库":
            parts.append("📚 内容来自知识库")
        elif s == "网络":
            parts.append("🌐 内容来自网络")
    return "　".join(parts)


# ==================================================================
# 四、会话持久化
# ==================================================================
def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)


def save_session(nickname, personality, budget, messages, filename=None):
    ensure_data_dir()
    if filename is None:
        filename = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f") + ".json"
    data = {
        "nickname": nickname,
        "personality": personality,
        "budget": budget,
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "messages": messages,
    }
    with open(os.path.join(DATA_DIR, filename), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    return filename


def list_sessions():
    if not os.path.exists(DATA_DIR):
        return []
    return sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".json")], reverse=True)


def load_session(filename):
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


# ==================================================================
# 五、Streamlit 页面
# ==================================================================
st.set_page_config(page_title="汽车购置推荐助手", page_icon="🚗", layout="wide")

if "msg_list" not in st.session_state:
    st.session_state.msg_list = []
if "current_session_file" not in st.session_state:
    st.session_state.current_session_file = None

with st.sidebar:
    st.title("🚗 购车小助手")
    nickname = st.text_input("你的昵称", value=st.session_state.get("nickname", ""), placeholder="例如：老司机") or "车主朋友"
    personality = st.text_area("购车偏好（性格）", value=st.session_state.get("personality", ""), placeholder="例如：务实家用 / 追求科技感 / 注重性价比") or "务实家用型"
    budget = st.select_slider(
        "预算范围（万元）",
        options=["8万以内", "8-12万", "12-18万", "18-25万", "25-35万", "35万以上", "还没想好"],
        value=st.session_state.get("budget", "还没想好"),
    )
    st.session_state.nickname, st.session_state.personality, st.session_state.budget = nickname, personality, budget

    st.divider()

    # 知识库管理
    st.caption("📂 知识库文件夹：upload_docs")
    if os.path.exists(UPLOAD_DIR):
        kb_files = [f for f in sorted(os.listdir(UPLOAD_DIR)) if os.path.isfile(os.path.join(UPLOAD_DIR, f))]
        if kb_files:
            for kf in kb_files:
                col_file, col_del = st.columns([4, 1])
                with col_file:
                    st.write(f"· {kf}")
                with col_del:
                    if st.button("🗑", key=f"del_kb_{kf}"):
                        file_path = os.path.join(UPLOAD_DIR, kf)
                        if os.path.exists(file_path):
                            os.remove(file_path)
                        build_vector_store.clear()
                        st.rerun()
        else:
            st.warning("文件夹为空！请放入 车型参数.txt / 购车攻略.pdf")

    uploaded_file = st.file_uploader("上传知识库文件", type=["txt", "pdf"])
    if uploaded_file is not None:
        if not os.path.exists(UPLOAD_DIR):
            os.makedirs(UPLOAD_DIR)
        with open(os.path.join(UPLOAD_DIR, uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getvalue())
        build_vector_store.clear()
        st.success(f"《{uploaded_file.name}》上传成功，已加入知识库！")
        st.rerun()

    if st.button("🔄 重建知识库向量", use_container_width=True):
        build_vector_store.clear()
        st.success("已清空缓存，下次提问将重新读取 upload_docs 并索引！")

    st.divider()

    if st.button("➕ 新建会话", use_container_width=True):
        st.session_state.msg_list = []
        st.session_state.current_session_file = None
        st.rerun()

    st.caption("历史会话")
    for fname in list_sessions():
        col1, col2 = st.columns([4, 1])
        with col1:
            if st.button(f"📄 {fname[:-5][:14]}", key=f"load_{fname}", use_container_width=True):
                data = load_session(fname)
                st.session_state.msg_list = data["messages"]
                st.session_state.current_session_file = fname
                st.session_state.nickname = data.get("nickname", nickname)
                st.session_state.personality = data.get("personality", personality)
                st.session_state.budget = data.get("budget", budget)
                st.rerun()
        with col2:
            if st.button("🗑", key=f"del_{fname}"):
                os.remove(os.path.join(DATA_DIR, fname))
                if st.session_state.current_session_file == fname:
                    st.session_state.current_session_file = None
                st.rerun()

# 右侧聊天区域
st.title("汽车购置推荐助手 🚘")
st.caption(f"你好 {nickname}！告诉我你的预算和用途（通勤/家用/长途），我优先查知识库帮你选车，知识库没有的才联网搜索～")

for item in st.session_state.msg_list:
    with st.chat_message(item["role"]):
        st.write(item["content"])
        if item.get("sources"):
            st.caption(source_label(item["sources"]))

question = st.chat_input("例如：预算15万，家用SUV，经常跑长途，推荐什么车？")
if question:
    st.chat_message("user").write(question)
    st.session_state.msg_list.append({"role": "user", "content": question})

    history_messages = [
        {"role": "system", "content": f"用户昵称：{nickname}；购车偏好：{personality}；预算范围：{budget}。请结合这些信息推荐。"},
    ]
    for item in st.session_state.msg_list:
        role = "user" if item["role"] == "user" else "assistant"
        history_messages.append({"role": role, "content": item["content"]})

    with st.spinner("小助手思考中..."):
        try:
            answer, sources = ask_agent(history_messages)
        except Exception as e:
            answer = f"调用出错了：{e}\n请检查：1.环境变量 DASHSCOPE_API_KEY 是否配置；2.网络是否正常；3.依赖包是否安装齐全（含 langchain-mcp-adapters、mcp）。"
            sources = []

    with st.chat_message("assistant"):
        st.write(answer)
        if sources:
            st.caption(source_label(sources))
    st.session_state.msg_list.append({"role": "assistant", "content": answer, "sources": sources})

    st.session_state.current_session_file = save_session(
        nickname, personality, budget,
        st.session_state.msg_list,
        filename=st.session_state.current_session_file,
    )