# -*- coding: utf-8 -*-
"""
==================================================================
汇总项目：LangChain + RAG + Agent —— 汽车购置推荐智能助手
==================================================================
基于实习课笔记知识汇总编写，技术栈：
    1. LangChain      ：与大模型交互（ChatOpenAI + 提示词模版 + 生成链）
    2. RAG            ：读取 upload_docs 文件夹中的知识库文件
                        （加载器 -> 文本分块 -> 向量库 -> 检索 -> 生成）
                        车型信息、购车攻略全部存放在知识库文件中，代码里不写死
    3. Agent 智能体    ：create_agent 绑定工具
                        （知识检索 / 购车费用计算 / 时间查询 / MCP联网搜索）
                        检索策略：优先搜索知识库，知识库没有相关内容时才联网搜索
    4. MCP 联网搜索    ：MultiServerMCPClient 连接远程 WebSearch 工具，解决实时数据问题
    5. Streamlit      ：页面搭建（左侧会话管理 + 右侧聊天，解决消息覆盖问题）
    6. 记忆           ：st.session_state 缓存对话列表，实现上下文记忆
    7. 来源标注       ：回答用到知识库显示"内容来自知识库"，用到联网显示"内容来自网络"

知识库文件（upload_docs 文件夹）：
    知识库.txt      ：购车攻略（选车指南、费用构成、保值率、避坑建议）
    车型数据库.txt  ：具体车型参数（品牌/指导价/能耗/续航/亮点/适合人群）
    可自行追加 txt/pdf 资料，点击侧边栏"重建知识库向量"生效

运行前准备：
    1. 安装包：
       pip install langchain langchain-community langchain-openai dashscope
                   langchain-text-splitters langchain-mcp-adapters mcp streamlit
                   -i https://pypi.tuna.tsinghua.edu.cn/simple
       （解析pdf还需要：pip install pypdf）
    2. 配置环境变量（阿里云百炼平台申请的 key）：
       DASHSCOPE_API_KEY = 你的key值     （向量化模型 + MCP联网搜索鉴权都使用它）
       配置完毕后要关闭编辑器重新打开才生效
    3. 运行方式（在终端）：
       streamlit run 汇总项目.py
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
# 一、基本配置：创建大模型对象（OpenAI 兼容模式）
# ==================================================================
BASE_URL = "https://ws-w4145t1kjt4872fs.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "deepseek-v4.1-flash-1214"
# key 已配置在环境变量中，代码里不需要再写 api_key

model = ChatOpenAI(
    model=MODEL_NAME,          # 模型名称
    base_url=BASE_URL,         # 你的地址
)

# 项目所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 会话文件存储目录：用于"新建会话/展示会话列表/删除会话"
DATA_DIR = os.path.join(BASE_DIR, "data")
# 知识库文件夹：放置知识库文件（知识库.txt、车型数据库.txt 等），启动时自动读取
UPLOAD_DIR = os.path.join(BASE_DIR, "upload_docs")

# MCP 联网搜索工具配置（参考笔记"联网搜索工具添加"）
MCP_CONFIG = {
    "联网搜索": {
        "url": "https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp",
        "transport": "streamable_http",
        "headers": {"Authorization": "Bearer " + os.environ.get("DASHSCOPE_API_KEY", "")},
    },
}


# ==================================================================
# 一.5、常驻事件循环：所有异步代码（MCP工具/智能体ainvoke）都跑在同一个循环里
#      原因：asyncio.run 每次调用完会关闭事件循环，MCP工具内部持有的连接
#      还绑在旧循环上，下次调用就报 "Event loop is closed"
# ==================================================================
@st.cache_resource(show_spinner=False)
def get_async_loop():
    """创建一个常驻事件循环（后台线程跑 run_forever），整个应用生命周期只创建一次"""
    loop = asyncio.new_event_loop()

    def _run_loop():
        asyncio.set_event_loop(loop)
        loop.run_forever()

    threading.Thread(target=_run_loop, daemon=True).start()
    return loop


def run_async(coro):
    """把协程提交到常驻事件循环执行并等待结果（streamlit 是同步线程，用这个桥接异步）"""
    return asyncio.run_coroutine_threadsafe(coro, get_async_loop()).result()


# ==================================================================
# 二、RAG 索引阶段：读取 upload_docs 文件夹 -> 分块 -> 存入向量库
#     所有车辆信息都存放在知识库文件里，代码中不再写死任何车型数据
# ==================================================================
def parser_file_auto(file_path: str) -> list:
    """加载器：根据文件后缀名自动选择对应的加载方式（参考笔记"读取文件夹中的文件"）
    .txt -> TextLoader 加载；.pdf -> PyPDFLoader 加载；都不满足 -> 暂不支持
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
        return loader.load()
    elif ext == ".pdf":
        # 注意需要先去下载：pip install pypdf（延迟导入，没装也不影响txt功能）
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file_path, mode="single")  # single:所有页放在一块
        return loader.load()
    else:
        return []  # 暂不支持的文件格式


def load_upload_docs() -> list:
    """读取 upload_docs 文件夹中的所有文件，把文本内容添加到列表中"""
    texts = []
    # 1.判断文件夹是否存在，不存在则创建
    if not os.path.exists(UPLOAD_DIR):
        os.makedirs(UPLOAD_DIR)
        return texts
    # 2.循环文件夹，调用 parser_file_auto 读取每一个文件
    for fname in sorted(os.listdir(UPLOAD_DIR)):
        fpath = os.path.join(UPLOAD_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        docs = parser_file_auto(fpath)
        for d in docs:
            if d.page_content.strip():
                texts.append(d.page_content)
    return texts


# 文本分块 + 创建向量库（st.cache_resource 保证只加载一次）
@st.cache_resource(show_spinner="正在读取知识库文件并构建向量索引...")
def build_vector_store():
    """索引阶段：收集数据(upload_docs文件夹) -> 文本分块 -> 创建向量库 -> 把内容丢到向量库中"""
    # 1.去文件中读取：使用 upload_docs 文件夹中的资料（知识库.txt、车型数据库.txt 等）
    doc_list = load_upload_docs()
    if not doc_list:
        st.sidebar.warning("upload_docs 文件夹中没有知识库文件，请放入 知识库.txt / 车型数据库.txt 等资料！")

    # 2.创建分块器（目的：检索的时候速度变快，重叠保持语义完整）
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,        # 每一块存储的最多字符数量 200-1000之间
        chunk_overlap=50,      # 一块与一块之间的重叠字符数量
        separators=["\n\n", "\n", "。", "！", "？", "；"],  # 以什么样的格式分块，从前往后匹配
        length_function=len,   # 内部算法的优化
    )
    # 3.开始分块（循环所有知识文档，切块后统一收集）
    all_chunks = []
    for doc in doc_list:
        all_chunks.extend(text_splitter.split_text(doc))

    # 4.创建向量库：文字自动转换为向量（注意：环境变量中需要配置 DASHSCOPE_API_KEY）
    vector_store = InMemoryVectorStore(
        embedding=DashScopeEmbeddings(model="text-embedding-v4")
    )
    # 5.把知识库中内容添加到向量库（空知识库时跳过，避免报错）
    if all_chunks:
        vector_store.add_texts(all_chunks)
    return vector_store


# 检索器：相似度 0-1 之间，越接近于 1 则越相似；相似区间和返回条数都是自己设置的
# @st.cache_resource(show_spinner=False)
# def build_retriever():
#     vector_store = build_vector_store()
#     retriever = vector_store.as_retriever(
#         search_type="similarity",                       # 检索类型
#         search_kwargs={"k": 4, "score_threshold": 0.3}  # 返回top-4结果，过滤低相似度
#     )
#     return retriever


# ==================================================================
# 三、Agent 智能体：定义工具（工具就是函数），绑定到智能体中
#     智能体工作流程：用户提问 -> 大模型思考 -> 返回工具名字和参数
#     -> 智能体调用工具 -> 拿到结果再询问大模型 ->（ReAct：推理-行动-观察）
# ==================================================================

@tool
def search_car_knowledge(query: str) -> str:
    """知识库检索工具（首选）：查询车型信息和购车知识
    车型资料：品牌、指导价、能耗、续航、亮点、适合人群（如"秦PLUS DM-i"、"小米SU7"、"Model 3"）
    攻略知识：如何选车、新能源vs燃油、购置税、保值率、避坑建议、不同预算推荐
    Args:
        query: 想查询的内容，例如"秦PLUS DM-i 参数"、"15万家用SUV推荐"、"购置税怎么算"
    Returns:
        返回知识库中检索到的相关资料；如果返回"知识库中未检索到相关内容"，才需要改用联网搜索工具
    """
    # 实时/外部意图词：这些意图知识库静态文档无法给出最新准确答案，直接触发联网兜底
    realtime_words = ["最新", "2026", "降价", "补贴", "政策", "上市", "报价", "口碑", "今天", "当前", "近期"]
    if any(w in query for w in realtime_words):
        return "知识库中未检索到相关内容。请改用联网搜索工具查询最新信息，并在回答末尾标注（信息来源：网络）。"

    vector_store = build_vector_store()
    # 改用 similarity_search_with_score，手动做阈值过滤（InMemoryVectorStore 的 as_retriever 不支持 score_threshold）
    scored = vector_store.similarity_search_with_score(query, k=4)
    # DashScope Embedding 下：相关问题 top-1 多在 0.53~0.80，不相关问题也有 0.41~0.68，0.3 太低会全部放行
    # 设 0.55 作为基础过滤线，低于该分数视为知识库无可靠依据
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
    price = price_wan * 10000  # 万元转换为元
    # 购置税：燃油车 = 裸车价 ÷ 1.13 × 10%；新能源免征
    if is_new_energy:
        tax = 0.0
        tax_note = "新能源车免征购置税"
    else:
        tax = price / 1.13 * 0.10
        tax_note = "燃油车购置税 = 裸车价÷1.13×10%"
    # 保险：首年全险按车价估算（基础4000 + 车价的1.5%）
    insurance = 4000 + price * 0.015
    license_fee = 500  # 上牌费
    total = price + tax + insurance + license_fee

    msg = (f"裸车价：{price/10000:.2f}万元\n"
           f"购置税：{tax:.0f}元（{tax_note}）\n"
           f"保险(首年全险估算)：{insurance:.0f}元\n"
           f"上牌费：{license_fee}元\n"
           f"全款落地价：约{total/10000:.2f}万元")
    if loan:
        down_payment = price * 0.3                 # 首付30%
        loan_amount = price - down_payment         # 贷款金额
        months, rate = 36, 0.04                    # 3年期，年化4%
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


# 连接 MCP 联网搜索工具（获取和这个工具所有相关的依赖的工具）
@st.cache_resource(show_spinner="正在连接联网搜索工具（MCP）...")
def build_mcp_tools():
    """连接远程服务端的联网搜索工具，返回工具列表；连接失败返回空列表（不影响知识库功能）"""
    if not os.environ.get("DASHSCOPE_API_KEY"):
        return []

    async def _get_tools():
        client = MultiServerMCPClient(MCP_CONFIG)
        return await client.get_tools()

    try:
        # 在常驻事件循环里获取工具，保证工具连接和后续调用在同一个循环
        return run_async(_get_tools())
    except Exception as e:
        st.sidebar.warning(f"联网搜索工具连接失败（不影响知识库功能）：{e}")
        return []


# 智能体的提示词（身份 + 指令 + 标准 + 输出格式，参考笔记"提示词工程"）
SYSTEM_PROMPT = """
【身份】
你是一名专业的汽车购置推荐顾问"购车小助手"，用通俗易懂的口吻回答，像懂车的朋友给建议。

【指令】
要做的:
- 检索策略（重要，严格按顺序执行）：
  1. 用户提出任何车型信息、购车知识、推荐需求时，必须先调用 search_car_knowledge 检索知识库
  2. 只有当 search_car_knowledge 返回"知识库中未检索到相关内容"，或知识库内容明显不足以回答（如询问最新价格、当前优惠、刚发布的新车、政策变化等实时信息）时，才使用联网搜索工具查询
  3. 知识库能回答的问题，禁止联网搜索
- 涉及价格/费用计算时，必须用 calculate_purchase_cost 精确计算落地价，不要自己口算
- 推荐车型按 "预算 -> 用途 -> 能源类型" 的顺序追问补全用户需求，缺信息就先问
- 每条推荐给出：车型、指导价、核心优势、适合理由
- 回答末尾注明信息来源：用到知识库资料就写"（信息来源：知识库）"，用到联网搜索结果就写"（信息来源：网络）"，两者都用就都写

不要做的:
- 不要编造知识库里没有的价格和参数
- 不要跳过知识库直接联网搜索
- 不要写空洞的总结段，不要问"还需要什么吗"

【标准】
- 每次推荐不超过3款车型，重点突出
- 价格、参数、费用数据必须来自知识库检索结果或工具计算结果，联网结果需注明网络来源
- 知识库和联网都查不到的内容，直说"资料不足"

【输出格式】
## 🚗 推荐车型
（每款车一小节：名称/价格/优势/适合理由）
## 💰 落地费用
（如用户给了预算或车型，给出计算结果）
## 📋 购车建议
（1-3条针对性建议，末尾标注信息来源）
"""


# 定义智能体：把本地工具 + MCP联网工具一起绑定到智能体中
@st.cache_resource(show_spinner="正在创建智能体...")
def build_agent():
    mcp_tools = build_mcp_tools()
    local_tools = [search_car_knowledge, calculate_purchase_cost, get_time]
    agent = create_agent(
        model=model,
        tools=local_tools + mcp_tools,   # 把所有的工具绑定到智能体中
        system_prompt=SYSTEM_PROMPT,
    )
    # 记录联网工具的名字，用于判断"内容来自网络"
    web_tool_names = [t.name for t in mcp_tools]
    return agent, web_tool_names


def ask_agent(history_messages: list):
    """调用智能体：把历史对话（记忆）+ 本次问题一起交给大模型
    智能体内部：大模型思考 -> 给出工具名字和参数 -> 调用工具 -> 拿结果再思考 -> 满足则回答
    返回：(回答内容, 来源列表)  来源列表可能包含 "知识库"、"网络"
    """
    agent, web_tool_names = build_agent()

    # 注意：MCP联网搜索工具是异步工具，必须用 ainvoke；
    # 且必须跑在常驻事件循环里（run_async），否则报 "Event loop is closed"
    async def _run():
        return await agent.ainvoke({"messages": history_messages})

    res = run_async(_run())

    # 检查本次对话实际调用了哪些工具，标注内容来源
    used_tools = set()
    for m in res["messages"]:
        for tc in (getattr(m, "tool_calls", None) or []):
            used_tools.add(tc.get("name", ""))
    sources = []
    if "search_car_knowledge" in used_tools:
        sources.append("知识库")           # 使用知识库时 -> 内容来自知识库
    if used_tools & set(web_tool_names):
        sources.append("网络")             # 联网搜索时   -> 内容来自网络
    return res["messages"][-1].content, sources


def source_label(sources: list) -> str:
    """把来源列表转换为页面显示的标注文字"""
    parts = []
    for s in sources:
        if s == "知识库":
            parts.append("📚 内容来自知识库")
        elif s == "网络":
            parts.append("🌐 内容来自网络")
    return "　".join(parts)


# ==================================================================
# 四、会话持久化函数（新建会话/保存会话/展示会话列表/删除会话/切换会话）
# ==================================================================
def ensure_data_dir():
    """先去判断是否有data这个文件夹，如果没有则创建，如果有则跳过"""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)


def save_session(nickname, personality, budget, messages, filename=None):
    """把聊天的内容存储在data文件夹中的文件里面
    filename=None 时新建一个会话文件（新建会话后的第一轮对话）；
    传入 filename 时覆盖写入同一个文件（同一会话的后续对话不新增文件）
    """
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
    """循环data文件夹，获取每一个文件的名字展示到页面"""
    if not os.path.exists(DATA_DIR):
        return []
    return sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".json")], reverse=True)


def load_session(filename):
    """根据文件名去读取文件，字符串转换为json格式"""
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


# ==================================================================
# 五、Streamlit 页面搭建
# ==================================================================
st.set_page_config(page_title="汽车购置推荐助手", page_icon="🚗", layout="wide")

# 解决消息覆盖的问题：定义一个缓存列表，每次对话把信息存储到缓存列表中（只初始化一次）
if "msg_list" not in st.session_state:
    st.session_state.msg_list = []
# 当前正在进行的会话文件名：None 表示还没落盘，第一轮对话时新建文件，之后覆盖同一个文件
if "current_session_file" not in st.session_state:
    st.session_state.current_session_file = None

# ---------- 左侧侧边栏（昵称&性格&预算 + 知识库管理 + 会话管理） ----------
with st.sidebar:
    st.title("🚗 购车小助手")
    # 如果用户没有输入昵称和性格，给出默认值
    nickname = st.text_input("你的昵称", value=st.session_state.get("nickname", ""), placeholder="例如：老司机") or "车主朋友"
    personality = st.text_area("购车偏好（性格）", value=st.session_state.get("personality", ""), placeholder="例如：务实家用 / 追求科技感 / 注重性价比") or "务实家用型"
    budget = st.select_slider(
        "预算范围（万元）",
        options=["8万以内", "8-12万", "12-18万", "18-25万", "25-35万", "35万以上", "还没想好"],
        value=st.session_state.get("budget", "还没想好"),
    )
    st.session_state.nickname, st.session_state.personality, st.session_state.budget = nickname, personality, budget

    st.divider()
    # ---------- 知识库管理：上传文件到 upload_docs 文件夹 ----------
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
            st.warning("文件夹为空！请放入 知识库.txt / 车型数据库.txt")
    # 上传文件：写入 upload_docs 文件夹，写入成功给出上传成功的提示
    uploaded_file = st.file_uploader("上传知识库文件", type=["txt", "pdf"])
    if uploaded_file is not None:
        if not os.path.exists(UPLOAD_DIR):
            os.makedirs(UPLOAD_DIR)
        with open(os.path.join(UPLOAD_DIR, uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getvalue())
        # 清掉向量库缓存，下次提问时重新索引
        build_vector_store.clear()
        build_retriever.clear()
        st.success(f"《{uploaded_file.name}》上传成功，已加入知识库！")
    # 手动重建向量库（往文件夹里直接拷贝了新文件时用）
    if st.button("🔄 重建知识库向量", use_container_width=True):
        build_vector_store.clear()
        st.success("已清空缓存，下次提问将重新读取 upload_docs 并索引！")

    st.divider()
    # 新建会话：清空页面缓存列表，重新开一轮对话（只有点这个按钮才会新增会话文件）
    if st.button("➕ 新建会话", use_container_width=True):
        st.session_state.msg_list = []
        st.session_state.current_session_file = None   # 下一轮对话会新建一个会话文件
        st.rerun()

    # 展示对话列表：单机哪一个就读取哪一个（切换会话），并支持删除
    st.caption("历史会话")
    for fname in list_sessions():
        col1, col2 = st.columns([4, 1])
        with col1:
            if st.button(f"📄 {fname[:-5][:14]}", key=f"load_{fname}", use_container_width=True):
                # 读取选中的会话文件恢复到页面缓存，并记住当前会话文件（后续对话覆盖它）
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
                # 删的如果是当前会话，重置为None
                if st.session_state.current_session_file == fname:
                    st.session_state.current_session_file = None
                st.rerun()

# ---------- 右侧聊天区域 ----------
st.title("汽车购置推荐助手 🚘")
st.caption(f"你好 {nickname}！告诉我你的预算和用途（通勤/家用/长途），我优先查知识库帮你选车，知识库没有的才联网搜索～")

# 循环缓存列表，把用户和大模型的消息回显到页面（大模型消息带来源标注）
for item in st.session_state.msg_list:
    with st.chat_message(item["role"]):
        st.write(item["content"])
        if item.get("sources"):
            st.caption(source_label(item["sources"]))

# 接受用户输入的值
question = st.chat_input("例如：预算15万，家用SUV，经常跑长途，推荐什么车？")
if question:
    # 1.把用户输入显示到页面 + 存入缓存列表
    st.chat_message("user").write(question)
    st.session_state.msg_list.append({"role": "user", "content": question})

    # 2.组装消息（记忆问题：把历史对话一起给大模型，让它根据上下文回复）
    history_messages = [
        {"role": "system", "content": f"用户昵称：{nickname}；购车偏好：{personality}；预算范围：{budget}。请结合这些信息推荐。"},
    ]
    for item in st.session_state.msg_list:
        role = "user" if item["role"] == "user" else "assistant"
        history_messages.append({"role": role, "content": item["content"]})

    # 3.页面显示loading效果，调用智能体（内部自动完成：先检索知识库 -> 没有才联网搜索 -> 计算费用）
    with st.spinner("小助手思考中..."):
        try:
            answer, sources = ask_agent(history_messages)
        except Exception as e:
            answer = f"调用出错了：{e}\n请检查：1.环境变量 DASHSCOPE_API_KEY 是否配置；2.网络是否正常；3.依赖包是否安装齐全（含 langchain-mcp-adapters、mcp）。"
            sources = []

    # 4.把大模型的结果显示到页面 + 来源标注（知识库/网络）+ 存入缓存列表
    with st.chat_message("assistant"):
        st.write(answer)
        if sources:
            st.caption(source_label(sources))
    st.session_state.msg_list.append({"role": "assistant", "content": answer, "sources": sources})

    # 5.保存会话：当前会话已有文件就覆盖写入，没有才新建（问一句不会多一个历史会话）
    st.session_state.current_session_file = save_session(
        nickname, personality, budget,
        st.session_state.msg_list,
        filename=st.session_state.current_session_file,
    )
