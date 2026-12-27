# 汽车购置推荐智能助手（LangChain + RAG + MCP）

## 1. 项目简介

面向汽车购置场景的智能问答助手：用户给出预算和用途后，优先用本地知识库（2 份车型/购车文档）回答；知识库覆盖不足或问题涉及实时信息时，切换到 MCP 联网搜索兜底，并在回答末尾标注来源；支持多会话保存与恢复。

**项目性质**：个人学习实践项目。开发过程中使用 AI 辅助进行代码生成、问题排查和实现思路梳理；个人将项目拆分为 `mini_01`—`mini_07` 七个模块进行复现，能脱离参考代码独立默写核心代码，并完成调试、评测补充与文档整理。完整分工见第 5 节「个人工作与贡献」。

**核心功能**

- **本地知识库优先**：2 份文档 → 递归切分（chunk 300 / overlap 50，13 片）→ DashScope Embedding → 内存向量库 → top-4 检索 + 相似度阈值 0.55。
- **多工具 Agent**：`langchain.agents.create_agent` 绑定 3 个本地工具（知识库检索、购车费用计算、时间查询）+ MCP WebSearch，由系统提示词约定「知识库优先、MCP 联网兜底」的路由。
- **MCP 联网兜底**：通过 `MultiServerMCPClient` 以 `streamable_http` 接入远程 DashScope WebSearch；用常驻事件循环解决 Streamlit 同步模型与 MCP 异步工具的事件循环冲突。
- **多会话持久化**：`st.session_state` + `data/*.json`，支持新建、加载、删除会话，重启可恢复历史。
- **可复现评测**：30 条基线（23 条知识库 + 7 条实时）+ 5 条硬负样本；0.50 / 0.55 / 0.60 三阈值 sweep，输出 `eval_report.json`。

**快速结果（口径分两层，避免混用）**

| 口径 | 范围 | 0.55 下结果 |
|---|---|---|
| 30 条基线 | 23 条 KB 题 + 7 条实时题 | KB 关键词覆盖命中 **21/23**；需兜底 **9/30**（7 条实时 + 2 条低分：低开发票 0.532、商业险 0.542） |
| 35 条完整题库 | 30 条基线 + 5 条硬负样本 | KB 命中仍为 21/23；负样本 **0/5 被兜底、5/5 误过阈值**；总兜底 9/35 |

> **注意**：`21/23` 是检索层「关键词覆盖命中」，不是最终答案准确率；`9/30` 是「检索层应兜底」，不是实际 MCP 调用次数；负样本的正确读数是 **5/5 误放行**，不是 5/5 被拒。详见第 4 节。

## 2. 技术架构

### 2.1 系统架构图

```mermaid
flowchart TD
    U["用户输入"] --> S["Streamlit 聊天区<br/>会话历史 + 昵称/偏好/预算"]
    S --> A["create_agent<br/>系统提示词 + 3 个本地工具 + MCP WebSearch"]
    A -->|工具调用| K["search_car_knowledge"]
    K --> R{"实时意图词命中？"}
    R -->|是| N["返回：未检索到，请联网<br/>（不检索）"]
    R -->|否| V["top-4 检索（InMemoryVectorStore）"]
    V --> T{"有片段 score ≥ 0.55？"}
    T -->|是| P["返回知识库片段"]
    T -->|否| N
    A --> C["calculate_purchase_cost"]
    A --> G["get_time"]
    A -.->|提示词引导，非硬编码| W["MCP WebSearch"]
    N -.->|请改用联网搜索| W
    A --> O["模型回答 + 来源标注"]
    O --> D["st.session_state + data/*.json"]
```

### 2.2 两条路径：知识库优先 vs 联网兜底

1. **知识库路径**：`search_car_knowledge` 先检查实时意图词（最新/当年年份/降价/补贴/政策/上市/报价/口碑/今天/当前/近期）；未命中则做 top-4 检索，有片段 `score ≥ 0.55` 时返回知识库片段，Agent 基于片段回答，来源标「知识库」。
2. **联网兜底路径**：实时词命中，或 top-4 没有片段过阈值时，`search_car_knowledge` 返回「未检索到，请改用联网搜索」；模型按系统提示词调用 MCP WebSearch，来源标「网络」。

**关键边界**：实时意图词是在 `search_car_knowledge` **工具内部**判断的，不是 Agent 之前的独立硬编码预路由；MCP 是否被调用由模型按提示词决定；来源标注按 `ToolMessage` 的实际返回内容判断（知识库返回「未检索到/未找到/知识库无」时不标「知识库」），**不是逐句引用**。

### 2.3 目录

| 路径 | 作用 |
|---|---|
| `汽车项目.py` | Streamlit 主程序（RAG、Agent、MCP、常驻事件循环、会话、来源标注） |
| `eval_rag.py` | 评测脚本：真实切分 + 建库 + 30 条基线 + 5 条负样本 + 阈值 sweep，输出 `eval_report.json` |
| `eval_questions.json` | 评测题库（v2 写出 35 条） |
| `eval_report.json` | 阈值 sweep 结果（v2 生成；唯一事实来源） |
| `docs/threshold_sweep.svg` | 三阈值对比图（KB 命中率 / 负样本误放行率 / 兜底率） |
| `mini_01_split.py` … `mini_04_agent.py` | 个人复现的 01—04 学习片段（切分 / 检索 / 工具 / Agent） |
| `mini_05_mcp.py` | 05 练习：MCP 客户端 + 常驻事件循环（手敲复现） |
| `mini_06_eval.py` | 06 练习：知识库 / 实时 / 负样本评测（手敲复现） |
| `mini_07_session.py` | 07 会话练习：`session_state` + JSON 保存 / 加载 / 删除；基于主项目会话模块改写（当前 `import 汽车项目` 会先加载主页面） |
| `upload_docs/` | 2 份本地文档：`车型参数.txt`、`购车攻略.pdf` |
| `data/` | 会话 JSON（已 `.gitignore`，不提交） |
| `requirements.txt` | 依赖清单（最小清单，未锁定版本） |

### 2.4 六块核心链路

| 块 | 代码位置 | 当前实现 | 边界 |
|---|---|---|---|
| RAG | 切分/建库/检索；`eval_rag.py` | 300/50、13 片、top-4、0.55 | 无 rerank / 混合检索 / 查询改写；InMemory 重启重建 |
| Agent | `create_agent` + 工具 | 3 本地 + MCP；`st.spinner` | 路由靠提示词，非硬编码；无重试 / 超时 / 循环上限 |
| MCP | `MultiServerMCPClient` | 远程 WebSearch；05 手敲复现客户端 | 只做客户端，未写 MCP server |
| 事件循环 | 线程常驻 loop + `run_async` | 解决 `Event loop is closed` | 非高并发方案；未做超时 / 降级 |
| 会话 | `st.session_state` + JSON；`mini_07_session.py` | 多会话、重启恢复；07 复现保存/加载/删除 | 消息列表 ≠ 长期/语义记忆；JSON 并发/多用户弱 |
| 评测 | `eval_rag.py` | 35 条、阈值 sweep、负样本 | 关键词覆盖口径；未测答案准确率 / Agent / MCP 端到端 |

## 3. 技术实现

### 3.1 文档切分与向量检索

- 文档：`upload_docs/车型参数.txt`（4 款车参数/预算/税费/保险/贷款/上牌/避坑）与 `upload_docs/购车攻略.pdf`。
- 切分：`RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)`；当前 2 份文档切出 13 片。
- 向量：`DashScopeEmbeddings(model="text-embedding-v4")` + `InMemoryVectorStore`；检索 `similarity_search_with_score(k=4)`，`score ≥ 0.55` 的片段作为参考。
- 实时词：`["最新", 当前年份, "降价", "补贴", "政策", "上市", "报价", "口碑", "今天", "当前", "近期"]`（当前年份动态取 `datetime.now().year`，不再写死 2026）。

### 3.2 Agent 与工具

- 框架：`from langchain.agents import create_agent`，`tools = [search_car_knowledge, calculate_purchase_cost, get_time] + mcp_tools`。
- 本地工具：
  - `search_car_knowledge`：实时词判断 → top-4 检索 → 过阈值片段 / 返回「未检索到」；
  - `calculate_purchase_cost`：购置税、保险、上牌费、落地价；贷款时按首付 30%、36 期、年化 4% 估算月供；
  - `get_time`：当前时间 / 日期 / 星期。
- 路由：`SYSTEM_PROMPT` 约定「先调知识库一次；只有返回未检索到时才允许联网；参数必须来自工具；费用必须用计算工具」；这是**提示词约束**，不是硬编码图路由。
- 购置税口径：新能源车 2026-01-01—2027-12-31 购置税减半（5%）、每辆新能源乘用车减税不超过 1.5 万元；燃油车为裸车价 ÷ 1.13 × 10%。

### 3.3 MCP 与事件循环

- `MCP_CONFIG` 使用 `streamable_http` 连接远程 DashScope WebSearch MCP，`Authorization: Bearer $DASHSCOPE_API_KEY`。
- Streamlit 主线程已有同步模型调用，MCP 工具是异步的；直接 `asyncio.run()` 会触发 `Event loop is closed`。解决：后台线程启动常驻事件循环 `_loop.run_forever()`，用 `asyncio.run_coroutine_threadsafe(coro, _loop).result()` 提交协程（`run_async`）。
- `build_mcp_tools()` 用 `@st.cache_resource` 缓存；连接失败时在侧边栏 warning 并返回空列表，知识库功能仍可用。
- **边界**：只消费远程 MCP 工具，未自建 MCP server；`mini_05_mcp.py` 是个人手敲的客户端练习。

### 3.4 多会话持久化

- 会话文件：`data/<timestamp>.json`；状态：`st.session_state.msg_list`、`current_session_file`、昵称/偏好/预算。
- 函数：`ensure_data_dir()`、`save_session()`、`list_sessions()`、`load_session()`、`delete`（侧边栏）。
- 保存内容：`messages`（role/content/sources）、`nickname`、`nature`、`budget`；每次提问后自动保存；重启后从侧边栏加载。
- **边界**：保存的是消息列表，不是长期记忆/语义记忆；JSON 并发写和多用户能力弱；`mini_07_session.py` 基于主项目会话模块改写，当前 `import 汽车项目` 会先加载主页面，不是独立小页（核心的保存/加载/删除逻辑已能独立默写）。

### 3.5 来源标注

- 在 Agent 返回的 `messages` 中找 `ToolMessage`：`search_car_knowledge` 返回非「未检索到/未找到/知识库无」内容 → 来源含「知识库」；MCP 工具返回非空内容 → 来源含「网络」。
- **不是逐句引用**，没有 URL/页码；当知识库和网络都被调用时，来源是「知识库+网络」，不能保证每句都能对应到具体片段。

## 4. 项目评测

### 4.1 题库与口径

- **30 条基线**：23 条知识库题（车型参数/预算/税费/保险/贷款/上牌/避坑）+ 7 条实时题（2026 补贴/降价/上市/口碑/报价/上牌政策/购置税政策）。
- **5 条硬负样本**：`比亚迪汉轴距`、`特斯拉 Model 3 CLTC`、`小鹏 P7 电池`、`极氪 007 快充`、`理想 L6 指导价`——知识库没有答案（只有秦 L / Model Y / G6 / 极氪 001 / 秦 L 指导价），但话题/关键词高度相似，专门测试「看似相关、其实 KB 答不了」的误放行；`expect=[]`，`type=negative`。
- **KB 命中**：top-4 中至少一条 `score ≥ 阈值`，且该题 `expect` 关键词全部出现在过阈值片段里——**检索层关键词覆盖，不是答案准确率**。
- **KB 低分**：top-4 没有一条过阈值 → 应兜底。
- **实时兜底**：问题含实时意图词 → 不检索，直接返回联网提示。
- **负样本兜底 / 误放行**：`type=negative` 且无片段过阈值 = 正确兜底；有片段过阈值 = 误放行。
- **总兜底**：实时 + 低分 KB（30 条口径 9/30）；35 条口径 7 实时 + 2 低分 = 9/35；负样本单独统计。

### 4.2 0.55 基线结果（35 条 = 30 条基线 + 5 条负样本）

| 指标 | 结果 |
|---|---|
| 真实切分 | 2 份文档 / 13 片 |
| KB 关键词覆盖命中 | 21/23（91.3%） |
| KB 低分 | 2（低开发票 0.532、商业险 0.542） |
| 实时兜底 | 7/7 |
| 需兜底合计 | 9/35（7 实时 + 2 低分；30 条基线口径为 9/30） |
| 负样本被兜底 | 0/5 |
| 负样本误过阈值 | **5/5** |

> **重要负面结果**：5 条硬负样本在 0.55 下 **5/5 误过阈值、0/5 被拒**。说明 0.55 只适合「召回优先」，不能替代语义拒答；不要写成「负样本 5/5 被拒」。下一步需要 rerank / 拒答规则，而不是继续只调阈值。

### 4.3 阈值 sweep（35 条，`eval_report.json`）

2026-12-20 12:52 本机 `python eval_rag.py` 实际输出；0.55 与 `mini_06_eval.py` 结果一致。

| 阈值 | KB 命中 | KB 低分 | KB 检索到但关键词未覆盖 | 实时兜底 | 负样本兜底 | 负样本误放行 | 总兜底 |
|---|---|---|---|---|---|---|---|
| 0.50 | 23/23 | 0 | 0 | 7/7 | 0/5 | 5/5 | 7/35 |
| 0.55 | 21/23 | 2 | 0 | 7/7 | 0/5 | **5/5** | 9/35 |
| 0.60 | 20/23 | 3 | 0 | 7/7 | 3/5 | 2/5 | 13/35 |

![阈值 sweep 对比](docs/threshold_sweep.svg)

**怎么读这张表**

- 阈值降低：KB 命中更多，但负样本更容易误放行；阈值升高：兜底更多，KB 命中更少。
- 0.55 下 2 条 KB 低分（0.532/0.542）说明阈值对少数边界题很敏感；5 条负样本 **5/5 误过**，说明阈值不是语义拒答。
- 0.60 能兜住 3/5 负样本（2/5 仍误过），但 KB 命中 21/23 → 20/23（秦 L 轴距 0.58 被挡），总兜底升到 13/35；0.50 命中 23/23，但负样本仍 5/5 误过、总兜底仅 7/35。
- **结论**：0.55 是「召回优先、拒答未解决」的折中，不是最优阈值；硬负样本需要 rerank / 拒答规则。

### 4.4 复现命令

```powershell
python eval_rag.py
# 或只跑 0.55 并看逐条
python eval_rag.py --thresholds 0.55
```

输出：切分片段数、sweep 表、KB 未命中列表、负样本误放行列表、0.55 逐条明细，并写 `eval_questions.json`（35 条）与 `eval_report.json`。

### 4.5 评测边界

- 只测**检索 / 兜底路由**，不测最终答案准确率、Agent 工具选择、MCP 联网质量、延迟与成本。
- 35 条小样本、关键词覆盖口径；存在人工出题偏差；不能外推为「线上准确率」。
- 下一版可加：Agent 端到端 20 条、MCP 成功率、P95 延迟、答案级人工抽检。

## 5. 个人工作与贡献

### 5.1 项目性质与个人贡献

本项目为个人学习实践项目，开发过程中使用 AI 辅助进行代码生成、问题排查和实现思路梳理。

个人主要完成以下工作：

- 将项目拆分为 `mini_01`—`mini_07` 七个模块进行学习和复现。
- 能够脱离参考代码独立默写七个模块的核心代码。
- 理解 RAG、Embedding、向量检索、Agent、MCP、评测及会话管理等核心实现。
- 对运行过程中出现的问题进行调试，并理解关键参数和模块之间的调用关系。

AI 主要作为开发辅助工具，帮助提高开发效率；本人负责代码理解、复现、调试和技术实现的学习验证。

### 5.2 mini_01—07 分工

| 模块 | 内容 | 个人完成情况 |
|---|---|---|
| `mini_01` | RAG 文档加载与文本切分 | 独立复现并掌握；能默写核心代码 |
| `mini_02` | Embedding 与向量检索 | 独立复现并掌握；能默写核心代码 |
| `mini_03` | 工具调用 | 独立复现并掌握；能默写核心代码 |
| `mini_04` | Agent 构建 | 独立复现并掌握；能默写核心代码 |
| `mini_05` | MCP 客户端与常驻事件循环 | 手敲复现并掌握；能默写核心代码 |
| `mini_06` | RAG 检索评测与阈值测试 | 手敲复现并掌握；能默写核心代码 |
| `mini_07` | Streamlit 会话管理与历史持久化 | 基于主项目会话模块复现并掌握；能默写保存/加载/删除核心代码 |

> 以上 `mini_01`—`mini_07` 均已完成个人代码复现，能够脱离参考代码独立默写核心代码，并理解核心实现逻辑及关键参数。

### 5.3 主程序与评测参与情况

- 主程序底座与原始 30 条评测：在课程/参考实现基础上由 AI 辅助生成；本人完成复跑、参数修改、问题排查与文档整理。
- 已修问题：新能源购置税（减半 5%、上限 1.5 万）、`2026` 硬编码改动态年份、来源标注改按 `ToolMessage` 实际返回内容判断、会话字段统一为 `nature`。
- 评测补充：新增 5 条硬负样本、三阈值 sweep、逐条明细与 `eval_report.json`；将「21/23」「9/30→9/35」「负样本 5/5 误放行」写清口径。
- 工程补充：修复 `requirements.txt` 缺失与 README 运行说明；补 `docs/threshold_sweep.svg`；整理 README。
- 需要说明的边界：项目不是「主程序与原始评测从零独立开发」；AI 是开发辅助工具，个人贡献集中在 `mini_01`—`mini_07` 复现/默写、调试、评测补充与文档。

### 5.4 面试 30 秒口径

> “这是个人学习实践项目：参考课程/项目实现，AI 辅助代码生成和排查；我把项目拆成 `mini_01`—`mini_07` 七个模块复现，能脱离参考代码默写核心代码。主程序底座和原始评测是 AI 辅助 + 我在基础上复跑、修问题；我补了 5 条负样本、三阈值 sweep，发现 0.55 下负样本 5/5 误放行。评测只测检索层，下一步是 rerank/拒答，而不是继续调阈值。”

## 6. 项目局限与改进方向

### 6.1 当前已实现

- RAG 基础链路（2 份文档、13 片、top-4、0.55）、3 个本地工具 + MCP WebSearch、`create_agent` 编排、常驻事件循环、`st.session_state` + JSON 多会话、来源标注、35 条评测 + 三阈值 sweep。
- `mini_01`—`mini_07` 学习片段；README 的运行、评测、口径与边界说明。

### 6.2 已知问题

1. **检索**：`InMemoryVectorStore` 重启重建；无 rerank、无混合检索、无查询改写；chunk 300/50 与阈值 0.55 只有 35 条小样本，缺系统性调参。
2. **拒答**：0.55 下 5 条硬负样本 5/5 误放行；阈值不是语义拒答，需要 rerank / 拒答规则 / 负样本训练。
3. **来源**：按 `ToolMessage` 返回内容判定，不是逐句引用；无 URL、无 PDF 页码；知识库与网络同时调用时无法逐句对齐。
4. **Agent**：路由靠系统提示词，不是硬编码；无重试、超时、循环上限；没有端到端评测。
5. **MCP**：只消费远程 WebSearch，未自建 MCP server；`mini_05` 是客户端练习。
6. **会话**：消息列表 + JSON，不是长期/语义记忆；JSON 并发与多用户能力弱；`mini_07_session.py` 会先 `import 汽车项目`，不是独立小页。
7. **工程**：无 FastAPI / SQLite / Chroma / logging / 自动化测试 / 部署；当前是单用户 Streamlit 演示；依赖为最小清单，未锁定版本。

### 6.3 后续改进方向（尚未实现，不在当前能力内）

- **评测/拒答（优先）**：负样本拒答规则或 rerank；Agent 端到端小样本；答案级人工抽检；失败案例集。
- **工程化**：`logging`（请求 ID、工具名、延迟、错误）→ FastAPI（`/health`、`/chat`、`/ingest`）→ SQLite 会话表 → Chroma 持久化向量库（带 chunk 元数据）；补 pytest。
- **MCP / 检索**：自建最小 MCP server（购车费用/保养周期）；混合检索 / rerank；查询改写。
- **说明**：以上为改进方向，尚未写入当前架构或「已实现」；完成并验证后再更新本 README。

## 7. 环境配置与运行

**环境**：Python 3.11（Windows 已验证；本机 Streamlit 1.68.0）。

```powershell
cd D:\汽车购置项目
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**配置**：项目根目录 `.env`（不要提交）：

```env
DASHSCOPE_API_KEY=sk-你的Key
```

**运行**：

```powershell
streamlit run 汽车项目.py
# 浏览器打开 http://localhost:8501
# 侧边栏上传/刷新 upload_docs 知识文档；提问后回答末尾带来源标注
```

**07 会话小练**：

```powershell
streamlit run mini_07_session.py
```

07 与主项目共用 `DATA_DIR`（`from 汽车项目 import DATA_DIR, nickname, budget, nature`），运行时会先加载主程序页面，再显示 07 的「新建对话/历史对话」按钮；用于对照主项目会话模块做保存/加载/删除练习，**不是独立小页**。删除按钮会删 `data/` 同目录 JSON，练习时注意。

**评测**：

```powershell
python eval_rag.py
# 默认阈值 0.50,0.55,0.60；输出表格 + 0.55 逐条明细；写 eval_questions.json / eval_report.json
python eval_rag.py --thresholds 0.50,0.55,0.60 --no-detail
```

**依赖说明**：`requirements.txt` 为最小依赖清单，**当前未锁定版本**；如需严格复现，用本机 `venv\Scripts\python.exe -m pip freeze > requirements.txt` 生成锁定版本（替换前先确认没有把本机环境无关包带进来）。

**数据**：`upload_docs/车型参数.txt` 与 `upload_docs/购车攻略.pdf`；当前切分 13 片。换文档后需重新上传/重建向量库（InMemory 不持久化）。

## 8. 版本与更新

- **2026-12-20**：修复新能源购置税、`2026` 硬编码、来源标注；补齐 `requirements.txt`；评测升级为 35 条（30 基线 + 5 负样本）+ 三阈值 sweep，写入 `eval_report.json`；README 补充评测口径与边界。
- **2026-12-27**：加入 `mini_07_session.py`；README 按「项目简介前置 → 技术架构 → 技术实现 → 评测 → 个人工作 → 局限 → 运行 → 版本」重构；个人贡献与 `mini_01`—`mini_07` 分工独立成节；删除过期投递/冻结时间安排。
- **数据口径**：30 条基线（21/23、9/30）为 2026-12-19 20:28 本机复跑；35 条 0.55 与 0.50/0.60 sweep（`eval_report.json`，2026-12-20 12:52）为 2026-12-20 本机复跑；**负样本 0/5 被兜底、5/5 误过阈值**，不要写成「5/5 被拒」或「阈值能拒答」。

**GitHub**：https://github.com/langhan1/car-purchase-agent
