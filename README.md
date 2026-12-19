# 汽车购置推荐智能助手

基于 LangChain + RAG + Agent + MCP 的汽车购置问答助手。

## 技术栈
- Python / LangChain / DashScope Embedding
- InMemoryVectorStore / Streamlit / MCP

## 功能
- 本地知识库 RAG 检索
- 知识库优先、MCP 联网兜底
- 多会话持久化
- 支持知识库上传/删除/重建

## 修复与迭代

- 新能源购置税按 2026—2027 政策改为减半 5%、上限 1.5 万元，不再写“免征”
- `realtime_words` 年份改为动态当前年份，避免跨年后失效
- 来源标注改为按 `ToolMessage` 实际返回内容判断：知识库返回“未检索到”时不再误标“知识库”
- 实测：纯知识库问题约 6 秒；知识库未命中走联网约 9—11 秒；MCP 连接约 0.9 秒
## 运行
```bash
pip install -r requirements.txt
streamlit run 汽车项目.py