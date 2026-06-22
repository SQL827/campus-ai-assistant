"""
====================================================
校园AI百事通 — Streamlit 主界面
====================================================

用纯Python写Web界面，面试时可以直接打开演示。
Streamlit 的核心概念：
  - st.session_state：在页面刷新间保存数据（类似session）
  - st.chat_message：对话气泡组件
  - st.sidebar：侧边栏，放配置和不常用的功能

面试话术：
"前端我用了Streamlit而不是React/Vue，因为它能让我把精力集中在
RAG核心逻辑上，用纯Python在30分钟内搭出可交互的界面。对于快速
验证和原型展示来说，效率非常高。"
"""

import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

# -------------------------------------------------------------------
# 📚 面试知识点11：Python 模块导入的最佳实践
# -------------------------------------------------------------------
# 为什么要用 try-except 包裹导入？
# - 如果用户还没 pip install，能给出友好的提示
# - 面试官能看到你有容错意识

# 页面配置（必须是st的第一个命令）
st.set_page_config(
    page_title="安工大AI助手",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded"
)


# ================================================================
# 📚 面试知识点12：应用初始化策略
# ================================================================
#
# @st.cache_resource 是 Streamlit 的缓存装饰器。
# 它的作用：只加载一次模型/数据库，之后每次页面刷新都复用。
# 如果不加缓存，每次用户输入都会重新加载模型（非常慢且耗内存）。
#
# 面试问"怎么优化的"：
# "Streamlit 每次交互都会重新运行整个脚本，所以我用 @st.cache_resource
#  把 Embedding 模型和向量数据库缓存住，只在第一次加载时初始化，
#  后续请求直接复用，响应速度从10秒降到2秒以内。"
#

@st.cache_resource
def init_rag_engine():
    """初始化 RAG 引擎（只执行一次，结果会被缓存）"""
    from knowledge_builder import load_embedding_model
    from rag_engine import RAGEngine
    from langchain_community.vectorstores import Chroma

    # 配置本地 ChromaDB 使用 duckdb+parquet 模式
    # 避免与 Streamlit 的 sqlite3 版本冲突
    persist_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")

    # 加载 Embedding 模型
    with st.spinner("正在加载 Embedding 模型..."):
        embeddings = load_embedding_model()

    # 加载向量数据库
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        with st.spinner("正在加载知识库..."):
            vectorstore = Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings,
                collection_name="campus_knowledge"
            )
        st.success(f"✅ 知识库加载完成（{vectorstore._collection.count()} 条知识）")
    else:
        with st.spinner("首次运行，正在构建知识库..."):
            from knowledge_builder import load_and_split_documents, build_vector_store
            chunks = load_and_split_documents("./data/campus_docs")
            vectorstore = build_vector_store(chunks, embeddings, persist_dir)
        st.success(f"✅ 知识库构建完成（{vectorstore._collection.count()} 条知识）")

    # 创建 RAG 引擎
    engine = RAGEngine(embeddings, vectorstore)

    return engine



# ================================================================
# 页面 UI 开始
# ================================================================

# --- 侧边栏 ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/university.png", width=72)
    st.title("🎓 安工大AI助手")

    st.markdown("---")

    # 显示当前配置
    st.subheader("⚙️ 配置")

    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if api_key:
        st.success("🔑 DeepSeek API 已配置")
    else:
        st.warning("⚠️ 未配置 API Key")
        st.caption("检索功能正常，但回答需要配置 DeepSeek API")

        # 直接在侧边栏设置 API Key
        with st.expander("💡 配置API Key"):
            st.markdown("""
            1. 访问 [platform.deepseek.com](https://platform.deepseek.com)
            2. 注册账号（新用户送500万token）
            3. 在 API Keys 页面创建 Key
            4. 粘贴到下面：
            """)
            user_api_key = st.text_input(
                "DeepSeek API Key",
                type="password",
                placeholder="sk-xxxxxxxxxxxxxxxx..."
            )
            if user_api_key:
                os.environ["DEEPSEEK_API_KEY"] = user_api_key
                st.success("✅ 临时生效！刷新后需重新输入")
                st.caption("永久配置：在项目目录创建 .env 文件，写入 DEEPSEEK_API_KEY=你的key")

    st.markdown("---")

    # 关于
    st.subheader("📖 关于项目")
    st.markdown("""
    **技术栈：**
    - 🧠 LangChain RAG框架
    - 📊 ChromaDB 向量数据库
    - 🤖 DeepSeek 大模型
    - 🎨 Streamlit 界面
    - 📐 Sentence-Transformers 嵌入

    **作者：** 安徽工业大学 人工智能专业
    """)

    st.caption("💡 提示：这是一个求职展示项目，代码开源在 GitHub")

    st.markdown("---")

    # 重置按钮
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory.clear() if hasattr(st.session_state, 'memory') else None
        st.rerun()



# ================================================================
# 主内容区
# ================================================================

st.title("🎓 安徽工业大学 AI 助手")
st.caption("问我任何关于安工大的问题：选课、食堂、宿舍、图书馆、奖学金...")

# 初始化 RAG 引擎
rag_engine = init_rag_engine()

# 初始化对话记忆
from rag_engine import ConversationMemory
if 'memory' not in st.session_state:
    st.session_state.memory = ConversationMemory(max_history=6)

# 初始化消息列表
if 'messages' not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "你好！我是安工大AI助手 🤖\n\n你可以问我关于安徽工业大学的任何问题，比如：\n\n- 🍔 **生活类**：食堂在哪？宿舍怎么样？校园卡怎么用？\n- 📚 **学习类**：怎么选课？图书馆几点开？学分要求？\n- 🎓 **升学就业**：人工智能专业学什么？就业怎么样？\n- 💰 **奖学金**：有哪些奖学金？怎么申请？\n\n请随便问～"}
    ]



# ================================================================
# 显示历史消息
# ================================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🎓" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])



# ================================================================
# 📚 面试知识点13：交互流程设计
# ================================================================
#
# 用户输入后的完整流程：
# ① 用户输入问题 → 显示在对话区
# ② 传入 RAGEngine.ask() → 检索相关文档
# ③ 检索结果注入Prompt → LLM生成回答
# ④ 显示回答 + 引用来源
#
# 面试可能的问题：
# Q: 如果用户问的问题知识库里没有怎么办？
# A: 我的System Prompt要求模型诚实回答"不知道"，而不是编造。
#    另外在UI上展示检索到的来源，用户可以自己判断可信度。
#
# Q: 怎么提高检索精度？
# A: ① 优化chunk_size（太大太小都不好）
#    ② 使用MATE检索而不是纯相似度搜索
#    ③ 对用户问题做Query Rewriting（重写模糊问题为精确问题）
#    ④ 混合检索：向量搜索 + 关键词搜索（Hybrid Search）
#

if prompt := st.chat_input("输入你的问题，比如：食堂在哪里？"):
    # ① 显示用户消息
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.memory.add_user_message(prompt)

    # ② 调用 RAG 引擎
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("正在从知识库中检索..."):
            result = rag_engine.ask(prompt)

        answer = result["answer"]
        sources = result.get("sources", [])

        # 显示回答
        st.markdown(answer)

        # 显示引用来源
        if sources:
            st.caption(f"📚 参考来源：{'、'.join(sources)}")

        # 高级：展示检索到的文档（可折叠）
        if result.get("context_docs"):
            with st.expander("🔍 查看检索结果（调试用）"):
                for i, doc in enumerate(result["context_docs"]):
                    source = doc.metadata.get('source', '未知')
                    st.text(f"[块{i+1}] 来源: {source}")
                    st.text(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))
                    st.divider()

    # 保存消息
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.memory.add_assistant_message(answer)
