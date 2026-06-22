"""
====================================================
RAG 核心引擎 — 面试最核心的部分
====================================================

RAG = Retrieval-Augmented Generation（检索增强生成）

整个流程：
  用户问题 → [检索器] 从向量库中找到相关文档
           → [增强器] 把文档作为上下文拼进 Prompt
           → [生成器] LLM根据上下文回答问题

为什么需要RAG？
  - LLM的知识截止到训练日期，不知道校园的具体情况
  - LLM容易"幻觉"（胡编乱造），而RAG用真实文档约束它
  - 更新知识不需要重新训练模型，更新文档就行了

面试中几乎100%会问的 RAG 问题都标注在代码里。
"""

import os
from dotenv import load_dotenv

load_dotenv()



# ================================================================
# 📚 面试知识点5：RAG 的核心组件详解
# ================================================================

class RAGEngine:
    """
    RAG 引擎：把检索和生成串起来的核心类

    面试时你要能画出这个流程图:
      用户问 "食堂在哪里"
        → Embedding模型转成向量 [0.12, -0.34, ...]
        → 在ChromaDB中检索最相似的K个文本块
        → 把这K个文本块拼成 Context
        → 构造 Prompt = 系统提示 + Context + 用户问题
        → 发送给 DeepSeek LLM 生成答案
        → 返回答案 + 引用来源
    """

    def __init__(self, embeddings, vectorstore, model_name="deepseek-chat"):
        self.embeddings = embeddings
        self.vectorstore = vectorstore
        self.model_name = model_name

        # ================================================================
        # 📚 面试知识点6：Retriever（检索器）的两种模式
        # ================================================================
        #
        # ① Similarity Search（相似度搜索）
        #    纯粹的向量相似度匹配，返回最相似的K个文档。
        #    问题：可能返回语义相近但信息重复的文档
        #
        # ② MMR（最大边际相关性搜索）⭐
        #    在相似度的基础上，增加"多样性"约束。
        #    不仅要求文档和问题相关，还要求返回的文档之间不重复。
        #    原理：选第一个最相关的文档后，第二个文档要"和问题相关 且 和第一个不重复"
        #
        #    Lambda Mult 参数控制多样性权重：
        #    - 1.0 = 纯相似度搜索
        #    - 0.0 = 纯多样性搜索
        #    - 0.5-0.7 = 平衡（推荐）
        #
        # 面试话术：
        # "我用了 MMR 检索而不是简单的余弦相似度，因为如果知识库里有多个相似的内容，
        #  MMR能避免返回重复信息，保证检索结果的多样性，让LLM有更全面的上下文。"
        #
        self.retriever = vectorstore.as_retriever(
            search_type="mmr",          # 用 MMR 而不是默认的 similarity
            search_kwargs={
                "k": 4,                  # 返回4个最相关的文本块
                "fetch_k": 10,           # 先用相似度找10个候选，再用MMR从中挑4个
                "lambda_mult": 0.6,      # 0.6偏向多样性，0.4偏向相关性
            }
        )



    # ================================================================
    # 📚 面试知识点7：Prompt Engineering（提示词工程）
    # ================================================================
    #
    # 为什么 Prompt 要有固定的结构？
    #   因为LLM是概率模型，你的指令越清晰，输出质量越高。
    #
    # 一个好的 RAG Prompt 至少包含三部分：
    #   ① System Prompt：定义AI的角色和行为规范
    #   ② Context：从知识库检索到的真实资料
    #   ③ User Question：用户的问题
    #
    # 面试高频问题：
    #   Q: 你怎么防止模型"幻觉"（编造不存在的信息）？
    #   A: ① 在Prompt里明确要求"只能根据提供的资料回答"
    #      ② 如果资料不足以回答，直接说不知道
    #      ③ 要求引用具体的来源
    #
    #   Q: 为什么要把 Context 放在 User Question 前面？
    #   A: 这是LLM的"近因效应"——模型更容易关注最后看到的内容。
    #      把问题放最后可以让模型在读完资料后直接聚焦到问题上。
    #      也有一些策略是把问题放在前面（"前置指令"），不同模型偏好不同。
    #
    SYSTEM_PROMPT = """你是安徽工业大学的AI助手，专门回答关于安工大的各种问题。

你的回答规则：
1. 只根据下面提供的【参考资料】来回答，不要使用你自己的知识
2. 如果【参考资料】中没有相关信息，诚实地告诉用户"目前知识库中还没有这个信息"，不要编造
3. 回答要简洁有用，用中文回答
4. 如果【参考资料】中的信息有多个相关条目，综合起来给出最完整的答案
5. 回答最后列出你引用了哪些资料（格式：【参考来源：xxx】）
6. 语言风格要亲切，像热心的学长/学姐
"""

    CONTEXT_PROMPT = """
【参考资料】
{context}

【用户问题】
{question}

请根据上述参考资料回答问题："""


    def _format_docs(self, docs):
        """
        把检索到的文档格式化成 LLM 能理解的文本

        面试考点：为什么要把文档格式化？
        - 检索结果是 Document 对象（包含文本+元数据）
        - LLM 只接受字符串输入
        - 格式化时要保留来源信息，方便追溯
        """
        formatted = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get('source', '未知来源')
            content = doc.page_content.strip()
            formatted.append(f"[资料{i+1} 来源：{source}]\n{content}")
        return "\n\n---\n\n".join(formatted)


    # ================================================================
    # 📚 面试知识点8：RAG 的完整调用链
    # ================================================================
    #
    # 这就是 LangChain 帮你做的事情。你也可以手写，但 LangChain 让代码更规范。
    #
    # 面试问"你用什么框架实现的RAG"：
    #   我用的是 LangChain，但我也理解底层原理。如果不用 LangChain，
    #   我可以手写检索→拼接→调LLM的流程，大概30行代码就能实现基本功能。
    #   选择 LangChain 是因为它的抽象更好，后续扩展（比如加Agent、加记忆）更方便。
    #
    def ask(self, question: str) -> dict:
        """
        核心方法：接收问题，返回答案

        返回格式：
        {
            "question": "用户的问题",
            "answer": "AI的回答",
            "sources": ["来源1", "来源2"],  # 引用的文档来源
            "context_docs": [...]  # 检索到的原始文档
        }
        """
        # ---------- Step 1: 检索（Retrieval）----------
        # 把用户问题在向量数据库中搜索，找到最相关的文档
        retrieved_docs = self.retriever.invoke(question)

        if not retrieved_docs:
            return {
                "question": question,
                "answer": "抱歉，我在知识库中没有找到与您问题相关的信息。"
                          "建议您查看学校官网或联系相关部门获取准确信息。",
                "sources": [],
                "context_docs": []
            }

        # ---------- Step 2: 增强（Augmentation）----------
        # 把检索到的文档拼接成"上下文"，注入到 Prompt 中
        context_text = self._format_docs(retrieved_docs)
        sources = list(set(doc.metadata.get('source', '未知') for doc in retrieved_docs))

        # 构造完整的 Prompt
        full_prompt = self.SYSTEM_PROMPT + self.CONTEXT_PROMPT.format(
            context=context_text,
            question=question
        )

        # ---------- Step 3: 生成（Generation）----------
        # 调用 LLM 生成最终答案
        answer = self._call_llm(full_prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "context_docs": retrieved_docs
        }


    # ================================================================
    # 📚 面试知识点9：LLM API 调用
    # ================================================================
    #
    # 我用的是 DeepSeek API，它兼容 OpenAI SDK 的调用格式。
    # 这意味着只要改 base_url 和 api_key，就能零成本切换到
    # OpenAI / 通义千问 / Kimi / 豆包 等任何兼容 OpenAI 格式的LLM。
    #
    # 面试高频问题：
    #   Q: Temperature 参数是什么意思？
    #   A: Temperature 控制输出的随机性，范围 0-2。
    #      - 低（0-0.3）：输出确定性强，适合事实性问答
    #      - 中（0.5-0.7）：输出有一定创造性，适合通用对话
    #      - 高（0.8+）：输出非常随机，适合创意写作
    #      我在这个项目里用 0.3，因为校园知识问答需要准确而不是创意。
    #
    #   Q: 为什么不用本地模型（Ollama/Llama）？
    #   A: 本地模型需要GPU，我的笔记本跑不动7B以上的模型。
    #      DeepSeek API 性价比高，注册就送500万token免费额度，
    #      对于个人项目完全够用。如果要做离线部署，可以换成 Ollama。
    #
    def _call_llm(self, prompt: str) -> str:
        """
        调用 LLM API 生成回答

        面试考点：
        1. OpenAI SDK 的工作原理（它只是HTTP请求的封装）
        2. 兼容性设计（DeepSeek/Qwen/Kimi都兼容OpenAI格式）
        3. 错误处理和重试机制
        """
        from openai import OpenAI

        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

        if not api_key:
            # 如果没有API Key，返回本地模拟回答（方便演示）
            return self._fallback_answer(prompt)

        try:
            client = OpenAI(api_key=api_key, base_url=base_url)

            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,       # 低温度，保证事实准确性
                max_tokens=2000,        # 限制输出长度
                stream=False,           # stream=True 可以实现打字机效果
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"调用LLM时出错：{str(e)}\n\n请检查你的 DeepSeek API Key 是否正确配置。"


    def _fallback_answer(self, prompt: str) -> str:
        """
        没有API Key时的兜底方案：直接返回检索结果
        这样即使不花钱也能展示RAG的检索能力
        """
        return ("⚠️ 当前没有配置 LLM API Key，以下是知识库中检索到的相关内容：\n\n"
                + "---\n\n"
                + prompt.split("【参考资料】")[-1].split("【用户问题】")[0].strip()
                + "\n\n---\n\n"
                + "💡 提示：配置 DeepSeek API Key 后可以获得完整的AI回答。"
                  "在 https://platform.deepseek.com 注册即可免费获取。")


class ConversationMemory:
    """
    ================================================================
    📚 面试知识点10：对话记忆（Conversation Memory）
    ================================================================

    如果没有记忆，每次对话都是独立的，用户问"那第二个呢？"AI完全不知道在说什么。

    解决方案（面试99%会问）：
    ① 全量记忆：把历史对话全塞进上下文
       - 优点：信息完整
       - 缺点：对话长了会超出上下文窗口，Token费用也越来越高

    ② 窗口记忆（Window Buffer）：只保留最近N轮对话
       - 我用的就是这个，够简单够用

    ③ 摘要记忆（Summary Memory）：用LLM把旧对话总结成摘要
       - 优点：压缩信息，省Token
       - 缺点：一次额外的LLM调用，可能丢失细节

    ④ 向量记忆（Vector Store Memory）：把历史对话存入向量库
       - 优点：可以检索跟当前问题最相关的历史对话
       - 缺点：实现复杂，检索不完美

    面试话术：
    "我在项目里用的是窗口记忆+简单的对话历史管理，因为校园AI助手的
    对话通常不会超过5轮。对于生产环境，我会考虑用摘要记忆，在对话
    长度超过阈值时自动压缩历史消息为摘要。"
    """

    def __init__(self, max_history=6):
        self.history = []  # 每条是 {"role": "user"|"assistant", "content": "..."}
        self.max_history = max_history

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})
        # 只保留最近N轮
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def add_assistant_message(self, content: str):
        self.history.append({"role": "assistant", "content": content})

    def get_context(self) -> str:
        """把历史对话转成文本，注入到新Prompt中"""
        if not self.history:
            return ""
        lines = ["\n【历史对话】"]
        for msg in self.history[:-1]:  # 不包括最后一个（那是当前问题）
            role = "👤 用户" if msg["role"] == "user" else "🤖 助手"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines) + "\n"

    def clear(self):
        self.history = []
