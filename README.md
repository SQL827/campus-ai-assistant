# 🎓 校园AI百事通 — RAG智能问答系统

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-green.svg)](https://www.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41+-red.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-orange.svg)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 基于 **RAG（检索增强生成）** 架构的安徽工业大学智能问答助手。
> 能回答关于选课、食堂、宿舍、图书馆、奖学金等校园问题。

**🔗 在线体验：** `streamlit run main.py` 一键启动

<p align="center">
  <img src="https://img.icons8.com/color/96/university.png" width="96" alt="logo"/>
</p>

---

## 🏗 系统架构

```
用户输入问题 ──→ 向量检索引擎 ──→ 检索结果注入 Prompt ──→ LLM 生成回答
                    │                                              │
                    ▼                                              ▼
            ┌──────────────┐                          ┌─────────────────┐
            │   ChromaDB   │                          │  DeepSeek API   │
            │  向量数据库   │                          │   (LLM 模型)    │
            └──────┬───────┘                          └─────────────────┘
                   │
            ┌──────▼───────┐
            │  Embedding   │
            │  向量嵌入模型 │
            └──────────────┘
```

**核心技术链路：**

| 阶段 | 技术 | 说明 |
|------|------|------|
| 📥 **数据采集** | BeautifulSoup + PyMuPDF | 网页爬取 + PDF解析 + 手动整理 |
| ✂️ **文本切分** | RecursiveCharacterTextSplitter | chunk_size=500, overlap=50, 按语义边界切分 |
| 🧮 **向量嵌入** | text2vec-base-chinese | 中文优化，384维向量，本地CPU运行 |
| 📊 **向量存储** | ChromaDB | MMR检索（k=4, fetch_k=10, λ=0.6） |
| 🧠 **答案生成** | DeepSeek Chat API | Temperature=0.3 保证事实准确性 |
| 🎨 **用户界面** | Streamlit | 对话式交互，展示来源引用 |
| 🔄 **对话记忆** | 自实现 Memory | 窗口缓冲（最近6轮），可扩展为摘要记忆 |

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone https://github.com/SQL827/campus-ai-assistant.git
cd campus-ai-assistant

# 安装依赖
pip install -r requirements.txt

# 配置环境变量（复制模板后填入你的 Key）
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=你的Key
```

### 2. 构建知识库

```bash
# 一键构建（使用内置示例数据 or 你的校园文档）
python knowledge_builder.py
```

### 3. 启动应用

```bash
streamlit run main.py
# 浏览器打开 http://localhost:8501
```

---

## 💡 使用示例

| 问题 | AI回答（基于真实知识库） | 引用来源 |
|------|------------------------|----------|
| "食堂在哪里？" | 秀山校区共有5个食堂：第一食堂在... | 📚 食堂信息 |
| "怎么选课？" | 选课在每学期17-18周通过教务系统... | 📚 选课指南 |
| "学分要求？" | 本科生需修满约170学分，包括通识必修... | 📚 学分制度 |
| "奖学金有哪些？" | 国家奖学金8000元、国家励志奖学金... | 📚 奖学金 |

---

## 📂 项目结构

```
campus-ai-assistant/
├── main.py                 # Streamlit 前端（对话界面）
├── rag_engine.py           # RAG 核心引擎（检索+生成+记忆）
├── knowledge_builder.py    # 知识库构建（文档→向量）
├── scraper.py              # 校园数据爬取工具
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── .gitignore
├── data/
│   └── campus_docs/        # 原始知识文档（txt/pdf）
├── chroma_db/              # 向量数据库文件
└── README.md
```

---

## 🔬 技术深度

### RAG 核心优化

- **MMR 检索**：使用最大边际相关性算法，在相关性与多样性间取得平衡（λ=0.6）
- **中文优化**：text2vec-base-chinese 专门针对中文语义训练，检索精度优于多语言通用模型
- **安全设计**：System Prompt 约束模型只能基于知识库回答，有效防止幻觉
- **来源追溯**：每条回答都标注参考来源，可验证可追溯

### 面试可讲的技术细节

<details>
<summary>📚 点击展开：我在这项目中掌握的知识点</summary>

1. **Embedding 原理**：Transformer编码 → 池化 → 固定维度向量，对比学习训练
2. **向量检索**：余弦相似度 vs 欧氏距离，MMR算法平衡相关性和多样性
3. **Chunking 策略**：chunk_size 和 overlap 的权衡，语义边界切分
4. **Prompt Engineering**：System Prompt设计，防止幻觉，近因效应
5. **对话记忆**：窗口缓冲 vs 摘要记忆 vs 向量记忆，各自优劣
6. **LLM API**：OpenAI兼容协议，temperature控制，错误处理
7. **安全实践**：环境变量管理API Key，.gitignore 防护

</details>

---

## 🎯 未来规划

- [ ] 支持多轮对话上下文理解
- [ ] 添加联网搜索兜底（知识库没有的自动搜索）
- [ ] 接入语音输入输出（Whisper + TTS）
- [ ] 支持学生上传自己的课程表/笔记，个性化问答
- [ ] 部署到云端（使用 Streamlit Cloud 或 HuggingFace Spaces）

---

## 🛠 技术栈

```
Python │ LangChain │ ChromaDB │ Streamlit │ text2vec-base-chinese
DeepSeek API │ BeautifulSoup │ PyMuPDF │ Sentence-Transformers
```

---

## 👤 作者

**安徽工业大学 · 人工智能专业**

- GitHub: [@SQL827](https://github.com/SQL827)
- 项目开发周期：2026年6月
- 开发目的：AI实习求职展示项目 + 校园服务

---

## 📄 许可证

MIT License — 详见 [LICENSE](LICENSE) 文件

---

*🤖 这个项目展示了从数据采集、向量化、检索增强到LLM生成的完整RAG链路，是我AI实习求职的核心展示项目。*
