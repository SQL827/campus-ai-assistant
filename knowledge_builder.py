"""
====================================================
知识库构建器 — 面试核心知识点全在这里
====================================================

这个模块完成 RAG 的第一步到第三步：
  第一步：加载文档（Document Loading）
  第二步：文本切分（Text Chunking）
  第三步：向量嵌入（Embedding）
  第四步：存入向量数据库（Vector Store）

每个函数都标注了面试中可能被问到的知识点。
"""

import os
import glob
from dotenv import load_dotenv

load_dotenv()  # 加载 .env 文件里的环境变量



# ================================================================
# 📚 面试知识点1：什么是 Embedding（向量嵌入）？
# ================================================================
#
# Embedding 就是把一段文字变成一个高维向量（比如768维的浮点数数组）。
# 这个向量的神奇之处在于：语义相近的文字，其向量在空间中距离也近。
#
# 例如：
#   "食堂在哪里"   → [0.12, -0.34, 0.56, ...]
#   "餐厅怎么走"   → [0.11, -0.32, 0.54, ...]  ← 两个向量很接近！
#   "如何选课"     → [-0.45, 0.78, -0.23, ...] ← 这个就离得很远
#
# 面试高频问题：
#   Q: Embedding 模型有哪些？你怎么选的？
#   A: 常见的分两类——
#      ① 云端API：OpenAI text-embedding-3、Cohere Embed 等（效果好但花钱）
#      ② 本地开源：sentence-transformers、BGE、M3E 等（免费但需要GPU/CPU）
#      我选的是 sentence-transformers 的 paraphrase-multilingual-MiniLM-L12-v2，
#      它是一个支持中文的轻量模型，384维向量，CPU就能跑，适合个人项目。
#
#   Q: 为什么向量维度是384？维度越高越好吗？
#   A: 不是。维度越高能编码更多语义信息，但检索速度和存储开销也越大。
#      384维是权衡后的选择——对于校园知识库这个规模，完全够用。
#      生产环境中常用768维（BGE-large）或1536维（OpenAI）。
#

def load_embedding_model():
    """
    加载嵌入模型 — 优先本地模型，备选API

    【面试考点】sentence-transformers 原理
    - 底层是 Transformer 架构（跟BERT一个家族）
    - 输入一句话 → 经过多层Transformer编码 → 取最后一层隐藏状态做池化 → 输出固定维度的向量
    - 训练时使用对比学习（contrastive learning）：让相似句子的向量靠近，不同句子的拉远

    【面试考点】国内下载模型的解决方案
    - HuggingFace 在国内被墙，可以用 hf-mirror.com 镜像下载
    - 或者用 ModelScope（魔搭社区）下载国内托管的中文模型
    - 企业里一般有内部的模型仓库/镜像站
    """
    import os

    # 方案A：尝试从 HuggingFace 镜像下载本地模型（免费，离线可用）
    try:
        # 设置国内镜像，避开 GFW
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

        from langchain_community.embeddings import HuggingFaceEmbeddings

        # shibing624/text2vec-base-chinese 是专门为中文优化的嵌入模型
        # 也可以用 paraphrase-multilingual-MiniLM-L12-v2（多语言）
        model_name = "shibing624/text2vec-base-chinese"

        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print(f"✅ 本地 Embedding 模型加载完成: {model_name}")
        return embeddings

    except Exception as e:
        print(f"⚠️ 本地模型加载失败（{str(e)[:80]}...），尝试API方案...")
        # 方案B：使用 DeepSeek/OpenAI 兼容的 Embedding API（需要网络+API Key）
        try:
            from langchain_community.embeddings import OpenAIEmbeddings
            api_key = os.getenv("DEEPSEEK_API_KEY")
            base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            if api_key:
                embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    api_key=api_key,
                    base_url=base_url
                )
                print("✅ 使用 API Embedding 模型（OpenAI 兼容）")
                return embeddings
            else:
                raise RuntimeError("没有 API Key")
        except Exception as e2:
            raise RuntimeError(
                "无法加载任何 Embedding 模型。请尝试：\n"
                "1. 设置环境变量 HF_ENDPOINT=https://hf-mirror.com 使用本地模型\n"
                "2. 或者配置 DEEPSEEK_API_KEY 使用API服务\n"
                f"本地模型错误: {e}\nAPI模型错误: {e2}"
            )



# ================================================================
# 📚 面试知识点2：为什么要做文本切分（Text Chunking）？
# ================================================================
#
# 大模型的上下文窗口是有限的（虽然有100K的，但塞太多信息会稀释关键内容）。
# 最关键的是：向量检索时，如果把整本书变成一个向量，那搜到的结果太粗粒度了。
#
# 所以要把长文档切成小块。但切的策略很重要：
#
#   Chunk Size（块大小）：一块包含多少字符？
#     - 太小（<200字）：语义碎片化，可能把一句话切两半
#     - 太大（>2000字）：包含太多噪音，检索精度下降
#     - 推荐 500-1000 字：平衡语义完整性和检索精度
#
#   Chunk Overlap（重叠）：相邻两块之间重叠多少？
#     - 如果不重叠，一句话可能刚好在边界被切断
#     - 重叠100-200字可以保证语义连贯
#     - 比如：块1=[0:600], 块2=[500:1100], 块3=[1000:1600]
#
#   面试话术：
#   "我用了 RecursiveCharacterTextSplitter，它按优先级 [换行符 > 句号 > 空格 > 字符]
#    逐步切分，能最大程度保留文档的段落和句子结构。Chunk Size 设为500，Overlap 设为50，
#    这是在实验中调出来的平衡点。"
#

def load_and_split_documents(data_dir: str, embeddings=None):
    """
    第二步：加载文档 → 切成小块

    面试考点：
    1. RecursiveCharacterTextSplitter 的工作机制
    2. chunk_size 和 chunk_overlap 的权衡
    3. 不同的文档格式（txt/pdf/html）需要用不同的 Loader
    """
    from langchain_community.document_loaders import (
        TextLoader,
        PyMuPDFLoader,
        DirectoryLoader,
        UnstructuredHTMLLoader
    )
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    documents = []

    # --- 加载文本文件 ---
    txt_files = glob.glob(os.path.join(data_dir, "*.txt"))
    for f in txt_files:
        loader = TextLoader(f, encoding='utf-8')
        documents.extend(loader.load())
    print(f"📄 加载了 {len(txt_files)} 个 TXT 文件")

    # --- 加载PDF文件 ---
    pdf_files = glob.glob(os.path.join(data_dir, "*.pdf"))
    for f in pdf_files:
        loader = PyMuPDFLoader(f)
        documents.extend(loader.load())
    print(f"📄 加载了 {len(pdf_files)} 个 PDF 文件")

    # --- 如果没有文档，创建示例数据 ---
    if not documents:
        print("⚠️ 未找到文档，使用内置示例知识库")
        documents = _create_sample_documents()

    print(f"📚 总共加载了 {len(documents)} 个文档")

    # --- 文本切分 ---
    # 面试重点：解释这几个参数
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,        # 每块最多500个字符
        chunk_overlap=50,      # 相邻块重叠50个字符
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        # ↑ 切分的优先级：先按段落切，再按句号切，再按逗号...保证语义完整
        length_function=len,
        add_start_index=True,  # 记录每个块在原文档的起始位置，方便追溯
    )

    chunks = text_splitter.split_documents(documents)
    print(f"✂️ 切分完成：{len(documents)} 个文档 → {len(chunks)} 个文本块")

    return chunks



def _create_sample_documents():
    """
    如果没有真实文档，就先用示例数据构建知识库
    这样项目就能立刻跑起来展示
    """
    from langchain_core.documents import Document

    sample_knowledge = [
        # === 生活类 ===
        Document(page_content="""
        安徽工业大学有两个校区：佳山校区（本部）和秀山校区（东校区）。
        佳山校区位于马鞍山市花山区湖东中路，靠近市中心，主要是研究生和大四学生。
        秀山校区位于马鞍山市秀山新区，是主校区，大部分本科生在这里上课。
        两个校区之间有校车接送，单程约30分钟，校车免费乘坐。
        """, metadata={"source": "校园概况", "category": "生活"}),

        Document(page_content="""
        秀山校区共有5个食堂：第一食堂（靠近教学楼A区）、第二食堂（靠近宿舍区）、
        第三食堂（北区）、民族餐厅（清真）、和教职工食堂。
        第一食堂一楼的麻辣香锅和煲仔饭很受欢迎，人均15-20元。
        第二食堂二楼的牛肉面是招牌，人均8-12元。
        食堂营业时间：早餐 6:30-9:00，午餐 11:00-13:00，晚餐 16:30-19:00。
        都可以使用校园卡或支付宝付款。
        """, metadata={"source": "食堂信息", "category": "生活"}),

        Document(page_content="""
        秀山校区图书馆共6层，藏书超过200万册。开馆时间：周一至周日 7:00-22:00，
        寒暑假期间缩短为 8:00-17:00。需要刷校园卡入馆。
        图书馆提供免费WiFi（ahut-student），账号是学号，密码是身份证后6位。
        自习室在3-5层，考试周需要早起占座。可以在图书馆官网预约研讨间。
        电子资源包括：中国知网（CNKI）、万方数据、Web of Science、IEEE Xplore等。
        """, metadata={"source": "图书馆", "category": "学习"}),

        # === 学习类 ===
        Document(page_content="""
        学期选课在每学期第17-18周进行，通过教务系统选课。
        选课网址是 http://jwc.ahut.edu.cn，使用学号和密码登录。
        选课分为三轮：第一轮预选（志愿抽签）、第二轮正选（先到先得）、第三轮补选。
        公共选修课需要修满8学分才能毕业，其中至少要包含2学分艺术类课程。
        体育课每学期必修1学分，共4学分。热门体育课（游泳、羽毛球）竞争激烈，建议第一轮多报几个志愿。
        """, metadata={"source": "选课指南", "category": "学习"}),

        Document(page_content="""
        安徽工业大学实行学分制。本科生毕业需要修满约170学分，包括：
        通识必修课（约40学分）：思政课、大学英语、计算机基础、体育等
        学科基础课（约30学分）：高等数学、线性代数、概率论与数理统计
        专业必修课（约50学分）：各专业核心课程
        实践环节（约30学分）：课程设计、毕业设计、实习等
        通识选修课（8学分）：人文社科、艺术等
        挂科后有一次补考机会，补考不过需要重修，重修费为每学分100元。
        """, metadata={"source": "学分制度", "category": "学习"}),

        Document(page_content="""
        关于期末考试：考试周通常在每学期第19-20周。考试安排会在考前2周公布在教务系统。
        考试需要携带学生证或校园卡。作弊被抓会记入档案并取消学位证，千万不要尝试。
        成绩查询在教务系统或"安工大教务"微信小程序。对成绩有异议可在出成绩后
        2周内申请成绩复核。绩点（GPA）计算：优秀(>=90)=4.0，良好(80-89)=3.0，
        中等(70-79)=2.0，及格(60-69)=1.0，不及格(<60)=0。
        """, metadata={"source": "考试与成绩", "category": "学习"}),

        # === 宿舍类 ===
        Document(page_content="""
        秀山校区宿舍以4人间为主，也有少量6人间。住宿费：4人间1200元/年，6人间800元/年。
        宿舍配备空调（需要租赁，约300元/年）、独立卫生间、热水淋浴。
        每层楼有公共洗衣机（扫码支付，3-5元/次）和直饮水机。
        宿舍供电时间：周日到周四 6:00-23:00，周五周六 6:00-24:00。空调线路24小时供电。
        网络：每个宿舍有网线接口，也可以使用校园WiFi。
        宿舍报修：使用"安工大后勤"小程序在线报修。
        """, metadata={"source": "宿舍说明", "category": "生活"}),

        Document(page_content="""
        校园卡是学生在校期间最重要的证件，用于食堂消费、门禁出入、图书借阅、考试身份验证等。
        办理：新生入学时统一发放，首次办卡免费。补办：如果丢失，需要去一卡通中心补办，
        补办费20元，携带身份证或学生证。充值方式：1）食堂窗口现金充值
        2）支付宝搜索"校园一卡通"绑定充值 3）中国银行APP充值。
        挂失：发现丢失应立即在支付宝或自助机上挂失，防止被盗刷。
        校园卡每天消费限额50元，超过需要输入密码（默认密码是身份证后6位）。
        """, metadata={"source": "校园卡使用", "category": "生活"}),

        # === 奖学金类 ===
        Document(page_content="""
        安徽工业大学奖学金体系包括：
        1. 国家奖学金：8000元/年，要求专业排名前5%，全校竞争
        2. 国家励志奖学金：5000元/年，要求家庭经济困难且成绩优秀
        3. 校级一等奖学金：2000元/年，专业排名前10%
        4. 校级二等奖学金：1000元/年，专业排名前20%
        5. 校级三等奖学金：500元/年，专业排名前30%
        此外还有各种企业奖学金和校友奖学金。
        评选时间：每年9-10月进行，以学年成绩为评选依据。
        评选条件：无挂科记录，无违纪处分，体测合格。
        """, metadata={"source": "奖学金", "category": "其他"}),

        Document(page_content="""
        关于社团和学生组织：学校有超过100个学生社团，涵盖学术科技、文化艺术、
        体育健身、志愿服务等类别。每年9月开学后有"百团大战"招新活动。
        校级学生组织包括：学生会、研究生会、社团联合会、青年志愿者协会等。
        参加社团可以加综合素质学分，对评奖学金有加分作用。
        人工智能学院有AI创新实验室和机器人协会，对专业学习很有帮助。
        加入创新实验室需要经过笔试和面试，一般在每年10月招新。
        """, metadata={"source": "社团组织", "category": "其他"}),

        Document(page_content="""
        人工智能专业简介：安徽工业大学人工智能专业隶属于计算机科学与技术学院（或人工智能学院），
        是近年来新增的热门专业。核心课程包括：Python程序设计、数据结构与算法、
        机器学习、深度学习、计算机视觉、自然语言处理、数据挖掘等。
        学院有多个实验室和研究团队，研究方向包括：图像识别、知识图谱、推荐系统、
        智能机器人等。大二开始可以申请加入导师的科研项目组。
        就业方向：算法工程师、AI产品经理、数据分析师、软件开发工程师等。
        往年毕业生平均起薪约8000-12000元/月，主要去往合肥、南京、上海、杭州等地。
        """, metadata={"source": "人工智能专业", "category": "学习"}),

        # === 周边生活 ===
        Document(page_content="""
        秀山校区周边生活指南：
        交通：校门口有公交站，可乘坐3路、6路、13路等到市区。打车到市中心约15分钟，15元左右。
        最近的商场是万达广场（马鞍山店），打车约10分钟。
        购物：校内及校门外有多家超市和便利店，满足日常需求。
        快递：校内菜鸟驿站在学生活动中心一楼，取件时间9:00-20:00。
        快递地址：安徽省马鞍山市秀山新区安徽工业大学秀山校区，邮编243002。
        银行：校内有多台ATM机（中国银行、建设银行、工商银行），校门口有中国银行网点。
        医院：校医院在行政楼西侧，小病可以去看。大病建议去马鞍山市人民医院（三甲）。
        """, metadata={"source": "周边生活", "category": "生活"}),
    ]

    return sample_knowledge



# ================================================================
# 📚 面试知识点3：什么是向量数据库（Vector Database）？
# ================================================================
#
# 普通数据库存的是结构化数据（数字、字符串），用精确匹配来查询。
# 向量数据库存的是 Embedding 向量，用"相似度搜索"来查询。
#
# ChromaDB 是怎么工作的？
#   1. 把每个文本块用 Embedding 模型转成向量
#   2. 把向量 + 原文 + 元数据一起存入 ChromaDB
#   3. 用户提问时，把问题也转成向量
#   4. 在数据库中找与问题向量最相似的 K 个向量
#   5. 返回这些向量对应的原文
#
# 面试高频问题：
#   Q: 为什么不用直接用关键词搜索（Elasticsearch/Bing搜索）？
#   A: 关键词搜索只能精确匹配，用户说"吃饭的地方"搜不到"食堂"。
#      向量搜索理解语义，"吃饭的地方"、"餐厅"、"食堂"、"干饭"在向量空间里都很近。
#
#   Q: 向量检索的相似度怎么算？
#   A: 最常用的是余弦相似度（Cosine Similarity）：
#      similarity = cos(θ) = (A·B) / (|A|×|B|)
#      两个向量夹角越小（余弦越接近1），表示语义越相似。
#      另外还有欧氏距离（L2）、点积（Dot Product）等方案。
#
#   Q: ChromaDB 和 Pinecone/Weaviate/Milvus 有什么区别？
#   A: ChromaDB 是轻量级的，可以嵌入应用进程内运行，适合个人项目和小规模部署。
#      Pinecone和Milvus是生产级的，支持分布式、亿级向量检索，但部署复杂且贵。
#      我选ChromaDB是因为它够轻量，零配置就能跑，适合个人项目快速验证。
#

def build_vector_store(chunks, embeddings, persist_dir="./chroma_db"):
    """
    第三步+第四步：把文本块向量化并存入 ChromaDB

    面试考点：
    1. 向量数据库的工作原理
    2. 为什么要把向量存下来（持久化），而不是每次都重新算？
    """
    from langchain_community.vectorstores import Chroma

    print(f"🔨 正在构建向量数据库，共 {len(chunks)} 个文本块...")
    print("   这步会调用 Embedding 模型把每个文本块转成向量，可能需要几分钟...")

    # Chroma.from_documents 做的事：
    # ① 对每个 chunk，调用 embedding 模型 → 得到向量
    # ② 把 (向量, 原文, 元数据) 三元组存入 ChromaDB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,  # 存到磁盘，下次直接用
        collection_name="campus_knowledge",
    )

    # ⚠️ 如果遇到 sqlite3 版本问题，可以用下面的替代方案：
    # from chromadb.config import Settings
    # vectorstore = Chroma.from_documents(
    #     documents=chunks,
    #     embedding=embeddings,
    #     persist_directory=persist_dir,
    #     collection_name="campus_knowledge",
    #     client_settings=Settings(anonymized_telemetry=False, is_persistent=True),
    # )

    print(f"✅ 向量数据库已构建，存储在: {persist_dir}")
    print(f"   包含 {vectorstore._collection.count()} 条向量")
    return vectorstore



# ================================================================
# 📚 面试知识点4：整个构建流程串起来
# ================================================================

def main():
    """一键构建知识库"""
    print("=" * 60)
    print("🏫 校园AI百事通 — 知识库构建")
    print("=" * 60)

    # Step 1: 加载嵌入模型
    print("\n[1/3] 加载 Embedding 模型...")
    embeddings = load_embedding_model()

    # Step 2: 加载文档并切分
    print("\n[2/3] 加载并切分文档...")
    chunks = load_and_split_documents("./data/campus_docs", embeddings)

    # Step 3: 构建向量数据库
    print("\n[3/3] 构建向量数据库...")
    vectorstore = build_vector_store(chunks, embeddings)

    print("\n" + "=" * 60)
    print("✅ 知识库构建完成！现在可以运行 main.py 来提问了")
    print("=" * 60)



if __name__ == "__main__":
    main()
