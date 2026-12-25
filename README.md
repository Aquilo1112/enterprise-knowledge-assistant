# 企业知识库 AI 助手 | Enterprise Knowledge Base AI Assistant

基于 RAG（Retrieval-Augmented Generation）的企业内部知识库问答系统，帮助员工快速查询企业文档和政策信息，减少人工查找文档的时间，并通过检索过滤和后端拒答机制降低大语言模型的幻觉风险。

> 相关文档：[产品需求文档（PRD）](prd.md) · [RAG 检索与问答评估报告](RAG_Evaluation_Report.md)

## 1. 项目背景

在企业日常工作中，员工经常需要查询差旅报销、员工福利、内部活动规则等信息。这些信息通常分散在不同的 PDF、Word 文档中。

传统方式需要员工手动查找文档、定位相关内容，效率较低。同时，直接使用大语言模型回答企业政策问题，可能产生不准确或未经文档支持的信息。

因此，本项目开发了一个企业内部知识库 AI 助手，通过文档解析、混合检索、重排序和后端拒答机制，为员工提供基于企业文档的问答服务。

## 2. 核心功能

### 用户与权限管理
- 支持管理员和普通员工两种角色登录。
- 管理员可以上传、搜索和删除知识库文档。
- 普通员工只能使用知识库查询功能，不能管理文档。

### 多格式文档处理
- 支持 PDF 和 Word（.docx）文件上传。
- 提取 PDF 文本及 Word 段落、普通表格内容。
- 将文档切分为较小的文本片段（Chunks）。
- 使用 Embedding 模型生成向量，并存储到 ChromaDB。
- 使用 SHA-256 文件哈希识别重复文档。

### 智能知识库问答
- 支持自然语言提问。
- 使用 Vector Search 和 BM25 进行混合检索。
- 使用 Reciprocal Rank Fusion（RRF）融合不同检索结果。
- 使用 Reranker 对候选文本重新排序。
- 将筛选后的相关内容交给 LLM 生成答案。
- 展示回答对应的文档来源。

### 后端拒答机制
- 在调用 LLM 之前执行检索结果过滤。
- 当检索结果不满足设定条件时，系统直接拒答。
- 拒答时不调用 LLM，也不展示无效来源。
- 限制模型只能根据检索到的企业文档内容回答。

### AI Skills
- **企业文档总结：** 提取文档主要内容、核心规定、关键数字及注意事项。
- **企业政策精准查询：** 按照适用对象、政策内容、金额或额度、申请条件及生效日期等维度整理答案。
- **历史问答记录：** 展示当前会话中的历史问题、答案和来源。

## 3. 系统架构

```mermaid
flowchart TD
    subgraph Build["知识库构建（管理员）"]
        A["管理员上传 PDF / Word"] --> B["文档解析"]
        B --> C["文本切分 Chunking"]
        C --> D["Embedding 模型"]
        D --> E[("ChromaDB")]
    end

    subgraph Query["知识问答（员工）"]
        F["员工输入问题"] --> G["问题向量化"]
        F --> I["BM25 Search"]
        E --> H["Vector Search"]
        G --> H
        H --> J["RRF 混合检索"]
        I --> J
        J --> K["Reranker 重排序"]
        K --> L["后端距离阈值过滤"]
        L --> M{"是否通过过滤"}
        M -->|"是"| N["LLM 生成答案"]
        M -->|"否"| O["后端直接拒答"]
        N --> P["答案与文档来源展示"]
        O --> Q["展示拒答信息"]
    end
```

## 4. 技术栈

| 模块 | 使用技术 |
|---|---|
| 前端与交互 | Streamlit |
| 编程语言 | Python |
| PDF 解析 | PyMuPDF |
| Word 解析 | python-docx |
| 文本向量化 | Sentence Transformers |
| Embedding 模型 | paraphrase-multilingual-MiniLM-L12-v2 |
| 向量数据库 | ChromaDB |
| 关键词检索 | BM25、jieba |
| 混合检索 | Reciprocal Rank Fusion（RRF） |
| 重排序 | BAAI/bge-reranker-base |
| 大语言模型 | Qwen/Qwen3-8B |
| LLM API | SiliconFlow |
| 环境变量管理 | python-dotenv |

## 5. RAG 检索流程

本项目采用多阶段检索流程：

1. **Vector Search：** 根据用户问题的语义向量，从 ChromaDB 中检索 Top 20 候选文本。
2. **BM25 Search：** 根据关键词匹配检索 Top 20 候选文本。
3. **RRF Fusion：** 融合两种检索结果，生成统一候选列表。
4. **Reranker：** 使用 BAAI/bge-reranker-base 对候选文本重新排序，保留 Top 5。
5. **Backend Filtering：** 对 Reranker Top 5 中的候选片段，进一步检查其向量 L2 Distance 是否不超过设定阈值。
6. **LLM Generation：** 只有通过后端过滤的内容才会进入 LLM 上下文。
7. **Source Display：** 展示答案对应的文档来源。

**重要设计：** 系统不只依赖 Prompt 要求模型不要产生幻觉，而是在后端设置检索过滤条件。当没有符合条件的检索内容时，直接返回拒答结果（不调用 LLM，也不展示来源）。

当前代码与实验配置中的 L2 Distance 阈值为 **14.0**（由初始经验值 11.0 调整而来，调整依据见 [RAG_Evaluation_Report.md](RAG_Evaluation_Report.md)）。该值仍是当前模型与测试集下的经验参数，尚未通过大规模实验确定为最优值，不代表模型置信度，也不是通用准确率标准。

### 检索评估

- **评估报告与范围：** 详见 [RAG_Evaluation_Report.md](RAG_Evaluation_Report.md)。目前已完成 30 道测试题（26 道有答案、4 道无答案）的初步检索与拒答测试；测试集规模、Ground Truth 标注粒度（页码/文件级）以及生成质量指标（如 Faithfulness、Answer Relevance）仍有局限，评估结果不代表生产环境的整体准确率。
- **复现评估脚本：** 先在应用中登录管理员账号并上传评估所用的 4 份政策文档，确保本地 `chroma_db/` 已建立对应知识库，然后在项目根目录运行 `python evaluate_retrieval.py`。测试问题与标注定义位于 `evaluation_dataset.py`（`evaluate_retrieval.py` 评估检索结果，不替代对 Streamlit 应用最终回答与拒答表现的人工核对）。

## 6. 本地运行

### 环境要求
- Python 3.10+
- Windows / macOS / Linux
- 可用的 SiliconFlow API Key

### 安装项目依赖

```bash
pip install streamlit pymupdf chromadb python-docx python-dotenv openai sentence-transformers jieba torch rank-bm25 transformers
```

### 配置环境变量

在项目根目录创建 `.env` 文件：

```env
SILICONFLOW_API_KEY=your_api_key

EMPLOYEE_USERNAME=employee
EMPLOYEE_PASSWORD=your_employee_password

ADMIN_USERNAME=admin
ADMIN_PASSWORD=your_admin_password
```

请替换为自己的 API Key 和登录账号密码，不要将 `.env` 上传到 GitHub。

### 启动项目

```bash
streamlit run app.py
```

首次运行时，系统需要下载 Embedding 和 Reranker 模型，请确保网络连接正常。

## 7. 项目目录

GitHub 仓库包含的受版本控制文件如下：

```text
enterprise-knowledge-assistant/
├── app.py                     # Streamlit 主程序（登录权限、文档管理、混合检索问答、拒答与 AI Skills）
├── prd.md                     # 产品需求文档（PRD）
├── RAG_Evaluation_Report.md   # RAG 检索与问答评估报告
├── evaluate_retrieval.py      # 检索效果评估脚本（对比 Vector / BM25 / Hybrid / Hybrid+Reranker）
├── evaluation_dataset.py      # 评估测试问题集与 Ground Truth 标注
├── requirements.txt           # Python 依赖及版本
├── README.md                  # 项目说明文档
└── .gitignore                 # Git 忽略配置
```

以下文件或目录仅存在于本地运行环境，已加入 `.gitignore`，不会上传到 GitHub：

- `.env`：API Key 与管理员/员工登录账号配置。
- `chroma_db/`：ChromaDB 本地向量库数据（首次通过应用上传文档后生成）。
- `.venv/`、`__pycache__/`：Python 虚拟环境与缓存。
- `app_old.py`、`test_*.py`：早期版本备份与本地临时调试脚本。

## 8. 当前项目限制

- 当前支持 PDF 和 `.docx`，暂不支持 Excel。
- PDF 目前主要提取文本内容，暂不支持扫描件 OCR。
- Word 目前支持普通段落和表格，不保证提取图片及复杂嵌套对象中的文字。
- 历史问答保存在当前 Streamlit 会话中，不是跨会话持久化记录。
- 当前检索阈值（14.0）属于经验配置，且测试集规模与 Ground Truth 标注粒度有限，仍需通过更大规模、更细粒度的测试集验证。
- 当前版本主要用于项目演示和功能验证，不应直接作为生产环境中的企业政策决策系统。

## 9. 后续优化方向

- 扩充标准化 RAG 测试集（在现有 30 题初步测试集基础上扩充），细化 Chunk 级 Ground Truth，补充生成质量指标（Faithfulness、Answer Relevance）与更充分的无答案拒答测试。
- 优化 Chunking 策略和检索阈值。
- 增加 Excel 文档解析能力。
- 增加 OCR，支持扫描版 PDF。
- 优化长文档总结流程。
- 增加持久化问答历史和更完善的用户管理能力。

## 10. 项目亮点

本项目不仅实现了基于 RAG 的企业知识库问答，还关注了 AI 产品在实际企业场景中的可靠性问题：

- 结合语义检索与关键词检索，提高不同类型问题的检索覆盖能力。
- 使用 Reranker 对候选文本进行二次排序。
- 将拒答判断放在后端，而不是完全依赖 Prompt。
- 通过来源展示增强回答的可追溯性。
- 通过管理员与员工角色区分，模拟企业内部知识管理场景。

**项目关键词：** RAG、LLM、Hybrid Search、Vector Search、BM25、RRF、Reranker、ChromaDB、Hallucination Control、Streamlit。
