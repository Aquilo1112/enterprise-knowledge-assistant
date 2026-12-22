
import chromadb
import jieba
import torch
import math

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from evaluation_dataset import test_questions, ground_truth


# ==========================================
# 1. 基础配置
# ==========================================

TOP_K = 5
RETRIEVAL_TOP_K = 20
RRF_K = 60

EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("RAG Retrieval Evaluation")
print("=" * 60)

print(f"当前设备：{DEVICE}")


# ==========================================
# 2. 初始化模型和数据库
# ==========================================

print("\n正在加载 Embedding 模型...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)

print("正在加载 Reranker 模型...")

reranker_tokenizer = AutoTokenizer.from_pretrained(
    RERANKER_MODEL_NAME
)

reranker_model = AutoModelForSequenceClassification.from_pretrained(
    RERANKER_MODEL_NAME
)

reranker_model.to(DEVICE)
reranker_model.eval()

print("正在连接 ChromaDB...")

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="enterprise_knowledge"
)

print("模型和数据库加载完成！")


# ==========================================
# 3. 获取统一知识库数据
# ==========================================

data = collection.get(
    include=["documents", "metadatas"]
)

all_ids = data["ids"]
all_documents = data["documents"]
all_metadatas = data["metadatas"]

if not all_documents:
    raise ValueError("知识库为空，请先上传并处理知识库文档。")

id_to_index = {
    chunk_id: index
    for index, chunk_id in enumerate(all_ids)
}

print(f"\n知识库 Chunk 总数：{len(all_documents)}")

# 检查测试集中的来源文件是否存在
available_sources = {
    metadata.get("source", "")
    for metadata in all_metadatas
}

expected_sources = {
    item["expected_source"]
    for item in test_questions
    if item["answerable"]
}

missing_sources = expected_sources - available_sources

if missing_sources:
    print("\n警告：以下 Ground Truth 来源文件未在知识库中找到：")

    for source in missing_sources:
        print(f"- {source}")

    print("\n请检查 ChromaDB metadata 中的 source 是否与测试集完全一致。")


# ==========================================
# 4. BM25 检索
# ==========================================

print("\n正在建立 BM25 索引...")

tokenized_documents = [
    list(jieba.cut(doc))
    for doc in all_documents
]

bm25 = BM25Okapi(tokenized_documents)


def bm25_search(query, top_k=20):

    tokenized_query = list(jieba.cut(query))

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_k]:

        if scores[index] > 0:

            results.append({
                "index": index,
                "score": float(scores[index])
            })

    return results


# ==========================================
# 5. Vector Search
# ==========================================

def vector_search(query, top_k=20):

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    raw_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, len(all_documents)),
        include=["distances"]
    )

    results = []

    for chunk_id, distance in zip(
        raw_results["ids"][0],
        raw_results["distances"][0]
    ):

        if chunk_id in id_to_index:

            results.append({
                "index": id_to_index[chunk_id],
                "score": float(distance)
            })

    return results


# ==========================================
# 6. Hybrid Search：RRF 混合检索
# ==========================================

def hybrid_search(
    vector_results,
    bm25_results,
    top_k=20,
    k=60
):

    rrf_scores = {}

    for rank, item in enumerate(
        vector_results,
        start=1
    ):

        index = item["index"]

        rrf_scores[index] = (
            rrf_scores.get(index, 0)
            + 1 / (k + rank)
        )

    for rank, item in enumerate(
        bm25_results,
        start=1
    ):

        index = item["index"]

        rrf_scores[index] = (
            rrf_scores.get(index, 0)
            + 1 / (k + rank)
        )

    ranked = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        {
            "index": index,
            "score": float(score)
        }
        for index, score in ranked[:top_k]
    ]


# ==========================================
# 7. Reranker
# ==========================================

def rerank_documents(query, hybrid_results, top_k=5):

    if not hybrid_results:
        return []

    pairs = [
        [
            query,
            all_documents[item["index"]]
        ]
        for item in hybrid_results
    ]

    inputs = reranker_tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = reranker_model(**inputs)

        scores = outputs.logits.view(-1)

    ranked_indices = torch.argsort(
        scores,
        descending=True
    ).tolist()

    return [
        {
            "index": hybrid_results[index]["index"],
            "score": float(scores[index].item())
        }
        for index in ranked_indices[:top_k]
    ]


# ==========================================
# 8. 定义评估粒度
# ==========================================

def get_target_key(source, page):

    """
    PDF：按照来源文件 + 页码评估。
    DOCX：按照来源文件评估。

    注意：
    当前 Word 文档的 page metadata 统一为 1，
    并不代表真实 Word 页码。
    """

    if source.lower().endswith(".docx"):

        return (source, None)

    return (source, int(page))


# ==========================================
# 9. Chunk 结果转换为去重后的评估结果
# ==========================================

def get_unique_results(results):

    unique_results = []
    seen = set()

    for item in results:

        index = item["index"]

        metadata = all_metadatas[index]

        source = metadata.get("source", "")

        page = int(metadata.get("page", 1))

        target_key = get_target_key(
            source,
            page
        )

        if target_key in seen:
            continue

        seen.add(target_key)

        unique_results.append({
            "source": source,
            "page": page,
            "text": all_documents[index],
            "score": item["score"]
        })

    return unique_results


# ==========================================
# 10. 计算检索评估指标
# ==========================================

def evaluate_metrics(results, relevant_items, k=5):

    results = results[:k]

    relevant_set = {
        get_target_key(
            item["source"],
            item["page"]
        )
        for item in relevant_items
    }

    hits = 0
    reciprocal_rank = 0
    dcg = 0

    relevant_ranks = []

    for rank, item in enumerate(
        results,
        start=1
    ):

        result_key = get_target_key(
            item["source"],
            item["page"]
        )

        if result_key in relevant_set:

            hits += 1
            relevant_ranks.append(rank)

            if reciprocal_rank == 0:
                reciprocal_rank = 1 / rank

            dcg += 1 / math.log2(rank + 1)

    # Recall@K
    recall = (
        hits / len(relevant_set)
        if relevant_set else 0
    )

    # Precision@K
    # 固定使用 K 作为分母
    precision = hits / k

    # nDCG@K
    ideal_hits = min(
        len(relevant_set),
        k
    )

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = (
        dcg / idcg
        if idcg > 0 else 0
    )

    return {
        "Recall@5": recall,
        "Precision@5": precision,
        "MRR": reciprocal_rank,
        "nDCG@5": ndcg,
        "Relevant Ranks": relevant_ranks
    }


# ==========================================
# 11. 初始化评估结果
# ==========================================

methods = {
    "Vector Search": [],
    "BM25": [],
    "Hybrid Search": [],
    "Hybrid + Reranker": []
}

unanswerable_results = []


# ==========================================
# 12. 运行全部 30 道测试题
# ==========================================

for question in test_questions:

    question_id = question["id"]
    query = question["question"]

    print("\n" + "=" * 70)
    print(f"问题 ID：Q{question_id:02d}")
    print(f"问题：{query}")
    print(f"是否有答案：{question['answerable']}")
    print("=" * 70)

    # ------------------------------
    # 12.1 Vector Search
    # ------------------------------

    vector_results = vector_search(
        query,
        top_k=RETRIEVAL_TOP_K
    )

    vector_top5 = get_unique_results(
        vector_results
    )[:TOP_K]

    # ------------------------------
    # 12.2 BM25
    # ------------------------------

    bm25_results = bm25_search(
        query,
        top_k=RETRIEVAL_TOP_K
    )

    bm25_top5 = get_unique_results(
        bm25_results
    )[:TOP_K]

    # ------------------------------
    # 12.3 Hybrid Search
    # ------------------------------

    hybrid_results = hybrid_search(
        vector_results,
        bm25_results,
        top_k=RETRIEVAL_TOP_K,
        k=RRF_K
    )

    hybrid_top5 = get_unique_results(
        hybrid_results
    )[:TOP_K]

    # ------------------------------
    # 12.4 Hybrid + Reranker
    # ------------------------------

    rerank_results = rerank_documents(
        query,
        hybrid_results,
        top_k=RETRIEVAL_TOP_K
    )

    rerank_top5 = get_unique_results(
        rerank_results
    )[:TOP_K]

    method_results = {
        "Vector Search": vector_top5,
        "BM25": bm25_top5,
        "Hybrid Search": hybrid_top5,
        "Hybrid + Reranker": rerank_top5
    }

    # ------------------------------
    # 12.5 有答案的问题：计算检索指标
    # ------------------------------

    if question["answerable"]:

        relevant_item = ground_truth[question_id]

        relevant_items = [relevant_item]

        print("\n【检索评估】")

        for method, results in method_results.items():

            metrics = evaluate_metrics(
                results,
                relevant_items,
                k=TOP_K
            )

            methods[method].append(metrics)

            print(f"\n{method}")

            for rank, item in enumerate(
                results,
                start=1
            ):

                print(
                    f"Rank {rank}: "
                    f"{item['source']} "
                    f"第 {item['page']} 页"
                )

            print(
                f"Recall@5: {metrics['Recall@5']:.4f}"
            )

            print(
                f"Precision@5: {metrics['Precision@5']:.4f}"
            )

            print(
                f"MRR: {metrics['MRR']:.4f}"
            )

            print(
                f"nDCG@5: {metrics['nDCG@5']:.4f}"
            )

    # ------------------------------
    # 12.6 无答案的问题：单独记录检索结果
    # ------------------------------

    else:

        print("\n【无答案问题：检索观察】")

        unanswerable_results.append({
            "id": question_id,
            "question": query,
            "results": method_results
        })

        print(
            "该问题不参与 Recall@5、Precision@5、MRR 和 nDCG@5 计算。"
        )

        print(
            "以下结果仅用于观察检索器是否找到了相似但不足以回答问题的内容。"
        )

        for method, results in method_results.items():

            print(f"\n{method} Top 3:")

            if not results:
                print("没有检索到结果。")
                continue

            for rank, item in enumerate(
                results[:3],
                start=1
            ):

                print(
                    f"Rank {rank}: "
                    f"{item['source']} "
                    f"第 {item['page']} 页"
                )

                print(
                    f"内容预览：{item['text'][:100]}"
                )


# ==========================================
# 13. 汇总有答案问题的评估结果
# ==========================================

print("\n\n")
print("=" * 70)
print("RAG Retrieval Evaluation Report")
print("=" * 70)

answerable_count = sum(
    1
    for item in test_questions
    if item["answerable"]
)

unanswerable_count = sum(
    1
    for item in test_questions
    if not item["answerable"]
)

print(f"\n测试问题总数：{len(test_questions)}")
print(f"有答案问题：{answerable_count}")
print(f"无答案问题：{unanswerable_count}")

print("\n========== 四种检索方法对比 ==========")

metric_names = [
    "Recall@5",
    "Precision@5",
    "MRR",
    "nDCG@5"
]

for method, metric_list in methods.items():

    print(f"\n【{method}】")

    if not metric_list:
        print("没有可用的评估结果。")
        continue

    for metric in metric_names:

        average = sum(
            item[metric]
            for item in metric_list
        ) / len(metric_list)

        print(
            f"{metric}: {average:.4f}"
        )


# ==========================================
# 14. 无答案问题统计
# ==========================================

print("\n\n========== 无答案问题统计 ==========")

print(
    f"无答案问题数量：{len(unanswerable_results)}"
)

print(
    "这些问题的检索结果已单独输出，"
    "需要结合实际政策内容人工检查是否存在误检。"
)

print(
    "\n注意：本脚本评估的是检索效果，"
    "不等同于 Streamlit 应用最终的拒答准确率。"
)

print("\n评估运行完成！")
