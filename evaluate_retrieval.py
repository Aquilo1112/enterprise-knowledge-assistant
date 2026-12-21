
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

from test_questions import test_questions, ground_truth


# ==============================
# 1. 初始化模型和数据库
# ==============================

print("正在加载 Embedding 模型...")

embedding_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

print("正在加载 Reranker 模型...")

reranker_name = "BAAI/bge-reranker-base"

reranker_tokenizer = AutoTokenizer.from_pretrained(
    reranker_name
)

reranker_model = AutoModelForSequenceClassification.from_pretrained(
    reranker_name
)

reranker_model.eval()

print("正在连接 ChromaDB...")

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="enterprise_knowledge"
)

print("模型和数据库加载完成！")


# ==============================
# 2. 获取统一知识库数据
# ==============================

data = collection.get(
    include=["documents", "metadatas"]
)

all_ids = data["ids"]
all_documents = data["documents"]
all_metadatas = data["metadatas"]

id_to_index = {
    chunk_id: index
    for index, chunk_id in enumerate(all_ids)
}

print(f"知识库 Chunk 总数：{len(all_documents)}")


# ==============================
# 3. BM25 检索
# ==============================

print("正在建立 BM25 索引...")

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


# ==============================
# 4. Vector Search
# ==============================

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


# ==============================
# 5. RRF 混合检索
# ==============================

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


# ==============================
# 6. Reranker
# ==============================

def rerank_documents(query, hybrid_results, top_k=5):

    pairs = [
        [
            query,
            all_documents[item["index"]]
        ]
        for item in hybrid_results
    ]

    if not pairs:
        return []

    inputs = reranker_tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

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
            "score": float(scores[index])
        }
        for index in ranked_indices[:top_k]
    ]


# ==============================
# 7. 将 Chunk 转换为页面级结果
# ==============================

def get_unique_pages(results):

    unique_results = []
    seen = set()

    for item in results:

        index = item["index"]
        metadata = all_metadatas[index]

        page_key = (
            metadata["source"],
            int(metadata["page"])
        )

        if page_key in seen:
            continue

        seen.add(page_key)

        unique_results.append({
            "source": metadata["source"],
            "page": int(metadata["page"]),
            "text": all_documents[index],
            "score": item["score"]
        })

    return unique_results


# ==============================
# 8. 计算评估指标
# ==============================


def evaluate_metrics(results, relevant_pages, k=5):

    results = results[:k]

    relevant_set = set(
        (
            item["source"],
            int(item["page"])
        )
        for item in relevant_pages
    )

    hits = 0
    reciprocal_rank = 0
    dcg = 0
    relevant_ranks = []

    for rank, item in enumerate(results, start=1):

        page_key = (
            item["source"],
            int(item["page"])
        )

        if page_key in relevant_set:

            hits += 1
            relevant_ranks.append(rank)

            if reciprocal_rank == 0:
                reciprocal_rank = 1 / rank

            dcg += 1 / math.log2(rank + 1)

    recall = (
        hits / len(relevant_set)
        if relevant_set else 0
    )

    precision = hits / k

    # 理想情况下，相关结果排在最前面
    ideal_hits = min(len(relevant_set), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = dcg / idcg if idcg > 0 else 0

    return {
        "Recall@5": recall,
        "Precision@5": precision,
        "MRR": reciprocal_rank,
        "nDCG@5": ndcg,
        "Relevant Ranks": relevant_ranks
    }

# ==============================
# 9. 运行测试
# ==============================

# 目前只评估已经人工核实 Ground Truth 的问题
verified_question_ids = [1]

methods = {
    "Vector Search": [],
    "Hybrid Search": [],
    "Hybrid + Reranker": []
}

for question in test_questions:

    if question["id"] not in verified_question_ids:
        continue

    query = question["question"]

    relevant_pages = ground_truth[question["id"]]

    print("\n" + "=" * 60)
    print(f"问题：{query}")
    print("=" * 60)

    # Vector Search
    vector_results = vector_search(query, top_k=20)

    vector_top5 = get_unique_pages(
        vector_results
    )[:5]

    # BM25
    bm25_results = bm25_search(
        query,
        top_k=20
    )

    # Hybrid
    hybrid_results = hybrid_search(
        vector_results,
        bm25_results,
        top_k=20
    )

    hybrid_top5 = get_unique_pages(
        hybrid_results
    )[:5]

    # Hybrid + Reranker
    rerank_results = rerank_documents(
        query,
        hybrid_results,
        top_k=5
    )

    rerank_top5 = get_unique_pages(
        rerank_results
    )[:5]

    # 计算指标
    method_results = {
        "Vector Search": vector_top5,
        "Hybrid Search": hybrid_top5,
        "Hybrid + Reranker": rerank_top5
    }

    for method, results in method_results.items():

        metrics = evaluate_metrics(
            results,
            relevant_pages
        )

        methods[method].append(metrics)

        print(f"\n【{method}】")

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

        print(
            f"Relevant Ranks: {metrics['Relevant Ranks']}"
        )


# ==============================
# 10. 汇总结果
# ==============================

print("\n\n========== 评估结果汇总 ==========")

for method, metric_list in methods.items():

    print(f"\n{method}")

    for metric in [
        "Recall@5",
        "Precision@5",
        "MRR",
        "nDCG@5"
    ]:

        average = sum(
            item[metric]
            for item in metric_list
        ) / len(metric_list)

        print(f"{metric}: {average:.4f}")
