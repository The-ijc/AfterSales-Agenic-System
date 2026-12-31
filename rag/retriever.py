"""说明书高级检索：Chroma + 中文 BM25 + RRF + CrossEncoder。

运行示例：python -m rag.retriever "洗衣机过滤网怎么清洗" --mode retrieve
"""

import argparse
import re
from functools import lru_cache
from typing import Any

import jieba
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag.embedding import embed_question
from rag.vector_store import get_collection


RERANKER_MODEL = "BAAI/bge-reranker-base"
FILTER_FIELDS = {"brand_name", "category_code", "model_code", "source_id"}
_CODE_OR_CHINESE = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*|[\u4e00-\u9fff]+")


def _where(filters: dict[str, str] | None) -> dict[str, Any] | None:
    """把已入库的元数据字段变为 Chroma 原生过滤条件。"""
    if not filters:
        return None
    unknown = set(filters) - FILTER_FIELDS
    if unknown:
        raise ValueError(f"不支持的过滤字段：{', '.join(sorted(unknown))}")
    conditions = []
    for key, value in filters.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} 必须是非空字符串")
        conditions.append({key: value.strip()})
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("召回数量必须大于 0")


def dense_search(
    query: str, k: int = 20, filters: dict[str, str] | None = None
) -> list[dict]:
    """使用现有 Embedding 和 Chroma 集合做带过滤的向量检索。"""
    _check_k(k)
    if not query.strip():
        return []
    collection = get_collection()
    count = collection.count()
    if not count:
        return []
    where = _where(filters)
    if where and not collection.get(where=where, limit=1, include=[])["ids"]:
        return []
    params: dict[str, Any] = {
        "query_embeddings": [embed_question(query.strip())],
        "n_results": min(k, count),
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        params["where"] = where
    found = collection.query(**params)
    return [
        {
            "id": chunk_id,
            "text": text,
            "metadata": metadata or {},
            "scores": {"dense_distance": float(distance)},
        }
        for chunk_id, text, metadata, distance in zip(
            found["ids"][0],
            found["documents"][0],
            found["metadatas"][0],
            found["distances"][0],
        )
    ]


def _tokenize(text: str) -> list[str]:
    """jieba 切中文，保留型号和故障码等连续字母数字串。"""
    tokens = []
    for part in _CODE_OR_CHINESE.findall(text):
        if "\u4e00" <= part[0] <= "\u9fff":
            tokens.extend(word for word in jieba.lcut(part) if word.strip())
        else:
            tokens.append(part.lower())
    return tokens


@lru_cache(maxsize=4)
def _bm25_index(ids: tuple[str, ...]) -> BM25Retriever:
    """ID 随文件哈希变化，新增、更新、删除都会得到新的缓存键。"""
    collection = get_collection()
    documents = []
    for start in range(0, len(ids), 500):
        batch = collection.get(
            ids=list(ids[start:start + 500]),
            include=["documents", "metadatas"],
        )
        documents.extend(
            Document(id=chunk_id, page_content=text, metadata=metadata or {})
            for chunk_id, text, metadata in zip(
                batch["ids"], batch["documents"], batch["metadatas"]
            )
            if text
        )
    return BM25Retriever.from_documents(documents, preprocess_func=_tokenize)


def get_bm25_retriever(
    filters: dict[str, str] | None = None, k: int = 20
) -> BM25Retriever | None:
    """从当前有效 Chunk 构建/复用 BM25 索引；每次核对 Chroma ID。"""
    _check_k(k)
    where = _where(filters)
    params: dict[str, Any] = {"include": []}
    if where:
        params["where"] = where
    ids = tuple(sorted(get_collection().get(**params)["ids"]))
    if not ids:
        return None
    # 复制检索器只改本次请求的 k，不影响共享索引及并发请求。
    return _bm25_index(ids).model_copy(update={"k": k})


def bm25_search(
    query: str, k: int = 20, filters: dict[str, str] | None = None
) -> list[dict]:
    """关键词召回；零匹配分数不当成相关文档。"""
    _check_k(k)
    if not query.strip():
        return []
    retriever = get_bm25_retriever(filters, k)
    if retriever is None:
        return []
    tokens = _tokenize(query)
    if not tokens:
        return []
    scores = retriever.vectorizer.get_scores(tokens)
    score_by_id = {
        doc.id: float(score) for doc, score in zip(retriever.docs, scores)
    }
    # 极小语料中 BM25 的 IDF 可能恰好为 0；用词项命中打破同分，
    # 并剔除完全没有关键词交集的文档，不改动 BM25 的分数计算。
    hits_by_id = {
        doc.id: sum(token in frequencies for token in tokens)
        for doc, frequencies in zip(retriever.docs, retriever.vectorizer.doc_freqs)
    }
    ranked = retriever.model_copy(update={"k": len(retriever.docs)}).invoke(query)
    ranked = [doc for doc in ranked if hits_by_id[doc.id] > 0]
    ranked.sort(
        key=lambda doc: (score_by_id[doc.id], hits_by_id[doc.id]),
        reverse=True,
    )
    return [
        {
            "id": doc.id,
            "text": doc.page_content,
            "metadata": doc.metadata.copy(),
            "scores": {"bm25_score": score_by_id[doc.id]},
        }
        for doc in ranked[:k]
    ]


def hybrid_search(
    query: str,
    filters: dict[str, str] | None = None,
    dense_k: int = 20,
    bm25_k: int = 20,
    weights: tuple[float, float] = (0.5, 0.5),
    candidate_k: int = 20,
) -> list[dict]:
    """使用 LangChain EnsembleRetriever 的 RRF，按原始 Chunk ID 去重。"""
    _check_k(candidate_k)
    if len(weights) != 2 or any(weight < 0 for weight in weights) or sum(weights) == 0:
        raise ValueError("weights 需要两个非负数，且总和大于 0")
    if not query.strip():
        return []
    dense = dense_search(query, dense_k, filters)
    sparse = bm25_search(query, bm25_k, filters)
    if not dense and not sparse:
        return []

    def as_docs(results: list[dict]) -> list[Document]:
        return [
            Document(
                id=item["id"],
                page_content=item["text"],
                metadata={**item["metadata"], "chunk_id": item["id"]},
            )
            for item in results
        ]

    # 两路已完成各自检索，这里只交给 LangChain 做融合。
    ensemble = EnsembleRetriever(
        retrievers=[
            RunnableLambda(lambda _: as_docs(dense)),
            RunnableLambda(lambda _: as_docs(sparse)),
        ],
        weights=list(weights),
        id_key="chunk_id",
    )
    fused = ensemble.invoke(query)[:candidate_k]
    by_id = {item["id"]: item for item in [*dense, *sparse]}
    dense_scores = {item["id"]: item["scores"] for item in dense}
    sparse_scores = {item["id"]: item["scores"] for item in sparse}
    return [
        {
            **by_id[doc.id],
            "scores": {
                **dense_scores.get(doc.id, {}),
                **sparse_scores.get(doc.id, {}),
                "fusion_rank": rank,
            },
        }
        for rank, doc in enumerate(fused, start=1)
    ]


@lru_cache(maxsize=1)
def get_reranker(model_name: str = RERANKER_MODEL):
    """按需加载并缓存 CrossEncoder；只对融合候选执行。"""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank(
    query: str, candidates: list[dict], k: int = 5, batch_size: int = 16
) -> list[dict]:
    """批量打分后按 CrossEncoder 相关性降序返回。"""
    _check_k(k)
    _check_k(batch_size)
    if not query.strip() or not candidates:
        return []
    pairs = [(query.strip(), item["text"]) for item in candidates]
    scores = get_reranker().predict(pairs, batch_size=batch_size, show_progress_bar=False)
    ranked = [
        {**item, "scores": {**item["scores"], "rerank_score": float(score)}}
        for item, score in zip(candidates, scores)
    ]
    return sorted(ranked, key=lambda item: item["scores"]["rerank_score"], reverse=True)[:k]


def retrieve(
    query: str,
    filters: dict[str, str] | None = None,
    dense_k: int = 20,
    bm25_k: int = 20,
    weights: tuple[float, float] = (0.5, 0.5),
    candidate_k: int = 20,
    final_k: int = 5,
    batch_size: int = 16,
) -> list[dict]:
    """统一入口：过滤 → 双路召回 → RRF → CrossEncoder → Top-K。"""
    candidates = hybrid_search(query, filters, dense_k, bm25_k, weights, candidate_k)
    return rerank(query, candidates, final_k, batch_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="说明书高级检索独立测试入口")
    parser.add_argument("query", help="用户问题")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "retrieve"], default="retrieve")
    parser.add_argument("--brand-name")
    parser.add_argument("--category-code")
    parser.add_argument("--model-code")
    parser.add_argument("--source-id")
    parser.add_argument("--dense-k", type=int, default=20)
    parser.add_argument("--bm25-k", type=int, default=20)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument("--dense-weight", type=float, default=0.5)
    parser.add_argument("--bm25-weight", type=float, default=0.5)
    args = parser.parse_args()
    filters = {
        key: value for key, value in {
            "brand_name": args.brand_name,
            "category_code": args.category_code,
            "model_code": args.model_code,
            "source_id": args.source_id,
        }.items() if value is not None
    }
    if args.mode == "dense":
        results = dense_search(args.query, args.dense_k, filters)
    elif args.mode == "bm25":
        results = bm25_search(args.query, args.bm25_k, filters)
    elif args.mode == "hybrid":
        results = hybrid_search(
            args.query, filters, args.dense_k, args.bm25_k,
            (args.dense_weight, args.bm25_weight), args.candidate_k,
        )
    else:
        results = retrieve(
            args.query, filters, args.dense_k, args.bm25_k,
            (args.dense_weight, args.bm25_weight), args.candidate_k, args.final_k,
        )
    print(f"命中 {len(results)} 个 Chunk")
    for item in results:
        print(f"ID: {item['id']}  来源: {item['metadata'].get('source_id', '-')}")
        print(f"分数: {item['scores']}")
        print(f"文本: {item['text'][:200].replace(chr(10), ' ')}\n")


if __name__ == "__main__":
    main()
