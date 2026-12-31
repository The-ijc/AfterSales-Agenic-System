"""说明书检索使用的本地中文 Embedding 模型。"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """加载一次模型，供文档入库和用户问题检索共同使用。"""
    load_dotenv()
    model_name = (os.getenv("EMBEDDING_MODEL") or DEFAULT_MODEL).strip()

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={
            "normalize_embeddings": True,
            "prompt": QUERY_INSTRUCTION,
        },
    )


def embed_chunks(chunks: list[Document]) -> list[list[float]]:
    """将切好的说明书块转成向量；顺序与输入的 chunks 一致。"""
    if not chunks:
        return []

    texts = [chunk.page_content for chunk in chunks]
    if any(not text.strip() for text in texts):
        raise ValueError("chunk 中不能包含空文本")

    return get_embeddings().embed_documents(texts)


def embed_question(question: str) -> list[float]:
    """将用户问题转成与文档向量同维度的向量。"""
    if not question.strip():
        raise ValueError("问题不能为空")

    return get_embeddings().embed_query(question.strip())


if __name__ == "__main__":
    import sys

    from rag.loader import load_file
    from rag.spliter import split_manual_documents

    if len(sys.argv) != 2:
        raise SystemExit("用法：python -m rag.embedding <文件路径>")

    documents = load_file(sys.argv[1])
    chunks = split_manual_documents(documents)
    if not chunks:
        raise SystemExit("文件没有可向量化的文字")

    # 入口演示只处理前两块，避免每次运行都重新计算整份说明书。
    document_vectors = embed_chunks(chunks[:2])
