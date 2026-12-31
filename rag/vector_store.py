"""使用本地 Chroma 保存和检索说明书文本块。"""

import argparse
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from rag.embedding import DEFAULT_MODEL, embed_chunks, embed_question
from rag.loader import calculate_sha256, load_file
from rag.spliter import split_manual_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "manuals" / "raw"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}

# 修改解析、切分参数或元数据结构后，提升这个版本以创建新的集合。
INDEX_VERSION = "loader1_chunk400_overlap60_v1"


def _model_name() -> str:
    load_dotenv()
    return (os.getenv("EMBEDDING_MODEL") or DEFAULT_MODEL).strip()


def _collection_name() -> str:
    signature = f"{_model_name()}|{INDEX_VERSION}"
    suffix = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
    return f"manuals_{suffix}"


@lru_cache(maxsize=1)
def get_collection():
    """连接项目目录下的持久化 Chroma 集合。"""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # 向量由 rag.embedding 生成，关闭 Chroma 默认的英文 Embedding。
    return client.get_or_create_collection(
        name=_collection_name(),
        embedding_function=None,
    )


def _source_id(file_path: str | Path) -> str:
    """用 raw 目录内的相对路径标识一份文件。"""
    try:
        return Path(file_path).resolve().relative_to(RAW_DIR.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"文件必须位于 {RAW_DIR} 内") from exc


def index_file(file_path: str | Path) -> str:
    """新增或更新单个文件；内容未变时跳过，返回处理结果。"""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"暂不支持的文件类型：{path.suffix}")

    source_id = _source_id(path)
    file_hash = calculate_sha256(str(path))
    collection = get_collection()
    existing = collection.get(
        where={"source_id": source_id},
        include=["metadatas"],
    )
    old_ids = existing["ids"]
    old_metadatas = existing["metadatas"] or []

    if old_ids and len(old_metadatas) == len(old_ids) and all(
        metadata is not None
        and metadata.get("file_sha256") == file_hash
        and metadata.get("index_version") == INDEX_VERSION
        for metadata in old_metadatas
    ):
        return "skipped"

    documents = load_file(str(path))
    chunks = split_manual_documents(documents)
    if not chunks:
        raise ValueError(f"文件没有可入库的文字：{path}")

    # 在变更数据库之前完成向量计算。更新时，新旧记录使用不同 ID。
    vectors = embed_chunks(chunks)
    source_key = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:16]
    ids = [f"{source_key}:{file_hash[:16]}:{index:06d}" for index in range(len(chunks))]
    metadatas = [
        {
            **chunk.metadata,
            "source_id": source_id,
            "file_sha256": file_hash,
            "index_version": INDEX_VERSION,
            "embedding_model": _model_name(),
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=[chunk.page_content for chunk in chunks],
        metadatas=metadatas,
    )

    # 新版写入成功后，清理同一文件先前版本的文本块。
    stale_ids = list(set(old_ids) - set(ids))
    if stale_ids:
        collection.delete(ids=stale_ids)

    return "updated" if old_ids else "added"


def index_directory(directory: str | Path = RAW_DIR) -> dict[str, int]:
    """逐个处理目录中的说明书；可重复运行。"""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"找不到说明书目录：{root}")

    counts = {"added": 0, "updated": 0, "skipped": 0}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            result = index_file(path)
            counts[result] += 1

    return counts


def search(question: str, limit: int = 3) -> list[dict]:
    """使用中文问题检索相近文本块，返回内容和来源信息。"""
    if not question.strip():
        raise ValueError("问题不能为空")
    if limit <= 0:
        raise ValueError("limit 必须大于 0")

    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    result = collection.query(
        query_embeddings=[embed_question(question.strip())],
        n_results=min(limit, count),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "id": record_id,
            "text": text,
            "metadata": metadata,
            "distance": distance,
        }
        for record_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="本地说明书向量库")
    commands = parser.add_subparsers(dest="command", required=True)

    index_command = commands.add_parser("index", help="入库一个文件或整个 raw 目录")
    index_command.add_argument("path", nargs="?", default=str(RAW_DIR))

    search_command = commands.add_parser("search", help="检索说明书")
    search_command.add_argument("question")
    search_command.add_argument("--limit", type=int, default=3)

    args = parser.parse_args()
    if args.command == "index":
        path = Path(args.path)
        if path.is_file():
            print(f"{_source_id(path)}: {index_file(path)}")
        else:
            print(index_directory(path))
    else:
        for item in search(args.question, args.limit):
            metadata = item["metadata"] or {}
            print(
                f"来源：{metadata.get('source_id')}  "
                f"页码：{metadata.get('page', '-')}  "
                f"距离：{item['distance']:.4f}"
            )
            print((item["text"] or "")[:150].replace("\n", " "))


if __name__ == "__main__":
    main()
