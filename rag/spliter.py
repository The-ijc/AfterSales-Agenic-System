from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_manual_documents(
    documents: list[Document],
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> list[Document]:
    """逐个切分 Document，保留来源、页码、章节和页面图片等元数据。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0，且小于 chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        length_function=len,
        add_start_index=True,
    )

    chunks: list[Document] = []
    for document in documents:
        if not document.page_content.strip():
            continue

        # 每次只传入一个原始 Document，避免跨 PDF 页或 Word 章节拼接。
        pieces = splitter.split_documents([document])
        for chunk_index, piece in enumerate(pieces):
            piece.metadata["chunk_index"] = chunk_index
            chunks.append(piece)

    return chunks


if __name__ == "__main__":
    import sys

    from rag.loader import load_file

    if len(sys.argv) != 2:
        raise SystemExit("用法：python -m rag.spliter <文件路径>")

    source_documents = load_file(sys.argv[1])
    result = split_manual_documents(source_documents)
    print(f"原始 Document：{len(source_documents)}，切分后 chunk：{len(result)}")

    for chunk in result[:3]:
        print(f"长度：{len(chunk.page_content)}，元数据：{chunk.metadata}")
        print(chunk.page_content[:80].replace("\n", " "))
