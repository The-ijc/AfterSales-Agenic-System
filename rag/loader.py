import hashlib
import os
import sys

import pymupdf
from docx import Document as WordDocument
from langchain_core.documents import Document
from pydantic import BaseModel

from docx.table import Table
from docx.text.paragraph import Paragraph

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "manuals", "processed")


class PdfSpan(BaseModel):
    """一段具有相同字体属性的文字。"""

    text: str
    font: str
    font_size: float
    bbox: tuple[float, float, float, float]


class PdfTextBlock(BaseModel):
    """页面上的一个文字块。"""

    text: str
    bbox: tuple[float, float, float, float]
    spans: list[PdfSpan]


class PdfPageData(BaseModel):
    """一页 PDF 的文字版面信息和页面图片。"""

    page_number: int
    page_image: str
    blocks: list[PdfTextBlock]


class PdfLayout(BaseModel):
    """一整份 PDF 的解析结果。"""

    source: str
    file_sha256: str
    pages: list[PdfPageData]


def relative_to_project(file_path: str) -> str:
    """生成相对于项目根目录的路径，方便保存在元数据里。"""
    return os.path.relpath(file_path, PROJECT_ROOT).replace("\\", "/")


def calculate_sha256(file_path: str) -> str:
    """根据文件内容计算编号；相同文件会得到相同编号。"""
    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        while data := file.read(1024 * 1024):
            digest.update(data)

    return digest.hexdigest()


def file_metadata(file_path: str, file_type: str) -> dict[str, str]:
    """返回各类原始文件共有的来源和内容哈希。"""
    return {
        "source": os.path.basename(file_path),
        "file_type": file_type,
        "file_sha256": calculate_sha256(file_path),
    }


def extract_pdf_layout(file_path: str) -> PdfLayout:
    """
    提取 PDF 的文字块、字体和坐标；
    同时把每一页保存为 PNG，保留原始图示。
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"找不到文件：{file_path}")

    file_hash = calculate_sha256(file_path)
    page_dir = os.path.join(PROCESSED_DIR, "pages", file_hash[:16])
    layout_dir = os.path.join(PROCESSED_DIR, "layout")

    os.makedirs(page_dir, exist_ok=True)
    os.makedirs(layout_dir, exist_ok=True)

    parsed_pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            # 保存完整页面。图片、箭头和 PDF 中绘制的线条都会保留。
            image_path = os.path.join(
                page_dir,
                f"page_{page_number:03d}.png",
            )
            if not os.path.exists(image_path):
                page.get_pixmap(dpi=150).save(image_path)

            text_blocks = []
            page_data = page.get_text("dict", sort=True)

            for raw_block in page_data["blocks"]:
                # type=0 是文字块；页面图片已负责保存视觉内容。
                if raw_block.get("type") != 0:
                    continue

                line_texts = []
                spans = []

                for line in raw_block.get("lines", []):
                    raw_spans = line.get("spans", [])

                    line_text = "".join(
                        span.get("text", "") for span in raw_spans
                    ).strip()
                    if line_text:
                        line_texts.append(line_text)

                    for raw_span in raw_spans:
                        span_text = raw_span.get("text", "").strip()
                        if not span_text:
                            continue

                        spans.append(PdfSpan(
                            text=span_text,
                            font=str(raw_span.get("font", "")),
                            font_size=float(raw_span["size"]),
                            bbox=tuple(raw_span["bbox"]),
                        ))

                if line_texts:
                    text_blocks.append(PdfTextBlock(
                        text="\n".join(line_texts),
                        bbox=tuple(raw_block["bbox"]),
                        spans=spans,
                    ))

            parsed_pages.append(PdfPageData(
                page_number=page_number,
                page_image=relative_to_project(image_path),
                blocks=text_blocks,
            ))

    layout = PdfLayout(
        source=os.path.basename(file_path),
        file_sha256=file_hash,
        pages=parsed_pages,
    )

    layout_path = os.path.join(layout_dir, f"{file_hash[:16]}.json")
    with open(layout_path, "w", encoding="utf-8") as file:
        file.write(layout.model_dump_json(indent=2))

    return layout


def load_pdf(file_path: str) -> list[Document]:
    """把版面解析结果转换成后续 RAG 可使用的 Document。"""
    layout = extract_pdf_layout(file_path)
    layout_path = os.path.join(
        PROCESSED_DIR,
        "layout",
        f"{layout.file_sha256[:16]}.json",
    )

    documents = []

    for page in layout.pages:
        text = "\n\n".join(block.text for block in page.blocks).strip()
        if not text:
            continue

        documents.append(Document(
            page_content=text,
            metadata={
                "source": layout.source,
                "file_type": "pdf",
                "file_sha256": layout.file_sha256,
                "page": page.page_number,
                "page_image": page.page_image,
                "layout_json": relative_to_project(layout_path),
            },
        ))

    return documents


def load_docx(file_path: str) -> list[Document]:
    word = WordDocument(file_path)
    base_metadata = file_metadata(file_path, "docx")

    documents: list[Document] = []
    section_title = ""
    section_index = 0
    content_parts: list[str] = []

    def save_section() -> None:
        body = "\n\n".join(content_parts).strip()
        if not body:
            return

        content = f"{section_title}\n\n{body}" if section_title else body
        documents.append(Document(
            page_content=content,
            metadata={
                **base_metadata,
                "section_index": section_index,
                "section_title": section_title,
            },
        ))

    for block in word.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue

            style_name = block.style.name if block.style else ""
            is_heading = (
                style_name.startswith("Heading")
                or style_name.startswith("标题")
            )

            if is_heading:
                save_section()
                section_title = text
                section_index += 1
                content_parts = []
            else:
                content_parts.append(text)

        elif isinstance(block, Table):
            table_rows = []

            for row in block.rows:
                cells = [
                    cell.text.strip().replace("\n", "；")
                    for cell in row.cells
                ]
                table_rows.append(" | ".join(cells))

            if table_rows:
                content_parts.append("表格：\n" + "\n".join(table_rows))

    save_section()
    return documents


def load_txt(file_path: str) -> list[Document]:
    with open(file_path, "r", encoding="utf-8-sig") as file:
        text = file.read().strip()

    if not text:
        return []

    return [Document(
        page_content=text,
        metadata=file_metadata(file_path, "txt"),
    )]


def load_md(file_path: str) -> list[Document]:
    with open(file_path, "r", encoding="utf-8-sig") as file:
        text = file.read().strip()

    if not text:
        return []

    return [Document(
        page_content=text,
        metadata=file_metadata(file_path, "md"),
    )]


def load_file(file_path: str) -> list[Document]:
    """根据文件扩展名选择读取方式。"""
    extension = os.path.splitext(file_path)[1].lower()

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_txt,
        ".md": load_md,
    }

    if extension not in loaders:
        raise ValueError(f"暂不支持的文件类型：{extension}")

    return loaders[extension](file_path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("用法：python -m rag.loader <文件路径>")

    result = load_file(sys.argv[1])
    print(f"读取到 {len(result)} 个 Document")

    for document in result[:3]:
        print(document.metadata)
        print(document.page_content[:80].replace("\n", " "))
