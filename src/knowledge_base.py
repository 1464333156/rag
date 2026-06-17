"""
知识库
"""
import os
import io
import tempfile
import time
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from src import config
from src.vector_stores import VectorStoreService
from src.ocr_service import AliyunOCRService

def check_md5(md5_str:str):
    """检查传入的MD5字符串是否已经被处理过了
            return False未处理，True已处理
    """
    if not os.path.exists(config.md5_path):
        # if 进入表示文件不存在，表示没有处理过这个MD5
        open(config.md5_path,'w',encoding='utf-8').close()
        return False
    else:
        for line in open(config.md5_path,'r',encoding='utf-8').readlines():
            line=line.strip()   # 处理字符串前后的空格和回车
            if line == md5_str:
                return True     # 已处理过
        return False

def save_md5(md5_str:str):
    """将传入的md5字符串，记录到文件内保存"""
    with open(config.md5_path,'a',encoding="utf-8")as f:
        f.write(md5_str + '\n')

def get_string_md5(input_data, encoding='utf-8'):
    """将传入的字符串或bytes转换为md5字符串"""
    if isinstance(input_data, bytes):
        str_bytes = input_data
    else:
        str_bytes = input_data.encode(encoding=encoding)

    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    return md5_obj.hexdigest()


@dataclass
class DocumentElement:
    type: str
    text: str
    page_number: int = 1
    metadata: dict = field(default_factory=dict)


class DocumentParser(object):
    _IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}
    _UNSTRUCTURED_EXTENSIONS = {"pdf"}
    _NATIVE_OFFICE_EXTENSIONS = {"docx", "pptx", "xlsx"}
    _PLAIN_TEXT_EXTENSIONS = {"md", "txt"}

    def __init__(self):
        self._ocr_service: Optional[AliyunOCRService] = None

    @property
    def ocr_service(self) -> AliyunOCRService:
        if self._ocr_service is None:
            self._ocr_service = AliyunOCRService(
                access_key_id=config.alibabacloud_access_key_id,
                access_key_secret=config.alibabacloud_access_key_secret,
            )
        return self._ocr_service

    def parse(self, file_bytes: bytes, filename: str) -> List[DocumentElement]:
        if not file_bytes:
            return []

        suffix = self._get_extension(filename)

        if suffix in self._PLAIN_TEXT_EXTENSIONS:
            return self._parse_plain_text(file_bytes)
        elif suffix in self._NATIVE_OFFICE_EXTENSIONS:
            return self._parse_office_native(file_bytes, suffix)
        elif suffix in self._UNSTRUCTURED_EXTENSIONS:
            elements = self._parse_with_unstructured(file_bytes, suffix)
            total_text = "".join(e.text for e in elements).strip()
            if len(total_text) < config.ocr_min_text_length:
                return self._parse_scanned_pdf_fallback(file_bytes)
            return elements
        elif suffix in self._IMAGE_EXTENSIONS:
            return self._parse_image_ocr(file_bytes)
        else:
            return self._parse_plain_text(file_bytes)

    def _get_extension(self, filename: str) -> str:
        return filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"

    def _parse_plain_text(self, file_bytes: bytes) -> List[DocumentElement]:
        text = file_bytes.decode("utf-8", errors="replace")
        text = text.replace("\x00", "")
        if not text.strip():
            return []
        return [DocumentElement(type="text", text=text)]

    def _parse_office_native(self, file_bytes: bytes, suffix: str) -> List[DocumentElement]:
        if suffix == "docx":
            return self._parse_docx(file_bytes)
        elif suffix == "pptx":
            return self._parse_pptx(file_bytes)
        elif suffix == "xlsx":
            return self._parse_xlsx(file_bytes)
        return []

    def _parse_docx(self, file_bytes: bytes) -> List[DocumentElement]:
        from docx import Document as DocxDocument

        elements = []
        doc = DocxDocument(io.BytesIO(file_bytes))

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            elem_type = "Title" if para.style and para.style.name and "Heading" in para.style.name else "NarrativeText"
            elements.append(DocumentElement(
                type=elem_type,
                text=text,
                page_number=1,
            ))

        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                rows.append("\t".join(cells))

            if rows:
                table_text = "\n".join(rows)
                # Build simple HTML for Markdown conversion downstream
                html_parts = ["<table>"]
                if rows:
                    html_parts.append("<thead><tr>" + "".join(f"<th>{c}</th>" for c in rows[0].split("\t")) + "</tr></thead>")
                    html_parts.append("<tbody>")
                    for row in rows[1:]:
                        html_parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in row.split("\t")) + "</tr>")
                    html_parts.append("</tbody>")
                html_parts.append("</table>")

                elements.append(DocumentElement(
                    type="Table",
                    text=table_text,
                    page_number=1,
                    metadata={"is_table": True, "text_as_html": "".join(html_parts)},
                ))

        return elements

    def _parse_pptx(self, file_bytes: bytes) -> List[DocumentElement]:
        from pptx import Presentation

        elements = []
        prs = Presentation(io.BytesIO(file_bytes))

        for slide_num, slide in enumerate(prs.slides, 1):
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        text = para.text.strip()
                        if not text:
                            continue
                        elements.append(DocumentElement(
                            type="NarrativeText",
                            text=text,
                            page_number=slide_num,
                        ))

                if shape.has_table:
                    table = shape.table
                    rows = []
                    for row in table.rows:
                        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                        rows.append("\t".join(cells))

                    if rows:
                        table_text = "\n".join(rows)
                        html_parts = ["<table>"]
                        if rows:
                            html_parts.append("<thead><tr>" + "".join(f"<th>{c}</th>" for c in rows[0].split("\t")) + "</tr></thead>")
                            html_parts.append("<tbody>")
                            for row in rows[1:]:
                                html_parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in row.split("\t")) + "</tr>")
                            html_parts.append("</tbody>")
                        html_parts.append("</table>")

                        elements.append(DocumentElement(
                            type="Table",
                            text=table_text,
                            page_number=slide_num,
                            metadata={"is_table": True, "text_as_html": "".join(html_parts)},
                        ))

        return elements

    def _parse_xlsx(self, file_bytes: bytes) -> List[DocumentElement]:
        from openpyxl import load_workbook

        elements = []
        wb = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            filtered_rows = []
            for row in rows:
                str_cells = [str(c) if c is not None else "" for c in row]
                if any(c.strip() for c in str_cells):
                    filtered_rows.append(str_cells)

            if not filtered_rows:
                continue

            table_text = "\n".join("\t".join(r) for r in filtered_rows)
            html_parts = ["<table>"]
            if filtered_rows:
                html_parts.append("<thead><tr>" + "".join(f"<th>{c}</th>" for c in filtered_rows[0]) + "</tr></thead>")
                html_parts.append("<tbody>")
                for row in filtered_rows[1:]:
                    html_parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
                html_parts.append("</tbody>")
            html_parts.append("</table>")

            elements.append(DocumentElement(
                type="Table",
                text=table_text,
                page_number=1,
                metadata={"is_table": True, "text_as_html": "".join(html_parts), "sheet_name": sheet_name},
            ))

        wb.close()
        return elements

    def _parse_with_unstructured(self, file_bytes: bytes, suffix: str) -> List[DocumentElement]:
        from unstructured.partition.auto import partition

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            raw_elements = partition(filename=tmp_path)

            elements = []
            for e in raw_elements:
                e_dict = e.to_dict()
                info = getattr(e, "metadata", None)
                page_number = getattr(info, "page_number", 1) if info else 1

                extra_meta = {}
                if e_dict.get("type") == "Table":
                    text_as_html = getattr(info, "text_as_html", None) if info else None
                    if text_as_html:
                        extra_meta["text_as_html"] = text_as_html
                    extra_meta["is_table"] = True

                elements.append(DocumentElement(
                    type=e_dict.get("type", "NarrativeText"),
                    text=getattr(e, "text", "") or "",
                    page_number=page_number,
                    metadata=extra_meta,
                ))

            return elements

        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _parse_image_ocr(self, file_bytes: bytes) -> List[DocumentElement]:
        if len(file_bytes) > config.ocr_max_file_size_mb * 1024 * 1024:
            return []

        text = self.ocr_service.recognize(file_bytes)
        if not text.strip():
            return []
        return [DocumentElement(type="text", text=text)]

    def _parse_scanned_pdf_fallback(self, file_bytes: bytes) -> List[DocumentElement]:
        from pdf2image import convert_from_bytes

        elements = []

        try:
            images = convert_from_bytes(file_bytes, dpi=200)
        except Exception:
            return []

        for i, image in enumerate(images):
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            img_bytes = buf.getvalue()

            if len(img_bytes) > config.ocr_max_file_size_mb * 1024 * 1024:
                continue

            text = self.ocr_service.recognize(img_bytes)
            if text.strip():
                elements.append(DocumentElement(
                    type="text",
                    text=text,
                    page_number=i + 1,
                ))

        return elements


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


class SmartChunker(object):
    def __init__(self, max_chunk_size: int = 1000, chunk_overlap: int = 100,
                 parent_chunk_size: int = 2000, parent_chunk_overlap: int = 200):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.parent_chunk_size = parent_chunk_size
        self.parent_chunk_overlap = parent_chunk_overlap
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
            separators=config.separators,
            length_function=len,
        )
        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def chunk(self, elements: List[DocumentElement], source_filename: str):
        segments = self._build_segments(elements, source_filename)
        parent_chunks = self._make_parents(segments, source_filename)
        child_chunks = self._make_children(parent_chunks)
        return parent_chunks, child_chunks

    def _build_segments(self, elements: List[DocumentElement], source_filename: str):
        segments: list = []
        pending_title: Optional[str] = None

        for elem in elements:
            text = (elem.text or "").strip()
            if not text:
                continue

            if elem.type == "Table":
                if pending_title:
                    text = pending_title + "\n" + text
                    pending_title = None
                markdown_text = self._table_to_markdown(elem)
                segments.append((markdown_text, {
                    "chunk_type": "table",
                    "page_number": elem.page_number,
                    "source": source_filename,
                }))
                continue

            if elem.type == "Title":
                if len(text) >= 50:
                    segments.append((text, {
                        "chunk_type": "title",
                        "page_number": elem.page_number,
                        "source": source_filename,
                    }))
                else:
                    pending_title = text
                continue

            if pending_title:
                text = pending_title + "\n" + text
                pending_title = None

            segments.append((text, {
                "chunk_type": "text",
                "page_number": elem.page_number,
                "source": source_filename,
            }))

        if pending_title:
            segments.append((pending_title, {
                "chunk_type": "title",
                "page_number": 1,
                "source": source_filename,
            }))

        return segments

    def _make_parents(self, segments, source_filename):
        parent_chunks = []
        for idx, (seg_text, seg_meta) in enumerate(segments):
            parent_id = f"parent_{idx}"
            base_meta = {"chunk_type": "parent", "source": source_filename, "parent_id": parent_id}
            if "page_number" in seg_meta:
                base_meta["page_number"] = seg_meta["page_number"]
            if len(seg_text) > self.parent_chunk_size:
                parts = self._parent_splitter.split_text(seg_text)
                for part_idx, part in enumerate(parts):
                    meta = dict(base_meta)
                    meta["parent_id"] = f"{parent_id}_{part_idx}" if len(parts) > 1 else parent_id
                    parent_chunks.append(Chunk(text=part, metadata=meta))
            else:
                parent_chunks.append(Chunk(text=seg_text, metadata=base_meta))
        return parent_chunks

    def _make_children(self, parent_chunks):
        child_chunks = []
        for parent in parent_chunks:
            parent_id = parent.metadata["parent_id"]
            child_meta = {
                "chunk_type": "text",
                "source": parent.metadata["source"],
                "parent_id": parent_id,
            }
            if "page_number" in parent.metadata:
                child_meta["page_number"] = parent.metadata["page_number"]
            if len(parent.text) > self.max_chunk_size:
                parts = self._child_splitter.split_text(parent.text)
                for part in parts:
                    child_chunks.append(Chunk(text=part, metadata=dict(child_meta)))
            else:
                child_chunks.append(Chunk(text=parent.text, metadata=dict(child_meta)))
        return child_chunks

    def _table_to_markdown(self, elem: DocumentElement) -> str:
        import pandas as pd
        import io as _io

        html = elem.metadata.get("text_as_html")
        if html:
            try:
                dfs = pd.read_html(_io.StringIO(html))
                if dfs:
                    return dfs[0].to_markdown(index=False)
            except Exception:
                pass

        return elem.text


class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config.persist_directory, exist_ok=True)

        self.embedding_function = DashScopeEmbeddings(
            model=config.embedding_model_name,
            dashscope_api_key=config.dashscope_api_key,
        )
        self.vector_service = VectorStoreService(self.embedding_function)
        self.parent_chroma = Chroma(
            collection_name=config.collection_name + "_parent",
            embedding_function=self.embedding_function,
            persist_directory=config.persist_directory,
        )
        self.parser = DocumentParser()
        self.chunker = SmartChunker(
            max_chunk_size=config.max_spliter_char_number,
            chunk_overlap=config.chunk_overlap,
            parent_chunk_size=config.parent_chunk_size,
            parent_chunk_overlap=config.parent_chunk_overlap,
        )

    @property
    def chroma(self):
        """Backward-compatible access to the child Chroma vector store."""
        return self.vector_service.vector_store

    @staticmethod
    def _batch_add_texts(chroma, texts: list, metadatas: list, batch_size: int = 10):
        """分批调用 add_texts，兼容 DashScope 单次最多 10 条的限制。"""
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size]
            chroma.add_texts(batch_texts, metadatas=batch_metadatas)

    def upload_by_file(self, file_bytes: bytes, filename: str) -> str:
        if not file_bytes:
            return "[Error] 文件内容为空"

        t0 = time.perf_counter()

        md5_hex = get_string_md5(file_bytes)
        if check_md5(md5_hex):
            return "[Repeat] 内容已存在知识库"

        t1 = time.perf_counter()
        elements = self.parser.parse(file_bytes, filename)
        if not elements:
            return "[Error] 无法从文件中提取内容"
        logger.bind(stage="parse").debug(
            f"file={filename}  elements={len(elements)}  "
            f"t={time.perf_counter() - t1:.3f}s"
        )

        t2 = time.perf_counter()
        parent_chunks, child_chunks = self.chunker.chunk(elements, source_filename=filename)
        if not child_chunks:
            return "[Error] 未能从文件生成内容块"
        logger.bind(stage="chunk").debug(
            f"file={filename}  parents={len(parent_chunks)}  "
            f"children={len(child_chunks)}  t={time.perf_counter() - t2:.3f}s"
        )

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 存储父块到 parent_chroma
        if parent_chunks:
            parent_texts = [c.text for c in parent_chunks]
            parent_metadatas = []
            for c in parent_chunks:
                meta = dict(c.metadata)
                meta["create_time"] = now_str
                meta["operator"] = "客户"
                parent_metadatas.append(meta)
            self._batch_add_texts(self.parent_chroma, parent_texts, parent_metadatas)

        # 存储子块到 chroma
        child_texts = [c.text for c in child_chunks]
        child_metadatas = []
        for c in child_chunks:
            meta = dict(c.metadata)
            meta["create_time"] = now_str
            meta["operator"] = "客户"
            child_metadatas.append(meta)

        t3 = time.perf_counter()
        self.vector_service.add_texts(child_texts, child_metadatas)
        logger.bind(stage="embed").debug(
            f"file={filename}  child_texts={len(child_texts)}  "
            f"parent_texts={len(parent_texts) if parent_chunks else 0}  "
            f"t={time.perf_counter() - t3:.3f}s"
        )

        save_md5(md5_hex)

        total_t = time.perf_counter() - t0
        logger.bind(stage="upload_total").info(
            f"file={filename}  chunks={len(child_texts)}  "
            f"size_kb={len(file_bytes) / 1024:.1f}  t={total_t:.3f}s"
        )
        return "[Success] 内容已经成功载入向量库"


if __name__ == '__main__':
    service = KnowledgeBaseService()
    r = service.upload_by_file("流星划过夜空".encode("utf-8"), "testfile.txt")
    print(r)
