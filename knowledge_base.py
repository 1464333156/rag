"""
知识库
"""
import os
import io
import tempfile
import config_data as config
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ocr_service import AliyunOCRService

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
    _UNSTRUCTURED_EXTENSIONS = {"pdf", "docx", "pptx", "xlsx"}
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
        elif suffix in self._UNSTRUCTURED_EXTENSIONS:
            elements = self._parse_with_unstructured(file_bytes, suffix)
            total_text = "".join(e.text for e in elements).strip()
            if len(total_text) < config.ocr_min_text_length and suffix == "pdf":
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
    def __init__(self, max_chunk_size: int = 1000, chunk_overlap: int = 100):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def chunk(self, elements: List[DocumentElement], source_filename: str) -> List[Chunk]:
        chunks: List[Chunk] = []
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
                base_meta = {
                    "chunk_type": "table",
                    "page_number": elem.page_number,
                    "source": source_filename,
                }
                chunks.append(Chunk(text=markdown_text, metadata=base_meta))
                continue

            if elem.type == "Title":
                if len(text) >= 50:
                    base_meta = {
                        "chunk_type": "title",
                        "page_number": elem.page_number,
                        "source": source_filename,
                    }
                    chunks.append(Chunk(text=text, metadata=base_meta))
                else:
                    pending_title = text
                continue

            if pending_title:
                text = pending_title + "\n" + text
                pending_title = None

            if len(text) > self.max_chunk_size:
                split_texts = self._splitter.split_text(text)
                for split_part in split_texts:
                    chunks.append(Chunk(
                        text=split_part,
                        metadata={
                            "chunk_type": "text",
                            "page_number": elem.page_number,
                            "source": source_filename,
                        }
                    ))
            else:
                chunks.append(Chunk(
                    text=text,
                    metadata={
                        "chunk_type": "text",
                        "page_number": elem.page_number,
                        "source": source_filename,
                    }
                ))

        if pending_title:
            chunks.append(Chunk(
                text=pending_title,
                metadata={"chunk_type": "title", "page_number": 1, "source": source_filename},
            ))

        return chunks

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
        # 如果文件夹不存在则创建，如果存在则跳过
        os.makedirs(config.persist_directory,exist_ok=True)

        self.chroma=Chroma(          # 向量存储的示例 Chroma向量库对象
            collection_name=config.collection_name,      #数据库表名
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            persist_directory=config.persist_directory,   #数据库本地存储文件夹
        )      # 向量存储的实例，Chroma向量库对象
        self.spliter=RecursiveCharacterTextSplitter(  # 文本分割器的对象
            chunk_size=config.chunk_size,             # 分割后的文本段最大长度
            chunk_overlap=config.chunk_overlap,       # 连续文本段之间的字符重叠数量
            separators=config.separators,             # 自然段落划分的符号
            length_function=len,                      # 使用python自带的len函数做长度统计的依赖
        )      # 文本分割器的对象

    def upload_by_str(self,data:str,filename):
        """将传入的字符串，进行向量化，存入向量数据库中"""
        # 先得到出传入的字符串的md5值
        md5_hex=get_string_md5(data)
        if check_md5(md5_hex):
            return "[Repeat] 内容已存在知识库"
        if len(data) > config.max_spliter_char_number:
            knowledge_chunks:list[str]=self.spliter.split_text(data) # 类型统一，均用列表套字符串
        else:
            knowledge_chunks=[data]

        metadata={
            "source":filename,
            #2026-3-8 15:43:30
            "create_time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator":"客户",
        }

        self.chroma.add_texts(        # 内容加载到向量库中
            # iterable-> list \tuple
            knowledge_chunks,
            metadata=[metadata for _ in knowledge_chunks],

        )
        save_md5(md5_hex)
        return "[Success]内容已经成功载入向量库"

if __name__ =='__main__':
    # r1 = get_string_md5("周杰伦")
    # r2 = get_string_md5("周杰伦")
    # r3 = get_string_md5("周杰伦4")
    # # 为什么用md5  哈希算法（散列函数）能把任意长度数据，算出一串32位16进制的字符串
    # #优点： 快 简单 能做简单文件校验   ，缺点：  不能做安全加密   易于被破解，过时
    # #SHA-256  SHA-512
    #
    # print(r1)
    # print(r2)
    # print(r3)

    #save_md5("7a8941058aaf4df5147042ce104568da")
    #print(check_md5("7a8941058aaf4df5147042ce104568da"))
    service= KnowledgeBaseService()
    r=service.upload_by_str("流星","testfile")
    print(r)
