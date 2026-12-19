"""Bóc tách cấu trúc văn bản pháp luật từ data/Luat/*.docx (đã sửa regex gạch dưới)."""
import re
from pathlib import Path
from typing import Dict, List

from docx import Document

from config import CHUNK_MAX_WORDS, CHUNK_OVERLAP_WORDS, LAW_DOCX_DIR
from text_norm import normalize_text, normalize_unicode, segment_vi, tokenize_bm25

RE_CHAPTER = re.compile(r"^\s*(Chương\s+[IVXLC\d]+[^\n]*)", re.IGNORECASE)
RE_ARTICLE = re.compile(r"^\s*Điều\s+(\d+[a-zA-Z]?)\s*[\.:]\s*(.*)", re.IGNORECASE)
RE_CLAUSE = re.compile(r"^\s*(\d+)\.\s+(.*)")
RE_POINT = re.compile(r"^\s*([a-zđ])\)\s+(.*)")
# Bắt chuẩn cả 168_2024_ND-CP_m_619502.docx lẫn 91_2015_QH13_296215.docx
RE_DOC_CODE = re.compile(r"(\d{1,4})[_/](\d{4})[_/]([A-ZĐ]+(?:\d+|-[A-ZĐ]+)*)", re.IGNORECASE)


def _extract_lines_from_docx(path: Path) -> List[str]:
    doc = Document(str(path))
    lines: List[str] = []
    for p in doc.paragraphs:
        txt = normalize_unicode(p.text)
        if txt:
            lines.append(txt)
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [normalize_unicode(c.text) for c in row.cells]
            cells = [c for i, c in enumerate(cells) if c and (i == 0 or c != cells[i - 1])]
            if cells:
                lines.append(" | ".join(cells))
    return lines


def _infer_doc_meta(filename: str, lines: List[str]) -> Dict[str, str]:
    doc_id = Path(filename).stem
    m = RE_DOC_CODE.search(doc_id)
    doc_code = f"{m.group(1)}/{m.group(2)}/{m.group(3).upper()}" if m else doc_id

    title_candidates = []
    for ln in lines[:25]:
        if re.search(r"\b(LUẬT|BỘ LUẬT|NGHỊ ĐỊNH|THÔNG TƯ|PHÁP LỆNH)\b", ln):
            title_candidates.append(ln)
            if len(title_candidates) >= 2:
                break
    doc_title = " - ".join(title_candidates) if title_candidates else doc_code
    return {"doc_id": doc_id, "doc_code": doc_code, "doc_title": doc_title[:220]}


def _split_long_text(text: str, max_words: int = CHUNK_MAX_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> List[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks = []
    start = 0
    step = max(max_words - overlap, 1)
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def parse_docx_file(path: Path) -> List[Dict]:
    lines = _extract_lines_from_docx(path)
    meta = _infer_doc_meta(path.name, lines)

    chunks: List[Dict] = []
    chapter = article_num = article_title = clause_num = point_label = ""
    buffer: List[str] = []

    def flush_buffer() -> None:
        nonlocal buffer
        if not buffer:
            return
        raw_text = normalize_unicode(" ".join(buffer))
        buffer = []
        if len(raw_text.split()) < 6:
            return
        header = f"{meta['doc_code']}"
        if article_num:
            header += f" - Điều {article_num}"
            if article_title:
                header += f" ({article_title[:80]})"
        if clause_num:
            header += f", Khoản {clause_num}"
        if point_label:
            header += f", Điểm {point_label}"

        for idx, sub in enumerate(_split_long_text(raw_text)):
            full_text = f"{header}: {sub}"
            norm = normalize_text(full_text, expand_abbr=True)
            chunk_id = (
                f"{meta['doc_id']}__D{article_num or '0'}"
                f"__K{clause_num or '0'}__P{point_label or '0'}__{len(chunks)}_{idx}"
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "group_id": f"{meta['doc_id']}__D{article_num or '0'}",
                    "doc_id": meta["doc_id"],
                    "doc_code": meta["doc_code"],
                    "doc_file": path.name,
                    "doc_title": meta["doc_title"],
                    "chapter": chapter,
                    "article_num": article_num,
                    "article_title": article_title,
                    "clause_num": clause_num,
                    "point_label": point_label,
                    "raw_body": sub,
                    "text": full_text,
                    "text_norm": norm,
                    "text_seg": segment_vi(norm),
                    "bm25_tokens": tokenize_bm25(full_text),
                }
            )

    for ln in lines:
        m_ch = RE_CHAPTER.match(ln)
        if m_ch and len(ln) < 150:
            flush_buffer()
            chapter = m_ch.group(1)
            continue

        m_art = RE_ARTICLE.match(ln)
        if m_art:
            flush_buffer()
            article_num = m_art.group(1)
            article_title = m_art.group(2).strip()
            clause_num = point_label = ""
            if article_title:
                buffer.append(article_title)
            continue

        m_cl = RE_CLAUSE.match(ln)
        if m_cl and article_num:
            flush_buffer()
            clause_num = m_cl.group(1)
            point_label = ""
            buffer.append(m_cl.group(2).strip())
            continue

        m_pt = RE_POINT.match(ln)
        if m_pt and article_num:
            flush_buffer()
            point_label = m_pt.group(1)
            buffer.append(m_pt.group(2).strip())
            continue

        buffer.append(ln)

    flush_buffer()
    return chunks


def load_all_law_docx(docx_dir: Path = LAW_DOCX_DIR) -> List[Dict]:
    files = sorted(docx_dir.glob("*.docx"))
    if not files:
        raise FileNotFoundError(f"Không tìm thấy tệp .docx nào trong {docx_dir}.")
    all_chunks: List[Dict] = []
    for f in files:
        try:
            all_chunks.extend(parse_docx_file(f))
        except Exception as exc:
            print(f"[Cảnh báo] Lỗi đọc {f.name}: {exc}")
    print(f"[DOCX] Đã phân tách {len(files)} tệp luật -> {len(all_chunks)} chỉ mục Điều/Khoản/Điểm.")
    return all_chunks