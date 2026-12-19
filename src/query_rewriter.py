"""Chuyển đổi câu hỏi/nhận định đời thường sang câu chuẩn văn phong pháp luật & tách mệnh đề."""
import json
import urllib.error
import urllib.request
from typing import Dict, List

from text_norm import split_clauses

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "gemma4:e4b"

SYSTEM_PROMPT = """Bạn là chuyên gia chuẩn hóa ngôn ngữ pháp luật Việt Nam.
Nhiệm vụ của bạn:
1. Tách câu đầu vào thành các mệnh đề độc lập (nếu câu có nhiều hành vi/vế nối bởi "và", "nhưng", "đồng thời", dấu phẩy...).
2. Khôi phục đầy đủ chủ ngữ bị lược bỏ ở các vế sau.
3. Chuyển đổi từ ngữ đời thường sang thuật ngữ chuẩn trong văn bản pháp luật Việt Nam để tối ưu tra cứu BM25/Vector (ví dụ: "xe máy" -> "xe mô tô, xe gắn máy"; "vượt đèn đỏ" -> "không chấp hành hiệu lệnh của đèn tín hiệu giao thông"; "bằng lái" -> "giấy phép lái xe"; "say xỉn" -> "có nồng độ cồn khi điều khiển phương tiện").
4. Tuyệt đối KHÔNG tự kết luận đúng/sai, chỉ viết lại trung thành với nội dung gốc.

Chỉ trả về JSON hợp lệ theo định dạng:
{
  "is_question": false,
  "clauses": [
    {
      "original": "đoạn gốc của vế",
      "legal_text": "câu hoàn chỉnh đủ chủ ngữ theo văn phong luật"
    }
  ]
}"""


def rewrite_and_decompose(
    query: str,
    model: str = DEFAULT_MODEL,
    timeout: int = 30,
) -> Dict:
    """Trả về {"clauses": [{"original": ..., "legal_text": ...}], "used_llm": bool}."""
    raw = query.strip()
    if not raw:
        return {"clauses": [], "used_llm": False}

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.1},
        "keep_alive": "30s",
    }

    try:
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["message"]["content"]
        parsed = json.loads(content)
        clauses: List[Dict[str, str]] = [
            {
                "original": str(c.get("original", raw)).strip(),
                "legal_text": str(c.get("legal_text", raw)).strip(),
            }
            for c in parsed.get("clauses", [])
            if str(c.get("legal_text", "")).strip()
        ]
        if clauses:
            return {"clauses": clauses, "used_llm": True}
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
        pass

    # Fallback an toàn nếu Ollama chưa chạy hoặc trả JSON lỗi
    return {
        "clauses": [{"original": c, "legal_text": c} for c in split_clauses(raw)],
        "used_llm": False,
    }