from config import VALID_ASPECTS, VALID_SENTIMENTS


# JSON Schema dùng cho Structured Output của Ollama
OLLAMA_FORMAT = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "Aspect":    {"type": "string", "enum": sorted(VALID_ASPECTS)},
            "Sentiment": {"type": "string", "enum": sorted(VALID_SENTIMENTS)},
        },
        "required": ["Aspect", "Sentiment"],
        "additionalProperties": False,
    },
}

OLLAMA_OPTIONS = {
    "num_gpu":     99,
    "temperature": 0.0,
    "seed":        42,
    "top_k":       1,
    "top_p":       1.0,
}


def build_prompt(review: str) -> str:
    """Tạo few-shot prompt ABSA cho một câu review."""
    return f"""Bạn là chuyên gia phân tích cảm xúc (ABSA) cho đánh giá điện thoại tiếng Việt.
Nhiệm vụ: Đọc đánh giá, trích xuất các khía cạnh (Aspect) được đề cập và phân loại cảm xúc.

════════════════════════════════════════
DANH SÁCH ASPECT HỢP LỆ — chỉ được dùng đúng tên sau, không được sáng tạo tên mới:
════════════════════════════════════════
Thời lượng pin | Tốc độ sạc    | Nhiệt độ          | Chơi game
Tốc độ xử lý  | Kết nối       | Camera            | Trải nghiệm chung
Màn hình       | Cảm ứng       | Loa/Mic           | Cầm nắm
Ngoại hình     | Cập nhật phần mềm | Lỗi hệ thống  | Nhân viên
Bảo hành       | Giá cả        | Bảo mật           | Giao hàng | Độ bền

════════════════════════════════════════
QUY TẮC CẢM XÚC
════════════════════════════════════════
- Tích cực  : khen, hài lòng  — "nhanh", "đẹp", "mượt", "chắc", "tốt", "ok"
- Tiêu cực  : chê, phàn nàn  — "chậm", "nóng", "tệ", "lag", "lỗi", "chán"
- Trung tính: tạm, thông số kỹ thuật — "pin 5000mAh", "RAM 8GB", "ổn"

⚠ QUY TẮC PHỦ ĐỊNH — quan trọng:
   "ko nóng" / "không lag"   → aspect tương ứng = Tích cực
   "không đẹp" / "ko mượt"   → aspect tương ứng = Tiêu cực

════════════════════════════════════════
QUY TẮC TRÍCH XUẤT — đọc kỹ từng điểm
════════════════════════════════════════
[1] Chỉ trích xuất aspect được nhắc TRỰC TIẾP hoặc NGẦM ĐỊNH trong câu.
[2] TUYỆT ĐỐI KHÔNG thêm aspect cụ thể nếu nó không được nhắc đến.
[3] BẮT BUỘC LUÔN THÊM "Trải nghiệm chung".
[4] Mỗi aspect chỉ xuất hiện MỘT LẦN trong output.

════════════════════════════════════════
VÍ DỤ MẪU
════════════════════════════════════════

--- Ví dụ 1 ---
Input : "Máy sạc hay bị nóng, mới dùng 5 tháng pin đã xuống nhanh."
Output: [{{"Aspect":"Nhiệt độ","Sentiment":"Tiêu cực"}},{{"Aspect":"Tốc độ sạc","Sentiment":"Tiêu cực"}},{{"Aspect":"Thời lượng pin","Sentiment":"Tiêu cực"}},{{"Aspect":"Trải nghiệm chung","Sentiment":"Tiêu cực"}}]

--- Ví dụ 2 ---
Input : "Nhân viên nhiệt tình, máy cầm đầm chắc, lướt web mượt, ko nóng."
Output: [{{"Aspect":"Nhân viên","Sentiment":"Tích cực"}},{{"Aspect":"Cầm nắm","Sentiment":"Tích cực"}},{{"Aspect":"Tốc độ xử lý","Sentiment":"Tích cực"}},{{"Aspect":"Nhiệt độ","Sentiment":"Tích cực"}},{{"Aspect":"Trải nghiệm chung","Sentiment":"Tích cực"}}]

--- Ví dụ 3 ---
Input : "tốt"
Output: [{{"Aspect":"Trải nghiệm chung","Sentiment":"Tích cực"}}]

--- Ví dụ 4 ---
Input : "quá tệ"
Output: [{{"Aspect":"Trải nghiệm chung","Sentiment":"Tiêu cực"}}]

--- Ví dụ 5 ---
Input : "dùng tạm ổn"
Output: [{{"Aspect":"Trải nghiệm chung","Sentiment":"Trung tính"}}]

--- Ví dụ 6 ---
Input : "Máy 12 triệu, pin 5000mAh, chụp ảnh ổn không có gì nổi bật."
Output: [{{"Aspect":"Giá cả","Sentiment":"Trung tính"}},{{"Aspect":"Thời lượng pin","Sentiment":"Trung tính"}},{{"Aspect":"Camera","Sentiment":"Trung tính"}},{{"Aspect":"Trải nghiệm chung","Sentiment":"Trung tính"}}]

--- Ví dụ 7 ---
Input : "giao hàng lâu"
Output: [{{"Aspect":"Giao hàng","Sentiment":"Tiêu cực"}},{{"Aspect":"Trải nghiệm chung","Sentiment":"Tiêu cực"}}]

--- Ví dụ 8 ---
Input : "pin tốt nhưng nhân viên tư vấn không nhiệt tình"
Output: [{{"Aspect":"Thời lượng pin","Sentiment":"Tích cực"}},{{"Aspect":"Nhân viên","Sentiment":"Tiêu cực"}},{{"Aspect":"Trải nghiệm chung","Sentiment":"Tiêu cực"}}]

════════════════════════════════════════
YÊU CẦU ĐẦU RA
════════════════════════════════════════
Trả về CHỈ một mảng JSON hợp lệ.
KHÔNG giải thích. KHÔNG markdown. KHÔNG thêm field ngoài "Aspect" và "Sentiment".

Input : "{review}"
Output:"""