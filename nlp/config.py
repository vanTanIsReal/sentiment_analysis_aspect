import os

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OLLAMA_GPU_OVERHEAD"] = "0"

# ── Ollama ────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b"

# Số thread song song — tăng nếu GPU còn dư VRAM
MAX_WORKERS = 4

# ── Danh sách hợp lệ ─────────────────────────────────
VALID_ASPECTS = {
    "Thời lượng pin", "Tốc độ sạc", "Nhiệt độ", "Chơi game",
    "Tốc độ xử lý", "Kết nối", "Camera",
    "Màn hình", "Cảm ứng", "Loa/Mic", "Cầm nắm", "Ngoại hình",
    "Cập nhật phần mềm", "Lỗi hệ thống", "Nhân viên", "Bảo hành", "Giá cả",
    "Độ bền", "Bảo mật", "Giao hàng", "Trải nghiệm chung",
}

VALID_SENTIMENTS = {"Tích cực", "Tiêu cực", "Trung tính"}

SENTIMENT_EMOJI = {
    "Tích cực": "🟢",
    "Tiêu cực": "🔴",
    "Trung tính": "🟡",
}

EXAMPLE_REVIEWS = [
    "Máy mới dùng được 5 tháng mà pin xuống nhanh dữ, sạc hay bị nóng máy",
    "tốt",
    "quá tệ",
    "dùng tạm ổn",
    "Mới mua ở TGDD chiều nay, nhân viên tư vấn nhiệt tình, điện thoại cầm đầm chắc, lướt web nhanh, mượt, ko nóng",
    "Camera chụp ảnh đẹp, màn hình sắc nét nhưng pin hao quá và máy hay bị nóng khi chơi game",
    "giao hàng lâu, đóng gói cẩu thả nhưng máy chạy ổn",
    "pin tốt nhưng nhân viên tư vấn không nhiệt tình",
    "Máy 12 triệu, pin 5000mAh, chụp ảnh ổn không có gì nổi bật",
]