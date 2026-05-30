import re
from collections import Counter
from config import VALID_ASPECTS, VALID_SENTIMENTS, SENTIMENT_EMOJI


def clean_json_response(text: str) -> str:
    """Trích xuất JSON array/object từ chuỗi raw của model."""
    match = re.search(r'\[.*\]|\{.*\}', text, re.DOTALL)
    return match.group(0) if match else text


def infer_overall_sentiment(sentiments: list) -> str:
    """Suy ra cảm xúc tổng thể từ danh sách cảm xúc con."""
    if "Tiêu cực" in sentiments:
        return "Tiêu cực"
    if "Tích cực" in sentiments:
        return "Tích cực"
    return "Trung tính"


def clean_and_validate(raw_json) -> list:
    """Lọc và chuẩn hóa danh sách aspect-sentiment từ output model."""
    if isinstance(raw_json, dict):
        raw_json = [raw_json]
    if not isinstance(raw_json, list):
        return [{"Aspect": "Trải nghiệm chung", "Sentiment": "Trung tính"}]

    result = []
    seen = set()

    for item in raw_json:
        if not isinstance(item, dict):
            continue
        aspect = str(item.get("Aspect", "")).strip()
        sentiment = str(item.get("Sentiment", "")).strip()

        if aspect in VALID_ASPECTS and sentiment in VALID_SENTIMENTS:
            if aspect not in seen:
                seen.add(aspect)
                result.append({"Aspect": aspect, "Sentiment": sentiment})

    if "Trải nghiệm chung" not in seen:
        sentiments = [item["Sentiment"] for item in result]
        overall = infer_overall_sentiment(sentiments)
        result.append({"Aspect": "Trải nghiệm chung", "Sentiment": overall})

    return result


def build_summary(validated: list) -> str:
    """Tạo markdown tóm tắt từ danh sách aspect-sentiment đã validate."""
    if not validated:
        return "Không có kết quả."

    counts = Counter(item["Sentiment"] for item in validated)
    total = len(validated)

    overall = next(
        (item["Sentiment"] for item in validated if item["Aspect"] == "Trải nghiệm chung"),
        None,
    )
    overall_str = f"{SENTIMENT_EMOJI.get(overall, '')} **{overall}**" if overall else "N/A"

    lines = [
        f"### 📊 Tóm tắt phân tích",
        f"- **Tổng số khía cạnh phát hiện**: {total}",
        f"- 🟢 Tích cực: **{counts.get('Tích cực', 0)}**",
        f"- 🔴 Tiêu cực: **{counts.get('Tiêu cực', 0)}**",
        f"- 🟡 Trung tính: **{counts.get('Trung tính', 0)}**",
        f"- **Đánh giá tổng thể**: {overall_str}",
    ]
    return "\n".join(lines)