import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import gradio as gr
import pandas as pd

from config import MAX_WORKERS, SENTIMENT_EMOJI
from analyzer import call_ollama_single
from utils import build_summary

# Cache tránh phân tích lại các review trùng lặp
_csv_analysis_cache: dict = {}


def load_csv_and_get_products(file):
    """
    Đọc file CSV, trả về:
    - Thông báo trạng thái (str)
    - Danh sách tên sản phẩm (gr.update) cho dropdown
    - DataFrame gốc (lưu vào gr.State)
    """
    if file is None:
        return "⚠️ Chưa chọn file.", gr.update(choices=[], value=None), None

    for encoding in ("utf-8", "utf-8-sig"):
        try:
            df = pd.read_csv(file.name, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            return f"❌ Lỗi đọc file: {e}", gr.update(choices=[], value=None), None
    else:
        return "❌ Không đọc được file (thử utf-8 và utf-8-sig đều thất bại).", gr.update(choices=[], value=None), None

    df.columns = df.columns.str.lower().str.strip()

    missing = {"review", "product"} - set(df.columns)
    if missing:
        return (
            f"❌ File CSV thiếu cột: **{', '.join(missing)}**.\n"
            "File cần có các cột: `review, rating, product, source, date`",
            gr.update(choices=[], value=None),
            None,
        )

    products = sorted(df["product"].dropna().unique().tolist())
    status = (
        f"✅ Đã tải **{len(df)} đánh giá** | "
        f"**{len(products)} sản phẩm**: {', '.join(products[:5])}"
        f"{'...' if len(products) > 5 else ''}"
    )
    return status, gr.update(choices=products, value=products[0] if products else None), df


def analyze_csv_for_product(df_state, product_name: str, progress=gr.Progress()):
    """
    Phân tích tất cả review của một sản phẩm trong DataFrame.
    Trả về: (stat_df, detail_df, summary_markdown)
    """
    empty = pd.DataFrame()

    if df_state is None:
        return empty, empty, "⚠️ Chưa có dữ liệu CSV. Vui lòng upload file trước."
    if not product_name:
        return empty, empty, "⚠️ Chưa chọn sản phẩm."

    subset = (
        df_state[df_state["product"] == product_name]
        .copy()
        .dropna(subset=["review"])
    )
    subset = subset[subset["review"].str.strip() != ""]

    if subset.empty:
        return empty, empty, f"⚠️ Không có đánh giá nào cho **{product_name}**."

    reviews = subset["review"].tolist()
    n = len(reviews)
    all_results = [None] * n
    errors = 0
    completed = 0
    lock = threading.Lock()

    def analyze_one(idx_review):
        idx, review = idx_review
        key = review.strip()
        if key in _csv_analysis_cache:
            return idx, _csv_analysis_cache[key], False
        result = call_ollama_single(review)
        if result is not None:
            _csv_analysis_cache[key] = result
            return idx, result, False
        fallback = [{"Aspect": "Trải nghiệm chung", "Sentiment": "Trung tính"}]
        return idx, fallback, True

    progress(0, desc=f"Bắt đầu phân tích {n} đánh giá với {MAX_WORKERS} luồng...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(analyze_one, (i, r)): i for i, r in enumerate(reviews)}
        for future in as_completed(futures):
            idx, result, is_error = future.result()
            all_results[idx] = result
            with lock:
                if is_error:
                    errors += 1
                completed += 1
            progress(completed / n, desc=f"Đang phân tích {completed}/{n}...")

    # ── Bảng chi tiết ────────────────────────────────
    detail_rows = []
    for idx, (review, result) in enumerate(zip(reviews, all_results)):
        aspects_str = " | ".join(
            f"{SENTIMENT_EMOJI.get(r['Sentiment'], '')} {r['Aspect']}" for r in result
        )
        overall = next(
            (r["Sentiment"] for r in result if r["Aspect"] == "Trải nghiệm chung"),
            "Trung tính",
        )
        row = {
            "STT":      idx + 1,
            "Đánh giá": review[:120] + ("..." if len(review) > 120 else ""),
            "Kết quả":  aspects_str,
            "Tổng thể": f"{SENTIMENT_EMOJI.get(overall, '')} {overall}",
        }
        if "rating" in subset.columns:
            val = subset.iloc[idx].get("rating", "")
            row["Rating"] = val if pd.notna(val) else ""
        detail_rows.append(row)

    detail_df = pd.DataFrame(detail_rows)

    # ── Bảng thống kê theo aspect ─────────────────────
    aspect_counts: dict = {}
    for result in all_results:
        for item in result:
            asp, sen = item["Aspect"], item["Sentiment"]
            if asp not in aspect_counts:
                aspect_counts[asp] = {"Tích cực": 0, "Tiêu cực": 0, "Trung tính": 0}
            aspect_counts[asp][sen] += 1

    stat_rows = []
    for asp, counts in sorted(aspect_counts.items()):
        total_mentions = sum(counts.values())
        pos, neg, neu  = counts["Tích cực"], counts["Tiêu cực"], counts["Trung tính"]
        score    = round((pos - neg) / total_mentions * 100, 1) if total_mentions else 0
        dominant = max(counts, key=counts.get)
        stat_rows.append({
            "Khía cạnh":         asp,
            "Số lượt":           total_mentions,
            "🟢 Tích cực":       pos,
            "🔴 Tiêu cực":       neg,
            "🟡 Trung tính":     neu,
            "Điểm cảm xúc (%)":  score,
            "Xu hướng":          f"{SENTIMENT_EMOJI.get(dominant, '')} {dominant}",
        })

    stat_rows.sort(
        key=lambda x: (0 if x["Khía cạnh"] == "Trải nghiệm chung" else 1, -x["Số lượt"])
    )
    stat_df = pd.DataFrame(stat_rows)

    # ── Tóm tắt ──────────────────────────────────────
    overall_counts = Counter(
        next(
            (r["Sentiment"] for r in result if r["Aspect"] == "Trải nghiệm chung"),
            "Trung tính",
        )
        for result in all_results
    )

    neg_aspects = sorted(
        [(r["Khía cạnh"], r["🔴 Tiêu cực"]) for r in stat_rows
         if r["Khía cạnh"] != "Trải nghiệm chung" and r["🔴 Tiêu cực"] > 0],
        key=lambda x: -x[1]
    )[:3]

    pos_aspects = sorted(
        [(r["Khía cạnh"], r["🟢 Tích cực"]) for r in stat_rows
         if r["Khía cạnh"] != "Trải nghiệm chung" and r["🟢 Tích cực"] > 0],
        key=lambda x: -x[1]
    )[:3]

    lines = [
        f"## 📱 Báo cáo: {product_name}",
        f"",
        f"**Tổng đánh giá phân tích**: {n - errors}/{n}"
        + (f" _(lỗi: {errors})_" if errors else ""),
        f"",
        f"### Cảm xúc tổng thể",
        f"| 🟢 Tích cực | 🔴 Tiêu cực | 🟡 Trung tính |",
        f"|:-----------:|:-----------:|:-------------:|",
        f"| **{overall_counts.get('Tích cực', 0)}** "
        f"| **{overall_counts.get('Tiêu cực', 0)}** "
        f"| **{overall_counts.get('Trung tính', 0)}** |",
    ]
    if pos_aspects:
        lines += ["", "### 💪 Điểm mạnh nổi bật"] + \
                 [f"- 🟢 **{a}**: {c} đánh giá tích cực" for a, c in pos_aspects]
    if neg_aspects:
        lines += ["", "### ⚠️ Điểm yếu cần cải thiện"] + \
                 [f"- 🔴 **{a}**: {c} đánh giá tiêu cực" for a, c in neg_aspects]
    if errors:
        lines.append(f"\n> ⚠️ {errors} đánh giá không phân tích được do lỗi kết nối.")

    return stat_df, detail_df, "\n".join(lines)