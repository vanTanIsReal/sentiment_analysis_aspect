import json
import requests
import pandas as pd

from config import OLLAMA_URL, MODEL_NAME, SENTIMENT_EMOJI
from prompt import build_prompt, OLLAMA_FORMAT, OLLAMA_OPTIONS
from utils import clean_json_response, clean_and_validate, build_summary


def _call_ollama(review: str) -> list | None:
    """
    Gọi Ollama API cho một review đơn lẻ.
    Trả về list[dict] hoặc None nếu xảy ra lỗi.
    """
    payload = {
        "model":   MODEL_NAME,
        "prompt":  build_prompt(review.strip()),
        "stream":  False,
        "format":  OLLAMA_FORMAT,
        "options": OLLAMA_OPTIONS,
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        raw = resp.json().get("response", "")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = json.loads(clean_json_response(raw))
        return clean_and_validate(parsed)
    except Exception:
        return None


def analyze_sentiment(review: str):
    """
    Phân tích một câu review.
    Trả về: (df_display, json_output, summary_markdown)
    """
    review = review.strip()
    if not review:
        empty_df = pd.DataFrame(columns=["Aspect", "Sentiment"])
        return empty_df, "[]", "⚠️ Vui lòng nhập nội dung đánh giá."

    raw_result = None

    payload = {
        "model":   MODEL_NAME,
        "prompt":  build_prompt(review),
        "stream":  False,
        "format":  OLLAMA_FORMAT,
        "options": OLLAMA_OPTIONS,
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        raw_result = response.json().get("response", "")

        try:
            parsed_json = json.loads(raw_result)
        except json.JSONDecodeError:
            parsed_json = json.loads(clean_json_response(raw_result))

        validated = clean_and_validate(parsed_json)
        df = pd.DataFrame(validated) if validated else pd.DataFrame(columns=["Aspect", "Sentiment"])

        df_display = df.copy()
        df_display["Cảm xúc"] = df_display["Sentiment"].map(
            lambda s: f"{SENTIMENT_EMOJI.get(s, '')} {s}"
        )
        df_display = df_display[["Aspect", "Cảm xúc"]]

        summary      = build_summary(validated)
        json_output  = json.dumps(validated, indent=4, ensure_ascii=False)
        return df_display, json_output, summary

    except requests.exceptions.ConnectionError:
        msg = (
            "❌ **Không thể kết nối đến Ollama.**\n\n"
            f"Hãy đảm bảo Ollama đang chạy tại `{OLLAMA_URL}` "
            f"và model `{MODEL_NAME}` đã được tải về.\n\n"
            "Lệnh khởi động: `ollama run qwen2.5:7b`"
        )
        return pd.DataFrame([{"Aspect": "Lỗi kết nối", "Cảm xúc": "—"}]), "[]", msg

    except requests.exceptions.Timeout:
        msg = (
            f"⏱️ **Timeout** — Model `{MODEL_NAME}` xử lý quá 60 giây.\n\n"
            "Kiểm tra lại tài nguyên GPU/CPU hoặc thử lại sau."
        )
        return pd.DataFrame([{"Aspect": "Lỗi Timeout", "Cảm xúc": "—"}]), "[]", msg

    except requests.exceptions.HTTPError as e:
        msg = f"❌ **Lỗi HTTP {e.response.status_code}**: {e.response.text}"
        return pd.DataFrame([{"Aspect": "Lỗi HTTP", "Cảm xúc": "—"}]), "[]", msg

    except (json.JSONDecodeError, ValueError) as e:
        msg = (
            f"❌ **Lỗi parse JSON**: {str(e)}\n\n"
            f"**Raw output từ model:**\n```\n{raw_result}\n```"
        )
        return pd.DataFrame([{"Aspect": "Lỗi parse", "Cảm xúc": "—"}]), raw_result or "[]", msg

    except Exception as e:
        msg = (
            f"❌ **Lỗi không xác định**: {str(e)}\n\n"
            f"**Raw output:**\n```\n{raw_result or 'None'}\n```"
        )
        return pd.DataFrame([{"Aspect": "Lỗi hệ thống", "Cảm xúc": "—"}]), "[]", msg


# Re-export để batch_analyzer dùng
call_ollama_single = _call_ollama