import gradio as gr

from config import EXAMPLE_REVIEWS
from analyzer import analyze_sentiment
from batch_analyzer import load_csv_and_get_products, analyze_csv_for_product

CSS = """
.gradio-container { font-family: 'Segoe UI', sans-serif; }
footer { display: none !important; }
.dataframe td, .dataframe th { text-align: center !important; vertical-align: middle !important; }
"""

with gr.Blocks(css=CSS, title="ABSA — Phân Tích Cảm Xúc Điện Thoại") as demo:

    gr.Markdown(
        """
        <div style="text-align: center; margin-bottom: 20px;">

        # 📊 Phân Tích Cảm Xúc Đa Khía Cạnh (ABSA)
        ### Dành cho đánh giá điện thoại
        """
    )

    with gr.Tabs():

        # ── TAB 1: Phân tích đơn lẻ ──────────────────
        with gr.TabItem("✏️ Phân tích đơn lẻ"):
            with gr.Row():
                with gr.Column(scale=5):
                    input_text = gr.Textbox(
                        lines=5,
                        placeholder="Nhập câu đánh giá tại đây...\nVí dụ: Camera chụp đẹp nhưng pin yếu, hay nóng máy.",
                        label="📝 Nội dung đánh giá",
                    )
                    with gr.Row():
                        submit_btn = gr.Button("🔍 Phân tích", variant="primary", scale=3)
                        clear_btn  = gr.Button("🗑️ Xóa",       variant="secondary", scale=1)

                    gr.Examples(
                        examples=EXAMPLE_REVIEWS,
                        inputs=input_text,
                        label="💡 Ví dụ nhanh (click để thử)",
                        examples_per_page=5,
                    )

                with gr.Column(scale=5):
                    output_summary = gr.Markdown(label="Tóm tắt")
                    output_table   = gr.Dataframe(
                        headers=["Aspect", "Cảm xúc"],
                        label="📋 Kết quả trích xuất",
                        interactive=False,
                        wrap=True,
                    )
                    with gr.Accordion("🔧 JSON chi tiết", open=False):
                        output_json = gr.Code(
                            label="JSON chuẩn hóa",
                            language="json",
                            interactive=False,
                        )

            submit_btn.click(
                fn=analyze_sentiment,
                inputs=input_text,
                outputs=[output_table, output_json, output_summary],
            )
            input_text.submit(
                fn=analyze_sentiment,
                inputs=input_text,
                outputs=[output_table, output_json, output_summary],
            )
            clear_btn.click(
                fn=lambda: ("", None, "[]", ""),
                inputs=[],
                outputs=[input_text, output_table, output_json, output_summary],
            )

        # ── TAB 2: Phân tích theo CSV ─────────────────
        with gr.TabItem("📂 Phân tích theo file CSV"):
            gr.Markdown(
                """
                ### Hướng dẫn
                Upload file CSV có định dạng: `review, rating, product, source, date`
                Sau đó chọn sản phẩm và nhấn **Phân tích**.
                > ⚠️ Quá trình gọi Ollama cho từng đánh giá — có thể mất vài phút với file lớn.
                """
            )

            csv_df_state = gr.State(None)

            with gr.Row():
                csv_file_input = gr.File(label="📎 Upload file CSV", file_types=[".csv"], scale=4)
                csv_load_btn   = gr.Button("📥 Tải file", variant="primary", scale=1)

            csv_status = gr.Markdown("_Chưa có file nào được tải._")

            with gr.Row():
                product_dropdown = gr.Dropdown(
                    label="📱 Chọn sản phẩm",
                    choices=[],
                    value=None,
                    interactive=True,
                    scale=4,
                )
                analyze_csv_btn = gr.Button("🔍 Phân tích", variant="primary", scale=1)

            csv_summary_md = gr.Markdown()

            with gr.Tabs():
                with gr.TabItem("📊 Thống kê theo khía cạnh"):
                    csv_stat_table = gr.Dataframe(
                        label="Thống kê cảm xúc theo aspect",
                        interactive=False,
                        wrap=True,
                    )
                with gr.TabItem("📋 Chi tiết từng đánh giá"):
                    csv_detail_table = gr.Dataframe(
                        label="Chi tiết từng đánh giá",
                        interactive=False,
                        wrap=True,
                    )

            csv_load_btn.click(
                fn=load_csv_and_get_products,
                inputs=[csv_file_input],
                outputs=[csv_status, product_dropdown, csv_df_state],
            )
            csv_file_input.upload(
                fn=load_csv_and_get_products,
                inputs=[csv_file_input],
                outputs=[csv_status, product_dropdown, csv_df_state],
            )
            analyze_csv_btn.click(
                fn=analyze_csv_for_product,
                inputs=[csv_df_state, product_dropdown],
                outputs=[csv_stat_table, csv_detail_table, csv_summary_md],
            )

    gr.Markdown("---")


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
    )