"""Gradio UIs for voice clone (simple + instruct)."""

from __future__ import annotations

import gradio as gr

from qwen3_tts_ft.serve.clone import voice_clone, voice_clone_instruct

_DEFAULT_ASR = "Dataset-Cantonese-Training/Qwen3-ASR-0.6B"
_DEFAULT_TTS = "Dataset-Cantonese-Training/Qwen3-TTS-12Hz-0.6B-Base"


def _model_choices(default: str, extras: list[str]) -> list[str]:
    seen: list[str] = []
    for path in [default, *extras]:
        if path and path not in seen:
            seen.append(path)
    return seen


def create_demo(
    asr_model: str = _DEFAULT_ASR,
    tts_model: str = _DEFAULT_TTS,
):
    with gr.Blocks(title="🎤 Qwen3 Voice Clone Server") as demo:
        gr.Markdown(
            "# 🎤 Qwen3 Voice Clone Web Server\n"
            "**Upload your voice → Type any text → Get perfect clone** (HK Cantonese supported!)"
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    label="📤 Upload Reference Voice (your voice to clone)",
                    type="filepath",
                )
                text_input = gr.Textbox(
                    label="✍️ Text to Speak in Cloned Voice",
                    placeholder="例如：昨晚我嘗試咗去做一個 vegetarian pizza...",
                    lines=3,
                )

            with gr.Column(scale=1):
                output_audio = gr.Audio(
                    label="🔊 Generated Cloned Voice",
                    type="filepath",
                    interactive=False,
                )
                status = gr.Textbox(label="Status", interactive=False)

        with gr.Accordion("⚙️ Advanced Settings", open=False):
            with gr.Row():
                asr_dropdown = gr.Dropdown(
                    choices=_model_choices(asr_model, ["Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B"]),
                    value=asr_model,
                    allow_custom_value=True,
                    label="Qwen3-ASR Model",
                )
                tts_dropdown = gr.Dropdown(
                    choices=_model_choices(
                        tts_model,
                        [
                            "Dataset-Cantonese-Training/output_hk_cantonese_lora/final_merged",
                            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                        ],
                    ),
                    value=tts_model,
                    allow_custom_value=True,
                    label="Qwen3-TTS Model (base or fine-tuned final_merged)",
                )

            language_dropdown = gr.Dropdown(
                choices=["Auto", "Chinese", "Cantonese", "English"],
                value="Auto",
                label="Language (Auto recommended)",
            )

            with gr.Row():
                temperature_slider = gr.Slider(0.1, 1.2, value=0.8, step=0.05, label="Temperature (creativity)")
                top_p_slider = gr.Slider(0.1, 1.0, value=0.95, step=0.05, label="Top-p")

            no_flash = gr.Checkbox(label="Disable Flash Attention (use if GPU is old)", value=False)

        generate_btn = gr.Button("🚀 Generate Cloned Voice", variant="primary", size="large")

        def generate_wrapper(ref_audio, text, asr, tts, lang, temp, tp, no_flash_attn):
            if lang == "Auto":
                lang = None
            elif lang == "Cantonese":
                lang = "chinese"
            return voice_clone(
                reference_audio_path=ref_audio,
                generate_text=text,
                qwen3_asr_model=asr,
                qwen3_tts_model=tts,
                language=lang,
                temperature=temp,
                top_p=tp,
                no_flash_attn=no_flash_attn,
            )

        generate_btn.click(
            fn=generate_wrapper,
            inputs=[audio_input, text_input, asr_dropdown, tts_dropdown, language_dropdown,
                    temperature_slider, top_p_slider, no_flash],
            outputs=[output_audio, status],
        )

        gr.Markdown(
            "### 💡 Tips\n"
            "- First generation loads models (10–30 seconds)\n"
            "- Cantonese voice works perfectly (auto-mapped to 'chinese')\n"
            "- Best with 5–30 second clear reference audio"
        )

    return demo


def create_demo_adv(
    asr_model: str = _DEFAULT_ASR,
    tts_model: str = _DEFAULT_TTS,
):
    with gr.Blocks(title="🎤 Qwen3 Voice Clone Server - HK Cantonese（獨立 instruct）") as demo:
        gr.Markdown("# 🎤 Qwen3 Voice Clone Web Server\n**香港廣東話專用版**｜**已使用獨立 instruct 參數**")

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(label="📤 上傳參考聲音（要Clone嘅聲音）", type="filepath")

            with gr.Column(scale=2):
                instruction_input = gr.Textbox(
                    label="🎯 Style Instruction（每行一句語調指令）",
                    placeholder="每行輸入一句語調指令，例如：\n用熱情專業香港客服語調，語速正常，帶微笑\n用急切擔心嘅語氣，語速稍快",
                    lines=18,
                    max_lines=20,
                )
                text_input = gr.Textbox(
                    label="✍️ Dialog Text（每行對應講嘅文字）",
                    placeholder="每行輸入對應的對話文字（行數必須同左邊一樣）",
                    lines=18,
                    max_lines=20,
                )

            with gr.Column(scale=1):
                output_audio = gr.Audio(label="🔊 生成後嘅完整克隆語音（已合併）", type="filepath", interactive=False)
                status = gr.Textbox(label="Status", interactive=False)

        with gr.Accordion("⚙️ Advanced Settings", open=False):
            with gr.Row():
                asr_dropdown = gr.Dropdown(
                    choices=_model_choices(asr_model, ["Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B"]),
                    value=asr_model,
                    allow_custom_value=True,
                    label="Qwen3-ASR Model",
                )
                tts_dropdown = gr.Dropdown(
                    choices=_model_choices(
                        tts_model,
                        [
                            "Dataset-Cantonese-Training/output_hk_cantonese_lora/final_merged",
                            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                        ],
                    ),
                    value=tts_model,
                    allow_custom_value=True,
                    label="Qwen3-TTS Model",
                )

            language_dropdown = gr.Dropdown(
                choices=["Auto", "Chinese", "Cantonese", "English"],
                value="Auto",
                label="Language（粵語請選Auto或Cantonese）",
            )

            with gr.Row():
                temperature_slider = gr.Slider(0.1, 1.2, value=0.75, step=0.05, label="Temperature（0.7左右最自然）")
                top_p_slider = gr.Slider(0.1, 1.0, value=0.95, step=0.05, label="Top-p")

            no_flash = gr.Checkbox(label="Disable Flash Attention", value=False)

        generate_btn = gr.Button("🚀 生成完整香港粵語對話（自動合併）", variant="primary", size="large")

        def generate_wrapper(ref_audio, inst_text, txt_text, asr, tts, lang, temp, tp, no_flash_attn):
            if lang == "Auto":
                lang = None
            elif lang == "Cantonese":
                lang = "chinese"
            return voice_clone_instruct(
                reference_audio_path=ref_audio,
                instructions=inst_text,
                texts=txt_text,
                qwen3_asr_model=asr,
                qwen3_tts_model=tts,
                language=lang,
                temperature=temp,
                top_p=tp,
                no_flash_attn=no_flash_attn,
            )

        generate_btn.click(
            fn=generate_wrapper,
            inputs=[audio_input, instruction_input, text_input, asr_dropdown, tts_dropdown,
                    language_dropdown, temperature_slider, top_p_slider, no_flash],
            outputs=[output_audio, status],
        )

        gr.Markdown(
            "### 💡 使用提示\n"
            "• Instruction 會作為獨立 instruct 參數（不會被讀出來）\n"
            "• 上傳 reference audio → 按生成 → 一次出完整對話WAV"
        )

    return demo


def launch_demo(
    mode: str = "app",
    host: str = "0.0.0.0",
    port: int = 7860,
    asr_model: str = _DEFAULT_ASR,
    tts_model: str = _DEFAULT_TTS,
) -> None:
    print("🌐 Starting Qwen3 Voice Clone Web Server...")
    factory = create_demo_adv if mode in ("app_adv", "adv") else create_demo
    demo = factory(asr_model=asr_model, tts_model=tts_model)
    demo.launch(
        server_name=host,
        server_port=port,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
    )
