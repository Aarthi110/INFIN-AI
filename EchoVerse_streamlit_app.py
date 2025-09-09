"""EchoVerse Streamlit app (single-file, improved error handling)"""

import os
import io
import requests
from dotenv import load_dotenv
import streamlit as st
from huggingface_hub import InferenceClient
from gtts import gTTS

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN", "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")
HF_MODEL = os.getenv("HF_MODEL", "ibm-granite/granite-3.3-2b-instruct")  # safer default

if not HF_TOKEN:
    st.warning("⚠️ Hugging Face token (HF_TOKEN) not found in environment. HF calls may fail.")

# Initialize client
_hf_client = None
def get_hf_client():
    global _hf_client
    if _hf_client is None:
        _hf_client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()
    return _hf_client


# 🔹 Improved HF generation function
def hf_generate(prompt: str, max_new_tokens: int = 1024, temperature: float = 0.7):
    client = get_hf_client()
    try:
        resp = client.post(
            json={"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens, "temperature": temperature}},
            model=HF_MODEL,
            timeout=60
        )
        data = resp.json()
        print("DEBUG HF RESPONSE:", data)  # Shows in terminal

        # Try to extract text
        if isinstance(data, list) and len(data) > 0:
            if isinstance(data[0], dict):
                return data[0].get("generated_text", str(data))
            if isinstance(data[0], str):
                return data[0]
        elif isinstance(data, dict):
            return data.get("generated_text") or data.get("text") or str(data)

        return str(data)
    except Exception as e:
        # Backup raw request
        try:
            headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
            payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens, "temperature": temperature}}
            url = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            return f"[HF RAW RESPONSE]: {r.text}"
        except Exception as e2:
            return f"Error: {e}\nBackup Error: {e2}"


# 🔹 TTS synthesis (gTTS)
def synthesize_gtts(text: str, lang: str = "en") -> bytes:
    tts = gTTS(text=text, lang=lang)
    out_io = io.BytesIO()
    tts.write_to_fp(out_io)
    return out_io.getvalue()


# Prompt templates
BULLETS_PROMPT = (
    "Extract the essential facts and main points from the following passage as a compact bullet list. "
    "Do NOT add new facts or explanations, only restate the existing content in short bullets. "
    "Return only the bullet list.\n\nTEXT:\n"
)
REWRITE_PROMPT_TEMPLATE = (
    "You are an audiobook editor. Re-write the following passage "
    "into a {tone} tone for an engaging audio narration. Preserve the exact meaning and facts; do not invent new details. "
    "Use the bullet points below as the authoritative guide for content. Aim for expressive, natural-sounding sentences appropriate for an audiobook. "
    "Return only the rewritten passage (no extra commentary).\n\nBULLETS:\n{bullets}\n\nORIGINAL TEXT:\n{orig}\n"
)


# 🔹 Streamlit UI
st.set_page_config(page_title="EchoVerse — AI Audiobook Creator", layout="wide")
st.title("EchoVerse — AI-Powered Audiobook Creator")

with st.sidebar:
    st.header("Settings")
    hf_model_input = st.text_input("Hugging Face model", HF_MODEL)
    if hf_model_input.strip() != HF_MODEL:
        HF_MODEL = hf_model_input.strip()
        st.info(f"✅ Model updated: {HF_MODEL}")

    st.markdown("**TTS Language**")
    lang_choice = st.selectbox("Select language", ["en", "ta", "hi", "fr", "de"], index=0)

st.write("Paste text below or upload a .txt file. The app rewrites with the selected tone and generates MP3 audio using gTTS.")

col1, col2 = st.columns([1, 1])
with col1:
    uploaded = st.file_uploader("Upload .txt file (optional)", type=["txt"])
    text_in = st.text_area("Or paste your text here", height=300)
    if uploaded is not None and not text_in.strip():
        try:
            raw = uploaded.read()
            text_in = raw.decode('utf-8')
        except Exception:
            text_in = uploaded.getvalue().decode('utf-8', errors='ignore')

with col2:
    tone = st.selectbox("Tone for rewrite", ["Neutral", "Suspenseful", "Inspiring"])
    st.markdown("**Prompt-chaining options**")
    do_bullets = st.checkbox("Use bullet-extraction (recommended)", value=True)
    generate_btn = st.button("Rewrite + Generate Audio")


if generate_btn:
    if not text_in.strip():
        st.error("Please paste text or upload a .txt file first.")
    else:
        with st.spinner("Contacting Hugging Face model..."):
            try:
                bullets = ""
                if do_bullets:
                    bullets_prompt = BULLETS_PROMPT + text_in
                    bullets = hf_generate(bullets_prompt, max_new_tokens=400, temperature=0.1)

                rewrite_prompt = REWRITE_PROMPT_TEMPLATE.format(tone=tone, bullets=bullets, orig=text_in)
                rewritten = hf_generate(rewrite_prompt, max_new_tokens=1400, temperature=0.7)
            except Exception as e:
                rewritten = f"Error: {e}"

        if rewritten:
            st.success("Rewrite complete — showing side-by-side comparison below.")
            left, right = st.columns(2)
            with left:
                st.subheader("Original")
                st.text_area("Original text", value=text_in, height=300)
            with right:
                st.subheader(f"Rewritten — {tone}")
                st.text_area("Rewritten text", value=rewritten, height=300)

            with st.spinner("Synthesizing audio (gTTS)..."):
                try:
                    mp3_bytes = synthesize_gtts(rewritten, lang=lang_choice)
                    st.audio(mp3_bytes, format='audio/mp3')
                    st.download_button("Download MP3", data=mp3_bytes, file_name="echoverse_narration.mp3", mime="audio/mpeg")
                except Exception as e:
                    st.error(f"TTS Error: {e}")
        else:
            st.error("❌ No output from Hugging Face. Check logs for errors.")

st.markdown("---")
st.markdown(
    "**Tips:**\n"
    "- Put your Hugging Face token in HF_TOKEN.\n"
    "- Use a public open model first (e.g., HuggingFaceH4/zephyr-7b-beta) to test.\n"
    "- For large content: split into chapters for better results.\n"
)
