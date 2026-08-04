from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.local_llm import LocalAdapterLLM
from configs import settings

DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts" / "adapters" / "code" / "code_styler" / "checkpoint-840"
DEFAULT_SYSTEM = "You are a senior engineer. Improve style/readability without changing logic. Output only cleaned code."
DEFAULT_PROMPT = """Refactor/style cleanup requested. Rewrite without changing behavior:\n\n```python\ndef get_name(user):\n    if user==None:\n        return ''\n    return user.get('name','').strip()\n```"""

st.set_page_config(page_title="Code Styler UI", page_icon="paintbrush", layout="wide")
st.title("Code Styler UI")
st.caption("Fast local test UI for the current code_styler checkpoint")

with st.sidebar:
    st.subheader("Model")
    checkpoint_path = st.text_input("Checkpoint", value=str(DEFAULT_CHECKPOINT))
    max_new_tokens = st.slider("Max new tokens", min_value=8, max_value=384, value=96, step=8)
    system_prompt = st.text_area("System prompt", value=DEFAULT_SYSTEM, height=120)
    run_button = st.button("Run Style Cleanup", type="primary", use_container_width=True)

prompt = st.text_area("Code / instruction", value=DEFAULT_PROMPT, height=320)

if "last_output" not in st.session_state:
    st.session_state.last_output = ""

if run_button:
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        st.error(f"Checkpoint not found: {checkpoint}")
    elif not (checkpoint / "adapter_config.json").exists():
        st.error("Checkpoint is missing adapter_config.json and cannot be loaded as a PEFT adapter.")
    elif not prompt.strip():
        st.error("Enter a prompt first.")
    else:
        with st.spinner("Loading model and generating..."):
            started_at = time.perf_counter()
            try:
                llm = LocalAdapterLLM(config_path=settings.local_generation.config_path)
                output = llm.generate(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    adapter_name="code_styler",
                    adapter_path=checkpoint,
                    max_new_tokens=max_new_tokens,
                )
                elapsed = time.perf_counter() - started_at
                st.session_state.last_output = output
                st.success(f"Generation finished in {elapsed:.2f}s")
            except Exception as exc:
                st.exception(exc)

left, right = st.columns(2)
with left:
    st.subheader("Input")
    st.code(prompt, language="python")
with right:
    st.subheader("Output")
    st.code(st.session_state.last_output or "", language="python")
