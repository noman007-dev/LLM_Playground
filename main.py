import streamlit as st

from generator import generate
from models import load_models, models

# Load models once
if "loaded" not in st.session_state:
    load_models()
    st.session_state.loaded = True

st.title("🤖 LLM Playground")

model_key = st.selectbox("Model", ["gpt2", "opt-125m"])
prompt = st.text_area("Prompt", "Tell me a fun fact about space.")
strategy = st.selectbox("Strategy", ["greedy", "top_k", "top_p"])

# with this
temperature = st.slider(
    "Temperature",
    min_value=0.1,
    max_value=2.0,
    value=1.0,
    disabled=(strategy == "greedy"),
)
max_tokens = st.slider("Max Tokens", 10, 300, 100, step=10)

if st.button("⚡ Generate"):
    with st.spinner("Generating..."):
        result = generate(model_key, prompt, strategy, temperature, max_tokens)
    st.markdown("### 📤 Output:")
    st.write(result)
