# 🤖 LLM Playground

An interactive text generation playground built with Streamlit, supporting multiple language models and decoding strategies.

---

## 📸 Features

- 🧠 **Multiple Models** — GPT-2 and OPT-125M
- ⚙️ **Decoding Strategies** — Greedy, Top-k, Top-p sampling
- 🌡️ **Temperature Control** — Adjust randomness of output
- 📏 **Max Token Control** — Control output length

---

## 📁 Project Structure

```
LLM_Playground/
├── main.py         # Streamlit UI entry point
├── models.py       # Model registry and loading
├── generator.py    # Text generation logic
├── .gitignore
└── requirements.txt
```

---

## ⚙️ Installation

**1 — Clone the repo**
```bash
git clone https://github.com/noman007-dev/LLM_Playground.git
cd LLM_Playground
```

**2 — Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows
```

**3 — Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 🚀 Run the App

```bash
streamlit run main.py
```

Opens automatically in your browser at `http://localhost:8501`

---

## 📦 Requirements

```
transformers
torch
accelerate
streamlit
```

Install all at once:
```bash
pip install transformers torch accelerate streamlit
```

---

## 🧠 Models

| Model | Parameters | Source |
|---|---|---|
| GPT-2 | 124M | OpenAI via HuggingFace |
| OPT-125M | 125M | Meta via HuggingFace |

Models are downloaded automatically on first run from HuggingFace.

---

## 🎛️ Decoding Strategies

| Strategy | Description |
|---|---|
| **Greedy** | Always picks the highest probability token — deterministic |
| **Top-k** | Samples from the top 50 most likely tokens |
| **Top-p** | Samples from tokens whose cumulative probability ≥ 0.9 |

---

## 🙌 Author

**noman007-dev** — [github.com/noman007-dev](https://github.com/noman007-dev)
