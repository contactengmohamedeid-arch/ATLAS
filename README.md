# ⚡ ATLAS

**A learning project for building a small, provider-based LLM toolkit in Python.**

ATLAS is exploring the pieces behind an LLM application: a shared interface for model providers, streamed or complete responses, and token-aware context budgeting.

> **Project status:** Early-stage and still being built. The current `run.py` is a token-counter demo; the provider classes are available as separate Python modules.

## What it can do

- Use one asynchronous `LLMProvider` interface for complete and streamed responses.
- Create providers through a central registry: **Ollama**, **Groq**, and **Hugging Face Inference**.
- Count text and chat-message tokens with the `cl100k_base` encoding.
- Check whether a prompt fits a context window and estimate the remaining input budget.

Token counts for chat messages are estimates, not an exact count for every model's chat format.

## Quick start

Requires **Python 3.10+**.

```bash
git clone https://github.com/contactengmohamedeid-arch/ATLAS.git
cd ATLAS
python -m venv .venv
```

Activate the environment, then install the libraries used by the current modules:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install httpx huggingface_hub tiktoken
python run.py
```

The demo prints token counts for sample text and chat messages, then checks them against a sample context window.

## Provider setup

- **Ollama:** start Ollama locally and make the model you want to use available (for example, `ollama pull llama3.2`).
- **Groq:** set the `GROQ_API_KEY` environment variable.
- **Hugging Face:** set the `HF_TOKEN` environment variable.

Provider credentials should stay in environment variables and out of source control.

## Project layout

```text
ATLAS/
├── models/
│   ├── providers/       # Ollama, Groq, and Hugging Face adapters
│   ├── base.py          # Shared message type and provider interface
│   ├── chat_templates.py
│   ├── registry.py      # Provider registration and creation
│   └── token_counter.py # Token and context-budget helpers
├── utils/
└── run.py               # Token-counter demo
```

## Learning goals

ATLAS is a place to experiment with clean provider boundaries, asynchronous generation, token counting, and the building blocks for retrieval-augmented generation.

## License

No license file is currently included. Check with the author before reusing this project.
