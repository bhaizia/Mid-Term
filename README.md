# 🔭 AgentLens — LLM Discovery for Agentic Workflows

**Mid-Term Exam Project | SAI – AI (ML/DL) Engineering | Corvit Systems**

AgentLens is an end-to-end AI-powered assistant that helps developers discover and
compare Large Language Models (LLMs) best suited for agentic AI workflows.

---

## Project Structure

```
agentlens/
├── app.py            # Streamlit UI (main entry point)
├── agent_core.py     # OpenAI Responses API + Chat API logic
├── ollama_utils.py   # Local Ollama model utilities
├── config.py         # Settings, constants, system prompt
├── requirements.txt  # Python dependencies
├── .env.example      # Environment variable template
└── README.md
```

---

## Setup Instructions

### 1. Create & activate a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 4. Install & start Ollama (optional but recommended)
```bash
# Install from https://ollama.com
ollama pull llama3.2
ollama pull mistral
ollama pull qwen2.5
```

### 5. Run the app
```bash
streamlit run app.py
```

---

## Features

| Feature | Description |
|---------|-------------|
| **Responses API** | Uses OpenAI Responses API with live web search |
| **Chat API Fallback** | Falls back to Chat Completions if Responses API unavailable |
| **Structured Output** | Parses JSON responses into clean model cards |
| **Ollama Integration** | Lists and scores local models against your query |
| **Comparison Table** | Side-by-side table with suitability scores |
| **Model Testing** | Bonus: send test prompts to local Ollama models |
| **Session History** | Tracks search history in the sidebar |

---

## Architecture

```
User Query (natural language)
        ↓
  agent_core.py
        ├── OpenAI Responses API (web_search_preview tool)
        │         ↓
        │   Live web search → structured JSON
        │
        └── Fallback: Chat Completions API
                  ↓
            structured JSON (from training data)
                  ↓
          _parse_llm_json() → list of dicts
                  ↓
  ollama_utils.py
        ├── list_local_models()
        └── score_local_model_for_query()
                  ↓
          app.py (Streamlit UI)
                  ↓
  Model Cards + Local Section + Comparison Table
```

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `OLLAMA_BASE_URL` | Ollama server URL (default: http://localhost:11434) |
