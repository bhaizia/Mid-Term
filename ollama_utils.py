# ollama_utils.py — Local Ollama Model Utilities

import ollama
import requests
from config import OLLAMA_BASE_URL


def check_ollama_running() -> bool:
    """Check if the Ollama server is accessible."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return response.status_code == 200
    except Exception:
        return False


def list_local_models() -> list[dict]:
    """
    List all locally installed Ollama models with metadata.
    Handles both old dict-style and new object-style Ollama API responses.
    Returns a list of dicts with: name, size_gb, parameter_size, quantization, family.
    """
    if not check_ollama_running():
        return []

    try:
        client   = ollama.Client(host=OLLAMA_BASE_URL)
        response = client.list()
        models   = []

        # response may be a dict {"models": [...]} or an object with .models attribute
        raw_list = []
        if isinstance(response, dict):
            raw_list = response.get("models", [])
        elif hasattr(response, "models"):
            raw_list = response.models  # newer ollama SDK returns an object

        for m in raw_list:
            # Support both dict access and attribute access
            def _get(obj, key, default="Unknown"):
                if isinstance(obj, dict):
                    return obj.get(key, default)
                return getattr(obj, key, default)

            # Model name — try .model first (newer SDK), then .name
            name = _get(m, "model", None) or _get(m, "name", "Unknown")

            size_bytes = _get(m, "size", 0) or 0
            size_gb    = round(int(size_bytes) / (1024 ** 3), 2)

            # Details object
            details_raw = _get(m, "details", {})
            def _dget(key, default="Unknown"):
                if isinstance(details_raw, dict):
                    return details_raw.get(key, default)
                return getattr(details_raw, key, default)

            models.append({
                "name":           name,
                "size_gb":        size_gb,
                "parameter_size": _dget("parameter_size"),
                "quantization":   _dget("quantization_level"),
                "family":         _dget("family"),
                "modified_at":    _get(m, "modified_at", "Unknown"),
            })

        return models

    except Exception as e:
        print(f"[Ollama] Error listing models: {e}")
        return []


def score_local_model_for_query(model_name: str, query: str) -> int:
    """
    Simple keyword-based suitability scoring for local models against a query.
    Returns a score from 1 to 10.
    """
    query_lower  = query.lower()
    model_lower  = model_name.lower()

    score = 5  # baseline

    # Boost known capable models
    capable_models = ["llama3", "llama-3", "mistral", "qwen", "gemma", "phi",
                      "deepseek", "codellama", "mixtral", "command"]
    for cm in capable_models:
        if cm in model_lower:
            score += 1
            break

    # Boost for coding queries
    if any(k in query_lower for k in ["cod", "developer", "engineer", "debug", "script"]):
        if any(k in model_lower for k in ["code", "coder", "codellama", "deepseek-coder"]):
            score += 2

    # Boost for chat/assistant queries
    if any(k in query_lower for k in ["chat", "support", "assistant", "customer"]):
        if any(k in model_lower for k in ["chat", "instruct", "llama", "mistral"]):
            score += 1

    # Boost larger models
    if any(k in model_lower for k in ["70b", "72b", "405b", "65b"]):
        score += 2
    elif any(k in model_lower for k in ["13b", "14b", "32b"]):
        score += 1

    return min(score, 10)


def test_local_model(model_name: str, test_prompt: str) -> str:
    """
    Send a test prompt to a locally installed Ollama model and return its response.
    """
    if not check_ollama_running():
        return "❌ Ollama is not running."

    try:
        client   = ollama.Client(host=OLLAMA_BASE_URL)
        response = client.chat(
            model=model_name,
            messages=[{"role": "user", "content": test_prompt}],
        )
        return response["message"]["content"]
    except Exception as e:
        return f"❌ Error: {e}"
