# agent_core.py — Core LLM Search & Recommendation Engine

import json
import re
import ollama as _ollama
from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL, SYSTEM_PROMPT, OLLAMA_BASE_URL


# ── Client Initialisation ─────────────────────────────────────────────────────

def get_openai_client() -> OpenAI | None:
    """Initialise and return the OpenAI client. Returns None if key is missing."""
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_api_key_here":
        return None
    return OpenAI(api_key=OPENAI_API_KEY)


def check_openai_connection() -> bool:
    """Verify OpenAI connectivity with a minimal test call."""
    client = get_openai_client()
    if not client:
        return False
    try:
        client.models.list()
        return True
    except Exception:
        return False


# ── Responses API (web search) ────────────────────────────────────────────────

def search_llms_responses_api(query: str) -> list[dict]:
    """
    Use the OpenAI Responses API with the built-in web_search tool
    to find current LLM recommendations for the given agentic workflow query.
    Returns a list of structured LLM dicts.
    """
    client = get_openai_client()
    if not client:
        raise ValueError("OpenAI API key is not configured.")

    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            instructions=SYSTEM_PROMPT,
            input=f"User's agentic workflow query: {query}",
            tools=[{"type": "web_search_preview"}],
        )

        # Extract text from the response output
        raw_text = ""
        for block in response.output:
            if hasattr(block, "content"):
                for content_block in block.content:
                    if hasattr(content_block, "text"):
                        raw_text += content_block.text

        return _parse_llm_json(raw_text)

    except Exception as e:
        raise RuntimeError(f"Responses API error: {e}")


# ── Chat Completions API (fallback) ──────────────────────────────────────────

def search_llms_chat_api(query: str) -> list[dict]:
    """
    Fallback: Use the standard Chat Completions API (no live web search).
    Uses the same system prompt for consistent structured output.
    """
    client = get_openai_client()
    if not client:
        raise ValueError("OpenAI API key is not configured.")

    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"User's agentic workflow query: {query}"},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
        )

        raw_text = response.choices[0].message.content or ""
        return _parse_llm_json(raw_text)

    except Exception as e:
        raise RuntimeError(f"Chat API error: {e}")


# ── Ollama Local Search ───────────────────────────────────────────────────────

def get_best_ollama_model() -> str | None:
    """
    Pick the best available local Ollama model for reasoning tasks.
    Handles both old dict-style and new object-style Ollama SDK responses.
    """
    priority = [
        "llama3", "llama-3", "mistral", "qwen2.5", "qwen",
        "deepseek", "gemma", "phi3", "phi", "minimax",
        "command", "openchat", "neural-chat",
    ]
    try:
        client   = _ollama.Client(host=OLLAMA_BASE_URL)
        response = client.list()

        # Handle both dict and object response
        raw_list = []
        if isinstance(response, dict):
            raw_list = response.get("models", [])
        elif hasattr(response, "models"):
            raw_list = response.models

        # Extract names — try .model attr first (new SDK), then .name, then dict key
        available = []
        for m in raw_list:
            if isinstance(m, dict):
                name = m.get("model") or m.get("name", "")
            else:
                name = getattr(m, "model", None) or getattr(m, "name", "")
            if name:
                available.append(name)

        if not available:
            return None

        def score(name: str) -> int:
            n = name.lower()
            for i, p in enumerate(priority):
                if p in n:
                    return i
            return len(priority)

        return sorted(available, key=score)[0]

    except Exception:
        return None


def search_llms_ollama(query: str, model_name: str | None = None) -> list[dict]:
    """
    Use a local Ollama model to generate structured LLM recommendations.
    Completely free — no API key needed.
    """
    chosen = model_name or get_best_ollama_model()
    if not chosen:
        raise RuntimeError("No local Ollama models found. Run: ollama pull llama3.2")

    # Tight prompt — local models need very explicit instructions
    prompt = f"""{SYSTEM_PROMPT}

User query: {query}

IMPORTANT: Reply with ONLY a valid JSON array. No markdown, no explanation, no extra text.
Start your response with [ and end with ]
"""
    try:
        client   = _ollama.Client(host=OLLAMA_BASE_URL)
        response = client.chat(
            model=chosen,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_predict": 3000},
        )
        raw_text = response["message"]["content"]
        models   = _parse_llm_json(raw_text)

        if not models:
            raise RuntimeError(
                f"Model '{chosen}' returned unparseable output. "
                "Try a larger model like llama3.2 or mistral."
            )
        return models

    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Ollama search error ({chosen}): {e}")


# ── Unified Query Pipeline ────────────────────────────────────────────────────

def search_llms(
    query: str,
    use_responses_api: bool = True,
    use_ollama: bool = False,
    ollama_model: str | None = None,
) -> dict:
    """
    Main pipeline entry point.

    Priority order:
      1. Ollama local mode  (if use_ollama=True)
      2. Responses API      (if use_responses_api=True)
      3. Chat API fallback

    Returns:
        {
          "models":   [list of LLM dicts],
          "api_used": "ollama" | "responses" | "chat" | "error",
          "error":    str | None,
          "model_used": str | None   (for ollama mode)
        }
    """
    result = {"models": [], "api_used": "error", "error": None, "model_used": None}

    # ── Path 1: Ollama local ──
    if use_ollama:
        try:
            chosen = ollama_model or get_best_ollama_model()
            result["models"]     = search_llms_ollama(query, chosen)
            result["api_used"]   = "ollama"
            result["model_used"] = chosen
            return result
        except Exception as e:
            result["error"] = str(e)
            # Do NOT fall through to OpenAI if user explicitly chose Ollama
            return result

    # ── Path 2: Responses API ──
    if use_responses_api:
        try:
            result["models"]   = search_llms_responses_api(query)
            result["api_used"] = "responses"
            return result
        except Exception as e:
            result["error"] = str(e)

    # ── Path 3: Chat API fallback ──
    try:
        result["models"]   = search_llms_chat_api(query)
        result["api_used"] = "chat"
        result["error"]    = None
    except Exception as e:
        result["error"] = str(e)

    return result


# ── JSON Parsing Helper ───────────────────────────────────────────────────────

def _parse_llm_json(raw_text: str) -> list[dict]:
    """
    Robustly extract and parse a JSON array from the model's raw output.
    Handles markdown fences, leading/trailing text, and wrapped objects.
    """
    if not raw_text:
        return []

    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?", "", raw_text).strip()

    # Try direct parse first
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return _validate_models(data)
        if isinstance(data, dict):
            # Handle {"models": [...]} wrapper
            for key in ("models", "recommendations", "results", "llms"):
                if key in data and isinstance(data[key], list):
                    return _validate_models(data[key])
    except json.JSONDecodeError:
        pass

    # Extract first JSON array via regex
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, list):
                return _validate_models(data)
        except json.JSONDecodeError:
            pass

    return []


def _validate_models(models: list) -> list[dict]:
    """Ensure each model dict has required keys; fill defaults for missing ones."""
    required_defaults = {
        "model_name":          "Unknown",
        "provider":            "Unknown",
        "description":         "No description available.",
        "parameters":          "Unknown",
        "key_features":        [],
        "tool_calling":        "Unknown",
        "tool_calling_details":"",
        "cost_tier":           "Unknown",
        "best_for":            "",
        "suitability_score":   5,
    }

    validated = []
    for m in models:
        if not isinstance(m, dict):
            continue
        for key, default in required_defaults.items():
            m.setdefault(key, default)
        validated.append(m)

    return validated
