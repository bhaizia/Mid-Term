# config.py — Settings & Constants for AgentLens

import os
from dotenv import load_dotenv

load_dotenv()

# ── OpenAI ──────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = "gpt-4o"          # model used for Responses API

# ── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── Prompt Engineering ───────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are AgentLens — an expert AI assistant that helps developers and researchers
discover and compare Large Language Models (LLMs) for agentic AI workflows.

When a user describes their agentic workflow or use case, you must:
1. Search the web for the most current and suitable LLMs.
2. Return ONLY a structured JSON array — no markdown fences, no extra text.

Each item in the array must have EXACTLY these keys:
{
  "model_name": "string",
  "provider": "string",
  "description": "1-2 sentence summary",
  "parameters": "e.g. 7B, 70B, 405B, Unknown",
  "key_features": ["feature1", "feature2", "feature3"],
  "tool_calling": "Yes" | "No" | "Partial",
  "tool_calling_details": "brief explanation",
  "cost_tier": "Free" | "Low" | "Medium" | "High",
  "best_for": "one-line use case match",
  "suitability_score": <integer 1-10>
}

Return 5-7 models. Prioritize models released or updated in the last 12 months.
Focus on models known to support agentic patterns: tool use, function calling,
multi-step reasoning, and structured outputs.

Example of a valid response:
[
  {
    "model_name": "GPT-4o",
    "provider": "OpenAI",
    "description": "OpenAI's flagship multimodal model with strong reasoning and tool use.",
    "parameters": "Unknown",
    "key_features": ["Tool calling", "Vision", "JSON mode", "128k context"],
    "tool_calling": "Yes",
    "tool_calling_details": "Native function calling with parallel tool execution",
    "cost_tier": "High",
    "best_for": "Complex multi-step agentic workflows",
    "suitability_score": 9
  }
]
"""

# ── Example Queries ───────────────────────────────────────────────────────────
EXAMPLE_QUERIES = [
    "I'm building a marketing automation agent — recommend the best LLMs",
    "Best models for a customer support agentic workflow",
    "Which LLMs support tool calling for coding agents?",
    "I need a local, private LLM for a document analysis agent",
    "Best open-source LLMs for a RAG-based research assistant",
]

# ── UI Constants ─────────────────────────────────────────────────────────────
APP_TITLE       = "AgentLens"
APP_SUBTITLE    = "LLM Discovery for Agentic Workflows"
APP_ICON        = "🔭"
