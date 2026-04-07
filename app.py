# app.py — AgentLens Streamlit UI

import streamlit as st
import pandas as pd
import time

from config        import APP_TITLE, APP_SUBTITLE, APP_ICON, EXAMPLE_QUERIES
from agent_core    import search_llms, check_openai_connection, get_best_ollama_model
from ollama_utils  import (
    check_ollama_running,
    list_local_models,
    score_local_model_for_query,
    test_local_model,
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg:       #0a0e1a;
    --surface:  #111827;
    --border:   #1e2d40;
    --accent:   #00d4ff;
    --accent2:  #7c3aed;
    --green:    #10b981;
    --red:      #ef4444;
    --yellow:   #f59e0b;
    --text:     #e2e8f0;
    --muted:    #64748b;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2e 50%, #0a0e1a 100%);
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero h1 {
    font-size: 3.2rem;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero p {
    color: var(--muted);
    font-size: 1.05rem;
    margin-top: 0.4rem;
    font-family: 'Space Mono', monospace;
}

/* ── Model Card ── */
.model-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
}
.model-card:hover { border-color: var(--accent); }
.model-card h3 {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent);
    margin: 0 0 0.3rem;
}
.model-card .provider {
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 0.7rem;
}
.model-card .desc { color: var(--text); font-size: 0.93rem; line-height: 1.55; }

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    font-family: 'Space Mono', monospace;
    margin-right: 4px;
}
.badge-yes    { background: #064e3b; color: #6ee7b7; border: 1px solid #065f46; }
.badge-no     { background: #450a0a; color: #fca5a5; border: 1px solid #7f1d1d; }
.badge-partial{ background: #451a03; color: #fcd34d; border: 1px solid #92400e; }
.badge-free   { background: #064e3b; color: #6ee7b7; border: 1px solid #065f46; }
.badge-low    { background: #1e3a5f; color: #93c5fd; border: 1px solid #1d4ed8; }
.badge-medium { background: #451a03; color: #fcd34d; border: 1px solid #92400e; }
.badge-high   { background: #450a0a; color: #fca5a5; border: 1px solid #7f1d1d; }

/* ── Score Bar ── */
.score-bar-wrap { margin-top: 0.6rem; }
.score-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    margin-bottom: 3px;
}
.score-bar-bg {
    background: #1e293b;
    border-radius: 999px;
    height: 6px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--accent2), var(--accent));
}

/* ── Section Header ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--accent);
    border-left: 3px solid var(--accent);
    padding-left: 0.7rem;
    margin: 1.5rem 0 1rem;
    font-family: 'Space Mono', monospace;
}

/* ── Status Dot ── */
.status { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 0.85rem; }
.dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.dot-green  { background: var(--green);  box-shadow: 0 0 6px var(--green);  }
.dot-red    { background: var(--red);    box-shadow: 0 0 6px var(--red);    }
.dot-yellow { background: var(--yellow); box-shadow: 0 0 6px var(--yellow); }

/* ── Ollama local card ── */
.local-card {
    background: #0d1b2e;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.6rem;
    font-size: 0.88rem;
}
.local-card .lname {
    font-weight: 700;
    color: #a78bfa;
    font-family: 'Space Mono', monospace;
    font-size: 0.92rem;
}

/* ── Divider ── */
.divider { border-top: 1px solid var(--border); margin: 1.5rem 0; }

/* ── Streamlit overrides ── */
div[data-testid="stTextArea"] textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(0,212,255,0.15) !important;
}
.stButton > button {
    background: linear-gradient(135deg, var(--accent2), var(--accent)) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-family: 'Syne', sans-serif !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }
div[data-testid="stDataFrame"] { border: 1px solid var(--border) !important; border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Session State ─────────────────────────────────────────────────────────────
if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "last_results" not in st.session_state:
    st.session_state.last_results = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""


# ── Helper Renderers ──────────────────────────────────────────────────────────

def badge(label: str, kind: str) -> str:
    return f'<span class="badge badge-{kind.lower()}">{label}</span>'


def tool_badge(tc: str) -> str:
    tc = str(tc).strip().lower()
    if tc == "yes":
        return badge("✓ Tool Calling", "yes")
    elif tc == "partial":
        return badge("~ Partial", "partial")
    else:
        return badge("✗ No Tool Calling", "no")


def cost_badge(cost: str) -> str:
    cost = str(cost).strip().lower()
    mapping = {"free": "free", "low": "low", "medium": "medium", "high": "high"}
    cls = mapping.get(cost, "medium")
    return badge(f"💰 {cost.capitalize()}", cls)


def score_bar(score: int) -> str:
    pct = int(score) * 10
    return f"""
    <div class="score-bar-wrap">
      <div class="score-label">Suitability: {score}/10</div>
      <div class="score-bar-bg">
        <div class="score-bar-fill" style="width:{pct}%"></div>
      </div>
    </div>"""


def render_model_card(m: dict) -> None:
    features_html = "".join(
        f'<li style="color:#94a3b8;font-size:0.85rem">{f}</li>'
        for f in m.get("key_features", [])
    )
    tc      = str(m.get("tool_calling", "Unknown"))
    cost    = str(m.get("cost_tier", "Unknown"))
    details = m.get("tool_calling_details", "")
    score   = int(m.get("suitability_score", 5))
    best    = m.get("best_for", "")
    params  = m.get("parameters", "Unknown")

    st.markdown(f"""
    <div class="model-card">
      <h3>{m.get('model_name','Unknown')}</h3>
      <div class="provider">
        {m.get('provider','Unknown')} &nbsp;·&nbsp;
        <span style="color:#a78bfa">⚙ {params}</span>
        {f'&nbsp;·&nbsp;<span style="color:#94a3b8;font-size:0.78rem">{best}</span>' if best else ''}
      </div>
      <p class="desc">{m.get('description','')}</p>
      <div style="margin:0.7rem 0">
        {tool_badge(tc)}{cost_badge(cost)}
      </div>
      {f'<p style="color:#64748b;font-size:0.78rem;font-family:Space Mono,monospace;margin:0.3rem 0">{details}</p>' if details else ''}
      <ul style="margin:0.6rem 0 0.6rem 1.2rem;padding:0">{features_html}</ul>
      {score_bar(score)}
    </div>""", unsafe_allow_html=True)


def render_local_model_card(m: dict, score: int) -> None:
    score_color = "#10b981" if score >= 7 else "#f59e0b" if score >= 5 else "#ef4444"
    st.markdown(f"""
    <div class="local-card">
      <span class="lname">{m['name']}</span>
      <span style="float:right;color:{score_color};font-weight:700;
                   font-family:Space Mono,monospace;font-size:0.8rem">
        {score}/10
      </span><br>
      <span style="color:#64748b;font-size:0.78rem;font-family:Space Mono,monospace">
        {m['family'].upper()} · {m['parameter_size']} · {m['quantization']} · {m['size_gb']} GB
      </span>
    </div>""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(f"## {APP_ICON} {APP_TITLE}")
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # System Status
    st.markdown("**System Status**")
    openai_ok = check_openai_connection()
    ollama_ok = check_ollama_running()

    st.markdown(
        f'<div class="status">'
        f'<div class="dot {"dot-green" if openai_ok else "dot-red"}"></div>'
        f'OpenAI API {"Connected" if openai_ok else "Not Connected"}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="status">'
        f'<div class="dot {"dot-green" if ollama_ok else "dot-yellow"}"></div>'
        f'Ollama {"Running" if ollama_ok else "Not Detected"}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Local models count
    local_models = list_local_models()
    st.markdown(
        f'<div class="status">'
        f'<div class="dot dot-green"></div>'
        f'{len(local_models)} Local Model(s) Available'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── API Mode ──
    st.markdown("**Search Engine**")

    search_mode = st.radio(
        "Choose search engine",
        options=["🦙 Local Ollama (Free)", "☁️ OpenAI Responses API", "☁️ OpenAI Chat API"],
        index=0,          # default to Ollama — free!
        label_visibility="collapsed",
    )

    use_ollama        = search_mode.startswith("🦙")
    use_responses_api = search_mode == "☁️ OpenAI Responses API"

    # Ollama model picker
    if use_ollama:
        if local_models:
            ollama_model_names = [m["name"] for m in local_models]
            best_default = get_best_ollama_model()
            default_idx  = ollama_model_names.index(best_default) if best_default in ollama_model_names else 0
            selected_ollama_model = st.selectbox(
                "Model to use",
                ollama_model_names,
                index=default_idx,
                help="This local model will generate LLM recommendations for your query.",
            )
        else:
            selected_ollama_model = None
            st.markdown(
                '<div style="color:#f59e0b;font-size:0.78rem;font-family:Space Mono,monospace">'
                '⚠ No local models found.<br>Run: ollama pull llama3.2</div>',
                unsafe_allow_html=True,
            )
    else:
        selected_ollama_model = None
        if not openai_ok:
            st.markdown(
                '<div style="color:#ef4444;font-size:0.78rem;font-family:Space Mono,monospace">'
                '⚠ OpenAI not connected.<br>Check your API key in .env</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Search history
    st.markdown("**Session History**")
    if st.session_state.search_history:
        for i, q in enumerate(reversed(st.session_state.search_history[-6:]), 1):
            st.markdown(
                f'<div style="font-size:0.78rem;color:#64748b;padding:3px 0;'
                f'font-family:Space Mono,monospace;border-left:2px solid #1e2d40;'
                f'padding-left:8px;margin-bottom:4px">{i}. {q[:48]}{"…" if len(q)>48 else ""}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<span style="color:#374151;font-size:0.8rem">No searches yet.</span>', unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # How it works
    with st.expander("ℹ️ How AgentLens Works"):
        st.markdown("""
1. **Describe** your agentic workflow
2. **Choose engine** — free Ollama or OpenAI
3. **Local Ollama** uses your installed models (free, private)
4. **Results parsed** into structured model cards
5. **Ollama models** scored against your query
6. **Comparison table** generated automatically
        """)


# ── Main Layout ───────────────────────────────────────────────────────────────

st.markdown(f"""
<div class="hero">
  <h1>{APP_ICON} {APP_TITLE}</h1>
  <p>{APP_SUBTITLE}</p>
</div>
""", unsafe_allow_html=True)

# Query Input
col_input, col_btn = st.columns([5, 1])

with col_input:
    query = st.text_area(
        label="Describe your agentic workflow",
        placeholder=EXAMPLE_QUERIES[0],
        height=100,
        label_visibility="collapsed",
    )

with col_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    search_clicked = st.button("🔭 Search", use_container_width=True)

# Example query chips
st.markdown("**Try an example:**")
ex_cols = st.columns(len(EXAMPLE_QUERIES))
for i, (col, ex) in enumerate(zip(ex_cols, EXAMPLE_QUERIES)):
    with col:
        if st.button(f"#{i+1}", help=ex, use_container_width=True):
            query = ex
            search_clicked = True


# ── Search Execution ──────────────────────────────────────────────────────────

if search_clicked and query.strip():
    engine_label = (
        f"🦙 {selected_ollama_model}" if use_ollama
        else "☁️ Responses API + Web Search" if use_responses_api
        else "☁️ Chat Completions API"
    )
    with st.spinner(f"🔍 Searching via {engine_label} ..."):
        start  = time.time()
        result = search_llms(
            query.strip(),
            use_responses_api=use_responses_api,
            use_ollama=use_ollama,
            ollama_model=selected_ollama_model,
        )
        elapsed = round(time.time() - start, 2)

    st.session_state.last_results = result
    st.session_state.last_query   = query.strip()

    if query.strip() not in st.session_state.search_history:
        st.session_state.search_history.append(query.strip())

    if result["error"] and not result["models"]:
        st.error(f"❌ {result['error']}")
    elif result["error"]:
        st.warning(f"⚠️ Partial results: {result['error']}")

    if result["models"]:
        used  = result["api_used"]
        mused = result.get("model_used", "")
        if used == "ollama":
            label = f"🦙 Local Ollama · {mused}"
        elif used == "responses":
            label = "☁️ Responses API + Web Search"
        else:
            label = "☁️ Chat Completions API"
        st.markdown(
            f'<div style="font-family:Space Mono,monospace;font-size:0.78rem;'
            f'color:#64748b;margin-bottom:1rem">'
            f'✓ {len(result["models"])} models found via {label} in {elapsed}s'
            f'</div>',
            unsafe_allow_html=True,
        )

# ── Results Display ───────────────────────────────────────────────────────────

if st.session_state.last_results and st.session_state.last_results.get("models"):
    models  = st.session_state.last_results["models"]
    q       = st.session_state.last_query

    # ── Cloud Model Cards ──
    st.markdown('<div class="section-header">☁️ Cloud LLM Recommendations</div>', unsafe_allow_html=True)

    cols = st.columns(2)
    for i, m in enumerate(models):
        with cols[i % 2]:
            render_model_card(m)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Local Models (Ollama) ──
    st.markdown('<div class="section-header">🦙 Local Models (Ollama)</div>', unsafe_allow_html=True)

    if local_models:
        scored = sorted(
            [(m, score_local_model_for_query(m["name"], q)) for m in local_models],
            key=lambda x: x[1], reverse=True,
        )
        loc_cols = st.columns(3)
        for i, (m, s) in enumerate(scored):
            with loc_cols[i % 3]:
                render_local_model_card(m, s)

        # Optional: test a local model
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        with st.expander("🧪 Test a Local Model (Bonus)"):
            model_names  = [m["name"] for m in local_models]
            chosen_model = st.selectbox("Select model", model_names)
            test_prompt  = st.text_input(
                "Test prompt",
                value="What are your key strengths for agentic AI workflows?",
            )
            if st.button("▶ Run Test"):
                with st.spinner(f"Running {chosen_model}..."):
                    response_text = test_local_model(chosen_model, test_prompt)
                st.markdown(
                    f'<div style="background:#0d1b2e;border:1px solid #1e2d40;'
                    f'border-radius:8px;padding:1rem;font-size:0.88rem;'
                    f'color:#e2e8f0;white-space:pre-wrap">{response_text}</div>',
                    unsafe_allow_html=True,
                )
    else:
        st.markdown(
            '<div style="color:#64748b;font-size:0.88rem;padding:1rem;'
            'background:#111827;border-radius:8px;border:1px solid #1e2d40">'
            '🦙 Ollama is not running or no models are installed.<br>'
            '<span style="font-family:Space Mono,monospace;font-size:0.78rem">'
            'Run: <code>ollama pull llama3.2</code> to get started.'
            '</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Comparison Table ──
    st.markdown('<div class="section-header">📊 Side-by-Side Comparison</div>', unsafe_allow_html=True)

    df_data = []
    for m in models:
        df_data.append({
            "Model":         m.get("model_name", ""),
            "Provider":      m.get("provider", ""),
            "Parameters":    m.get("parameters", ""),
            "Tool Calling":  m.get("tool_calling", ""),
            "Cost Tier":     m.get("cost_tier", ""),
            "Suitability":   m.get("suitability_score", 5),
            "Best For":      m.get("best_for", ""),
        })

    if local_models:
        for m, s in scored:
            df_data.append({
                "Model":        m["name"],
                "Provider":     "Local (Ollama)",
                "Parameters":   m["parameter_size"],
                "Tool Calling": "Varies",
                "Cost Tier":    "Free",
                "Suitability":  s,
                "Best For":     "Local / Private deployment",
            })

    df = pd.DataFrame(df_data)
    df_sorted = df.sort_values("Suitability", ascending=False).reset_index(drop=True)

    st.dataframe(
        df_sorted,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Suitability": st.column_config.ProgressColumn(
                "Suitability",
                min_value=0,
                max_value=10,
                format="%d/10",
            ),
        },
    )

elif not search_clicked:
    # Empty state
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#374151">
      <div style="font-size:3rem;margin-bottom:1rem">🔭</div>
      <div style="font-size:1.1rem;color:#4b5563;font-family:Space Mono,monospace">
        Describe your agentic workflow above to discover the best LLMs
      </div>
      <div style="font-size:0.85rem;color:#374151;margin-top:0.6rem">
        Powered by OpenAI Responses API · Enriched with Ollama local models
      </div>
    </div>
    """, unsafe_allow_html=True)
