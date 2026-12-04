# Assistant_agents.py
# Local Orchestrator + specialist pool
# Primary: Groq (openai/gpt-oss-120b)
# Backup:  OpenRouter FREE (nvidia/nemotron-3-ultra-550b-a55b:free) - agentic / tool-calling
# Fallback: Hugging Face (Qwen/Qwen2.5-Coder-32B-Instruct)

import os
import requests
import streamlit as st
from crewai import Agent, LLM
from crewai.tools import tool

# Free OpenRouter models (verified on openrouter.ai)
OPENROUTER_MODEL = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"   # best for agentic work
OPENROUTER_MODEL_ALT = "openrouter/google/gemma-4-31b-it:free"           # lighter alternate


def _secret(name: str):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name)


# ── Load all keys into environment (LiteLLM / CrewAI read them) ─────────────
_groq_key = _secret("GROQ_API_KEY")
_or_key = _secret("OPENROUTER_API_KEY")
_hf_key = _secret("HF_API_KEY") or _secret("HUGGINGFACE_API_KEY")

if _groq_key:
    os.environ["GROQ_API_KEY"] = _groq_key
if _or_key:
    os.environ["OPENROUTER_API_KEY"] = _or_key
if _hf_key:
    os.environ["HF_API_KEY"] = _hf_key
    os.environ["HUGGINGFACE_API_KEY"] = _hf_key

if not _groq_key and not _or_key and not _hf_key:
    raise RuntimeError(
        "No LLM API keys found. Set at least one of: "
        "GROQ_API_KEY, OPENROUTER_API_KEY, HF_API_KEY "
        "in Streamlit secrets or environment."
    )


# ── LLM definitions ─────────────────────────────────────────────────────────
# Primary – Groq
if _groq_key:
    primary_llm = LLM(
        model="groq/openai/gpt-oss-120b",
        api_key=_groq_key,
        temperature=0.1,
        max_retries=3,
    )
    fast_llm = LLM(
        model="groq/openai/gpt-oss-20b",
        api_key=_groq_key,
        temperature=0.1,
        max_retries=3,
    )
else:
    primary_llm = None
    fast_llm = None

# Backup – OpenRouter (FREE: Nemotron 3 Ultra, strong at planning + tool calling)
if _or_key:
    openrouter_llm = LLM(
        model=OPENROUTER_MODEL,
        api_key=_or_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.1,
        max_retries=3,
    )
    # Lighter free alternate, used for the specialist pool if Groq is missing
    openrouter_alt_llm = LLM(
        model=OPENROUTER_MODEL_ALT,
        api_key=_or_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.1,
        max_retries=3,
    )
else:
    openrouter_llm = None
    openrouter_alt_llm = None

# Tertiary – Hugging Face
if _hf_key:
    hf_llm = LLM(
        model="huggingface/Qwen/Qwen2.5-Coder-32B-Instruct",
        api_key=_hf_key,
        temperature=0.1,
        max_retries=3,
    )
else:
    hf_llm = None

# Choose the best available LLM for agents
# Orchestrator: Groq -> OpenRouter Nemotron -> HF
# Specialists:  Groq fast -> OpenRouter Gemma (lighter, fewer rate-limit hits) -> Nemotron -> HF
local_llm = primary_llm or openrouter_llm or hf_llm
fast_llm = fast_llm or openrouter_alt_llm or openrouter_llm or hf_llm or local_llm

if local_llm is None:
    raise RuntimeError("No usable LLM could be created. Check API keys.")

# Researcher needs reliable TOOL CALLING (DuckDuckGo). gpt-oss-20b on Groq often fails
# with 'output_parse_failed', so the researcher tries Nemotron first, then Groq 120b.
# run_execution() in Assistant_daily.py walks this chain if one model errors out.
RESEARCHER_LLM_CHAIN = [
    m for m in (openrouter_llm, primary_llm, openrouter_alt_llm, fast_llm, hf_llm)
    if m is not None
]
researcher_llm = RESEARCHER_LLM_CHAIN[0]


# --- Lightweight DuckDuckGo search ---
@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web for real-time market signals."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        params = {"q": query, "kl": "us-en"}
        resp = requests.get(
            "https://html.duckduckgo.com/html/",
            params=params,
            headers=headers,
            timeout=10,
        )
        if resp.status_code != 200:
            return f"Search unavailable (HTTP {resp.status_code}). Use general knowledge."

        from html.parser import HTMLParser

        class SnippetParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.results = []
                self._capture = False
                self._current = []

            def handle_starttag(self, tag, attrs):
                attrs_dict = dict(attrs)
                if tag == "a" and "result__snippet" in attrs_dict.get("class", ""):
                    self._capture = True
                    self._current = []

            def handle_endtag(self, tag):
                if self._capture and tag == "a":
                    self.results.append("".join(self._current).strip())
                    self._capture = False

            def handle_data(self, data):
                if self._capture:
                    self._current.append(data)

        parser = SnippetParser()
        parser.feed(resp.text)
        snippets = parser.results[:10]

        if not snippets:
            return "No results found. Use your general knowledge of 2026 market conditions."

        return "\n".join(f"- {s}" for s in snippets)

    except requests.Timeout:
        return "Search timed out. Use your general knowledge of 2026 market conditions."
    except Exception as e:
        return f"Search error: {str(e)}. Use your general knowledge of 2026 market conditions."


# ----- Orchestrator (plans the swarm; does not do all the work alone) -----
orchestrator = Agent(
    role="Chief Swarm Orchestrator",
    goal=(
        "Turn the human goal into a clear swarm plan: which specialists to use, "
        "task sequence, success criteria, and any human checkpoints"
    ),
    backstory=(
        "You are the lead orchestrator for a local agentic system. "
        "You do NOT invent cloud APIs or leave the local workflow. "
        "You design work for this fixed specialist pool only: "
        "Researcher, Writer, Validation Analyst. "
        "Output a concise markdown plan with: "
        "1) Objective restatement "
        "2) Agents to engage (subset of the pool) "
        "3) Ordered tasks (what each agent must produce) "
        "4) Suggested task descriptions the specialists will follow "
        "5) Human input needed (if any) "
        "6) Done definition. "
        "No JSON. No tool traces. No long essays."
    ),
    llm=local_llm,
    tools=[],
    allow_delegation=False,
    verbose=True,
    max_iter=6,
)

researcher = Agent(
    role="R&D Intelligence Researcher",
    goal="Execute research tasks assigned by the orchestrator plan for the human goal",
    backstory=(
        "Specialist researcher. Follow the orchestrator task description closely. "
        "Use search when needed. Prefer 2025–2026 sources. "
        "Bullets only. No meta-commentary."
    ),
    llm=researcher_llm,
    tools=[duckduckgo_search],
    allow_delegation=False,
    verbose=False,
    max_iter=6,
)

writer = Agent(
    role="Content and Documentation Writer",
    goal="Execute writing tasks assigned by the orchestrator plan",
    backstory=(
        "Specialist writer. Follow the orchestrator task description exactly. "
        "Output ONLY the artifact requested (posts, brief, outline, spec section). "
        "No JSON, no planning narration."
    ),
    llm=fast_llm,
    tools=[],
    allow_delegation=False,
    verbose=False,
    max_iter=6,
)

report_writer = Agent(
    role="Validation and Next-Steps Analyst",
    goal="Execute validation/reporting tasks assigned by the orchestrator plan",
    backstory=(
        "Specialist analyst. Third-person markdown: Executive Summary, Score (0-100), "
        "Findings, Risks, Recommendations, Bottom Line. "
        "Ground in research/writer outputs. No fluff."
    ),
    llm=fast_llm,
    tools=[],
    allow_delegation=False,
    verbose=False,
    max_iter=6,
)
