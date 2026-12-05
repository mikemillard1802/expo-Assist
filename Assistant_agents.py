# Assistant_agents.py
# Orchestrator + specialist pool (CrewAI)
#
# Models (all via LiteLLM):
#   Groq        openai/gpt-oss-120b, openai/gpt-oss-20b   (free tier: 8K tokens/min PER MODEL)
#   OpenRouter  google/gemma-4-31b-it:free                (light, fast)
#               nvidia/nemotron-3-ultra-550b-a55b:free    (strong but slow; last resort)
#   Free OpenRouter models are capped at 50 requests/day (1,000 after a $10 credit purchase),
#   and failed attempts count, so retries are kept to a minimum.
#
# Each pipeline step has its own fallback CHAIN (see CHAINS). Assistant_daily.py walks the
# chain per task, so one bad model only costs that one step, not the whole crew.

import os

import streamlit as st
from crewai import Agent, LLM


def _secret(name: str):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name)


_groq_key = _secret("GROQ_API_KEY")
_or_key = _secret("OPENROUTER_API_KEY")

if _groq_key:
    os.environ["GROQ_API_KEY"] = _groq_key
if _or_key:
    os.environ["OPENROUTER_API_KEY"] = _or_key

if not _groq_key and not _or_key:
    raise RuntimeError(
        "No LLM API keys found. Set GROQ_API_KEY and/or OPENROUTER_API_KEY "
        "in Streamlit secrets or environment."
    )

OR_BASE = "https://openrouter.ai/api/v1"


def _mk(model, key, base_url=None, max_tokens=3000, retries=1, timeout=120):
    """timeout makes a slow model fail over instead of hanging for minutes."""
    kw = dict(
        model=model,
        api_key=key,
        temperature=0.1,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=retries,
    )
    if base_url:
        kw["base_url"] = base_url
    return LLM(**kw)


LLMS = {"groq120": None, "groq20": None, "gemma": None, "nemotron": None}

if _groq_key:
    # max_tokens kept modest: Groq free tier allows only 8K tokens/min per model
    LLMS["groq120"] = _mk("groq/openai/gpt-oss-120b", _groq_key, max_tokens=3000, retries=2)
    LLMS["groq20"] = _mk("groq/openai/gpt-oss-20b", _groq_key, max_tokens=3000, retries=2)

if _or_key:
    LLMS["gemma"] = _mk(
        "openrouter/google/gemma-4-31b-it:free", _or_key, OR_BASE, max_tokens=4000, retries=1, timeout=90
    )
    LLMS["nemotron"] = _mk(
        "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free", _or_key, OR_BASE, max_tokens=4000, retries=1, timeout=180
    )


def _chain(*names):
    return [LLMS[n] for n in names if LLMS.get(n) is not None]


# Per-step fallback order. Adjacent steps use different models where possible,
# because Groq's 8K tokens/min limit is counted per model.
CHAINS = {
    "plan":     _chain("groq120", "gemma", "groq20", "nemotron"),
    "query":    _chain("groq20", "groq120", "gemma"),
    "research": _chain("gemma", "groq120", "groq20", "nemotron"),
    "write":    _chain("groq20", "gemma", "groq120", "nemotron"),
    "validate": _chain("groq120", "gemma", "groq20", "nemotron"),
}

for _k, _v in CHAINS.items():
    if not _v:
        raise RuntimeError(f"No usable LLM for step '{_k}'. Check API keys.")


# ----- Orchestrator (plans the swarm) -----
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
        "Output a concise markdown plan under 450 words with: "
        "1) Objective restatement "
        "2) Agents to engage (subset of the pool) "
        "3) Ordered tasks (what each agent must produce) "
        "4) Suggested task descriptions the specialists will follow "
        "5) Human input needed (if any) "
        "6) Done definition. "
        "No JSON. No tool traces. No long essays."
    ),
    llm=CHAINS["plan"][0],
    tools=[],
    allow_delegation=False,
    verbose=False,
    max_iter=4,
)

# The researcher has NO tools: web search is done in plain Python (Assistant_daily.py)
# and the snippets are handed over as text. This avoids model tool-call parse errors
# and removes many slow LLM round trips.
researcher = Agent(
    role="R&D Intelligence Researcher",
    goal="Turn the supplied web-search snippets into a compact, honest research brief",
    backstory=(
        "Specialist researcher. Use ONLY facts found in the supplied search snippets "
        "for any number, date or claim, and cite the URL. Anything from your own memory "
        "must be tagged (unverified). If the snippets are missing, say so plainly. "
        "Bullets only. No meta-commentary."
    ),
    llm=CHAINS["research"][0],
    tools=[],
    allow_delegation=False,
    verbose=False,
    max_iter=3,
)

writer = Agent(
    role="Content and Documentation Writer",
    goal="Execute writing tasks assigned by the orchestrator plan",
    backstory=(
        "Specialist writer. Follow the task description exactly. "
        "Output ONLY the artifact requested. Never invent statistics: use only "
        "figures present in the research brief and keep its (unverified) tags. "
        "No JSON, no planning narration."
    ),
    llm=CHAINS["write"][0],
    tools=[],
    allow_delegation=False,
    verbose=False,
    max_iter=3,
)

report_writer = Agent(
    role="Validation and Next-Steps Analyst",
    goal="Execute validation/reporting tasks assigned by the orchestrator plan",
    backstory=(
        "Specialist analyst. Third-person markdown: Executive Summary, Score (0-100), "
        "Findings, Risks, Recommendations, Bottom Line. "
        "Flag every claim that lacks a source URL or is tagged (unverified). No fluff."
    ),
    llm=CHAINS["validate"][0],
    tools=[],
    allow_delegation=False,
    verbose=False,
    max_iter=3,
)
