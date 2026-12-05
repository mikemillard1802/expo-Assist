# Assistant_daily.py
# Orchestrator Assistant: plan -> web search (plain Python) -> research -> write -> validate
#
# Design notes
# * Web search runs in plain Python (ddgs package), NOT as an LLM tool. DuckDuckGo's HTML
#   endpoint returns HTTP 202 to cloud IPs, and tool calls were the slowest/flakiest part.
# * Every step is its own one-task crew with its own model fallback chain, so a failure
#   (rate limit, timeout, parse error) retries only that step, and the REAL error is kept.
# * Inputs are clipped: Groq's free tier rejects any request over ~8K tokens/minute.

import os
import time
from datetime import datetime
from html.parser import HTMLParser

import requests
from crewai import Crew, Process, Task

from Assistant_agents import (
    CHAINS,
    orchestrator,
    researcher,
    writer,
    report_writer,
)

today_date = datetime.now().strftime("%Y-%m-%d")
daily_folder = f"./daily_artifacts/{today_date}"
os.makedirs(daily_folder, exist_ok=True)

MAX_PLAN_CHARS = 2500
MAX_SEARCH_CHARS = 4500
MAX_RESEARCH_CHARS = 4500
MAX_DRAFT_CHARS = 5000

# --- Phase 1: Orchestrator plan task ---
plan_task = Task(
    description=(
        "Human goal:\n{goal}\n\n"
        "Design a swarm plan using only: Researcher, Writer, Validation Analyst. "
        "Write task descriptions those agents should follow. "
        "Call out any information the human should provide before execution. "
        "Keep the whole plan under 450 words."
    ),
    expected_output="Markdown swarm plan with objective, agents, ordered tasks, human checkpoints, done definition",
    agent=orchestrator,
)


def _clip(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "\n…(clipped)"


# ───────────────────────── web search (plain Python) ─────────────────────────
class _SnippetParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results, self._capture, self._current = [], False, []

    def handle_starttag(self, tag, attrs):
        if tag == "a" and "result__snippet" in dict(attrs).get("class", ""):
            self._capture, self._current = True, []

    def handle_endtag(self, tag):
        if self._capture and tag == "a":
            self.results.append("".join(self._current).strip())
            self._capture = False

    def handle_data(self, data):
        if self._capture:
            self._current.append(data)


def web_search(query: str, max_results: int = 6):
    """Returns (lines, error). Tries the ddgs package first, then the HTML endpoint."""
    errors = []
    try:
        try:
            from ddgs import DDGS
        except ImportError:  # older package name
            from duckduckgo_search import DDGS
        hits = DDGS(timeout=10).text(query, max_results=max_results) or []
        lines = []
        for h in hits:
            body = (h.get("body") or "").strip()
            if body:
                lines.append(f"- {(h.get('title') or '').strip()}: {body} [{(h.get('href') or '').strip()}]")
        if lines:
            return lines, None
        errors.append("ddgs: no results")
    except Exception as e:
        errors.append(f"ddgs: {str(e)[:200]}")

    try:
        resp = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query, "kl": "us-en"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        if resp.status_code == 200:
            p = _SnippetParser()
            p.feed(resp.text)
            lines = [f"- {s}" for s in p.results[:max_results] if s]
            if lines:
                return lines, None
            errors.append("html: no snippets")
        else:
            errors.append(f"html: HTTP {resp.status_code}")
    except Exception as e:
        errors.append(f"html: {str(e)[:200]}")

    return [], "; ".join(errors)


def quick_search(query: str) -> str:
    """Used by the Streamlit 'search:' box: raw snippets, no crew."""
    lines, err = web_search(query, max_results=10)
    return "\n".join(lines) if lines else f"No results ({err})."


def make_queries(goal: str, used: list) -> list:
    """Ask a small model for 4 short search queries; fall back to simple heuristics."""
    base = " ".join(goal.split())[:120]
    fallback = [base, f"{base} 2026 forecast", f"{base} Gartner IDC market share", f"{base} latest news"]
    prompt = (
        "Write 4 short web search queries (3-8 words each, one per line, no numbering, no quotes) "
        f"to research this goal with current 2026 data:\n{goal[:600]}"
    )
    for llm in CHAINS["query"]:
        try:
            out = str(llm.call(prompt))
            qs = [q.strip(" -*0123456789.\"'") for q in out.splitlines()]
            qs = [q for q in qs if 3 <= len(q) <= 120][:4]
            if len(qs) >= 2:
                used.append(f"queries: {llm.model}")
                return qs
        except Exception as e:
            print(f"[query-maker] {getattr(llm, 'model', llm)} failed: {str(e)[:200]}")
    return fallback


def gather_search_context(goal: str, used: list):
    """Returns (context_text, search_ok)."""
    seen, lines, errs = set(), [], []
    for q in make_queries(goal, used):
        found, err = web_search(q, max_results=6)
        if err:
            errs.append(f"'{q}': {err}")
        for ln in found:
            if ln not in seen:
                seen.add(ln)
                lines.append(ln)
        time.sleep(1.5)
    if not lines:
        print("[search] all queries failed:", errs)
        return (
            "LIVE WEB SEARCH UNAVAILABLE for this run. Do NOT present any figure as verified.",
            False,
        )
    return _clip("\n".join(lines), MAX_SEARCH_CHARS), True


# ───────────────────────── step runner with per-step fallback ─────────────────────────
def _run_step(agent, description: str, expected: str, chain: list, label: str, used: list) -> str:
    errors = []
    for llm in chain:
        agent.llm = llm
        task = Task(description=description, expected_output=expected, agent=agent)
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False, memory=False)
        model = getattr(llm, "model", str(llm))
        try:
            # no `inputs` on purpose: the text may contain {braces} that CrewAI would try to interpolate
            out = str(crew.kickoff()).strip()
            if out:
                used.append(f"{label}: {model}")
                return out
            errors.append(f"{model}: empty response")
        except Exception as e:
            errors.append(f"{model}: {str(e)[:300]}")
            print(f"[{label}] {model} failed: {str(e)[:300]}")
        time.sleep(2)
    raise RuntimeError(f"Step '{label}' failed on every model:\n" + "\n".join(errors))


def run_planner(goal: str, used: list = None) -> str:
    used = used if used is not None else []
    errors = []
    for llm in CHAINS["plan"]:
        orchestrator.llm = llm
        crew = Crew(agents=[orchestrator], tasks=[plan_task], process=Process.sequential, verbose=False, memory=False)
        try:
            out = str(crew.kickoff(inputs={"goal": goal})).strip()
            if out:
                used.append(f"plan: {llm.model}")
                return out
            errors.append(f"{llm.model}: empty response")
        except Exception as e:
            errors.append(f"{llm.model}: {str(e)[:300]}")
            print(f"[plan] {llm.model} failed: {str(e)[:300]}")
    raise RuntimeError("Planner failed on every model:\n" + "\n".join(errors))


def run_execution(goal: str, plan: str, used: list = None) -> str:
    used = used if used is not None else []
    plan_short = _clip(plan, MAX_PLAN_CHARS)

    # 1) search in plain Python
    search_ctx, search_ok = gather_search_context(goal, used)
    used.append(f"search: {'live results' if search_ok else 'UNAVAILABLE'}")

    # 2) research brief
    research = _run_step(
        researcher,
        description=(
            f"Human goal:\n{goal}\n\nPlan (abridged):\n{plan_short}\n\n"
            f"WEB SEARCH SNIPPETS (the only source you may treat as verified):\n{search_ctx}\n\n"
            "Write a research brief of at most 450 words, bullets only. Every number or claim must "
            "come from the snippets and end with its [URL]. Anything from memory must end with "
            "(unverified). If snippets are unavailable, say so in the first line."
        ),
        expected="Compact research bullets with source URLs",
        chain=CHAINS["research"], label="research", used=used,
    )

    # 3) draft
    draft = _run_step(
        writer,
        description=(
            f"Human goal:\n{goal}\n\nPlan (abridged):\n{plan_short}\n\n"
            f"RESEARCH BRIEF:\n{_clip(research, MAX_RESEARCH_CHARS)}\n\n"
            "Write the requested deliverable (market analysis + Executive Summary) in at most 800 words. "
            "Use only figures from the research brief and keep any (unverified) tags. "
            "Finish every table and section you start."
        ),
        expected="Writer deliverable only",
        chain=CHAINS["write"], label="write", used=used,
    )

    # 4) validation
    report = _run_step(
        report_writer,
        description=(
            f"Human goal:\n{goal}\n\n"
            f"Live web search worked: {search_ok}\n\n"
            f"RESEARCH BRIEF:\n{_clip(research, 3500)}\n\n"
            f"DRAFT:\n{_clip(draft, MAX_DRAFT_CHARS)}\n\n"
            "Validate the draft against the brief in at most 400 words: score 0-100, unsupported or "
            "(unverified) claims, stale data (anything older than 2026), risks, concrete next steps."
        ),
        expected="Markdown validation report",
        chain=CHAINS["validate"], label="validate", used=used,
    )

    banner = ""
    if not search_ok:
        banner = (
            "> ⚠️ **Live web search was unavailable.** Figures below come from model memory and are "
            "**unverified**. Do not rely on them without checking sources.\n\n"
        )
    footer = "\n\n---\n_Models used: " + " · ".join(used) + "_\n"
    return (
        f"{banner}## Research brief\n{research}\n\n## Draft\n{draft}\n\n## Validation\n{report}{footer}"
    )


def deep_research(goal: str, auto_confirm: bool = True) -> str:
    """Non-interactive entry point for the Streamlit app."""
    used = []
    plan = run_planner(goal, used)

    out_path = f"{daily_folder}/swarm_plan_{datetime.now().strftime('%H-%M-%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Swarm Plan\n\nGoal: {goal}\n\n{plan}\n")

    if not auto_confirm:
        return plan

    result = run_execution(goal, plan, used)

    out_path = f"{daily_folder}/assistant_output_{datetime.now().strftime('%H-%M-%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Assistant Output\n\nGoal: {goal}\n\n## Plan\n{plan}\n\n## Result\n{result}\n")
    return result


if __name__ == "__main__":
    print("=" * 60)
    print("ORCHESTRATOR ASSISTANT")
    print("=" * 60)
    user_goal = input("\nGoal: ").strip() or "Plan and draft an approach for a local agentic project assistant"

    print("\n--- Phase 1: Orchestrator planning ---\n")
    used_models = []
    plan = run_planner(user_goal, used_models)
    print(plan)

    extra = input("\nAdditional human input for the team (or Enter to skip): ").strip()
    if extra:
        plan += f"\n\n## Human input\n{extra}\n"
    if input("Run specialist swarm on this plan? (y/n): ").strip().lower() != "y":
        raise SystemExit(0)

    print("\n--- Phase 2: Specialist execution ---\n")
    print(run_execution(user_goal, plan, used_models))
