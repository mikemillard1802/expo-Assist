# Assistant_daily.py
# Local Orchestrator Assistant — plan, human gate, then specialists
# LLM routing lives in Assistant_agents.py (Groq -> OpenRouter free Nemotron/Gemma -> HF)

import os
from datetime import datetime

from crewai import Crew, Process, Task

from Assistant_agents import (
    orchestrator,
    researcher,
    writer,
    report_writer,
    RESEARCHER_LLM_CHAIN,
)

today_date = datetime.now().strftime("%Y-%m-%d")
daily_folder = f"./daily_artifacts/{today_date}"
os.makedirs(daily_folder, exist_ok=True)

# --- Phase 1: Orchestrator plans the swarm ---
plan_task = Task(
    description=(
        "Human goal:\n{goal}\n\n"
        "Design a swarm plan using only: Researcher, Writer, Validation Analyst. "
        "Write task descriptions those agents should follow. "
        "Call out any information the human should provide before execution."
    ),
    expected_output="Markdown swarm plan with objective, agents, ordered tasks, human checkpoints, done definition",
    agent=orchestrator,
)

# --- Phase 2: Specialists execute (descriptions are filled in by run_execution) ---
research_task = Task(
    description="Placeholder: replaced in run_execution().",
    expected_output="Research bullets with sources when possible",
    agent=researcher,
)

write_task = Task(
    description="Placeholder: replaced in run_execution().",
    expected_output="Writer deliverable only",
    agent=writer,
    context=[research_task],
)

validate_task = Task(
    description="Placeholder: replaced in run_execution().",
    expected_output="Markdown validation report",
    agent=report_writer,
    context=[research_task, write_task],
)


def run_planner(goal: str) -> str:
    plan_crew = Crew(
        agents=[orchestrator],
        tasks=[plan_task],
        process=Process.sequential,
        verbose=True,
        memory=False,
    )
    return str(plan_crew.kickoff(inputs={"goal": goal}))


def run_execution(goal: str, plan: str) -> str:
    # The plan is injected directly into each description. We do NOT pass `inputs`
    # to kickoff here: CrewAI would try to interpolate any {braces} in the LLM-written
    # plan (JSON snippets, code, etc.) and raise a KeyError.
    research_task.description = (
        f"Human goal:\n{goal}\n\nOrchestrator plan:\n{plan}\n\n"
        "Execute the research portion of the plan. "
        "If none, give a short note and 3 context bullets."
    )
    write_task.description = (
        f"Human goal:\n{goal}\n\nOrchestrator plan:\n{plan}\n\n"
        "Use the research output provided as context. "
        "Execute the writing portion of the plan. Output only the artifact(s)."
    )
    validate_task.description = (
        f"Human goal:\n{goal}\n\nOrchestrator plan:\n{plan}\n\n"
        "Use the research and writer outputs provided as context. "
        "Produce the validation / next-steps report."
    )

    # Try each researcher LLM in turn; a tool-call parse failure on one model
    # (e.g. Groq output_parse_failed) should not kill the whole run.
    last_err = None
    for llm in RESEARCHER_LLM_CHAIN:
        researcher.llm = llm
        exec_crew = Crew(
            agents=[researcher, writer, report_writer],
            tasks=[research_task, write_task, validate_task],
            process=Process.sequential,
            verbose=True,
            memory=False,
        )
        try:
            return str(exec_crew.kickoff())
        except Exception as e:
            last_err = e
            print(f"[retry] researcher LLM {getattr(llm, 'model', llm)} failed: {e}")
    raise RuntimeError(f"All researcher LLMs failed. Last error: {last_err}")


def deep_research(goal: str, auto_confirm: bool = True) -> str:
    """
    Non-interactive entry point for the Streamlit app.
    Runs the full plan -> execute pipeline without prompting for input.
    """
    plan = run_planner(goal)

    out_path = f"{daily_folder}/swarm_plan_{datetime.now().strftime('%H-%M-%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Swarm Plan\n\nGoal: {goal}\n\n{plan}\n")

    if not auto_confirm:
        return plan  # planning-only mode

    result = run_execution(goal, plan)

    out_path = f"{daily_folder}/assistant_output_{datetime.now().strftime('%H-%M-%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Assistant Output\n\nGoal: {goal}\n\n## Plan\n{plan}\n\n## Result\n{result}\n")

    return result


def quick_search(query: str) -> str:
    """
    Lightweight DuckDuckGo search for the Streamlit 'search:' box —
    no crew, no LLM, just raw snippets.
    """
    import requests
    from html.parser import HTMLParser

    headers = {"User-Agent": "Mozilla/5.0"}
    params = {"q": query, "kl": "us-en"}
    resp = requests.get(
        "https://html.duckduckgo.com/html/",
        params=params,
        headers=headers,
        timeout=10,
    )
    if resp.status_code != 200:
        return f"Search unavailable (HTTP {resp.status_code})."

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
        return "No results found."

    return "\n".join(f"- {s}" for s in snippets)


if __name__ == "__main__":
    print("=" * 60)
    print("LOCAL ORCHESTRATOR ASSISTANT")
    print("=" * 60)

    user_goal = input("\nGoal: ").strip()
    if not user_goal:
        user_goal = "Plan and draft an approach for a local agentic project assistant"

    print("\n--- Phase 1: Orchestrator planning ---\n")
    plan = run_planner(user_goal)
    print(plan)

    plan_path = f"{daily_folder}/swarm_plan_{datetime.now().strftime('%H-%M')}.md"
    with open(plan_path, "w", encoding="utf-8") as f:
        f.write(f"# Swarm Plan\n\nGoal: {user_goal}\n\n{plan}\n")
    print(f"\nPlan saved: {plan_path}")

    # Human-in-the-loop gate
    print("\n" + "-" * 60)
    extra = input("Additional human input for the team (or Enter to skip): ").strip()
    if extra:
        plan = plan + f"\n\n## Human input\n{extra}\n"

    confirm = input("Run specialist swarm on this plan? (y/n): ").strip().lower()
    if confirm != "y":
        print("Stopped after planning. Edit the plan file and re-run when ready.")
        raise SystemExit(0)

    print("\n--- Phase 2: Specialist execution ---\n")
    result = run_execution(user_goal, plan)

    out_path = f"{daily_folder}/assistant_output_{datetime.now().strftime('%H-%M')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Assistant Output\n\nGoal: {user_goal}\n\n## Plan\n{plan}\n\n## Result\n{result}\n")
    print(f"\nSaved: {out_path}")
    print("Done.")
