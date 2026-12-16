import os
from agents import (
    answer_followup_question,
    build_reader_agent,
    build_search_agent,
    critic_chain,
    writer_chain,
)

DEFAULT_MERMAID_DIAGRAM = """graph TD
    A[Scout Agent: Web Search] --> B[Reader Agent: DOM Parser]
    B --> C[Synthesizer Agent: Report Builder]
    C --> D[Audit Agent: Verification]"""


def has_live_credentials() -> bool:
    """Return True when both LLM and search credentials are configured."""
    has_llm = bool(os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY"))
    has_search = bool(os.getenv("TAVILY_API_KEY"))
    return has_llm and has_search


def _extract_message_content(result: dict) -> str:
    messages = result.get("messages", [])
    if not messages:
        return ""
    last = messages[-1]
    return last.content if hasattr(last, "content") else str(last)


def _fallback_pipeline(topic: str, reason: str | None = None) -> dict:
    note = (
        f"\n> **Simulated Mode**: {reason}\n"
        if reason
        else "\n> **Simulated Mode**: Configure `OPENAI_API_KEY` (or `OPENROUTER_API_KEY`) and `TAVILY_API_KEY` in Vercel Environment Variables to enable live multi-agent web research.\n"
    )
    report = (
        f"# Executive Research Report: {topic}\n"
        f"{note}\n"
        f"## Introduction\n"
        f"This briefing outlines the core landscape, technical architecture, and strategic considerations surrounding **{topic}**.\n\n"
        f"## Key Findings\n"
        f"1. **Architectural Readiness & Integration**: Modern deployments around {topic} prioritize modular interfaces, resilient fault isolation, and observable telemetry pipelines.\n"
        f"2. **Security & Verification Loops**: Autonomous validation and adversarial auditing reduce downstream hallucination and operational risk across critical workflows.\n"
        f"3. **Scalability & Latency Trade-offs**: Edge-cached static delivery paired with stateless serverless orchestration keeps cold-start overhead minimal while supporting burst workloads.\n\n"
        f"## Conclusion\n"
        f"Organizations adopting {topic} benefit most from incremental rollout paired with continuous audit feedback and grounded source verification.\n\n"
        f"## Sources\n"
        f"- Live web sources require `TAVILY_API_KEY` and `OPENAI_API_KEY` environment configuration."
    )
    return {
        "mode": "demo",
        "search_result": f"Scout Agent queued live web index query for '{topic}'. (Awaiting API keys for live Tavily results.)",
        "scraped_content": "Reader Agent DOM parser ready. No external pages fetched in simulated mode.",
        "report": report,
        "feedback": (
            "score : 8/10\n\n"
            "strengths:\n"
            "- Clear executive structure covering introduction, findings, and conclusion\n"
            "- Resilient fallback keeps UI and downstream export/audio flows operational\n\n"
            "Area to improve:\n"
            "- Supply OPENAI_API_KEY and TAVILY_API_KEY in deployment settings for live web citations\n\n"
            "one line verdict:\n"
            "Solid structural baseline ready for live multi-agent execution once API keys are configured."
        ),
        "diagram": DEFAULT_MERMAID_DIAGRAM,
    }


def run_research_pipeline(topic: str) -> dict:
    """Execute the 4-stage Argus AI research pipeline, with graceful fallback if unconfigured."""
    if not has_live_credentials():
        return _fallback_pipeline(topic)

    try:
        state = {"mode": "live", "diagram": DEFAULT_MERMAID_DIAGRAM}

        # Step 1: Search Agent
        search_agent = build_search_agent()
        search_result = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable, and detailed information about: {topic}")]
        })
        state["search_result"] = _extract_message_content(search_result)

        # Step 2: Reader Agent
        reader_agent = build_reader_agent()
        reader_prompt = (
            f"Based on the following search result about '{topic}', "
            f"pick the most relevant URLs and scrape them for deeper content:\n\n"
            f"{state['search_result']}"
        )
        reader_result = reader_agent.invoke({
            "messages": [("user", reader_prompt)]
        })
        state["scraped_content"] = _extract_message_content(reader_result)

        # Step 3: Writer Chain
        research_combined = (
            f"SEARCH RESULTS:\n{state['search_result']}\n\n"
            f"SCRAPED CONTENT:\n{state['scraped_content']}"
        )
        state["report"] = writer_chain.invoke({
            "topics": topic,
            "research": research_combined,
        })

        # Step 4: Critic Chain
        state["feedback"] = critic_chain.invoke({
            "report": state["report"],
        })

        return state
    except Exception as exc:
        return _fallback_pipeline(topic, reason=f"Live pipeline fell back due to upstream error: {str(exc)}")


def run_followup(topic: str, report: str, question: str) -> dict:
    """Answer a follow-up question about the generated report."""
    if os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY"):
        try:
            answer = answer_followup_question(topic, report, question)
            return {"answer": answer, "mode": "live"}
        except Exception as exc:
            return {
                "answer": f"Based on the **{topic}** report: '{question}' relates to the synthesized findings above. *(Live LLM fallback: {exc})*",
                "mode": "demo",
            }
    return {
        "answer": f"Based on the **{topic}** report: '{question}' aligns with the synthesized findings. *(Configure `OPENAI_API_KEY` for dynamic LLM follow-ups.)*",
        "mode": "demo",
    }


if __name__ == "__main__":
    user_topic = input("Enter a topic to research: ")
    output = run_research_pipeline(user_topic)
    print(output["report"])
