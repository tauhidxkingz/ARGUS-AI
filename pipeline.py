from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain

def run_research_pipeline(topic: str):
    # Dictionary for storing pipeline data
    state = {}

    # Step 1: Search Agent
    print("\n" + "=" * 50)
    print("Search agent working")
    print("=" * 50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user", f"Find recent, reliable, and detailed information about: {topic}")]
    })
    
    # Save search output to state
    state["search_result"] = search_result["messages"][-1].content
    print("\nsearch result:\n", state["search_result"])

    # Step 2: Reader Agent
    print("\n" + "=" * 50)
    print("reader agent is scraping top resources")
    print("=" * 50)

    reader_agent = build_reader_agent()
    
    # Properly format the combined message string
    reader_prompt = (
        f"Based on the following search result about '{topic}', "
        f"pick the most relevant URLs and scrape them for deeper content:\n\n"
        f"{state['search_result']}"
    )

    reader_result = reader_agent.invoke({
        "messages": [("user", reader_prompt)]
    })

    # FIX: Store the scraped content inside state['scraped_content']
    state["scraped_content"] = reader_result["messages"][-1].content

    print("\nreader result:\n", reader_result["messages"][-1].content)
    print("\nscraped content:\n", state["scraped_content"])

    # Step 3: Writer Chain
    print("\n" + "=" * 50)
    print("WRITER CHAIN")
    print("=" * 50)

    research_combined = (
        f"SEARCH RESULTS:\n{state['search_result']}\n\n"
        f"SCRAPED CONTENT:\n{state['scraped_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topics": topic,
        "research": research_combined
    })

    print("\nfinal report:\n", state["report"])

    # Step 4: Critic Chain
    print("\n" + "=" * 50)
    print("CRITIC REPORT")
    print("=" * 50)

    state["feedback"] = critic_chain.invoke({
        "report": state["report"]
    })

    print("\nfeedback:\n", state["feedback"])

    return state


if __name__ == "__main__":
    topic = input("enter a topic to research: ")
    run_research_pipeline(topic)