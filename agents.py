import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from tools import web_scrape, web_search

load_dotenv()


def get_llm() -> ChatOpenAI:
    """Lazily instantiate the ChatOpenAI client so module imports never fail without keys."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY (or OPENROUTER_API_KEY) environment variable is not set.")
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "openrouter/free"),
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
    )


def build_search_agent():
    """Build the Scout agent equipped with Tavily web search."""
    return create_agent(
        model=get_llm(),
        tools=[web_search],
    )


def build_reader_agent():
    """Build the Reader agent equipped with webpage scraping."""
    return create_agent(
        model=get_llm(),
        tools=[web_scrape],
    )


writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured, and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topics: {topics}

Research gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual, and professional."""),
])

writer_chain = RunnableLambda(lambda inputs: (writer_prompt | get_llm() | StrOutputParser()).invoke(inputs))

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific about weaknesses."),
    ("human", """Review this report and evaluate it strictly.

Report:
{report}

Respond in this exact format:

score : x/10

strengths:
- ...
- ...

Area to improve:
- ...
- ...

one line verdict:
..."""),
])

critic_chain = RunnableLambda(lambda inputs: (critic_prompt | get_llm() | StrOutputParser()).invoke(inputs))

followup_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are Argus AI, an executive research assistant. Answer follow-up questions concisely and accurately based on the provided report."),
    ("human", """Topic: {topic}

Report:
{report}

Question: {question}"""),
])


def answer_followup_question(topic: str, report: str, question: str) -> str:
    """Answer a follow-up question grounded in the synthesized report."""
    chain = followup_prompt | get_llm() | StrOutputParser()
    return chain.invoke({"topic": topic, "report": report, "question": question})
