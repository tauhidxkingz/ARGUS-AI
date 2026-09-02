import os
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, web_scrape
from dotenv import load_dotenv
load_dotenv()   

#model setup
llm = ChatOpenAI(model="openrouter/free",api_key=os.getenv("OPENAI_API_KEY"),
base_url="https://openrouter.ai/api/v1")


#1st agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search])

#2nd agent
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[web_scrape])
        
#writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "you are an expert research writer. write clear , structured and insightful reports."),
    ("human", """write a detailed research report on below.and

Topics: {topics}")

Research gathered: {research}

Structured the report as:
- Introduction
- Key Findings (minimum 3 well explained  points)
- Conclusion
- sources (list all URLs found in the research)

be detailed , factual and professional."""),

])
    
writer_chain = writer_prompt | llm | StrOutputParser()

#critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "you are a sharp and constructive research critic. Be honest and specific about weaknesses."),
    ("human", """Review this report and and evaluate it strictly.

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

critic_chain = critic_prompt | llm | StrOutputParser()

