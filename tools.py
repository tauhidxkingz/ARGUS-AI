from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
   """search the web for recent and reliable information on a topic. returns title, URLs and snippets."""
   results = tavily_client.search(query=query,max_results=5)
       
   out = []
   for r in results["results"]:
       out.append(
         f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'] [:300]}\n"
       )
   return "\n.-----\n".join(out)

print(web_search.invoke({"query": "whats the recent news of war?"}))

@tool
def web_scrape(url: str) -> str:
   """scrape a webpage for content."""
   try:
      response = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
      soup = BeautifulSoup(response.text, "html.parser")
      for tag in soup(["script", "style", "nav", "footer"]):
         tag.decompose()
      return soup.get_text(separator="\n", strip=True)[:3000]
   except Exception as e:
      return f"could not scrape URL: {str(e)}"
print(web_scrape.invoke({"url":"https://apnews.com/hub/iran"}))