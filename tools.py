import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

_tavily_client = None


def _get_tavily_client() -> TavilyClient:
    """Lazily initialize TavilyClient so importing tools never fails without API keys."""
    global _tavily_client
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY environment variable is not set.")
    if _tavily_client is None:
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns title, URLs and snippets."""
    try:
        client = _get_tavily_client()
        results = client.search(query=query, max_results=5)
        out = []
        for r in results.get("results", []):
            out.append(
                f"Title: {r.get('title', 'Untitled')}\n"
                f"URL: {r.get('url', '')}\n"
                f"Snippet: {r.get('content', '')[:300]}\n"
            )
        return "\n.-----\n".join(out) if out else "No search results found."
    except Exception as e:
        return f"Search error: {str(e)}"


@tool
def web_scrape(url: str) -> str:
    """Scrape a webpage for content."""
    try:
        response = requests.get(
            url,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0 (compatible; ArgusAI/4.0)"},
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"


if __name__ == "__main__":
    print(web_search.invoke({"query": "latest AI multi-agent research"}))
