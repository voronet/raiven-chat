"""Skill registry. To add a skill, write an async function and decorate it:

    @skill("name", "when the model should use it", {"arg": "what the arg is"})
    async def my_skill(arg): return {"text": "...context for the model...", "sources": [{"title": "", "url": ""}]}

The router in server.py reads the descriptions automatically; nothing else to wire up.
"""
import asyncio
import httpx
from bs4 import BeautifulSoup

REGISTRY = {}
UA = {"User-Agent": "rAIven/1.0 (self-hosted assistant)"}


def skill(name, description, args):
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "description": description, "args": args}
        return fn
    return deco


def describe():
    return "\n".join(f'- {n}: {s["description"]} Args: {s["args"]}' for n, s in REGISTRY.items())


async def run(name, args):
    return await REGISTRY[name]["fn"](**args)


async def _page_text(c, url, limit=3000):
    try:
        r = await c.get(url)
        if "html" not in r.headers.get("content-type", ""):
            return ""
        soup = BeautifulSoup(r.text, "html.parser")
        for t in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
            t.decompose()
        return " ".join(soup.get_text(" ").split())[:limit]
    except Exception:
        return ""


@skill("web_search", "Search the web for news, current events, prices, recent or niche facts, anything that may have changed recently.",
       {"query": "search query"})
async def web_search(query):
    from ddgs import DDGS
    res = await asyncio.to_thread(lambda: list(DDGS().text(query, max_results=5)))
    async with httpx.AsyncClient(headers=UA, timeout=8, follow_redirects=True) as c:
        pages = await asyncio.gather(*[_page_text(c, r["href"]) for r in res[:2]])
    parts, src = [], []
    for i, r in enumerate(res):
        body = pages[i] if i < len(pages) and pages[i] else r.get("body", "")
        parts.append(f'[{i+1}] {r["title"]} ({r["href"]})\n{body}')
        src.append({"title": r["title"], "url": r["href"]})
    return {"text": "\n\n".join(parts) or "No results.", "sources": src}


@skill("wikipedia", "Look up encyclopedic facts: people, places, history, science, definitions.",
       {"query": "topic or article title"})
async def wikipedia(query):
    api = "https://en.wikipedia.org/w/api.php"
    parts, src = [], []
    async with httpx.AsyncClient(headers=UA, timeout=10) as c:
        s = await c.get(api, params={"action": "query", "list": "search", "srsearch": query, "srlimit": 2, "format": "json"})
        for h in s.json()["query"]["search"]:
            e = await c.get(api, params={"action": "query", "prop": "extracts", "explaintext": 1, "titles": h["title"],
                                         "redirects": 1, "format": "json"})
            page = next(iter(e.json()["query"]["pages"].values()))
            url = "https://en.wikipedia.org/wiki/" + h["title"].replace(" ", "_")
            parts.append(f'{page["title"]} ({url})\n{(page.get("extract") or "")[:4000]}')
            src.append({"title": page["title"] + " - Wikipedia", "url": url})
    return {"text": "\n\n".join(parts) or "No results.", "sources": src}
