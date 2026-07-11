"""
research_agent.py

Runs API-toolkit research across the 100-app set. For each app it:
  1. searches the web for the developer / auth docs
  2. fetches the most relevant page(s) as evidence
  3. asks an LLM to fill a fixed JSON schema, grounded ONLY in that evidence
  4. records a confidence score and the evidence URL

Output: data/results.json  (one object per app, same schema every time)

Run:
    export GROQ_API_KEY=your_key
    python agent/research_agent.py
    python agent/research_agent.py --limit 20      run only the first 20
    python agent/research_agent.py --only 41,81     run specific app ids
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from ddgs import DDGS

ROOT = Path(__file__).resolve().parent.parent
APPS_FILE = ROOT / "data" / "apps.json"
OUT_FILE = ROOT / "data" / "results.json"
CACHE_FILE = ROOT / "data" / "_cache.json"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")

SCHEMA_KEYS = [
    "category_desc",
    "auth_method",
    "self_serve",
    "api_surface",
    "existing_mcp",
    "buildable",
    "blocker",
    "evidence_url",
    "confidence",
    "notes",
]

SYSTEM = """You are an API-integration research analyst. You decide whether a SaaS app
can be turned into an agent toolkit today. Answer ONLY from the evidence text provided.
If the evidence does not support a field, say "unknown" and lower the confidence.
Never invent a docs URL. Return STRICT JSON, no markdown, no preamble."""

PROMPT = """App: {app}
Category: {category}
Hint URL: {hint}

Evidence gathered from the web (title :: url :: snippet/text):
{evidence}

Return a JSON object with EXACTLY these keys:
- category_desc: one line, what the app does
- auth_method: one of "OAuth2", "API key", "Basic", "Token", "Other", or a short combo
- self_serve: "self-serve" if a developer can get credentials free/trial themselves,
  "gated" if it needs a paid plan / admin approval / sales or partnership contact,
  or "unknown"
- api_surface: "REST", "GraphQL", "REST+GraphQL", "SDK-only", "none", or "unknown",
  plus a rough size hint if visible (e.g. "REST, broad")
- existing_mcp: "yes", "no", or "unknown" (is there an official/known MCP server)
- buildable: "yes" (could be an agent toolkit today), "partial", or "no"
- blocker: the single main blocker if not fully buildable, else "none"
- evidence_url: the single best URL from the evidence that backs this
- confidence: integer 0-100, how sure you are given the evidence
- notes: max 15 words, anything a reviewer should know

JSON only."""


def load_apps():
    return json.loads(APPS_FILE.read_text())


def load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    return {}


def save_cache(cache):
    CACHE_FILE.write_text(json.dumps(cache, indent=2))


def web_search(query, k=4):
    """Return a list of {title, url, body} results. No API key needed."""
    try:
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=k))
    except Exception as e:
        print(f"  search failed: {e}", file=sys.stderr)
        return []


def fetch_text(url, limit=4000):
    """Fetch a page and return stripped visible text, truncated."""
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0 research-agent"})
        html = r.text
        html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:limit]
    except Exception:
        return ""


def gather_evidence(app):
    """Build a compact evidence block from search + one doc fetch."""
    name = app["app"]
    queries = [
        f"{name} API authentication OAuth API key developer docs",
        f"{name} MCP server model context protocol",
    ]
    seen, results = set(), []
    for q in queries:
        for hit in web_search(q, k=3):
            url = hit.get("href") or hit.get("url") or ""
            if not url or url in seen:
                continue
            seen.add(url)
            results.append(hit)
    lines = []
    for i, hit in enumerate(results[:6]):
        url = hit.get("href") or hit.get("url") or ""
        title = hit.get("title", "")
        body = hit.get("body", "")
        extra = fetch_text(url, 1500) if i < 2 else ""
        lines.append(f"- {title} :: {url} :: {body} {extra}".strip())
    return "\n".join(lines) if lines else "No results found."


def _call_anthropic(app, evidence):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    body = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 700,
        "temperature": 0,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": PROMPT.format(
            app=app["app"], category=app["category"],
            hint=app["hint"], evidence=evidence)}],
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    for attempt in range(6):
        r = requests.post(ANTHROPIC_URL, headers=headers, json=body, timeout=60)
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 0)) or (2 ** attempt)
            print(f"  rate limited, waiting {wait:.0f}s", file=sys.stderr)
            time.sleep(wait + 1)
            continue
        r.raise_for_status()
        text = "".join(b["text"] for b in r.json()["content"] if b["type"] == "text")
        text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(text)
    raise RuntimeError("rate limited after 6 retries")


def _call_groq(app, evidence):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set")
    payload = {
        "model": GROQ_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT.format(
                app=app["app"], category=app["category"],
                hint=app["hint"], evidence=evidence)},
        ],
    }
    for attempt in range(6):
        r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"},
                          json=payload, timeout=60)
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 0)) or (2 ** attempt) * 3
            print(f"  rate limited, waiting {wait:.0f}s", file=sys.stderr)
            time.sleep(wait + 1)
            continue
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        time.sleep(float(os.getenv("PACE_SECONDS", "2")))
        return json.loads(content)
    raise RuntimeError("rate limited after 6 retries")


def call_llm(app, evidence):
    if PROVIDER == "groq":
        return _call_groq(app, evidence)
    return _call_anthropic(app, evidence)


def normalize(app, raw):
    row = {"id": app["id"], "app": app["app"], "category": app["category"], "hint": app["hint"]}
    for k in SCHEMA_KEYS:
        row[k] = raw.get(k, "unknown")
    try:
        row["confidence"] = int(row["confidence"])
    except (ValueError, TypeError):
        row["confidence"] = 0
    return row


def research_one(app, cache):
    cid = str(app["id"])
    if cid in cache:
        return cache[cid]
    print(f"[{app['id']:>3}] {app['app']}")
    evidence = gather_evidence(app)
    try:
        raw = call_llm(app, evidence)
        row = normalize(app, raw)
    except Exception as e:
        print(f"  LLM error: {e}", file=sys.stderr)
        row = normalize(app, {"notes": f"error: {e}", "confidence": 0})
    cache[cid] = row
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", type=str, default=None, help="comma-separated app ids")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fresh", action="store_true", help="ignore cache")
    args = ap.parse_args()

    apps = load_apps()
    if args.only:
        want = {int(x) for x in args.only.split(",")}
        apps = [a for a in apps if a["id"] in want]
    elif args.limit:
        apps = apps[: args.limit]

    cache = {} if args.fresh else load_cache()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(research_one, a, cache): a for a in apps}
        for fut in as_completed(futs):
            rows.append(fut.result())
            save_cache(cache)

    rows.sort(key=lambda r: r["id"])
    OUT_FILE.write_text(json.dumps(rows, indent=2))
    done = sum(1 for r in rows if r["confidence"] > 0)
    print(f"\nDone. {done}/{len(rows)} researched -> {OUT_FILE}")


if __name__ == "__main__":
    main()