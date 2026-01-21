import os
import re
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

# -----------------------------
# Config
# -----------------------------
NOTION_TOKEN = os.getenv("NOTION_TOKEN", "").strip()
NOTION_DATABASE_ID = os.getenv("NOTION_DATABASE_ID", "").strip()
NOTION_PAGE_IDS = [x.strip() for x in os.getenv("NOTION_PAGE_IDS", "").split(",") if x.strip()]

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()

MASTODON_BASE_URL = os.getenv("MASTODON_BASE_URL", "").strip().rstrip("/")
MASTODON_ACCESS_TOKEN = os.getenv("MASTODON_ACCESS_TOKEN", "").strip()

# Notion API version
NOTION_VERSION = "2022-06-28"

# Basic safety defaults for posting
DEFAULT_VISIBILITY = "public"  # public | unlisted | private | direct
DEFAULT_LANGUAGE = "en"        # Mastodon "language" field

# -----------------------------
# Helpers
# -----------------------------
def require_env(name: str, value: str):
    if not value:
        raise RuntimeError(f"Missing required env var: {name}")

def notion_headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }

def mastodon_headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {MASTODON_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }

def clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s

# -----------------------------
# Notion -> plain text extraction
# -----------------------------
def _rich_text_to_plain(rich_text: List[Dict[str, Any]]) -> str:
    parts = []
    for rt in rich_text or []:
        parts.append(rt.get("plain_text", ""))
    return "".join(parts)

def block_to_text(block: Dict[str, Any]) -> str:
    """
    Converts a Notion block to plain text (best-effort).
    Handles common block types; you can extend this.
    """
    btype = block.get("type")
    data = block.get(btype, {})

    if btype in ("paragraph", "heading_1", "heading_2", "heading_3",
                 "bulleted_list_item", "numbered_list_item", "quote", "callout"):
        text = _rich_text_to_plain(data.get("rich_text", []))
        return text

    if btype == "to_do":
        checked = data.get("checked", False)
        text = _rich_text_to_plain(data.get("rich_text", []))
        return f"[{'x' if checked else ' '}] {text}"

    if btype == "code":
        lang = data.get("language", "")
        text = _rich_text_to_plain(data.get("rich_text", []))
        return f"```{lang}\n{text}\n```"

    if btype == "divider":
        return "---"

    if btype == "image":
        # You could optionally include the caption; avoid fetching image bytes unless you need them
        cap = _rich_text_to_plain(data.get("caption", []))
        return f"[image] {cap}".strip()

    if btype == "bookmark":
        url = data.get("url", "")
        return f"[bookmark] {url}".strip()

    # Fallback: try a generic rich_text if present
    if isinstance(data, dict) and "rich_text" in data:
        return _rich_text_to_plain(data.get("rich_text", []))

    return ""

def fetch_page_title(page_id: str) -> str:
    url = f"https://api.notion.com/v1/pages/{page_id}"
    r = requests.get(url, headers=notion_headers(), timeout=30)
    r.raise_for_status()
    page = r.json()

    # Title is stored in properties; the property name can vary
    props = page.get("properties", {})
    for _, v in props.items():
        if v.get("type") == "title":
            title = _rich_text_to_plain(v.get("title", []))
            return title or page_id
    return page_id

def fetch_block_children(block_id: str, start_cursor: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    url = f"https://api.notion.com/v1/blocks/{block_id}/children?page_size=100"
    if start_cursor:
        url += f"&start_cursor={start_cursor}"
    r = requests.get(url, headers=notion_headers(), timeout=30)
    r.raise_for_status()
    data = r.json()
    return data.get("results", []), data.get("next_cursor")

def fetch_page_plain_text(page_id: str, max_chars: int = 25_000) -> str:
    """
    Pulls all blocks of a page (recursively) and returns plain text.
    max_chars is a crude guardrail to keep prompts from exploding.
    """
    title = fetch_page_title(page_id)
    lines = [f"# {title}"]

    def walk(block_id: str, depth: int = 0):
        next_cursor = None
        while True:
            blocks, next_cursor = fetch_block_children(block_id, next_cursor)
            for b in blocks:
                text = block_to_text(b)
                text = clean_text(text)
                if text:
                    indent = "  " * depth
                    lines.append(f"{indent}{text}")

                # recurse if has children
                if b.get("has_children"):
                    walk(b["id"], depth + 1)

                if sum(len(x) for x in lines) > max_chars:
                    lines.append("[TRUNCATED]")
                    return
            if not next_cursor:
                break

    walk(page_id)
    return "\n".join(lines)

def query_database_page_ids(database_id: str, max_pages: int = 50) -> List[str]:
    """
    Gets page IDs from a Notion database (first max_pages).
    You can extend with filters/sorts.
    """
    url = f"https://api.notion.com/v1/databases/{database_id}/query"
    payload = {"page_size": min(max_pages, 100)}
    r = requests.post(url, headers=notion_headers(), data=json.dumps(payload), timeout=30)
    r.raise_for_status()
    results = r.json().get("results", [])
    return [p["id"] for p in results]

# -----------------------------
# Chunking (simple)
# -----------------------------
def chunk_text(text: str, chunk_size: int = 3500, overlap: int = 300) -> List[str]:
    """
    Simple char-based chunker; good enough for most doc-style Notion pages.
    """
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
        i += (chunk_size - overlap)
    return chunks

# -----------------------------
# OpenRouter call (OpenAI-compatible)
# -----------------------------
def openrouter_chat(messages: List[Dict[str, str]], model: str = OPENROUTER_MODEL, temperature: float = 0.7) -> str:
    require_env("OPENROUTER_API_KEY", OPENROUTER_API_KEY)

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # Optional but recommended by OpenRouter:
        "HTTP-Referer": "http://localhost",
        "X-Title": "Notion-to-Mastodon Poster",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
    r.raise_for_status()
    data = r.json()

    # OpenAI-compatible response shape
    return data["choices"][0]["message"]["content"]

# -----------------------------
# Post generation logic
# -----------------------------
@dataclass
class PostSpec:
    count: int = 5
    max_chars: int = 480  # Mastodon supports 500 by default; instances may vary
    brand_voice: str = "smart, slightly playful, direct, no cringe, no hashtags spam"
    include_cta: bool = True

def build_prompt(knowledge_chunks: List[str], spec: PostSpec) -> List[Dict[str, str]]:
    system = (
        "You write high-quality social media posts for a company.\n"
        "Output MUST be valid JSON only (no markdown), matching this schema:\n"
        "{'posts':[{'text':string,'content_warning':string|null,'visibility':"
        "'public'|'unlisted'|'private'|'direct','language':string}]}\n"
        "Rules:\n"
        f"- Produce exactly {spec.count} posts.\n"
        f"- Each post must be <= {spec.max_chars} characters.\n"
        "- No emojis unless truly necessary.\n"
        "- Avoid generic hype. Be specific.\n"
        "- Don’t invent facts not grounded in the provided docs.\n"
    )

    user = (
        "Company knowledge (from internal Notion docs):\n\n"
        + "\n\n---\n\n".join(knowledge_chunks)
        + "\n\n"
        "Write posts suitable for Mastodon. Voice:\n"
        f"{spec.brand_voice}\n\n"
        f"CTA: {'include a light CTA' if spec.include_cta else 'no CTA'}.\n"
        "If content might be sensitive/controversial, set a content_warning.\n"
        f"Use visibility='{DEFAULT_VISIBILITY}' and language='{DEFAULT_LANGUAGE}' unless a post clearly should differ.\n"
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]

def parse_posts_json(raw: str) -> List[Dict[str, Any]]:
    """
    LLM outputs JSON only (per system prompt). Still: be defensive.
    """
    raw = raw.strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        # Try to salvage if model accidentally wrapped text around JSON
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise
        obj = json.loads(m.group(0))

    posts = obj.get("posts", [])
    if not isinstance(posts, list) or not posts:
        raise ValueError("No posts found in model output.")
    return posts

# -----------------------------
# Mastodon posting
# -----------------------------
def mastodon_post_status(text: str,
                         visibility: str = DEFAULT_VISIBILITY,
                         language: str = DEFAULT_LANGUAGE,
                         content_warning: Optional[str] = None) -> Dict[str, Any]:
    require_env("MASTODON_BASE_URL", MASTODON_BASE_URL)
    require_env("MASTODON_ACCESS_TOKEN", MASTODON_ACCESS_TOKEN)

    url = f"{MASTODON_BASE_URL}/api/v1/statuses"
    payload = {
        "status": text,
        "visibility": visibility,
        "language": language,
    }
    if content_warning:
        payload["spoiler_text"] = content_warning

    r = requests.post(url, headers=mastodon_headers(), data=json.dumps(payload), timeout=30)
    r.raise_for_status()
    return r.json()

# -----------------------------
# Main
# -----------------------------
def load_notion_docs_as_chunks(max_pages: int = 30) -> List[str]:
    require_env("NOTION_TOKEN", NOTION_TOKEN)

    page_ids: List[str] = []
    if NOTION_DATABASE_ID:
        page_ids = query_database_page_ids(NOTION_DATABASE_ID, max_pages=max_pages)
    if NOTION_PAGE_IDS:
        page_ids.extend(NOTION_PAGE_IDS)

    # de-dupe while preserving order
    seen = set()
    page_ids = [pid for pid in page_ids if not (pid in seen or seen.add(pid))]

    if not page_ids:
        raise RuntimeError("No Notion pages specified. Set NOTION_DATABASE_ID or NOTION_PAGE_IDS.")

    texts = []
    for pid in page_ids:
        print(f"Fetching Notion page: {pid}")
        texts.append(fetch_page_plain_text(pid))

        # small delay to be nice to Notion API
        time.sleep(0.2)

    combined = "\n\n====================\n\n".join(texts)
    # Chunk for the model context
    return chunk_text(combined, chunk_size=3500, overlap=300)

def generate_posts_from_notion(spec: PostSpec) -> List[Dict[str, Any]]:
    chunks = load_notion_docs_as_chunks()
    messages = build_prompt(chunks, spec)
    raw = openrouter_chat(messages)
    posts = parse_posts_json(raw)

    # Final guardrails: enforce length
    out = []
    for p in posts:
        text = (p.get("text") or "").strip()
        if not text:
            continue
        if len(text) > spec.max_chars:
            text = text[: spec.max_chars - 1].rstrip() + "…"

        out.append({
            "text": text,
            "content_warning": p.get("content_warning"),
            "visibility": p.get("visibility") or DEFAULT_VISIBILITY,
            "language": p.get("language") or DEFAULT_LANGUAGE,
        })

    if len(out) < spec.count:
        raise ValueError(f"Expected {spec.count} posts, got {len(out)} after validation.")
    return out[: spec.count]

def main(dry_run: bool = True):
    spec = PostSpec(count=5, max_chars=480)
    posts = generate_posts_from_notion(spec)

    print("\n--- Generated posts ---\n")
    for i, p in enumerate(posts, 1):
        cw = p["content_warning"]
        if cw:
            print(f"[{i}] CW: {cw}")
        print(p["text"])
        print("-" * 40)

    if dry_run:
        print("\nDry run enabled: not posting to Mastodon.")
        return

    print("\nPosting to Mastodon...\n")
    for i, p in enumerate(posts, 1):
        resp = mastodon_post_status(
            text=p["text"],
            visibility=p["visibility"],
            language=p["language"],
            content_warning=p["content_warning"],
        )
        print(f"Posted [{i}] id={resp.get('id')} url={resp.get('url')}")
        time.sleep(1.0)  # gentle pacing

if __name__ == "__main__":
    # Set DRY_RUN=0 to post for real
    dry = os.getenv("DRY_RUN", "0").strip() != "0"
    main(dry_run=dry)
