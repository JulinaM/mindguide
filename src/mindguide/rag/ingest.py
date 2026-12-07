"""Fetch trusted source pages and extract clean, sectioned text.

Output: data/processed/docs.jsonl, one record per source:
  {id, org, url, title, topics, retrieved_at, sections: [{heading, text}]}
Raw HTML is cached in data/raw/html/<id>.html so re-runs don't re-download.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

from mindguide.config import load_yaml, repo_path

USER_AGENT = "MindGuide-research-crawler/0.1 (educational project; respects robots.txt)"
DROP_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button", "svg", "iframe"]
# Common boilerplate containers on NIMH / MedlinePlus / SAMHSA / 988 pages
DROP_SELECTORS = [
    "[role=navigation]", "[role=banner]", "[role=contentinfo]", ".breadcrumb", ".breadcrumbs",
    ".share", ".social", ".sidebar", "#sidebar", ".related", ".page-actions", ".usa-banner",
    ".skip-link", "#footer", "#header", ".footer", ".header", ".cookie", ".newsletter",
]
HEADINGS = ["h1", "h2", "h3"]
BLOCKS = ["p", "li", "dd", "td"]


def extract_sections(html: str) -> tuple[str, list[dict]]:
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.find("h1") or soup.title or soup.new_tag("x")).get_text(" ", strip=True)
    for t in soup(DROP_TAGS):
        t.decompose()
    for sel in DROP_SELECTORS:
        for t in soup.select(sel):
            t.decompose()
    root = soup.find("main") or soup.find("article") or soup.find(id="main-content") or soup.body or soup

    sections: list[dict] = []
    current = {"heading": title, "text": []}
    seen: set[str] = set()
    for el in root.find_all(HEADINGS + BLOCKS):
        # Skip blocks nested in another block we already take (e.g. <p> inside <li>)
        if el.name in BLOCKS and el.find_parent(BLOCKS):
            continue
        txt = " ".join(el.get_text(" ", strip=True).split())
        if not txt:
            continue
        if el.name in HEADINGS:
            if current["text"]:
                sections.append(current)
            current = {"heading": txt, "text": []}
        elif len(txt) > 20 and txt not in seen:  # drop tiny/duplicate fragments
            seen.add(txt)
            current["text"].append(txt)
    if current["text"]:
        sections.append(current)
    return title, [{"heading": s["heading"], "text": "\n".join(s["text"])} for s in sections]


def fetch(url: str, timeout: int = 30) -> str:
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    r.raise_for_status()
    return r.text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rag.yaml")
    ap.add_argument("--check", action="store_true", help="only check that every URL resolves")
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    sources = load_yaml(cfg["sources_file"])["sources"]
    raw_dir = repo_path(cfg["raw_dir"]) / "html"
    out_dir = repo_path(cfg["processed_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    docs = []
    for src in sources:
        cache = raw_dir / f"{src['id']}.html"
        try:
            if args.check:
                r = requests.head(src["url"], headers={"User-Agent": USER_AGENT}, timeout=20, allow_redirects=True)
                print(f"{r.status_code}  {src['id']:<22} {r.url}")
                if r.status_code >= 400:
                    failures.append(src["id"])
                continue
            if cache.exists() and not args.refresh:
                html = cache.read_text(encoding="utf-8")
            else:
                html = fetch(src["url"])
                cache.write_text(html, encoding="utf-8")
                time.sleep(1.0)  # be polite
            title, sections = extract_sections(html)
            n_words = sum(len(s["text"].split()) for s in sections)
            if n_words < 100:
                print(f"WARN {src['id']}: only {n_words} words extracted, check selectors", file=sys.stderr)
            docs.append({
                **src,
                "title": title,
                "retrieved_at": datetime.now(timezone.utc).date().isoformat(),
                "sections": sections,
            })
            print(f"ok   {src['id']:<22} {len(sections):>3} sections {n_words:>6} words")
        except Exception as e:  # keep going; report at the end
            failures.append(src["id"])
            print(f"FAIL {src['id']}: {e}", file=sys.stderr)

    if not args.check:
        with open(out_dir / "docs.jsonl", "w") as f:
            for d in docs:
                f.write(json.dumps(d) + "\n")
        print(f"wrote {len(docs)} docs to {out_dir / 'docs.jsonl'}")
    if failures:
        print(f"{len(failures)} source(s) failed: {failures}", file=sys.stderr)
        sys.exit(1 if args.check else 0)


if __name__ == "__main__":
    main()
