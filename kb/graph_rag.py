"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import json
import re
from collections import deque
from functools import lru_cache

import networkx as nx

from . import config, llm
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import BM25, get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_canon = canon(question)
    candidates: list[tuple[int, str, str]] = []
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section"):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl or (" " not in lbl and len(lbl) < 4):
            continue
        candidates.append((len(lbl), lbl, n))
    candidates.sort(key=lambda x: -x[0])

    out: list[str] = []
    seen: set[str] = set()
    for _, lbl, n in candidates:
        if n in seen:
            continue
        if re.search(rf"(?<![a-z0-9.]){re.escape(lbl)}(?![a-z0-9.])", q_canon):
            seen.add(n)
            out.append(n)

    added_pages = 0
    for hit in get_retriever().search(question, k_pages * 3):
        pid = f"page:{hit['slug']}"
        if pid in g and pid not in seen:
            seen.add(pid)
            out.append(pid)
            added_pages += 1
            if added_pages >= k_pages:
                break
    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seed_set = {n for n in start if n in g}
    visited = set(seed_set)
    queue = deque((n, 0) for n in start if n in g)
    edges: list[tuple] = []
    seen_edges: set[tuple] = set()
    while queue:
        cur, depth = queue.popleft()
        if depth >= hops:
            continue
        if cur not in seed_set and g.degree(cur) > HUB_DEGREE:
            continue
        incident = list(g.out_edges(cur, keys=True, data=True)) + list(g.in_edges(cur, keys=True, data=True))
        for u, v, key, d in incident:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            ekey = (u, v, key)
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges.append((u, v, d))
            nxt = v if u == cur else u
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    keep = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS")
    ]
    scored = [(_edge_score(d, q_tokens, g, u, v), u, v, d) for u, v, d in keep]
    scored.sort(key=lambda e: -e[0])
    top_facts = scored[:MAX_FACTS]

    fact_lines: list[str] = []
    page_scores: dict[str, float] = {}
    for n in nodes:
        if n.startswith("page:"):
            page_scores.setdefault(n[5:], 0.0)
    for sc, u, v, d in top_facts:
        src = d.get("source", "")
        ev = d.get("evidence", "")
        line = f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}   [{src}]" + (f' "{ev}"' if ev else "")
        fact_lines.append(line)
        if src and f"page:{src}" in g:
            page_scores[src] = page_scores.get(src, 0.0) + sc * (1.5 if d.get("layer") == "llm" else 1.0)
        for end in (u, v):
            if end.startswith("page:"):
                slug = end[5:]
                page_scores[slug] = page_scores.get(slug, 0.0) + sc * 0.5

    ret = get_retriever()
    bm_scores = ret.bm25.scores(tokenize(question))
    best_bm_by_slug: dict[str, tuple[float, int]] = {}
    for idx, ch in enumerate(ret.chunks):
        sl = ch["slug"]
        if sl in page_scores:
            prev = best_bm_by_slug.get(sl)
            if prev is None or bm_scores[idx] > prev[0]:
                best_bm_by_slug[sl] = (bm_scores[idx], idx)
    # Combine graph fact relevance with page's best BM25 match so relevant reached pages win over generic hubs
    for sl, (bms, _) in best_bm_by_slug.items():
        page_scores[sl] = page_scores.get(sl, 0.0) + bms

    top_pages = [s for s, _ in sorted(page_scores.items(), key=lambda x: (-x[1], x[0]))[:MAX_PAGES]]

    passages: list[str] = []
    used_pages: list[str] = []
    for slug in top_pages:
        hit = best_bm_by_slug.get(slug)
        if hit is None:
            continue
        _, best_i = hit
        passages.append(f"[{slug}] {ret.chunks[best_i]['text']}")
        used_pages.append(slug)

    parts = []
    if fact_lines:
        parts.append("Graph facts:\n" + "\n".join(fact_lines))
    if passages:
        parts.append("Supporting passages:\n" + "\n\n".join(passages))
    return "\n\n".join(parts), used_pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


# ------------------------------------------------------------ bonus: global summaries
COMMUNITY_FILE = config.OUT / "community_summaries.json"
COMMUNITY_SYSTEM = """You summarize one topical community from the Graph Nexus JavaScript SDK knowledge graph.
Write a concise technical summary (5-10 bullet points) covering all key entities, behaviors, options,
supported/unsupported lists, defaults, and caveats present in the provided facts and page excerpts.
Keep exact API names, option names, enum values, language lists, and cite source slugs in [brackets]."""


def build_community_summaries(g=None, seed: int = 42, force: bool = False) -> list[dict]:
    """Bonus (Microsoft GraphRAG Global search): detect communities with Louvain on the
    non-structural subgraph and summarize each community with the fast model."""
    if COMMUNITY_FILE.exists() and not force:
        return json.loads(COMMUNITY_FILE.read_text(encoding="utf-8"))
    g = g or graph()
    ug = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS or u == v:
            continue
        w = 3.0 if d.get("layer") == "llm" else float(d.get("weight", 1.0))
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
        else:
            ug.add_edge(u, v, weight=w)

    all_comms = list(nx.community.louvain_communities(ug, weight="weight", seed=seed))
    modularity = round(nx.community.modularity(ug, all_comms, weight="weight"), 3) if all_comms else 0.0
    comms = sorted([c for c in all_comms if len(c) >= 3], key=len, reverse=True)
    pages_by_slug = {p["slug"]: p for p in load_pages()}

    def summarize_one(item: tuple[int, set[str]]) -> dict:
        cid, members = item
        slugs = sorted(n[5:] for n in members if n.startswith("page:") and n[5:] in pages_by_slug)
        facts = []
        for u, v, d in g.edges(data=True):
            if u in members and v in members and d.get("layer") == "llm":
                facts.append(f"- {_label(g, u)} -[{d['relation']}]-> {_label(g, v)} [{d.get('source', '')}] \"{d.get('evidence', '')}\"")
        excerpts = []
        for s in slugs[:8]:
            p = pages_by_slug[s]
            excerpts.append(f"[{s}] {p['title']}:\n{p['markdown'][:3000]}")
        prompt = (
            f"Community #{cid} ({len(members)} nodes, {len(slugs)} pages: {', '.join(slugs)})\n\n"
            f"Graph facts:\n" + ("\n".join(facts[:40]) or "(none)") + "\n\n"
            f"Page excerpts:\n" + ("\n\n".join(excerpts) or "(none)")
        )
        summary = llm.chat(prompt, system=COMMUNITY_SYSTEM, tier="fast", max_tokens=500).strip()
        return {"id": cid, "size": len(members), "modularity": modularity, "pages": slugs, "summary": summary}

    summaries = llm.pmap(summarize_one, list(enumerate(comms)))
    COMMUNITY_FILE.write_text(json.dumps(summaries, indent=1, ensure_ascii=False), encoding="utf-8")
    return summaries


def global_answer(question: str, k: int = 5) -> dict:
    """Answer a corpus-level / aggregation question using Louvain community summaries."""
    summaries = build_community_summaries()
    bm = BM25([tokenize(c["summary"] + " " + " ".join(c["pages"])) for c in summaries])
    ranked = [i for i, _ in bm.top(tokenize(question), k)]
    chosen = [summaries[i] for i in ranked] or summaries[:k]
    context = "\n\n".join(f"[community-{c['id']}] ({', '.join(c['pages'])})\n{c['summary']}" for c in chosen)
    pages = list(dict.fromkeys(s for c in chosen for s in c["pages"]))
    return {
        "answer": generate(question, context),
        "pages": pages,
        "communities": len(summaries),
        "used_communities": [c["id"] for c in chosen],
        "context_tokens": llm.approx_tokens(context),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--global", dest="use_global", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    elif args.use_global:
        q = " ".join(args.question) or "Which centrality measures take link direction into account?"
        out = global_answer(q)
        print(out["answer"], "\n\ncommunities:", out["used_communities"], "| pages:", ", ".join(out["pages"]))
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
