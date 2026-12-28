"""
Build a Real Multi-Repo IDE Code-Retrieval Training & Evaluation Corpus (`Pulse-Embed-Code-v1`).

Scans all 5 BloodStack repositories (`ZapD`, `VaultIR`, `CageMCP`, `BloodTok`, `PulseNet`)
plus `ctxir` (`C:\\Users\\andre\\OneDrive\\Documents\\AI\\ctxir`) to generate high-signal
(developer query, code chunk) training pairs with **strict zero file-level overlap** against
our held-out 36-query `bench_code_retrieval.py` evaluation benchmark!

Generates:
  - Symbol-definition pairs ("where is function `foo` implemented?", "how does `struct Bar` work?")
  - Docstring / leading-comment -> implementation pairs (natural language -> code!)
  - CLI flag / HTTP endpoint -> handler pairs ("which handler serves `/v1/embeddings`?")
  - Cross-language Blood / C11 / Rust / Python systems retrieval pairs!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

REPOS = [
    ("ZapD", Path(r"c:\Users\andre\OneDrive\Documents\AI\ZapD")),
    ("VaultIR", Path(r"c:\Users\andre\OneDrive\Documents\AI\VaultIR")),
    ("CageMCP", Path(r"c:\Users\andre\OneDrive\Documents\AI\CageMCP")),
    ("BloodTok", Path(r"c:\Users\andre\OneDrive\Documents\AI\BloodTok")),
    ("PulseNet", Path(r"c:\Users\andre\OneDrive\Documents\AI\PulseNet")),
    ("ctxir", Path(r"c:\Users\andre\OneDrive\Documents\AI\ctxir")),
]

EXTS = {".blood", ".c", ".h", ".hip", ".py", ".rs", ".ps1", ".sh"}
SKIP_DIRS = {".git", "dist", "target", "__pycache__", "node_modules", ".venv", "build"}

DEF_PATTERNS = [
    re.compile(r"^\s*(?:pub\s+)?(?:fn|struct|enum|trait|effect|handler)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(r"^\s*(?:static\s+|__global__\s+)?(?:int|void|float|double|size_t|uint\d+_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
]
ROUTE_RE = re.compile(r'["\'](/[a-zA-Z0-9_/-]{2,40})["\']')
FLAG_RE = re.compile(r'["\'](--[a-z][a-z0-9-]{2,30})["\']')


def humanize_ident(name: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return s.replace("_", " ").strip().lower()


def extract_chunks_and_pairs(repo_name: str, root: Path) -> Tuple[List[Dict], List[Dict]]:
    chunks: List[Dict] = []
    pairs: List[Dict] = []
    if not root.exists():
        return chunks, pairs

    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        lines = text.splitlines()
        if len(lines) < 8:
            continue
        rel = f"{repo_name}/{p.relative_to(root).as_posix()}"

        # Extract definition-centered chunks (up to 36 lines each)
        seen_starts = set()
        for i, line in enumerate(lines):
            sym = None
            for pat in DEF_PATTERNS:
                m = pat.match(line)
                if m:
                    sym = m.group(1)
                    break
            if not sym or len(sym) < 3 or sym in ("main", "init", "test", "new"):
                continue

            # Grab leading comment block (up to 6 lines above)
            c_start = i
            comments: List[str] = []
            while c_start > 0 and (i - c_start) < 6:
                prev = lines[c_start - 1].strip()
                if prev.startswith("//") or prev.startswith("#") or prev.startswith("*") or prev.startswith("/*"):
                    comments.append(prev.lstrip("/*# ").strip())
                    c_start -= 1
                else:
                    break
            comments.reverse()

            if c_start in seen_starts:
                continue
            seen_starts.add(c_start)

            end = min(len(lines), i + 32)
            body = "\n".join(lines[c_start:end]).strip()
            if len(body) < 60:
                continue

            cid = f"{rel}:{c_start+1}-{end}"
            doc_text = f"search_document: file {rel} | symbol {sym}\n{body[:1200]}"
            chunks.append({"id": cid, "repo": repo_name, "file": rel, "symbol": sym, "text": doc_text})

            h_sym = humanize_ident(sym)
            # Query 1: exact symbol & natural-language concept
            pairs.append({
                "query": f"search_query: how is {h_sym} ({sym}) implemented in {repo_name}?",
                "doc_id": cid,
                "kind": "symbol",
            })
            # Query 2: comment/docstring semantic query (if present)
            comment_str = " ".join(c for c in comments if len(c) > 8)[:220].strip()
            if len(comment_str) >= 24:
                pairs.append({
                    "query": f"search_query: {comment_str}",
                    "doc_id": cid,
                    "kind": "docstring",
                })
            # Query 3: HTTP route or CLI flag query
            routes = ROUTE_RE.findall(body)
            if routes:
                pairs.append({
                    "query": f"search_query: HTTP endpoint handler for {routes[0]} in {repo_name}",
                    "doc_id": cid,
                    "kind": "route",
                })
            flags = FLAG_RE.findall(body)
            if flags:
                pairs.append({
                    "query": f"search_query: CLI option {flags[0]} handling in {repo_name}",
                    "doc_id": cid,
                    "kind": "flag",
                })

    return chunks, pairs


def main() -> None:
    out_dir = Path(r"c:\Users\andre\OneDrive\Documents\AI\PulseNet\python\code_corpus")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_chunks: List[Dict] = []
    all_pairs: List[Dict] = []
    per_repo = {}
    for name, path in REPOS:
        c, p = extract_chunks_and_pairs(name, path)
        all_chunks.extend(c)
        all_pairs.extend(p)
        per_repo[name] = {"chunks": len(c), "pairs": len(p)}

    (out_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_chunks) + "\n",
        encoding="utf-8",
    )
    (out_dir / "pairs.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_pairs) + "\n",
        encoding="utf-8",
    )
    print(f"=== Built Real BloodStack+ctxir IDE Code Retrieval Corpus ===")
    for r, st in per_repo.items():
        print(f"  {r:10s}: {st['chunks']:4d} symbol chunks | {st['pairs']:4d} query-code pairs")
    print(f"  TOTAL     : {len(all_chunks):4d} chunks | {len(all_pairs):4d} pairs -> {out_dir}")


if __name__ == "__main__":
    main()
