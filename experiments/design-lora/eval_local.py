#!/usr/bin/env python3
"""Evaluate a local OpenAI-compatible model endpoint on FDB's 12 held-out public briefs.

Generates self-contained static HTML/CSS/JS websites (with each brief's real brand
assets copied into ./inputs/), renders them in headless Chrome, collects hygiene
metrics, and optionally scores them with the calibrated VLM judge.

Usage:
  uv run --with pandas --with pyarrow --with requests --with playwright --with pillow \
      python3 experiments/design-lora/eval_local.py \
      --api-base http://127.0.0.1:8080/v1 \
      --model qwen4-swift \
      --run-name qwen4-base \
      --out /data/development/model-cache/fdb-evals/qwen4-base
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from render_site import find_chrome, render_one

SYSTEM_PROMPT = """You are an elite web designer and frontend engineer.
Given a client brief and a list of local brand assets available under `./inputs/`, build a complete,
production-quality, responsive static website as a single self-contained `index.html` file
(with embedded `<style>` and `<script>`, referencing provided local assets via relative paths like `./inputs/brand/logo.svg`).

Design standards:
- Strong visual hierarchy, generous whitespace, deliberate editorial or brand-native layout (avoid generic AI-template purple gradients or monotonous 3-column card grids).
- Cohesive typography (Google Fonts allowed with crisp fallbacks), intentional color palette derived from the brand, clear interactive navigation and multi-section / tabbed-page support so every requested page/section in the brief is genuinely navigable and usable.
- Clean responsive behavior at both 1440px desktop and 390px mobile with zero horizontal overflow.

Output ONLY the complete `index.html` inside a single ```html ... ``` code block."""

HTML_BLOCK_RE = re.compile(r"```html\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_HTML_RE = re.compile(r"(<!doctype\s+html.*</html>)", re.DOTALL | re.IGNORECASE)


def list_inputs(brief_dir: Path) -> list[str]:
    inputs_dir = brief_dir / "inputs"
    if not inputs_dir.is_dir():
        return []
    files = []
    for p in sorted(inputs_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(brief_dir).as_posix()
            files.append(rel)
    return files


def extract_text_inputs(brief_dir: Path, max_total_chars: int = 8000) -> str:
    inputs_dir = brief_dir / "inputs"
    if not inputs_dir.is_dir():
        return ""
    chunks: list[str] = []
    used = 0
    for p in sorted(inputs_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".txt", ".md", ".csv", ".json"):
            continue
        try:
            txt = p.read_text(errors="replace").strip()
        except Exception:
            continue
        if not txt:
            continue
        rel = p.relative_to(brief_dir).as_posix()
        snippet = txt[:2000]
        if used + len(snippet) > max_total_chars:
            break
        chunks.append(f"### File: `./{rel}`\n```\n{snippet}\n```")
        used += len(snippet)
    return "\n\n".join(chunks)


def strip_agent_boilerplate(brief_text: str) -> str:
    """Strip FDB's /app React/Vite CLI handing-in boilerplate for single-turn static HTML eval."""
    for marker in ("\n## Stack\n", "\n## Handing in\n", "\n## Handing In\n"):
        pos = brief_text.find(marker)
        if pos != -1:
            brief_text = brief_text[:pos]
    return brief_text.strip()


def extract_html(content: str) -> str:
    m = HTML_BLOCK_RE.search(content)
    if m:
        return m.group(1).strip()
    m2 = ANY_HTML_RE.search(content)
    if m2:
        return m2.group(1).strip()
    return content.strip()


def generate_site(
    api_base: str,
    api_key: str,
    model: str,
    brief_text: str,
    brief_dir: Path,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple[str, dict[str, Any]]:
    asset_list = list_inputs(brief_dir)
    text_snippets = extract_text_inputs(brief_dir)

    clean_brief = strip_agent_boilerplate(brief_text)
    user_prompt = (
        f"## Client Brief\n\n{clean_brief}\n\n"
        f"## Available Local Brand Assets (served from `./inputs/...`)\n"
        + "\n".join(f"- `./{f}`" for f in asset_list)
    )
    if text_snippets:
        user_prompt += f"\n\n## Excerpts from Text/Data Assets\n\n{text_snippets}"
    user_prompt += (
        "\n\nIMPORTANT: You do NOT have shell or filesystem tools in this environment. "
        "Do NOT output bash commands or try to inspect `/app`. "
        "Directly output the complete, responsive, multi-section/multi-view static website in a single "
        "self-contained `index.html` file inside a ```html ... ``` block, referencing the local `./inputs/...` "
        "assets directly where appropriate."
    )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "medium",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    t0 = time.time()
    r = requests.post(f"{api_base.rstrip('/')}/chat/completions", headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    elapsed = round(time.time() - t0, 2)
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    meta = {
        "elapsed_s": elapsed,
        "usage": usage,
        "has_reasoning": bool(msg.get("reasoning_content")),
        "finish_reason": data["choices"][0].get("finish_reason"),
    }
    return extract_html(content), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdb-root", type=Path, default=Path("/data/development/model-cache/fdb"))
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-key", default=os.environ.get("LOCAL_API_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--slugs", nargs="*", help="Optional subset of task_slugs")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    briefs = pd.read_parquet(args.fdb_root / "data" / "briefs.parquet")
    pub = briefs[briefs["brief_public"] == True].copy()  # noqa: E712
    if args.slugs:
        pub = pub[pub["task_slug"].isin(args.slugs)]

    chrome_path = find_chrome()
    args.out.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for row in pub.itertuples(index=False):
        slug = row.task_slug
        brief_dir = args.fdb_root / "briefs" / slug
        site_dir = args.out / "sites" / slug
        render_dir = args.out / "renders" / slug
        meta_path = site_dir / "gen_meta.json"

        if args.force or not (site_dir / "index.html").is_file():
            site_dir.mkdir(parents=True, exist_ok=True)
            # Copy real brief inputs so relative ./inputs/... links resolve
            src_inputs = brief_dir / "inputs"
            dst_inputs = site_dir / "inputs"
            if src_inputs.is_dir() and not dst_inputs.exists():
                shutil.copytree(src_inputs, dst_inputs)
            print(f"[{args.run_name}] Generating {slug}...")
            html, meta = generate_site(
                args.api_base,
                args.api_key,
                args.model,
                row.instruction,
                brief_dir,
                args.temperature,
                args.max_tokens,
                args.timeout,
            )
            (site_dir / "index.html").write_text(html)
            meta_path.write_text(json.dumps(meta, indent=2))
        else:
            meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
            print(f"[{args.run_name}] Reusing existing {slug}")

        metrics = render_one(site_dir, render_dir, chrome_path, skip_existing=not args.force)
        summary_rows.append(
            {
                "task_slug": slug,
                "render_ok": metrics.get("render_ok", False),
                "hygiene_pass": metrics.get("hygiene_pass", False),
                "elapsed_s": meta.get("elapsed_s"),
                "completion_tokens": (meta.get("usage") or {}).get("completion_tokens"),
                "broken_imgs": (metrics.get("desktop") or {}).get("broken_img_count"),
                "desktop_overflow": (metrics.get("desktop") or {}).get("overflow_x"),
                "mobile_overflow": (metrics.get("mobile") or {}).get("overflow_x"),
            }
        )
        print(f"  -> render_ok={metrics.get('render_ok')} hygiene={metrics.get('hygiene_pass')}")

    (args.out / "summary.json").write_text(json.dumps(summary_rows, indent=2))
    df_sum = pd.DataFrame(summary_rows)
    print("\n=== EVAL SUMMARY ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
