#!/usr/bin/env python3
"""Generate on-policy DPO preference pairs (chosen=verified teacher, rejected=local base).

Reads verified items from `/data/development/model-cache/design-sft-v2/items/`, runs the
live local base model (`swift-qwen4-35b-a3b-heretic`) on up to `--n-pairs` briefs, renders
and scores the local build with the calibrated VLM judge, and keeps pairs where the teacher
clearly outperforms the local model (`teacher_overall - local_overall >= min_margin` OR
local failed hygiene).

Usage:
  PYTHONUNBUFFERED=1 uv run --with requests --with playwright --with pillow --with pandas --with scipy \
      python3 experiments/design-lora/gen_dpo_pairs.py \
      --v2-root /data/development/model-cache/design-sft-v2 \
      --local-api http://127.0.0.1:18080/v1 \
      --local-model swift-qwen4-35b-a3b-heretic \
      --n-pairs 100 --min-margin 5.0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from calibrate_judge import DEFAULT_API_BASE, DEFAULT_API_KEY, RUBRIC_SYSTEM, call_vlm, site_images_content
from render_site import find_chrome, render_one

SYSTEM_PROMPT = (
    "You are an elite web designer and frontend engineer. Build complete, concise, "
    "production-quality, responsive static websites as a single self-contained `index.html` "
    "with deliberate typography, hierarchy, color contrast, and brand craft."
)

HTML_RE = re.compile(r"```html\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_HTML_RE = re.compile(r"(<!doctype\s+html.*</html>)", re.DOTALL | re.IGNORECASE)


def generate_local(api_base: str, api_key: str, model: str, brief: str, max_tokens: int = 16000) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0.7,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"## Client Brief\n\n{brief}\n\n"
                    "Build the complete, responsive, self-contained `index.html` inside a ```html ... ``` block."
                ),
            },
        ],
    }
    r = requests.post(f"{api_base.rstrip('/')}/chat/completions", headers=headers, json=payload, timeout=300)
    r.raise_for_status()
    content = (r.json()["choices"][0]["message"].get("content") or "").strip()
    m = HTML_RE.search(content)
    if m:
        return m.group(1).strip()
    m2 = ANY_HTML_RE.search(content)
    return m2.group(1).strip() if m2 else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-root", type=Path, default=Path("/data/development/model-cache/design-sft-v2"))
    ap.add_argument("--local-api", required=True)
    ap.add_argument("--local-key", default=os.environ.get("LOCAL_API_KEY", ""))
    ap.add_argument("--local-model", default="swift-qwen4-35b-a3b-heretic")
    ap.add_argument("--judge", default="claude-fable-5-2")
    ap.add_argument("--judge-api", default=DEFAULT_API_BASE)
    ap.add_argument("--judge-key", default=DEFAULT_API_KEY)
    ap.add_argument("--n-pairs", type=int, default=100)
    ap.add_argument("--min-teacher", type=float, default=68.0)
    ap.add_argument("--min-margin", type=float, default=5.0)
    ap.add_argument("--max-chars", type=int, default=42000)
    args = ap.parse_args()

    chrome_path = find_chrome()
    dpo_dir = args.v2_root / "dpo_candidates"
    dpo_dir.mkdir(parents=True, exist_ok=True)

    # Collect high-quality teacher items sorted by rubric score desc
    candidates = []
    for rec_file in sorted((args.v2_root / "items").glob("item_*/record.json")):
        rec = json.loads(rec_file.read_text())
        ov = rec.get("overall")
        if rec.get("hygiene_pass") and ov is not None and ov >= args.min_teacher and 5000 <= rec.get("html_chars", 0) <= args.max_chars:
            candidates.append((ov, rec_file.parent, rec))
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[: args.n_pairs]
    print(f"Found {len(candidates)} verified teacher items; generating on-policy rejected candidates for top {len(selected)}...")

    kept_pairs = []
    for i, (t_score, item_dir, rec) in enumerate(selected, 1):
        cid = item_dir.name
        c_dir = dpo_dir / cid
        c_meta = c_dir / "local_record.json"
        if c_meta.is_file():
            lrec = json.loads(c_meta.read_text())
            l_html = (c_dir / "site" / "index.html").read_text() if (c_dir / "site" / "index.html").is_file() else ""
        else:
            c_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            try:
                l_html = generate_local(args.local_api, args.local_key, args.local_model, rec["brief"])
            except Exception as exc:
                print(f"[{i}/{len(selected)}] {cid} local gen failed: {exc}")
                continue
            site_dir = c_dir / "site"
            render_dir = c_dir / "render"
            site_dir.mkdir(parents=True, exist_ok=True)
            if l_html:
                (site_dir / "index.html").write_text(l_html)
                metrics = render_one(site_dir, render_dir, chrome_path, skip_existing=False)
            else:
                metrics = {"render_ok": False, "hygiene_pass": False}

            l_score = None
            if args.judge and metrics.get("render_ok") and len(l_html) >= 2000:
                try:
                    jcontent: list[dict[str, Any]] = [{"type": "text", "text": f"## Client Brief\n{rec['brief'][:2500]}"}]
                    jcontent.extend(site_images_content(render_dir, "Website"))
                    jcontent.append({"type": "text", "text": "Grade this website on the rubric. Reply in JSON."})
                    rub = call_vlm(args.judge_api, args.judge_key, args.judge, RUBRIC_SYSTEM, jcontent, timeout=120)
                    l_score = float(rub.get("overall", 0))
                except Exception:
                    l_score = None

            lrec = {
                "item": cid,
                "teacher_overall": t_score,
                "local_overall": l_score,
                "local_hygiene": metrics.get("hygiene_pass", False),
                "local_chars": len(l_html),
                "elapsed_s": round(time.time() - t0, 1),
            }
            c_meta.write_text(json.dumps(lrec, indent=2))

        l_score = lrec.get("local_overall")
        l_hyg = lrec.get("local_hygiene", False)
        margin = (t_score - l_score) if l_score is not None else 99.0
        keep = len(l_html) >= 3000 and len(l_html) <= args.max_chars and ((not l_hyg) or margin >= args.min_margin)
        if keep:
            t_html = (item_dir / "site" / "index.html").read_text()
            kept_pairs.append(
                {
                    "id": f"dpo_{cid}",
                    "teacher_overall": t_score,
                    "local_overall": l_score,
                    "margin": round(margin, 2),
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"## Client Brief\n\n{rec['brief']}\n\n"
                                "Build the complete, responsive, self-contained `index.html` inside a ```html ... ``` block."
                            ),
                        },
                    ],
                    "chosen": f"```html\n{t_html}\n```",
                    "rejected": f"```html\n{l_html}\n```",
                }
            )
        print(
            f"[{i}/{len(selected)}] {cid} teacher={t_score:.1f} local={l_score} hyg={l_hyg} "
            f"margin={margin:.1f} keep={keep} (total_kept={len(kept_pairs)})"
        )

    out_path = args.v2_root / "design_dpo_v2.jsonl"
    with out_path.open("w") as f:
        for row in kept_pairs:
            f.write(json.dumps(row) + "\n")
    print(f"Exported {len(kept_pairs)} DPO pairs -> {out_path}")


if __name__ == "__main__":
    main()
