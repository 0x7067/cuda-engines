#!/usr/bin/env python3
"""Calibrate a VLM design judge against Frontier Design Benchmark (FDB) human votes & rubrics.

Validates a candidate VLM judge on real FDB rendered websites before using it to score
local fine-tuned models.

Usage:
  uv run --with pandas --with pyarrow --with pillow --with scipy --with requests \
      python3 experiments/design-lora/calibrate_judge.py \
      --fdb-root /data/development/model-cache/fdb \
      --renders /data/development/model-cache/fdb-renders \
      --model anthropic/claude-sonnet-5.5 \
      --mode both --n-pairs 20 --n-rubric 24
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image
from scipy.stats import pearsonr, spearmanr

DEFAULT_API_BASE = os.environ.get("JUDGE_API_BASE", "http://127.0.0.1:8317/v1")
DEFAULT_API_KEY = os.environ.get("JUDGE_API_KEY", os.environ.get("CLIPROXYAPI_API_KEY", ""))

PAIRWISE_SYSTEM = """You are a senior product & web designer judging two websites built for the same client brief.
Evaluate both sites strictly on real design craft:
1. Structure: visual hierarchy & emphasis, composition & layout, grouping & separation.
2. Visual craft: typography, color system, consistency & polish, imagery/icons/graphics, brand fit & expression (penalize generic AI-slop templates).
3. Content & use: usability & affordance, content/copy clarity, accessibility & readability.

Return ONLY valid JSON with keys:
{
  "winner": "A" or "B",
  "confidence": 1 to 5,
  "reason": "2-3 concise sentences citing concrete visual differences"
}"""

RUBRIC_SYSTEM = """You are a senior product & web designer grading a website built for a client brief on a 0-100 scale across three areas:
- area_structure (0-100): hierarchy & emphasis, composition & layout, grouping & separation.
- area_visual_craft (0-100): typography, color, consistency & polish, imagery/icons/graphics, brand fit & expression (penalize generic AI templates).
- area_content_use (0-100): usability & affordance, content & copy, accessibility.
- overall (0-100): holistic design quality score.

Calibrate strictly: 80+ is publication-ready agency/frontier craft, 65-79 is solid with noticeable polish gaps, 45-64 is generic/uneven, <45 has major layout/craft/usability defects.

Return ONLY valid JSON with keys:
{
  "area_structure": number,
  "area_visual_craft": number,
  "area_content_use": number,
  "overall": number,
  "critique": "2-3 concise sentences on biggest strengths and flaws"
}"""


def encode_image_b64(path: Path, max_width: int = 800, max_height: int = 1600, quality: int = 78) -> str:
    img = Image.open(path).convert("RGB")
    if img.height > max_height:
        img = img.crop((0, 0, img.width, max_height))
    if img.width > max_width:
        new_h = int(img.height * (max_width / img.width))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    if img.height > max_height:
        new_w = int(img.width * (max_height / img.height))
        img = img.resize((new_w, max_height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def site_images_content(render_dir: Path, label: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": f"### {label}"}]
    for fname, caption, max_w, max_h in [
        ("desktop_fold.png", "Desktop above-the-fold (1440x900)", 800, 1200),
        ("desktop_full.png", "Desktop upper page (1440x2400)", 720, 1600),
        ("mobile_fold.png", "Mobile above-the-fold (390x844)", 390, 900),
    ]:
        p = render_dir / fname
        if p.is_file():
            b64 = encode_image_b64(p, max_width=max_w, max_height=max_h)
            parts.append({"type": "text", "text": f"{label} — {caption}:"})
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
    return parts


def parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)


def call_vlm(
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_content: list[dict[str, Any]],
    timeout: int = 120,
) -> dict[str, Any]:
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    last_err = None
    for attempt in range(4):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 400:
                raise RuntimeError(f"HTTP 400: {r.text[:300]}")
            r.raise_for_status()
            data = r.json()
            msg = data["choices"][0]["message"]
            text = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
            if not text:
                raise RuntimeError(f"Empty response (finish={data['choices'][0].get('finish_reason')})")
            return parse_json_response(text)
        except Exception as exc:
            last_err = exc
            if "HTTP 400" in str(exc):
                raise
            time.sleep(min(20, 2 * (2**attempt)))
    raise RuntimeError(f"VLM call failed after 4 attempts: {last_err}")


def judge_pair_once(
    api_base: str,
    api_key: str,
    model: str,
    brief_text: str,
    dir_a: Path,
    dir_b: Path,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"## Client Brief\n{brief_text[:2500]}"},
    ]
    content.extend(site_images_content(dir_a, "Website A"))
    content.extend(site_images_content(dir_b, "Website B"))
    content.append({"type": "text", "text": "Which website is the better design for this brief? Reply in JSON."})
    return call_vlm(api_base, api_key, model, PAIRWISE_SYSTEM, content)


def run_pairwise(
    fdb_root: Path,
    renders_root: Path,
    api_base: str,
    api_key: str,
    model: str,
    n_pairs: int,
    workers: int,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    briefs = pd.read_parquet(fdb_root / "data" / "briefs.parquet")
    votes = pd.read_parquet(fdb_root / "data" / "votes.parquet")
    v = votes.merge(briefs[["brief_id", "task_slug", "brief_public", "instruction"]], on="brief_id")
    v = v[(v["brief_public"] == True) & (~v["rater_reported_error"])].copy()  # noqa: E712

    # Filter to pairs where both renders exist
    valid_rows = []
    for row in v.itertuples(index=False):
        da = renders_root / row.task_slug / row.model_a
        db = renders_root / row.task_slug / row.model_b
        if (da / "desktop_fold.png").is_file() and (db / "desktop_fold.png").is_file():
            valid_rows.append(row)
    if not valid_rows:
        raise RuntimeError("No rendered pairs found; run render_site.py first.")

    df_valid = pd.DataFrame(valid_rows)
    sample = df_valid.sample(n=min(n_pairs, len(df_valid)), random_state=seed)

    def eval_row(row: Any) -> dict[str, Any]:
        da = renders_root / row.task_slug / row.model_a
        db = renders_root / row.task_slug / row.model_b
        res_ab = judge_pair_once(api_base, api_key, model, row.instruction, da, db)
        res_ba = judge_pair_once(api_base, api_key, model, row.instruction, db, da)
        win_ab = row.model_a if str(res_ab.get("winner", "")).upper().startswith("A") else row.model_b
        win_ba = row.model_b if str(res_ba.get("winner", "")).upper().startswith("A") else row.model_a
        consistent = win_ab == win_ba
        human_winner = row.winner
        agreed = (win_ab == human_winner) if consistent else None
        return {
            "vote_id": row.vote_id,
            "task_slug": row.task_slug,
            "model_a": row.model_a,
            "model_b": row.model_b,
            "human_winner": human_winner,
            "judge_ab": win_ab,
            "judge_ba": win_ba,
            "consistent": consistent,
            "agreed": agreed,
            "reason_ab": res_ab.get("reason", ""),
        }

    records = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_row, r) for r in sample.itertuples(index=False)]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            print(
                f"[pair {i}/{len(futs)}] {rec['task_slug']} {rec['model_a']} vs {rec['model_b']} "
                f"human={rec['human_winner']} judge={rec['judge_ab']}/{rec['judge_ba']} ok={rec['agreed']}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    (out_dir / f"pairwise_{slug}.json").write_text(json.dumps(records, indent=2))

    cons = [r for r in records if r["consistent"]]
    n_tot = len(records)
    n_cons = len(cons)
    n_agree = sum(1 for r in cons if r["agreed"])
    # Soft accuracy counts inconsistent pairs as 0.5
    soft_acc = (n_agree + 0.5 * (n_tot - n_cons)) / max(n_tot, 1)
    summary = {
        "model": model,
        "n_pairs": n_tot,
        "consistent_rate": round(n_cons / max(n_tot, 1), 4),
        "consistent_agreement": round(n_agree / max(n_cons, 1), 4),
        "soft_agreement": round(soft_acc, 4),
    }
    print("PAIRWISE SUMMARY:", json.dumps(summary, indent=2))
    return summary


def run_rubric(
    fdb_root: Path,
    renders_root: Path,
    api_base: str,
    api_key: str,
    model: str,
    n_sites: int,
    workers: int,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    briefs = pd.read_parquet(fdb_root / "data" / "briefs.parquet")
    rubric = pd.read_parquet(fdb_root / "data" / "rubric_scores.parquet")
    df = rubric.merge(briefs[["task_slug", "instruction"]], on="task_slug", how="inner")

    valid = []
    for row in df.itertuples(index=False):
        rdir = renders_root / row.task_slug / row.model_id
        if (rdir / "desktop_fold.png").is_file():
            valid.append(row)
    if not valid:
        raise RuntimeError("No rendered sites found; run render_site.py first.")

    df_valid = pd.DataFrame(valid)
    sample = df_valid.sample(n=min(n_sites, len(df_valid)), random_state=seed)

    def eval_row(row: Any) -> dict[str, Any]:
        rdir = renders_root / row.task_slug / row.model_id
        content: list[dict[str, Any]] = [
            {"type": "text", "text": f"## Client Brief\n{row.instruction[:2500]}"},
        ]
        content.extend(site_images_content(rdir, "Website"))
        content.append({"type": "text", "text": "Grade this website on the rubric. Reply in JSON."})
        pred = call_vlm(api_base, api_key, model, RUBRIC_SYSTEM, content)
        return {
            "task_slug": row.task_slug,
            "model_id": row.model_id,
            "gt_overall": float(row.overall),
            "gt_structure": float(row.area_structure),
            "gt_visual_craft": float(row.area_visual_craft),
            "gt_content_use": float(row.area_content_use),
            "pred_overall": float(pred.get("overall", 0)),
            "pred_structure": float(pred.get("area_structure", 0)),
            "pred_visual_craft": float(pred.get("area_visual_craft", 0)),
            "pred_content_use": float(pred.get("area_content_use", 0)),
            "critique": pred.get("critique", ""),
        }

    records = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_row, r) for r in sample.itertuples(index=False)]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            print(
                f"[rubric {i}/{len(futs)}] {rec['task_slug']}/{rec['model_id']} "
                f"gt={rec['gt_overall']:.1f} pred={rec['pred_overall']:.1f}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    (out_dir / f"rubric_{slug}.json").write_text(json.dumps(records, indent=2))

    rdf = pd.DataFrame(records)
    summary: dict[str, Any] = {"model": model, "n_sites": len(rdf)}
    for col in ("overall", "structure", "visual_craft", "content_use"):
        gt = rdf[f"gt_{col}"]
        pr = rdf[f"pred_{col}"]
        summary[f"{col}_spearman"] = round(float(spearmanr(gt, pr).statistic), 4)
        summary[f"{col}_pearson"] = round(float(pearsonr(gt, pr).statistic), 4)
        summary[f"{col}_mae"] = round(float((gt - pr).abs().mean()), 2)
    print("RUBRIC SUMMARY:", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdb-root", type=Path, default=Path("/data/development/model-cache/fdb"))
    ap.add_argument("--renders", type=Path, default=Path("/data/development/model-cache/fdb-renders"))
    ap.add_argument("--out", type=Path, default=Path("/data/development/model-cache/fdb-calibration"))
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--api-key", default=DEFAULT_API_KEY)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["pairwise", "rubric", "both"], default="both")
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--n-rubric", type=int, default=24)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode in ("pairwise", "both"):
        run_pairwise(
            args.fdb_root, args.renders, args.api_base, args.api_key, args.model, args.n_pairs, args.workers, args.out, args.seed
        )
    if args.mode in ("rubric", "both"):
        run_rubric(
            args.fdb_root, args.renders, args.api_base, args.api_key, args.model, args.n_rubric, args.workers, args.out, args.seed
        )


if __name__ == "__main__":
    main()
