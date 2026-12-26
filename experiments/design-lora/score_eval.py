#!/usr/bin/env python3
"""Score a local eval run on FDB's 12 held-out briefs using the calibrated VLM judge.

Computes:
  1. Rubric scores (overall, structure, visual_craft, content_use) across all 12 briefs.
  2. Blind head-to-head pairwise win rate (both AB and BA orders) against either:
     - an FDB anchor model (e.g. `qwen3.8-max-prime`, `human-golden`, `claude-fable-5.2`), OR
     - another local eval run directory (e.g. Base vs. Design-LoRA!).
  3. Generates a blind side-by-side HTML review gallery (`review_ab.html`) for human inspection.

Usage:
  uv run --with pandas --with pyarrow --with pillow --with requests \
      python3 experiments/design-lora/score_eval.py \
      --run-a /data/development/model-cache/fdb-evals/qwen4-heretic-fable2k-base \
      --fdb-anchor qwen3.8-max-prime \
      --judge claude-fable-5-2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from calibrate_judge import (
    DEFAULT_API_BASE,
    DEFAULT_API_KEY,
    RUBRIC_SYSTEM,
    call_vlm,
    judge_pair_once,
    site_images_content,
)


def score_rubric_run(
    run_dir: Path,
    briefs_df: pd.DataFrame,
    api_base: str,
    api_key: str,
    judge_model: str,
    workers: int = 4,
) -> list[dict[str, Any]]:
    cache_path = run_dir / f"rubric_{judge_model.replace('/', '_')}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text())

    def one(row: Any) -> dict[str, Any]:
        slug = row.task_slug
        rdir = run_dir / "renders" / slug
        if not (rdir / "desktop_fold.png").is_file():
            return {"task_slug": slug, "error": "missing render"}
        content: list[dict[str, Any]] = [
            {"type": "text", "text": f"## Client Brief\n{row.instruction[:2500]}"},
        ]
        content.extend(site_images_content(rdir, "Website"))
        content.append({"type": "text", "text": "Grade this website on the rubric. Reply in JSON."})
        pred = call_vlm(api_base, api_key, judge_model, RUBRIC_SYSTEM, content)
        return {
            "task_slug": slug,
            "overall": float(pred.get("overall", 0)),
            "area_structure": float(pred.get("area_structure", 0)),
            "area_visual_craft": float(pred.get("area_visual_craft", 0)),
            "area_content_use": float(pred.get("area_content_use", 0)),
            "critique": pred.get("critique", ""),
        }

    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, r) for r in briefs_df.itertuples(index=False)]
        for fut in as_completed(futs):
            rec = fut.result()
            out.append(rec)
            print(f"[rubric {run_dir.name}] {rec['task_slug']:14s} overall={rec.get('overall')}")
    out.sort(key=lambda x: x["task_slug"])
    cache_path.write_text(json.dumps(out, indent=2))
    return out


def compare_runs(
    name_a: str,
    renders_a: dict[str, Path],
    name_b: str,
    renders_b: dict[str, Path],
    briefs_df: pd.DataFrame,
    api_base: str,
    api_key: str,
    judge_model: str,
    workers: int = 4,
) -> list[dict[str, Any]]:
    def one(row: Any) -> dict[str, Any]:
        slug = row.task_slug
        da = renders_a.get(slug)
        db = renders_b.get(slug)
        if not da or not db or not (da / "desktop_fold.png").is_file() or not (db / "desktop_fold.png").is_file():
            return {"task_slug": slug, "error": "missing render"}
        res_ab = judge_pair_once(api_base, api_key, judge_model, row.instruction, da, db)
        res_ba = judge_pair_once(api_base, api_key, judge_model, row.instruction, db, da)
        win_ab = name_a if str(res_ab.get("winner", "")).upper().startswith("A") else name_b
        win_ba = name_b if str(res_ba.get("winner", "")).upper().startswith("A") else name_a
        winner = win_ab if win_ab == win_ba else "TIE"
        return {
            "task_slug": slug,
            "name_a": name_a,
            "name_b": name_b,
            "win_ab": win_ab,
            "win_ba": win_ba,
            "winner": winner,
            "reason_ab": res_ab.get("reason", ""),
        }

    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, r) for r in briefs_df.itertuples(index=False)]
        for fut in as_completed(futs):
            rec = fut.result()
            out.append(rec)
            print(f"[pair {name_a} vs {name_b}] {rec['task_slug']:14s} -> {rec.get('winner')}")
    out.sort(key=lambda x: x["task_slug"])
    return out


def build_blind_gallery(
    out_dir: Path,
    name_a: str,
    renders_a: dict[str, Path],
    name_b: str,
    renders_b: dict[str, Path],
    slugs: list[str],
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    img_dir = out_dir / "gallery_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    key_map = []
    cards = []
    for slug in slugs:
        flip = rng.choice([False, True])
        left_name, right_name = (name_b, name_a) if flip else (name_a, name_b)
        left_dir, right_dir = (renders_b[slug], renders_a[slug]) if flip else (renders_a[slug], renders_b[slug])
        shutil.copy2(left_dir / "desktop_fold.png", img_dir / f"{slug}_L.png")
        shutil.copy2(right_dir / "desktop_fold.png", img_dir / f"{slug}_R.png")
        key_map.append({"slug": slug, "L": left_name, "R": right_name})
        cards.append(
            f"<section style='margin:32px 0;padding:16px;border:1px solid #ddd;border-radius:8px'>"
            f"<h2>{slug}</h2>"
            f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:16px'>"
            f"<div><h3>Option L</h3><img src='gallery_imgs/{slug}_L.png' style='width:100%;border:1px solid #ccc'></div>"
            f"<div><h3>Option R</h3><img src='gallery_imgs/{slug}_R.png' style='width:100%;border:1px solid #ccc'></div>"
            f"</div></section>"
        )
    (out_dir / "blind_key.json").write_text(json.dumps(key_map, indent=2))
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Blind A/B Design Review</title>"
        "<style>body{font-family:system-ui;max-width:1600px;margin:0 auto;padding:24px;background:#fafafa}</style>"
        "</head><body><h1>Blind A/B Design Review</h1>"
        + "".join(cards)
        + "</body></html>"
    )
    out_html = out_dir / "review_ab.html"
    out_html.write_text(html)
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdb-root", type=Path, default=Path("/data/development/model-cache/fdb"))
    ap.add_argument("--fdb-renders", type=Path, default=Path("/data/development/model-cache/fdb-renders"))
    ap.add_argument("--run-a", type=Path, required=True)
    ap.add_argument("--run-b", type=Path, help="Optional second local eval run to compare against")
    ap.add_argument("--fdb-anchor", help="Optional FDB model_id to compare run-a against (e.g. qwen3.8-max-prime)")
    ap.add_argument("--judge", default="claude-fable-5-2")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--api-key", default=DEFAULT_API_KEY)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    briefs = pd.read_parquet(args.fdb_root / "data" / "briefs.parquet")
    pub = briefs[briefs["brief_public"] == True].sort_values("task_slug").copy()  # noqa: E712

    rub_a = score_rubric_run(args.run_a, pub, args.api_base, args.api_key, args.judge, args.workers)
    df_a = pd.DataFrame([r for r in rub_a if "overall" in r])
    print(f"\n=== RUBRIC MEAN ({args.run_a.name}, n={len(df_a)}) ===")
    print(df_a[["overall", "area_structure", "area_visual_craft", "area_content_use"]].mean().round(2).to_string())

    renders_a = {r.task_slug: args.run_a / "renders" / r.task_slug for r in pub.itertuples(index=False)}

    if args.run_b:
        rub_b = score_rubric_run(args.run_b, pub, args.api_base, args.api_key, args.judge, args.workers)
        df_b = pd.DataFrame([r for r in rub_b if "overall" in r])
        print(f"\n=== RUBRIC MEAN ({args.run_b.name}, n={len(df_b)}) ===")
        print(df_b[["overall", "area_structure", "area_visual_craft", "area_content_use"]].mean().round(2).to_string())
        renders_b = {r.task_slug: args.run_b / "renders" / r.task_slug for r in pub.itertuples(index=False)}
        pairs = compare_runs(args.run_a.name, renders_a, args.run_b.name, renders_b, pub, args.api_base, args.api_key, args.judge, args.workers)
        out_p = args.run_a / f"vs_{args.run_b.name}.json"
        out_p.write_text(json.dumps(pairs, indent=2))
        wins_a = sum(1 for p in pairs if p.get("winner") == args.run_a.name)
        wins_b = sum(1 for p in pairs if p.get("winner") == args.run_b.name)
        ties = sum(1 for p in pairs if p.get("winner") == "TIE")
        print(f"\nHEAD-TO-HEAD: {args.run_a.name}={wins_a}  {args.run_b.name}={wins_b}  TIE={ties}")
        gal = build_blind_gallery(args.run_a / f"gallery_vs_{args.run_b.name}", args.run_a.name, renders_a, args.run_b.name, renders_b, list(pub["task_slug"]))
        print(f"Blind A/B gallery: {gal}")

    if args.fdb_anchor:
        renders_b = {r.task_slug: args.fdb_renders / r.task_slug / args.fdb_anchor for r in pub.itertuples(index=False)}
        pairs = compare_runs(args.run_a.name, renders_a, args.fdb_anchor, renders_b, pub, args.api_base, args.api_key, args.judge, args.workers)
        out_p = args.run_a / f"vs_fdb_{args.fdb_anchor}.json"
        out_p.write_text(json.dumps(pairs, indent=2))
        wins_a = sum(1 for p in pairs if p.get("winner") == args.run_a.name)
        wins_b = sum(1 for p in pairs if p.get("winner") == args.fdb_anchor)
        ties = sum(1 for p in pairs if p.get("winner") == "TIE")
        print(f"\nVS FDB {args.fdb_anchor}: {args.run_a.name}={wins_a}  {args.fdb_anchor}={wins_b}  TIE={ties}")


if __name__ == "__main__":
    main()
