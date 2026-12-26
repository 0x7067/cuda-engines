#!/usr/bin/env python3
"""Generate a render-verified synthetic web design SFT dataset modeled on FDB.

Pipeline:
  1. Synthesize diverse, realistic client briefs (strictly disjoint from FDB's 12 briefs)
     with concrete brand identity, color tokens, typography direction, copy voice, and pages.
  2. Distill complete, self-contained responsive static websites + <thought> design plans
     from a frontier teacher model (default: claude-fable-5-2 via local CLIProxy).
  3. Render every generated website in headless Chrome (1440x900 desktop + 390x844 mobile)
     and keep ONLY builds that pass deterministic hygiene checks (zero JS errors, zero
     horizontal overflow, non-empty content).
  4. Write clean ChatML JSONL (`messages` with `reasoning_content` + `content`) ready for
     Colab QLoRA training on Qwen4-35B-A3B (`SWIFTW8`) and Muse-Glimmer-1.5-30B.

Usage:
  uv run --with requests --with playwright python3 experiments/design-lora/gen_design_dataset.py \
      --out /data/development/model-cache/design-sft-v1 \
      --teacher claude-fable-5-2 \
      --n-briefs 120 --workers 3
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from render_site import find_chrome, render_one

DEFAULT_API_BASE = os.environ.get("TEACHER_API_BASE", "http://127.0.0.1:8317/v1")
DEFAULT_API_KEY = os.environ.get("TEACHER_API_KEY", os.environ.get("CLIPROXYAPI_API_KEY", ""))

DOMAINS = [
    ("Architectural concrete & timber studio", "editorial Swiss grid, warm stone & charcoal, restrained serif + grotesque"),
    ("Specialty Japanese matcha & tea roastery", "wabi-sabi minimalism, rice paper & moss green, vertical rhythm"),
    ("Independent vinyl pressing & mastering house", "industrial print catalog, stark black/cream/vermilion, tabular mono"),
    ("Botanical apothecary & natural skincare", "apothecary label craft, linen & deep amber, fine hairline borders"),
    ("Precision mechanical watch microbrand", "horological dark dial, brushed steel & warm gold, macro detail framing"),
    ("Artisanal sourdough & viennoiserie bakery", "warm tactile editorial, flour cream & crust brown, expressive display serif"),
    ("Bespoke gravel bicycle framebuilder", "workshop technical manual, olive & anodized copper, blueprint diagrams"),
    ("Contemporary photography & art museum", "gallery exhibition catalog, stark white space, asymmetrical grid"),
    ("Developer observability & tracing platform", "crisp high-density dark/light telemetry UI, geometric sans + crisp mono"),
    ("Independent documentary film festival", "cinema poster typography, high-contrast ink & saffron, schedule matrix"),
    ("Acoustic guitar & stringed instrument luthier", "craftsman journal, cedar & ebony palette, large editorial photography layout"),
    ("Small-batch hot sauce & fermentary", "bold screenprinted poster aesthetic, chili red & newsprint, playful display type"),
    ("Nordic modular furniture atelier", "Scandinavian catalog clarity, birch & slate, generous whitespace"),
    ("Marine conservation & coral research institute", "scientific field report, deep ocean navy & sand, clear data cards"),
    ("Boutique specialty coffee equipment maker", "industrial design studio, matte black & brushed aluminum, spec tables"),
    ("Independent literary press & bookshop", "bookish classicism, warm ivory & burgundy, refined readable measure"),
    ("Urban climbing & bouldering gym", "kinetic athletic energy, chalk white & cobalt, crisp schedule/pass UI"),
    ("Climate-tech heat pump & home energy startup", "trustworthy modern utility, crisp sky/forest palette, interactive savings calculator"),
    ("Handmade ceramics & stoneware studio", "tactile gallery lookbook, clay terracotta & bone, quiet editorial pacing"),
    ("Boutique cybersecurity red-team consultancy", "authoritative austere dark-on-light or obsidian technical brief, zero cliché matrix tropes"),
    ("Regional rail & slow-travel tour operator", "vintage travel timetable modernized, forest green & brass, route explorer"),
    ("Audio synthesizer & modular eurorack maker", "hardware faceplate aesthetic, anodized charcoal & patch-cable accents, interactive spec panel"),
    ("Specialty flower farm & seasonal CSA", "botanical press editorial, sage & buttercream, seasonal calendar"),
    ("Independent architectural lighting studio", "gallery chiaroscuro, warm tungsten glow on deep charcoal, fixture catalog"),
    ("Modern pediatric dental & orthodontics clinic", "calm approachable warmth, soft sage & terracotta, zero childish clipart"),
    ("Boutique IP & creative-industry law firm", "sharp editorial authority, ink navy & alabaster, clean typographic hierarchy"),
    ("Specialty running club & trail race series", "topographic outdoor magazine, granite & signal orange, race course cards"),
    ("Artisan chocolate bean-to-bar maker", "single-origin tasting notes aesthetic, cacao & parchment, origin map cards"),
    ("Custom letterpress & stationery print shop", "tactile paper-stock showcase, cotton white & indigo ink, sample book layout"),
    ("Independent coworking & maker loft", "architectural floorplan clarity, warm concrete & ochre, membership comparison"),
]

BRIEF_GEN_SYSTEM = """You write realistic, concise web design client briefs modeled on real freelance marketplace briefs.
Each brief must specify:
- Brand name (original, memorable, grounded — never generic like 'Acme' or 'Nova')
- Audience & core conversion goal
- Required sections / interactive views (5-7 concrete items: e.g. hero, filterable catalog/schedule, detail drawer/modal, inquiry form, FAQ accordion, etc.)
- Brand identity & visual direction (concrete color palette with hex codes, typography pairing vibe, tone of voice, and what clichés to avoid)
- Concrete starter copy / data items (3-5 real-sounding products, events, or projects with names, prices/dates, and short descriptions).

Output plain Markdown (no outer code fences), 250-400 words."""

TEACHER_SYSTEM = """You are an elite web designer and frontend engineer.
Given a client brief, build a complete, production-quality, responsive static website as a single self-contained `index.html` inside a single ```html ... ``` block.

Design & craft requirements:
- Strong visual hierarchy, generous whitespace, deliberate editorial or brand-native layout (distinct grid, strong focal point, clear typographic scale using Google Fonts with crisp fallbacks).
- Intentional color system with disciplined contrast (WCAG AA+) and refined micro-details (hairline dividers, thoughtful spacing rhythm, clear hover/focus states).
- Embed all CSS in `<style>` and all JS in `<script>` with genuine interactive behaviors (view/tab switching, filterable catalogs/schedules, detail drawers/modals, calculators, or FAQ accordions).
- Use crisp inline `<svg>` for brand logos, icons, and bespoke editorial illustrations/diagrams (never rely on broken external image URLs).
- Strictly avoid generic AI-slop defaults (no purple/indigo neon gradients, no monotonous 3-column rounded-box feature grids, no generic glassmorphism unless the brief explicitly asks for it).
- Ensure zero console errors and zero horizontal overflow on both 1440px desktop and 390px mobile."""

THOUGHT_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL | re.IGNORECASE)
HTML_RE = re.compile(r"```html\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_HTML_RE = re.compile(r"(<!doctype\s+html.*</html>)", re.DOTALL | re.IGNORECASE)


def chat_completion(
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 16000,
    timeout: int = 300,
    reasoning_effort: str | None = "medium",
) -> tuple[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    last_err = None
    for attempt in range(5):
        try:
            r = requests.post(
                f"{api_base.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if r.status_code == 400:
                raise RuntimeError(f"HTTP 400: {r.text[:300]}")
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return (msg.get("reasoning_content") or ""), (msg.get("content") or "")
        except Exception as exc:
            last_err = exc
            if "HTTP 400" in str(exc):
                raise
            time.sleep(min(30, 3 * (2**attempt)))
    raise RuntimeError(f"API failed after 5 attempts: {last_err}")


def generate_one(
    idx: int,
    domain: str,
    aesthetic: str,
    out_root: Path,
    api_base: str,
    api_key: str,
    brief_model: str,
    teacher_model: str,
    chrome_path: str,
) -> dict[str, Any]:
    item_dir = out_root / "items" / f"item_{idx:04d}"
    record_path = item_dir / "record.json"
    if record_path.is_file():
        return json.loads(record_path.read_text())

    item_dir.mkdir(parents=True, exist_ok=True)
    brief_path = item_dir / "brief.md"
    if brief_path.is_file():
        brief = brief_path.read_text()
    else:
        _, brief = chat_completion(
            api_base,
            api_key,
            brief_model,
            BRIEF_GEN_SYSTEM,
            f"Write a distinct client website brief for: {domain}.\nVisual direction seed: {aesthetic}.\nVariant seed #{idx}.",
            temperature=0.9,
            max_tokens=1024,
            timeout=120,
        )
        brief = brief.strip()
        brief_path.write_text(brief)

    reasoning, content = chat_completion(
        api_base,
        api_key,
        teacher_model,
        TEACHER_SYSTEM,
        f"## Client Brief\n\n{brief}\n\nBuild the complete, responsive, self-contained `index.html`.",
        temperature=0.65,
        max_tokens=16000,
        timeout=360,
        reasoning_effort="low",
    )

    m_thought = THOUGHT_RE.search(content)
    if m_thought and not reasoning:
        reasoning = m_thought.group(1).strip()
    m_html = HTML_RE.search(content)
    if m_html:
        html = m_html.group(1).strip()
    else:
        m_any = ANY_HTML_RE.search(content)
        html = m_any.group(1).strip() if m_any else ""

    site_dir = item_dir / "site"
    render_dir = item_dir / "render"
    site_dir.mkdir(parents=True, exist_ok=True)
    if html:
        (site_dir / "index.html").write_text(html)
        metrics = render_one(site_dir, render_dir, chrome_path, skip_existing=False)
    else:
        metrics = {"render_ok": False, "hygiene_pass": False, "error": "no html block extracted"}

    rec = {
        "idx": idx,
        "domain": domain,
        "aesthetic": aesthetic,
        "brief": brief,
        "reasoning": reasoning,
        "html_chars": len(html),
        "render_ok": metrics.get("render_ok", False),
        "hygiene_pass": metrics.get("hygiene_pass", False),
        "metrics": metrics,
        "teacher": teacher_model,
    }
    record_path.write_text(json.dumps(rec, indent=2))
    return rec


def export_jsonl(out_root: Path) -> tuple[int, int]:
    train_path = out_root / "design_sft_clean.jsonl"
    total = 0
    kept = 0
    with train_path.open("w") as fout:
        for rec_file in sorted((out_root / "items").glob("item_*/record.json")):
            total += 1
            rec = json.loads(rec_file.read_text())
            if not rec.get("hygiene_pass"):
                continue
            html_file = rec_file.parent / "site" / "index.html"
            if not html_file.is_file():
                continue
            html = html_file.read_text()
            if len(html) < 2500:
                continue
            kept += 1
            row = {
                "id": f"design_{rec['idx']:04d}",
                "domain": rec["domain"],
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an elite web designer and frontend engineer. Build complete, "
                            "production-quality, responsive static websites as a single self-contained "
                            "`index.html` with deliberate typography, hierarchy, color contrast, and brand craft."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"## Client Brief\n\n{rec['brief']}\n\n"
                            "Build the complete, responsive, self-contained `index.html` inside a ```html ... ``` block."
                        ),
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": rec.get("reasoning") or "",
                        "content": f"```html\n{html}\n```",
                    },
                ],
            }
            fout.write(json.dumps(row) + "\n")
    return total, kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data/development/model-cache/design-sft-v1"))
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--api-key", default=DEFAULT_API_KEY)
    ap.add_argument("--brief-model", default="anthropic/claude-sonnet-5.5")
    ap.add_argument("--teacher", default="claude-fable-5-2")
    ap.add_argument("--n-briefs", type=int, default=120)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    chrome_path = find_chrome()
    rng = random.Random(args.seed)
    schedule = []
    for i in range(args.n_briefs):
        dom, aes = DOMAINS[i % len(DOMAINS)]
        schedule.append((i, dom, aes))
    rng.shuffle(schedule)

    print(f"Generating {len(schedule)} synthetic design examples with teacher={args.teacher} workers={args.workers}...")
    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                generate_one,
                idx,
                dom,
                aes,
                args.out,
                args.api_base,
                args.api_key,
                args.brief_model,
                args.teacher,
                chrome_path,
            ): idx
            for idx, dom, aes in schedule
        }
        for done_i, fut in enumerate(as_completed(futs), 1):
            idx = futs[fut]
            try:
                rec = fut.result()
                if rec.get("hygiene_pass"):
                    ok += 1
                print(
                    f"[{done_i}/{len(futs)}] item_{idx:04d} chars={rec.get('html_chars', 0)} "
                    f"render={rec.get('render_ok')} hygiene={rec.get('hygiene_pass')} (kept={ok})"
                )
            except Exception as exc:
                print(f"[{done_i}/{len(futs)}] item_{idx:04d} FAILED: {exc}")

    total, kept = export_jsonl(args.out)
    print(f"Exported {kept}/{total} clean examples to {args.out / 'design_sft_clean.jsonl'}")


if __name__ == "__main__":
    main()
