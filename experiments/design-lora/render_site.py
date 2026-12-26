#!/usr/bin/env python3
"""Render static website directories in headless Chrome and collect hygiene metrics.

Usage:
  uv run --with playwright python3 experiments/design-lora/render_site.py \
      --site /path/to/site --out /path/to/out_dir

  uv run --with playwright --with pandas --with pyarrow python3 experiments/design-lora/render_site.py \
      --fdb-root /data/development/model-cache/fdb --out /data/development/model-cache/fdb-renders --workers 4
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import shutil
import socketserver
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

CHROME_CANDIDATES = [
    "/usr/bin/google-chrome",
    "/home/denguinho/.local/bin/chromium",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
]


def find_chrome() -> str:
    for p in CHROME_CANDIDATES:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("No Chrome/Chromium binary found")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


class ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


def start_static_server(root: Path) -> tuple[ReusableTCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root))
    server = ReusableTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def collect_page_metrics(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const docEl = document.documentElement;
            const body = document.body;
            const imgs = Array.from(document.querySelectorAll('img'));
            const brokenImgs = imgs.filter(img => img.complete && img.naturalWidth === 0).map(i => i.getAttribute('src') || '');
            const textLen = (body ? body.innerText : '').trim().length;
            const domNodes = document.querySelectorAll('*').length;
            const fontsLoaded = document.fonts ? Array.from(document.fonts).filter(f => f.status === 'loaded').length : 0;
            const scrollW = Math.max(docEl.scrollWidth, body ? body.scrollWidth : 0);
            const clientW = docEl.clientWidth;
            const scrollH = Math.max(docEl.scrollHeight, body ? body.scrollHeight : 0);
            return {
                overflow_x: scrollW > clientW + 2,
                scroll_width: scrollW,
                client_width: clientW,
                scroll_height: scrollH,
                img_count: imgs.length,
                broken_img_count: brokenImgs.length,
                broken_imgs: brokenImgs.slice(0, 10),
                text_len: textLen,
                dom_nodes: domNodes,
                fonts_loaded: fontsLoaded,
                title: document.title || '',
            };
        }"""
    )


def render_one(
    site_dir: Path,
    out_dir: Path,
    chrome_path: str,
    timeout_ms: int = 15000,
    max_full_height: int = 4500,
    skip_existing: bool = True,
) -> dict[str, Any]:
    metrics_path = out_dir / "metrics.json"
    if skip_existing and metrics_path.is_file() and (out_dir / "desktop_fold.png").is_file():
        return json.loads(metrics_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    if not (site_dir / "index.html").is_file():
        res = {"site_dir": str(site_dir), "render_ok": False, "error": "missing index.html"}
        metrics_path.write_text(json.dumps(res, indent=2))
        return res

    server, port = start_static_server(site_dir)
    url = f"http://127.0.0.1:{port}/"
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, Any]] = []
    t0 = time.time()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=chrome_path,
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--font-render-hinting=none",
                ],
            )
            try:
                # Desktop 1440x900
                ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
                page = ctx.new_page()
                page.on("console", lambda m: console_errors.append(m.text[:300]) if m.type == "error" else None)
                page.on("pageerror", lambda e: page_errors.append(str(e)[:300]))
                page.on(
                    "response",
                    lambda r: failed_requests.append({"url": r.url[:200], "status": r.status})
                    if r.status >= 400
                    and r.url.startswith(f"http://127.0.0.1:{port}")
                    and not r.url.endswith("/favicon.ico")
                    else None,
                )
                page.goto(url, wait_until="networkidle", timeout=timeout_ms)
                page.wait_for_timeout(400)
                desktop = collect_page_metrics(page)
                page.screenshot(path=str(out_dir / "desktop_fold.png"), full_page=False)
                full_h = min(max(desktop["scroll_height"], 900), max_full_height)
                page.screenshot(
                    path=str(out_dir / "desktop_full.png"),
                    clip={"x": 0, "y": 0, "width": 1440, "height": full_h},
                )
                ctx.close()

                # Mobile 390x844
                mctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1)
                mpage = mctx.new_page()
                mpage.goto(url, wait_until="networkidle", timeout=timeout_ms)
                mpage.wait_for_timeout(300)
                mobile = collect_page_metrics(mpage)
                mpage.screenshot(path=str(out_dir / "mobile_fold.png"), full_page=False)
                mctx.close()
            finally:
                browser.close()

        hygiene_pass = (
            desktop["text_len"] >= 50
            and len(page_errors) == 0
            and len(failed_requests) == 0
            and desktop["broken_img_count"] == 0
            and not desktop["overflow_x"]
            and not mobile["overflow_x"]
        )
        res = {
            "site_dir": str(site_dir),
            "render_ok": True,
            "hygiene_pass": hygiene_pass,
            "elapsed_s": round(time.time() - t0, 2),
            "console_error_count": len(console_errors),
            "console_errors": console_errors[:10],
            "page_error_count": len(page_errors),
            "page_errors": page_errors[:10],
            "failed_local_request_count": len(failed_requests),
            "failed_local_requests": failed_requests[:10],
            "desktop": desktop,
            "mobile": mobile,
        }
    except Exception as exc:
        res = {
            "site_dir": str(site_dir),
            "render_ok": False,
            "hygiene_pass": False,
            "elapsed_s": round(time.time() - t0, 2),
            "error": str(exc)[:400],
        }
    finally:
        server.shutdown()
        server.server_close()

    metrics_path.write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, help="Single site directory to render")
    ap.add_argument("--fdb-root", type=Path, help="FDB dataset root to batch-render")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for batch mode")
    ap.add_argument("--force", action="store_true", help="Re-render even if metrics.json exists")
    args = ap.parse_args()

    chrome_path = find_chrome()
    if args.site:
        res = render_one(args.site, args.out, chrome_path, skip_existing=not args.force)
        print(json.dumps(res, indent=2))
        return

    if not args.fdb_root:
        ap.error("Provide either --site or --fdb-root")

    import pandas as pd

    outputs_df = pd.read_parquet(args.fdb_root / "data" / "outputs.parquet")
    rows = list(outputs_df.itertuples(index=False))
    if args.limit > 0:
        rows = rows[: args.limit]

    jobs = [
        (r.task_slug, r.model_id, args.fdb_root / r.path, args.out / r.task_slug / r.model_id)
        for r in rows
    ]
    print(f"Rendering {len(jobs)} sites with {args.workers} workers using {chrome_path}...")
    ok = 0
    hygiene = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(render_one, site_dir, out_dir, chrome_path, skip_existing=not args.force): (slug, mid)
            for slug, mid, site_dir, out_dir in jobs
        }
        for i, fut in enumerate(as_completed(futs), 1):
            slug, mid = futs[fut]
            res = fut.result()
            if res.get("render_ok"):
                ok += 1
            if res.get("hygiene_pass"):
                hygiene += 1
            if i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] render_ok={ok} hygiene_pass={hygiene} (last={slug}/{mid})")


if __name__ == "__main__":
    main()
