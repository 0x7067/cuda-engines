#!/usr/bin/env python3
"""Attach an already-allocated Colab runtime (e.g., from Web UI) to colab-cli."""

import argparse
import sys
import time

# Run with: ~/.local/share/uv/tools/google-colab-cli/bin/python scripts/colab_attach.py <name>
from colab_cli.common import State
from colab_cli.state import SessionState


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="One or more session names to register in colab-cli")
    ap.add_argument("--gpus", default="A100,G4,L4", help="Accepted GPU types (comma-separated)")
    ap.add_argument("--wait", type=int, default=45, help="Seconds to wait for assignment")
    ap.add_argument("--list", action="store_true", help="List active assignments and attached sessions, then exit")
    args = ap.parse_args()

    st = State()
    if args.list:
        attached = {s.endpoint: s.name for s in st.store.list().values()}
        assignments = st.client.list_assignments()
        if not assignments:
            print("No active Colab assignments.")
            return
        for a in assignments:
            tag = attached.get(a.endpoint, "unattached")
            print(f"{a.endpoint}\t{a.accelerator.value}\t{a.machine_shape.name}\t{tag}")
        return

    if not args.names:
        ap.error("Provide at least one session name or pass --list")

    wanted = {g.strip().upper() for g in args.gpus.split(",") if g.strip()}
    remaining = list(args.names)
    deadline = time.time() + args.wait
    while remaining:
        existing_endpoints = {
            s.endpoint for s in st.store.list().values() if s.name not in remaining
        }
        assignments = st.client.list_assignments()
        matched = [
            a
            for a in assignments
            if a.accelerator.value.upper() in wanted
            and a.endpoint not in existing_endpoints
        ]
        while remaining and matched:
            name = remaining.pop(0)
            a = matched.pop(0)
            info = a.runtime_proxy_info
            st.store.add(
                SessionState(
                    name=name,
                    token=info.token,
                    url=info.url,
                    endpoint=a.endpoint,
                    token_expires_at=info.expires_at(),
                    variant=a.variant.name,
                    accelerator=a.accelerator.value,
                    machine_shape=a.machine_shape.name,
                )
            )
            print(f"ATTACHED {name} -> {a.endpoint} ({a.accelerator.value}, {a.machine_shape.name})")
        if not remaining:
            return
        if time.time() >= deadline:
            found = [(a.endpoint, a.accelerator.value) for a in assignments]
            print(
                f"Timed out waiting for {remaining} on {sorted(wanted)}; found: {found}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        time.sleep(3)


if __name__ == "__main__":
    main()
