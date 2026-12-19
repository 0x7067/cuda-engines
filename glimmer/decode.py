"""Measure decode-only candidates against identical target-only greedy prompts."""
import argparse
import json
import os
import statistics
import sys

import edit
import engine

EDIT_PROMPT = (
    "Return the whole Python module unchanged except rename seconds to duration. "
    "Only output the source.\n\n"
    + "".join(f"def wait_{i}(seconds):\n    # Keep the clock monotonic across retries.\n"
              f"    return clock.monotonic() + seconds + {i}\n\n" for i in range(10))
)
PROMPTS = {**engine.CHAT, "edit": EDIT_PROMPT}

DRAFTS = {f"df{n}": n for n in range(1, 8)}
PROFILES = {
    "target": [],
    **{name: [] for name in DRAFTS},
    "backend": ["--backend-sampling"],
    "ngram": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "5",
              "--spec-ngram-simple-size-m", "6"],
    "repeat": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "16",
              "--spec-ngram-simple-size-m", "16"],
    "threads": ["-t", "2", "--poll", "100"],
}


def compare(args):
    # With --pair the serial control uses untouched dispatch, including prefill.
    pair = getattr(args, "pair", False)
    if pair:
        for key in ("GLIMMER_PAIR", "GLIMMER_MMVQ", "GLIMMER_VEC"):
            os.environ.pop(key, None)

    baseline = {}
    ok = True
    for profile in ["target", *args.profiles]:
        args.profile = profile
        args.decode_flags = PROFILES[profile]
        drafted = 0
        draft = DRAFTS.get(profile, 0)
        if pair and draft:
            os.environ.update(GLIMMER_PAIR="1", GLIMMER_VEC="1")
        with engine.server(args, draft):
            params = engine.request(args.port, "props")["default_generation_settings"]["params"]
            if params["backend_sampling"] != ("--backend-sampling" in args.decode_flags):
                raise RuntimeError("Unexpected backend sampling setting")
            engine.generate(args, "Hello", 24)
            for name in args.prompts:
                prompt = engine.PROMPTS.get(name)
                if prompt is None:
                    prompt = engine.request(args.port, "apply-template", {
                        "messages": [{"role": "user", "content": PROMPTS[name]}]})["prompt"]
                runs = [engine.generate(args, prompt, args.tokens) for _ in range(args.repeats)]
                reference = baseline.setdefault(name, runs[0][0])
                first = min((i for tokens, _ in runs for i, t in enumerate(tokens)
                             if t != reference[i]), default=None)
                timings = [t for _, t in runs]
                n = sum(t.get("draft_n", 0) for t in timings)
                if draft and any(t.get("draft_n", 0) <= 0 for t in timings):
                    raise RuntimeError("No DFlash work recorded")
                drafted += n
                rate = statistics.median(t["predicted_per_second"] for t in timings)
                parity = "EXACT" if first is None else f"DIFF@{first}"
                print(profile, name, round(rate, 2), parity, n, file=sys.stderr, flush=True)
                print(json.dumps(dict(profile=profile, prompt=name, parity=parity, median_tps=rate,
                                      ctx=args.ctx, slots=args.slots, kv=args.kv, uncensored=args.uncensored,
                                      vec="GLIMMER_VEC" in os.environ, mmvq="GLIMMER_MMVQ" in os.environ,
                                      pair="GLIMMER_PAIR" in os.environ,
                                      timings=timings, tokens=[ids for ids, _ in runs])), flush=True)
                ok &= first is None
        if "--spec-type" in args.decode_flags and not drafted:
            print(f"{profile}: no drafts observed", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=list(PROFILES)[1:], default=["repeat"])
    parser.add_argument("--prompts", nargs="+", choices=[*engine.PROMPTS, *PROMPTS],
                        default=["code", "prose", "copy", "python", "design", "edit"])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--pair", action="store_true",
                        help="compare diagnostic df2 vector attention to untouched serial dispatch")
    parser.add_argument("--uncensored", action="store_true")
    parser.set_defaults(ctx=1048576, slots=8, kv="q4_0", port=18986)
    args = parser.parse_args()
    if args.pair or "GLIMMER_VEC" in os.environ or "GLIMMER_MMVQ" in os.environ:
        engine.require_diagnostics()
    if args.pair and args.profiles != ["df2"]:
        parser.error("--pair requires --profiles df2")
    if args.tokens < 2 or args.repeats < 1:
        parser.error("need two or more tokens and at least one repeat")
    os.environ.pop("GLIMMER_EDIT", None)
    os.environ.pop("GLIMMER_SPLIT", None)
    if args.uncensored:
        path = edit.CACHE / f"edit-{edit.PACKED[:12]}.f32"
        edit.verify(path.read_bytes(), edit.PACKED)
        os.environ["GLIMMER_EDIT"] = str(path)
    sys.exit(compare(args))
