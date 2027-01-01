"""Run on one isolated Glimmer server. Keep token fixtures across all arms."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import check_context
from strata import inputs
from vllm.bench import PROMPTS


def post(path, **body):
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/{path}",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as response:
        return json.load(response)


def freeze(directory):
    inputs.export(directory, args.port)
    rows = (HERE / "results/strata/stock.jsonl").read_text().splitlines()
    with (directory / "histories.txt").open("w") as out:
        for row in map(json.loads, rows):
            if row["mode"] != "serial" or row["prompt"] == "long.json":
                continue
            prompt = json.loads((directory / row["prompt"]).read_text())
            ids = prompt + row["ids"][:-1]
            print(Path(row["prompt"]).stem, len(ids), len(prompt)-1, *ids, file=out)
    speed = {}
    for task, text in PROMPTS.items():
        prompt = post("apply-template", messages=[dict(role="user", content=text)],
                      reasoning_effort="high" if task == "reason" else "low",
                      chat_template_kwargs={"current_date": inputs.CAPTURE_DATE})["prompt"]
        speed[task] = post("tokenize", content=prompt, add_special=True, parse_special=True)["tokens"]
    (directory / "speed.json").write_text(json.dumps(speed))
    ids, codes = check_context.ledger(post, args.context - 512)
    (directory / "ledger.json").write_text(json.dumps([ids, codes]))


def emit(**kwargs):
    print(json.dumps(kwargs), flush=True)


def complete(task, prompt, seed, count, ledger=None):
    t = time.monotonic()
    result = post("completion", prompt=prompt, n_predict=count, cache_prompt=False,
                  temperature=int(bool(seed)), top_k=64, top_p=0.95, min_p=0, seed=seed,
                  ignore_eos=ledger is None, return_tokens=True,
                  preserved_tokens=["<|start|>", "<|message|>", "<|eot|>", "<|eom|>"])
    timings = result["timings"]
    ids = result["tokens"]
    if (result.get("truncated") or timings.get("cache_n", 0) or
            result["tokens_evaluated"] != len(prompt) or
            timings["prompt_n"] != len(prompt) or timings["predicted_n"] != len(ids) or
            (ledger is None and len(ids) != count)):
        raise ValueError((task, len(prompt), len(ids), timings))
    answer = check_context.final_answer(result["content"])
    passed = None
    if ledger is not None:
        passed = (answer == ledger and result["stop_type"] != "limit" and
                  timings.get("draft_n_accepted", 0) > 0)
    emit(task=task, seed=seed, seconds=time.monotonic()-t, timings=timings,
         digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
         passed=passed, stop=result["stop_type"])
    if passed is False:
        (args.out / "ledger-failure.txt").write_text(result["content"])
        raise SystemExit("ledger answer, stop condition or draft acceptance failed")


TASKS = {
    "intervals": "Implement merge(xs) in Python. Given unsorted pairs of integers [lo,hi] "
                 "representing closed intervals, merge overlapping intervals (including shared endpoints, "
                 "but not adjacent integers) into a sorted list of lists. Do not mutate the input.",
    "paths": "Implement norm(path) in Python. Lexically normalize a nonempty Unix path, collapsing "
             "repeated slashes, . and .., preserving unmatched .. only in relative paths. "
             "Treat // as /. Return . for empty relative result. No imports.",
    "roman": "Implement roman(s) in Python. Parse canonical uppercase Roman numerals 1 to 3999 "
             "and raise ValueError for any other string. No imports.",
}


def coding():
    for task, text in TASKS.items():
        result = post("v1/chat/completions", model="glimmer", temperature=0, seed=0, max_tokens=1536,
                      reasoning_effort="low", messages=[dict(role="user", content=text +
                      " Return just the function in one Python code block.")])
        choice, = result["choices"]
        (args.out / (task+".txt")).write_text(choice["message"].get("content") or "")
        emit(task=task, finish=choice["finish_reason"], usage=result["usage"])


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        freeze(args.inputs)
    if args.speed or args.control:
        prompts = json.loads((args.inputs / "speed.json").read_text())
        complete("warmup", prompts["python"], 17, 64)
        for seed in ((0,) if args.control else (0, 42, 43, 44)):
            for task, prompt in prompts.items():
                complete(task, prompt, seed, 256 if seed else 128)
    if args.coding:
        coding()
    if args.parallel or args.ledgers:
        import concurrent_trials
        concurrent_trials.sweep(args)
    if args.long:
        ids, codes = json.loads((args.inputs / "ledger.json").read_text())
        if len(ids) != args.context - 512:
            raise ValueError("wrong ledger size")
        complete("ledger", ids, 42, 512, codes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", type=int, default=307200)
    parser.add_argument("--port", type=int, default=18986)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--ledgers", type=int, metavar="CLIENTS",
                        help="split context among CLIENTS simultaneous ledgers")
    for option in ("freeze", "speed", "coding", "long", "control", "parallel"):
        parser.add_argument("--"+option, action="store_true")
    args = parser.parse_args()
    if args.ledgers is not None:
        if not 1 <= args.ledgers <= args.slots:
            parser.error("ledger clients must fit the available slots")
        if args.context // args.ledgers < 1536:
            parser.error("each ledger needs at least 1536 context tokens")
    main()
