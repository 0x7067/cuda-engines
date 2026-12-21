"""Check Muse ledger retrieval on an idle llama.cpp worker, optionally filling the last token."""
import argparse
import json
import random
import time
import urllib.request


def ledger(post, size):
    def encode(text, first=False):
        return post("tokenize", content=text, add_special=first, parse_special=True)["tokens"]

    rng = random.Random(492109)
    codes = [f"{n:010x}" for n in rng.sample(range(16**10), 12)[:3]]
    records = [f"\nSPECIAL RECORD: The verification code for {k} is {v}.\n"
               for k, v in zip(("LARCH", "TOPAZ", "CEDAR"), codes)]
    marker = "__LEDGER_ROWS__"
    text = ("Ledger 0. Remember the exact verification codes in the three special records.\n"
            + marker.join(records)
            + "Return the verification codes for LARCH, TOPAZ and CEDAR in that order. "
            "Write only the three codes separated by spaces.")
    prompt = post("apply-template", messages=[dict(role="user", content=text)],
                  reasoning_effort="low")["prompt"]
    first, middle, last = prompt.split(marker)
    head, center, tail = encode(first, True), encode(middle), encode(last)
    fill = size - len(head) - len(center) - len(tail)
    if fill < 2:
        raise ValueError("context too small")
    rows = []
    while len(rows) < fill:
        block = encode("".join(f"{i:06d},{rng.randrange(10**6):06d},{rng.randrange(10**6):06d}\n"
                               for i in range(min(8192, fill - len(rows)))))
        if not block:
            raise ValueError("empty ledger tokenization")
        rows.extend(block)
    return head + rows[:fill//2] + center + rows[fill//2:fill] + tail, codes


def final_answer(text):
    # Score only the user-facing response, never a code mentioned in analysis.
    tail = text.rsplit("<|start|>assistant", 1)[-1]
    header, marker, answer = tail.partition("<|message|>")
    if marker:
        if header.strip() not in ("", "to=user", "assistant to=user"):
            return []
    else:
        answer = tail.rpartition("assistant to=user")[-1]
    return answer.split("<|eot|>")[0].split("<|eom|>")[0].split()


def run(args):
    def post(path, **body):
        req = urllib.request.Request(args.base_url.rstrip("/") + "/" + path,
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=14400) as response:
            return json.load(response)

    ids, codes = ledger(post, args.context - 512)
    if len(ids) != args.context - 512:
        raise ValueError("wrong prompt length")

    def complete(prompt, limit, boundary=False, sample=False):
        start = time.monotonic()
        result = post("completion", prompt=prompt, id_slot=0, n_predict=limit,
                      cache_prompt=True, temperature=int(sample), seed=42,
                      preserved_tokens=["<|start|>", "<|message|>", "<|eot|>", "<|eom|>"],
                      response_fields=["content", "tokens_evaluated", "tokens_predicted",
                                       "truncated", "timings", "stop_type"])
        timings = result["timings"]
        passed = (result["tokens_evaluated"] == len(prompt)
                  and timings["cache_n"] + timings["prompt_n"] == len(prompt)
                  and 1 <= result["tokens_predicted"] <= limit)
        # llama.cpp flags the last available token as truncated with --no-context-shift.
        if not boundary:
            passed &= not result["truncated"] and final_answer(result["content"]) == codes
            if sample:
                passed &= timings.get("draft_n_accepted", 0) > 0
        print(json.dumps(dict(case="boundary" if boundary else "sample" if sample else "retrieval", passed=passed,
                              context=args.context, prompt=result["tokens_evaluated"],
                              generated=result["tokens_predicted"], truncated=result["truncated"],
                              stop=result["stop_type"], timings=timings,
                              seconds=round(time.monotonic() - start, 3))), flush=True)
        return passed

    passed = complete(ids, 512)
    if args.require_draft:
        passed &= complete(ids, 512, sample=True)
    if args.check_limit:
        passed &= complete(ids + [28] * 511, 1, boundary=True)
    return int(not passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("--context", type=int, default=393216)
    parser.add_argument("--check-limit", action="store_true",
                        help="append 511 tokens and request the last token using the same slot")
    parser.add_argument("--require-draft", action="store_true")
    raise SystemExit(run(parser.parse_args()))
