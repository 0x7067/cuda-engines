"""Check early, middle and late Muse ledger records on an idle local worker."""
import argparse
import json
import random
import time
import urllib.request


def post(path, **kwargs):
    req = urllib.request.Request("http://127.0.0.1:5902/" + path, json.dumps(kwargs).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=14400) as res:
        return json.load(res)


def ledger(model, size):
    def encode(text):
        return post("tokenize", model=model, prompt=text, add_special_tokens=False)["tokens"]

    rng = random.Random(492109)
    codes = [f"{n:010x}" for n in rng.sample(range(16**10), 12)[:3]]
    names = ["LARCH", "TOPAZ", "CEDAR"]
    records = [encode(f"\nSPECIAL RECORD: The verification code for {k} is {v}.\n")
               for k, v in zip(names, codes)]
    marker = "LEDGER_ROWS_HERE"
    text = ("Ledger 0. Remember the exact verification codes in the three special records.\n"
            + marker + "\nReturn the verification codes for LARCH, TOPAZ and CEDAR in that order. "
            "Write only the three codes separated by spaces.")
    base = post("tokenize", model=model, messages=[dict(role="user", content=text)],
                chat_template_kwargs={"reasoning_effort": "low"},
                add_generation_prompt=True)["tokens"]
    key = encode(marker)
    start, = [i for i in range(len(base)) if base[i:i+len(key)] == key]
    count = size - len(base) + len(key) - sum(map(len, records))
    if count < 10:
        raise ValueError("context too small")
    rows = []
    while len(rows) < count:
        rows.extend(encode("".join(f"{i:06d},{rng.randrange(10**6):06d},{rng.randrange(10**6):06d}\n"
                                   for i in range(8192))))
    ids = base[:start] + records[0] + rows[:count//2] + records[1] + rows[count//2:count]
    return ids + records[2] + base[start+len(key):], codes


def run(model, context, check_limit=False):
    ids, codes = ledger(model, context - 512)
    if len(ids) + 512 != context:
        raise ValueError("wrong prompt length")
    start = time.monotonic()
    result = post("v1/completions", model=model, prompt=ids, max_tokens=512, temperature=0)
    usage = result["usage"]
    answer = result["choices"][0]["text"].rpartition("assistant to=user")[-1].split()
    passed = usage["prompt_tokens"] == len(ids) and answer == codes
    print(json.dumps(dict(model=model, context=context, usage=usage, passed=passed,
                          seconds=round(time.monotonic() - start, 3))), flush=True)
    if check_limit:
        # Reuse the ledger prefix so a boundary check costs one more chunk.
        start = time.monotonic()
        usage = post("v1/completions", model=model, prompt=ids + [28] * 511,
                     max_tokens=1, temperature=0)["usage"]
        full = (usage["prompt_tokens"], usage["completion_tokens"]) == (context - 1, 1)
        print(json.dumps(dict(model=model, boundary=context, usage=usage, passed=full,
                              seconds=round(time.monotonic() - start, 3))), flush=True)
        passed &= full
    return int(not passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("context", type=int)
    parser.add_argument("--check-limit", action="store_true",
                        help="reuse the ledger to test the exact total token limit")
    args = parser.parse_args()
    raise SystemExit(run(args.model, args.context, args.check_limit))
