"""Fixed, short answer checks shared by the two Glimmer targets."""

import hashlib
import json
from pathlib import Path


DATE = "2026-12-19"
LIMIT = 512
QUESTIONS = {
    "multiply": ("Compute 347 times 86.", "29842"),
    "fraction": ("Simplify 231/385 as an irreducible fraction a/b.", "3/5"),
    "clock": ("It is 22:47 on a 24-hour clock. What time will it be in 196 minutes? Use HH:MM.", "02:03"),
    "binary": ("Convert decimal 173 to binary without a prefix.", "10101101"),
    "leap": ("Give the date 60 days after 2024-01-01 in YYYY-MM-DD.", "2024-03-01"),
    "modulo": ("What is the smallest positive integer with remainders 2, 3 and 4 "
               "on division by 3, 5 and 7 respectively?", "53"),
    "slice": ("What does Python print for print('abcdefghijklmnop'[-2:2:-3])?", "olif"),
    "alias": ("What does Python print for a=[[0]]*4; a[1][0]=7; print(sum(x[0] for x in a))?", "28"),
    "loop": ("What does Python print for print(sum(i*i for i in range(15) if i%3==1))?", "335"),
    "regex": ("In Python with re imported, what does print(len(re.findall('aba', 'abababa'))) print?", "2"),
    "sort": ("Sort the integers 11, -4, 8, -19, 8, 20, 3 in ascending order. "
             "Separate them with commas and no spaces.", "-19,-4,3,8,8,11,20"),
    "filter": ("List the IDs of paid orders with amount > 40 in input order, joined by commas "
               "without spaces. Rows are (A,paid,40),(B,paid,54),(C,open,75),(D,paid,41).", "B,D"),
    "ledger": ("Events in chronological order are SET x=8, ADD x 3, BEGIN, SET x=2, ADD x 7, "
               "ROLLBACK, ADD x 1. Give the final integer x.", "12"),
    "graph": ("Directed edges with travel times are A-B 8, A-C 3, C-B 2, B-D 2, C-D 9, "
              "A-D 10. Give the length of a shortest path from A to D.", "7"),
    "queue": ("An empty FIFO receives push 7, push 3, pop, push 8, push 2, pop, push 1. "
              "List remaining values from front to back with commas and no spaces.", "8,2,1"),
    "median": ("What is the median of 7, 21, 4, 88, 20, 9, 17, 31?", "18.5"),
    "letters": ("How many times does the lowercase character r appear in strawberry raspberry cranberry?", "9"),
    "reverse": ("Reverse the characters in the string K7aQ9L2xP.", "Px2L9Qa7K"),
    "extract": ("Extract the value of code for id 204. Data are id=240 code=KJ-41, "
                "id=204 code=KT-14, id=402 code=KJ-14.", "KT-14"),
    "repeat": ("Repeat the string a9B exactly six times, with no spaces.", "a9Ba9Ba9Ba9Ba9Ba9B"),
}


def export(fmt, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "plan.txt").open("w") as plan:
        for name, (question, _) in QUESTIONS.items():
            text = question + " Give only the answer without explanations, markdown or final punctuation."
            ids = fmt.encode([dict(role="user", content=text)], "low", date=DATE)
            path = directory / f"{name}.json"
            path.write_text(json.dumps(ids))
            for mode in ("serial", "graph"):
                print(f"1 {mode} a8 fp32 {LIMIT} {path}", file=plan)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def extract(fmt, directory, profile):
    """Keep only final answers and token hashes, including stop IDs where returned."""
    root = Path(directory)

    def capture(engine):
        path = root / f"answers-{profile}-{engine}.jsonl"
        return list(map(json.loads, path.read_text().splitlines()))

    target, strata = capture("gguf"), capture("strata")
    if len(target) != len(QUESTIONS) or len(strata) != 2 * len(QUESTIONS):
        raise ValueError("Incomplete capture")
    for i, name in enumerate(QUESTIONS):
        prompt = json.loads((root / "answers" / f"{name}.json").read_text())
        serial, graph = strata[2*i:2*i+2]
        result = dict(model=profile, question=name, input_sha256=digest(prompt))
        for key, row in (("gguf", target[i]), ("serial", serial), ("graph", graph)):
            ids = row["ids"]
            if (row["prompt"] != (name if key == "gguf" else f"{name}.json")
                    or row["n"] != len(prompt) or not 0 < len(ids) <= LIMIT
                    or not all(type(v) is int and 0 <= v < 202048 for v in ids)):
                raise ValueError(f"Invalid {key} capture for {name}")
            if key != "gguf" and (row["mode"], row["precision"], row["wire"]) != (key, "a8", "fp32"):
                raise ValueError(f"Unexpected Strata configuration for {name}")
            result[key] = dict(n=len(ids), sha256=digest(ids), answer=fmt.decode(ids)["content"])
        if serial["ids"] != graph["ids"]:
            raise ValueError(f"Native speculative mismatch on {profile} {name}")
        result["decode_us"] = {r["mode"]: round(1e6 * r["seconds"]) for r in (serial, graph)}
        yield result
