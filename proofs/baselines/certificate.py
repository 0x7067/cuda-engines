"""Extract closed numerical claims from a PROOF_OUT file for a fresh Lean check."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re


PROOFS = {
    "Timing.Bound": "Timing.certify (by decide) rfl",
    "Timing.MedianRates": "by decide",
    "Timing.Aggregate": "Timing.group rfl",
    "Timing.Compared": "Timing.compareRuns (by decide) rfl rfl",
    "Timing.AgainstSource": "Timing.compareSource (Timing.compareRuns (by decide) rfl rfl) rfl rfl rfl",
    "Generation.Verified": "Generation.sound rfl",
    "Generation.Seeded": "Generation.sampled rfl",
}
DEPTH = "set_option maxRecDepth 8192"


def extract(text):
    """Only copy numeric literals. Build all Lean commands and proof terms here."""
    lines = text.splitlines()
    has_generation = lines[:2] == ["import Timing", "import Generation"]
    header = ["import Timing"] + ["import Generation"] * has_generation + [DEPTH]
    body = lines[len(header):]
    if lines[:len(header)] != header or not body or len(body) % 2:
        raise ValueError("Missing header or incomplete certificate")
    out = header.copy()
    counts = Counter()
    for i in range(0, len(body), 2):
        # The label is descriptive only. Never run it or use it to select
        # a theorem. The kernel checks the arguments of the statement.
        match = re.fullmatch(r"example : ([A-Za-z.]+) ([0-9 ,\[\]⟨⟩]+) := (.+)", body[i + 1])
        if not body[i].startswith("-- ") or not match:
            raise ValueError(f"Malformed statement at line {len(header) + i + 2}")
        name, values, proof = match.groups()
        if PROOFS.get(name) != proof or (name.startswith("Generation.") and not has_generation):
            raise ValueError(f"Unknown proof at line {len(header) + i + 2}")
        out.append(f"example : {name} {values} := {PROOFS[name]}")
        counts[name] += 1
    return "\n".join(out) + "\n", counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", help="Expected digest of the complete saved file")
    args = parser.parse_args()
    data = args.certificate.read_bytes()
    digest = sha256(data).hexdigest()
    if args.sha256 is not None and digest != args.sha256:
        parser.error("Certificate SHA-256 mismatch")
    try:
        source, counts = extract(data.decode("utf-8"))
    except ValueError as error:
        parser.error(str(error))
    with args.output.open("x", encoding="utf-8") as out:
        out.write(source)
    print("Certificate SHA-256", digest)
    for name, n in sorted(counts.items()):
        print(name, n)


if __name__ == "__main__":
    main()
