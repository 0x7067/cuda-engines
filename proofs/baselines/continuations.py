"""Check the complete ID sequences before replaying any checkpoint."""

from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q4 = ("chat", "code", "math")
TRIALS = {"qwen4": Q4, "unbound": Q4, "swift": (*Q4, "pt", "json", "count"),
          "inkling": ("python", "portuguese", "arithmetic")}
MTP = ("serial", "mtp1", "mtp2", "mtp3", "mtp4")
MODES = {"qwen4": MTP, "unbound": MTP, "swift": ("serial", "suffix", "dflash"),
         "inkling": tuple(f"{mode}{n}" for n in range(1, 6) for mode in ("serial", "dspark"))}


def width(name):
    return 200058 if name == "inkling" else 248320


def length(name, trial):
    if name == "inkling":
        return 39 if trial == "arithmetic" else 64
    return 192 if name == "swift" else 128


def sequence_hash(ids):
    # qwen4/src/main.cpp hashes each token as a word, not four byte updates.
    h = 14695981039346656037
    for token in ids:
        h = ((h ^ token) * 1099511628211) % (1 << 64)
    return f"hash={h:016x}"


def histories(name, text):
    data = {}
    for line in text.splitlines():
        trial, mode, *raw = line.split()
        if (trial, mode) in data or trial not in TRIALS[name] or mode not in ("prompt", *MODES[name]):
            raise ValueError(f"Unexpected or duplicate {name} run {trial} {mode}")
        ids = list(map(int, raw))
        if not ids or min(ids) < 0 or max(ids) >= width(name):
            raise ValueError(f"Invalid {name} token")
        data[trial, mode] = ids
    rows = []
    for trial in TRIALS[name]:
        prompt = data.get((trial, "prompt"))
        serial = data.get((trial, MODES[name][0]))
        if not prompt or not serial or len(serial) != length(name, trial) or len(prompt) > 128:
            raise ValueError(f"Missing or malformed history for {name} {trial}")
        for mode in MODES[name]:
            if data.get((trial, mode)) != serial:
                raise ValueError(f"Wrong {name} {trial} {mode} choices")
        rows.append((prompt, serial))
    if name in ("qwen4", "unbound"):
        for sub in (("", "recheck", "final") if name == "unbound" else ("",)):
            capture = HERE / "timings" / sub / f"{name}.txt"
            hashes = [line.split()[-1] for line in capture.read_text().splitlines()]
            if hashes != [sequence_hash(ids) for _, ids in rows for _ in MTP]:
                raise ValueError(f"{name} IDs differ from timed runs")
    return rows


def check_record(records, pins):
    """Bind the embedded prompts and emitted IDs to the original capture files."""
    groups = {name: [] for name in TRIALS}
    for line in records.splitlines(keepends=True):
        name, _, raw = line.partition(" ")
        if name not in groups or not raw.endswith("\n"):
            raise ValueError("Unknown pack or incomplete continuation record")
        groups[name].append(raw)
    count = 0
    for name, lines in groups.items():
        text = "".join(lines)
        rows = histories(name, text)
        digest = sha256(text.encode()).hexdigest()
        expected = [line for line in pins.splitlines() if line.endswith(f"  {name}/runs.txt")]
        if expected != [f"{digest}  {name}/runs.txt"]:
            raise ValueError(f"Changed prompt or generated IDs for {name}")
        count += len(MODES[name]) * sum(len(ids) for _, ids in rows)
    return count


if __name__ == "__main__":
    total = check_record((HERE / "continuations.tokens").read_bytes().decode("ascii"),
                         (HERE / "continuations.sha256").read_text())
    print(f"Checked prompt digests and {total} continuation IDs")
