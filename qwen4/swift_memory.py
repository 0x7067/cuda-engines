"""Check host RAM for a local Swift launch before pinning the 19.85 GiB PLE."""

import sys
from pathlib import Path

GIB = 1 << 30


def headroom(proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    """Return the tightest host or cgroup v2 estimate, in bytes."""
    available = next(
        int(line.split()[1]) * 1024
        for line in (proc / "meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    result = (available, "host")
    for entry in (proc / "self/cgroup").read_text().splitlines():
        if not entry.startswith("0::/") or ".." in Path(entry[3:]).parts:
            continue
        group = root / entry[3:].lstrip("/")
        # The service can be unlimited while its parent user slice is full.
        while True:
            limit = group / "memory.max"
            if limit.is_file() and (value := limit.read_text().strip()) != "max":
                used = int((group / "memory.current").read_text())
                stats = dict(
                    row.split()
                    for row in (group / "memory.stat").read_text().splitlines()
                )
                # Count only clean inactive file cache as reclaimable.
                cache = (
                    int(stats["inactive_file"])
                    - int(stats["file_dirty"])
                    - int(stats["file_writeback"])
                )
                result = min(result, (int(value) - used + max(0, cache), str(group)))
            if group == root:
                break
            group = group.parent
    return result


if __name__ == "__main__":
    # Leave room for staging, CUDA and the drafter, plus the server's host LRU and BF16 vision weights.
    required = 27 if "--serve" in sys.argv[1:] else 24
    if "--both" in sys.argv[1:]:
        required += 4  # The two 3 GiB prefix caches replace a single 2 GiB cache.
    free, source = headroom()
    if free < required * GIB:
        sys.exit(
            f"Swift needs about {required} GiB of available host RAM. "
            f"Only {free / GIB:.1f} GiB available at {source}."
        )
