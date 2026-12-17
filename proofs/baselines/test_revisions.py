from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from disagreements import comparisons, top_two
import greedy
import panels
import prefill
import record_change
from revisions import MODES, SNAPSHOTS, Trial, bounds, check_prefixes, gate, intervals, parse, snapshots, speed


def record():
    rows = []
    for mode in MODES:
        rows.append(f"{mode} decode_ids " + "8 " * 127 + "prefill_id 7")
        for i in range(1, 6):
            rows.append(f"{mode} repeat {i} prefill_ns 200 decode_ns 400 EXACT")
        rows.append(f"{mode} 127 + 128 full vocabulary logit rows")
    return "\n".join(rows)


def capture_fixture(root, engine, side, files):
    for name in record_change.outputs(engine):
        if name.stem == side:
            (root / name.parent).mkdir(exist_ok=True)
            data = bytes([int(side == "before")])
            if name.suffix == ".txt":
                data += root.name.encode()
            (root / name).write_bytes(data)


class RevisionTests(unittest.TestCase):
    def test_score_index_matches_the_archived_winners(self):
        base = Path(__file__).resolve().parent / "speedups" / "panels"
        for pack, engine, mode in (("pi", "qwen", "bf16"), ("terminal", "qwen", "bf16"),
                                   ("inkling", "inkling", "wht4-swa-bf16")):
            for order in ("forward", "reverse"):
                with self.subTest(pack=pack, order=order):
                    saved = (base / pack / (order + ".tsv")).read_text()
                    index = record_change.score_index(base / pack / order, engine, mode)
                    self.assertCountEqual(index.splitlines(), saved.splitlines())
        self.assertRaises(ValueError, record_change.score_index, base, "qwen", "wht4")
        self.assertRaises(ValueError, record_change.score_index, base, "qwen4", "fp8")

    def test_qwen4_score_index_selects_both_prefixes_for_its_mode(self):
        base = Path(__file__).resolve().parent / "speedups" / "panels" / "unbound"
        for order in ("forward", "reverse"):
            rows = (base / (order + ".tsv")).read_text().splitlines()
            runs = {s: parse((base / order / s / "run.txt").read_text()) for s in record_change.SIDES}
            records = {"revisions.tsv": "\n".join(rows[:8]) + "\n"}
            with mock.patch.object(record_change, "audit", return_value=(records, runs)):
                for mode in MODES:
                    expected = [s for s in rows if ".prefix\t" not in s or f"/{mode}.prefix\t" in s]
                    index = record_change.score_index(base / order, "qwen4", mode)
                    self.assertEqual(index.splitlines(), expected)

    def test_first_pair(self):
        cpu = np.zeros(greedy.WIDTH, "<f4")
        serial = cpu.copy()
        cpu[[2, 5]] = 1
        serial[6] = 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ("pi", "bf16", 1, 63, cpu, serial, root)
            entry, pin = greedy.first_pair(*args)
            file = "pi-bf16-1-63.first"
            self.assertEqual(entry, f"{file}\t248320\t2\t6\n")
            self.assertTrue(pin.endswith(f"  {file}\n"))
            self.assertEqual((root / file).read_bytes(), cpu.tobytes() + serial.tobytes())
            self.assertRaises(FileExistsError, greedy.first_pair, *args)
            self.assertRaises(ValueError, greedy.first_pair, "pi", "bf16", 1, 64, cpu, serial)
            self.assertRaises(ValueError, greedy.first_pair, "pi", "bf16", 1, 0, cpu, cpu)
            serial[7] = np.nan
            self.assertRaises(ValueError, greedy.first_pair, "pi", "bf16", 1, 0, cpu, serial)

    def test_greedy_continuation(self):
        expected = list(range(256))
        rows = []
        for pair in range(1, 6):
            for order in range(2):
                for p in range(4):
                    ids = " ".join(map(str, expected[64*p:64*(p+1)]))
                    rows.append(f"generated {pair} {order} {(pair % 2 ^ order)*4} {p} {ids}")
        greedy.timed(rows, expected)
        self.assertEqual(greedy.shared(expected, expected), 256)
        self.assertEqual(greedy.shared([1, 2, 3], [1, 9, 3]), 1)
        for bad in (rows[1:], rows[::-1], rows[:-1] + [rows[-1].replace("255", "45")]):
            self.assertRaises(ValueError, greedy.timed, bad, expected)

    def test_prefill_schedule(self):
        lines = []
        ids = {}
        for n in prefill.LENGTHS:
            for run in range(8):
                order = prefill.TAGS[run%4:] + prefill.TAGS[:run%4]
                if run >= 4:
                    order = order[::-1]
                for slot, tag in enumerate(order):
                    choice = ids[n, tag] = n + prefill.TAGS.index(tag)
                    lines.append(f"bf16 {n} {run} {slot} {tag} {choice} 19 EXACT")
        times = prefill.parse("bf16", lines, ids)
        self.assertEqual(len(times), 20)
        self.assertEqual(times[128, "latest"], [19]*8)
        for old, new in [("bf16", "k8v5"), ("31 0", "32 0"), ("both", "routes"),
                         ("both 31", "both 99"), ("19", "0"), ("EXACT", "CHANGED")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                prefill.parse("bf16", [lines[0].replace(old, new), *lines[1:]], ids)
        self.assertRaises(ValueError, prefill.parse, "bf16", lines[1:], ids)

    def test_device_requires_one_free_gpu(self):
        idle = "NVIDIA GeForce RTX 3090, 602.0, 300.0, 24115, 0\n"
        for line in (idle, idle.removeprefix("NVIDIA ")):
            with mock.patch("record_change.subprocess.check_output", side_effect=[line, ""]):
                self.assertEqual(record_change.device()["watts"], "300.0")
        for lines in ([idle, "99"], [idle + idle], [idle.replace("24115", "1024"), ""],
                      [idle.replace("3090", "3090 Ti"), ""], [idle.replace("GeForce ", ""), ""],
                      [idle.replace("3090", "4080"), ""], [idle.replace(", 0\n", ", 1\n"), ""]):
            with mock.patch("record_change.subprocess.check_output", side_effect=lines):
                self.assertRaises(RuntimeError, record_change.device)

    def test_capture_manifest(self):
        def run(root, engine, side, files):
            order.append(side)
            capture_fixture(root, engine, side, files)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            pack = directory / "weights"
            pack.write_bytes(b"fixture")
            builds = [directory / name for name in ("a", "b")]
            for build in builds:
                driver = build / "qwen/build/revision"
                driver.parent.mkdir(parents=True)
                driver.write_text("fixture " + build.name)
                (build / "commit").write_text(build.name * 40)
            self.assertRaises(ValueError, record_change.inputs, "qwen", pack, None, [builds[0]]*2)
            self.assertRaises(ValueError, record_change.inputs, "inkling", pack, None, builds)
            self.assertRaises(ValueError, record_change.inputs, "qwen", pack, pack, builds)
            files, commits = record_change.inputs("qwen", pack, None, builds)
            prepared = record_change.fingerprint(files)
            root = directory / "out"
            args = (root, "qwen", files, commits)
            order = []
            usage = mock.Mock(free=1 << 40, total=2 << 40)
            gpu = {"name": "NVIDIA GeForce RTX 3090", "driver": "600.1", "watts": "300.00"}
            first = directory / "forward"
            with mock.patch("record_change.time.sleep"), \
                    mock.patch("record_change.device", return_value=gpu), \
                    mock.patch("record_change.capture", side_effect=run), \
                    mock.patch("record_change.shutil.disk_usage", return_value=usage):
                record_change.record(*args, reverse=True)
                self.assertEqual(order, ["after", "before"])
                record_change.record(first, *args[1:], reverse=False)
                self.assertEqual(order[-2:], ["before", "after"])
                self.assertRaises(FileExistsError, record_change.record, *args, False)
                usage.free = 2048
                self.assertRaises(ValueError, record_change.record, directory / "low", *args[1:], False)
            record_change.verify(*args, reverse=True)
            record_change.verify(first, *args[1:], pair=root)
            self.assertRaisesRegex(ValueError, "order", record_change.verify, *args)
            self.assertRaisesRegex(ValueError, "separate", record_change.verify,
                                   first, *args[1:], pair=first)
            manifest = root / "capture.json"
            info = json.loads(manifest.read_text())
            log = root / "qwen/before.txt"
            original = log.read_bytes()
            log.write_bytes((first / "qwen/before.txt").read_bytes())
            manifest.write_text(json.dumps({**info, "outputs": record_change.measurements(root, "qwen")}))
            self.assertRaisesRegex(ValueError, "Duplicate timing", record_change.verify,
                                   first, *args[1:], pair=root)
            log.write_bytes(original)
            manifest.write_text(json.dumps(info))
            for label in ("GeForce RTX 3090", "NVIDIA GeForce RTX 3090 Ti"):
                changed = {**info, "gpu": dict(gpu, name=label)}
                manifest.write_text(json.dumps(changed))
                if label == "GeForce RTX 3090":
                    record_change.verify(*args, reverse=True)
                else:
                    with self.assertRaisesRegex(ValueError, "GPU description"):
                        record_change.verify(*args, reverse=True)
            for fields in ({"order": ["before", "after"]}, {"gpu": None},
                           {"gpu": dict(gpu, watts="200")}):
                manifest.write_text(json.dumps({**info, **fields}))
                self.assertRaises(ValueError, record_change.verify, first, *args[1:], pair=root)
            manifest.write_text(json.dumps(info))
            pack.write_bytes(b"changed")
            with mock.patch("record_change.shutil.disk_usage", return_value=mock.Mock(free=1 << 40, total=2 << 40)), \
                    mock.patch("record_change.device") as device:
                with self.assertRaisesRegex(ValueError, "Capture inputs changed"):
                    record_change.record(directory / "stale", *args[1:], False, prepared=prepared)
                device.assert_not_called()
            self.assertRaisesRegex(ValueError, "Changed binary", record_change.verify, *args, reverse=True)
            pack.write_bytes(b"fixture")
            (root / "qwen/after.panel").write_bytes(b"changed")
            self.assertRaisesRegex(ValueError, "Changed captures", record_change.verify, *args, reverse=True)
            info["outputs"] = record_change.measurements(root, "qwen")
            manifest.write_text(json.dumps(info))
            self.assertRaisesRegex(ValueError, "Unstable", record_change.verify,
                                   first, *args[1:], pair=root)
            self.assertEqual(len(list(record_change.outputs("qwen4"))), 16)
            self.assertEqual(len(list(record_change.outputs("inkling"))), 6)

    def test_identical_binaries_are_controls_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {"before": root / "binary-a", "after": root / "binary-b"}
            for path in files.values():
                path.write_bytes(b"same observer and engine")
            commits = {"before": "a" * 40, "after": "b" * 40}
            gpu = {"name": "GeForce RTX 3090", "driver": "600.1", "watts": "300"}
            usage = mock.Mock(free=1 << 40, total=2 << 40)
            with mock.patch("record_change.time.sleep"), \
                    mock.patch("record_change.device", return_value=gpu), \
                    mock.patch("record_change.capture", side_effect=capture_fixture), \
                    mock.patch("record_change.shutil.disk_usage", return_value=usage):
                for order, reverse in (("forward", False), ("reverse", True)):
                    args = (root / order, "qwen", files, commits)
                    record_change.record(*args, reverse=reverse)
                    record_change.verify(*args, reverse=reverse)
                with self.assertRaisesRegex(ValueError, "identical"):
                    record_change.verify(root / "forward", "qwen", files, commits, pair=root / "reverse")

    def test_archive(self):
        self.assertEqual(len(SNAPSHOTS["qwen4"]), 26)
        pairs = list(comparisons())
        self.assertEqual(len(pairs), len(set(pairs)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "versions"
            for text in ("", "qwen4 " + "z"*40, ("inkling " + "1"*40 + "\n")*2):
                path.write_text(text)
                self.assertRaises(ValueError, snapshots, path)

    def test_actual_runner_up(self):
        self.assertEqual(top_two(np.array([-2., 8., 1., 1.]), 1), (1, 2))
        self.assertIsNone(top_two(np.array([0., -0., -1.]), 0))
        self.assertRaises(ValueError, top_two, np.array([0., 3.]), 0)
        self.assertRaises(ValueError, top_two, np.array([0., np.nan]), 0)

    def test_panel_records(self):
        for engine, (pp, vocab) in panels.ENGINES.items():
            name = SNAPSHOTS[engine][-1]
            mode = panels.cache(engine, name)
            rows = [f"panel {mode} {pp} 128" + (" 1" + " 8"*32)*4]
            rows.extend(f"repeat {r} prefill_ns 98 decode_ns 400 EXACT" for r in range(1,6))
            rows.append(f"captured 128 rows {vocab}")
            t = panels.parse(rows, engine, mode)
            self.assertEqual(t.stable, 6)
            self.assertEqual(t.predictions[::33], [1]*4)
            self.assertEqual(panels.predictions(t), [8]*128)
            self.assertRaises(ValueError, panels.parse, rows[:-1], engine, mode)
            self.assertRaises(ValueError, panels.parse, rows, engine, "badmode")
            changed = rows.copy()
            ids = " 2" + " 8"*32 + (" 1" + " 8"*32)*3
            changed[2] = changed[2].replace(" EXACT", " CHANGED" + ids)
            changed[-1] += " CHANGED" + ids
            self.assertRaises(ValueError, panels.parse, changed, engine, mode)
            archive = panels.parse(changed, engine, mode, archive=True)
            self.assertEqual(archive.stable, 1)
            self.assertEqual(archive.predictions[0], 2)
            for suffix in (" 0", " -1", " bad"):
                invalid = changed.copy()
                invalid[-1] += suffix
                self.assertRaises(ValueError, panels.parse, invalid, engine, mode, archive=True)
            for old, new in [(" 8 ", f" {vocab} "), (" 400 ", " 2 "), (" 98 ", " nan "),
                             ("EXACT", "FAIL"), ("repeat 1", "repeat 2")]:
                data = "\n".join(rows).replace(old, new, 1).splitlines()
                self.assertRaises(ValueError, panels.parse, data, engine, mode)
            candidate = Trial(t.predictions, [95]*5, [395]*5)
            gate(t, candidate, (128, 128), "bytes", "decode", Fraction(1), rows=128, addends=4)
            self.assertRaises(ValueError, gate, t, candidate, (128, 128), "bytes",
                              "prefill", Fraction(1), rows=128, addends=4)
        self.assertEqual(panels.cache("inkling", "8a499a1"), "fp8")
        self.assertEqual(panels.cache("inkling", "5fbf69c"), "wht4-swa-bf16")

    def test_legacy_decode_only_requires_genuinely_absent_prefixes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = [("before.prefix", [1]), ("after.prefix", [1])]
            args = (root, records, 2, "decode", "bytes")
            self.assertEqual(check_prefixes(*args), "")
            (root / "capture.json").write_text("{}")
            self.assertRaises(FileNotFoundError, check_prefixes, *args)
            (root / "capture.json").unlink()
            for name, _ in records:
                (root / name).symlink_to("missing")
            self.assertRaises(FileNotFoundError, check_prefixes, *args)

    def test_partial_qwen4_capture_cannot_downgrade_to_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = [(Path(side) / "wht4.prefix", [1]) for side in ("before", "after")]
            args = (root, records, 2, "decode", "bytes")
            for path, _ in records:
                (root / path.parent).mkdir()
            self.assertEqual(check_prefixes(*args), "")
            for side in ("before", "after"):
                other = root / side / "bf16.prefix"
                other.touch()
                self.assertRaises(FileNotFoundError, check_prefixes, *args)
                other.unlink()
                other.symlink_to("missing")
                self.assertRaises(FileNotFoundError, check_prefixes, *args)
                other.unlink()

    def test_prefix_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = [("before.prefix", [1]), ("after.prefix", [1])]
            self.assertRaises(FileNotFoundError, check_prefixes, root, records, 2, "prefill", "bytes")
            def write(name, row):
                np.array(row, dtype="<f4").tofile(root / name)
            for name, _ in records:
                write(name, [0, 2])
            self.assertEqual(check_prefixes(root, records, 2, "prefill", "bytes"),
                             "before.prefix\t2\t1\nafter.prefix\t2\t1\n")
            write("after.prefix", [-0., 2])
            check_prefixes(root, records, 2, "prefill", "top1")
            self.assertRaises(ValueError, check_prefixes, root, records, 2, "prefill", "bytes")
            for row in ([2, 0], [2, 2], [np.inf, 0], [2]):
                write("after.prefix", row)
                self.assertRaises(ValueError, check_prefixes, root, records, 2, "prefill", "top1")

    def test_strict_bounds(self):
        # The open interval must widen even for an exact multiple of 0.001.
        self.assertEqual(bounds([2], [1]), (999, 5001))
        self.assertEqual(bounds([100, 200], [100, 200]), (496, 2016))
        sample = parse(record())
        rows = list(intervals({"a": sample, "b": sample}))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], "a b bf16 prefill 995 1006 same\n")

    def test_paired_trace(self):
        text = record()
        results = parse(text)
        self.assertEqual(results["bf16"].predictions, [8] * 127 + [7])
        self.assertEqual(results["wht4"].prefill, [200] * 5)
        self.assertEqual(results["wht4"].decode, [400] * 5)
        self.assertEqual(speed(results["wht4"].decode, results["bf16"].prefill), 2)
        for old, new in [("repeat 2", "repeat 3"), ("EXACT", "CHANGED"),
                         ("prefill_id 7", "prefill_id 248320"), ("400", "0"),
                         ("8 8 8", "8 8"), ("wht4", "bf16"), ("8 8 8", "8 -2 8")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                parse(text.replace(old, new, 1))
        self.assertRaises(ValueError, parse, text + "\ninvalid")

    def test_new_regression_gate(self):
        old = parse(record())["wht4"]
        new = Trial(old.predictions, [98, 98, 98, 98, 98], [399] * 5)
        gate(old, new, (255, 255), "bytes", "prefill", Fraction(2))
        gate(old, new, (200, 255), "top1", "prefill", Fraction(2))
        for matches, claim, stage, ratio in (
                ((200, 255), "bytes", "prefill", 1), ((0, 253), "top1", "prefill", 1),
                ((255, 255), "bytes", "decode", 1), ((255, 255), "bytes", "prefill", 0)):
            with self.assertRaises(ValueError):
                gate(old, new, matches, claim, stage, Fraction(ratio))
        # A single outlier invalidates the claim even with a faster median.
        new.prefill[-1] = 200
        self.assertRaises(ValueError, gate, old, new, (255, 255), "bytes", "prefill", Fraction(1))
        new.prefill[-1] = 98
        new.predictions = [1] * 128
        self.assertRaises(ValueError, gate, old, new, (255, 255), "top1", "prefill", Fraction(1))


if __name__ == "__main__":
    unittest.main()
