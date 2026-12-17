"""The timing check must reject invalid evidence even if it shows an improvement."""
import re
import unittest

import timing


def samples(suite):
    return (timing.HERE / (suite + ".txt")).read_text().splitlines()


class Timing(unittest.TestCase):
    def test_qsa_kernel_medians(self):
        lines = samples("qsa")
        rows = list(timing.qsa(lines))
        self.assertEqual([r.label for r in rows], [
            f"QSA rows={n} ctx={ctx}" for n in (1, 512)
            for ctx in (2563, 4096, 16384, 65536, 262144)])
        self.assertTrue(all(r.unit == "us" for r in rows))
        self.assertEqual([round(r.speedup, 3) for r in rows], [
            1.692, 1.877, 3.308, 6.589, 24.214, 1.815, 1.971, 2.102, 9.937, 6.791])
        # Simulate a slower radix kernel, including a valid updated median.
        for i in range(10):
            if "radix=1 " in lines[i]:
                lines[i] = re.sub(r"us=\S+", "us=20.000000", lines[i])
        lines[10] = re.sub(r"radix=\S+", "radix=20.000000", lines[10])
        slower = list(timing.qsa(lines))
        self.assertEqual(slower[1:], rows[1:])
        self.assertAlmostEqual(slower[0].speedup, 15.523840/20)

    def test_long_decode_controls(self):
        lines = samples("qsa-decode")
        rows = list(timing.qsa_decode(lines))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r.unit == "tok/s" for r in rows))
        for i, old, new in [(0, "radix=0", "radix=1"), (2, "steps=64", "steps=65"),
                            (2, "pair=1", "pair=5"), (3, "order=1", "order=0"),
                            (3, "radix=0", "radix=1"), (14, "16384", "4096"),
                            (15, "ns=", "ns=-"), (23, "EXACT", "DRIFT")]:
            bad = lines.copy()
            bad[i] = bad[i].replace(old, new)
            self.assertNotEqual(lines, bad)
            with self.subTest(index=i, edit=new), self.assertRaises(ValueError):
                list(timing.qsa_decode(bad))
        for both, token in [(False, "0"), (True, "248320"), (True, "248046"), (True, "248044")]:
            bad = lines.copy()
            for i in range(1 + both):
                fields = bad[i].split()
                fields[2] = token
                bad[i] = " ".join(fields)
            self.assertNotEqual(lines, bad)
            with self.assertRaises(ValueError):
                list(timing.qsa_decode(bad))

    def test_qsa_invalid_samples(self):
        lines = samples("qsa")
        for i, old, new in [
                (0, "rows=1", "rows=512"), (1, "2563", "4096"), (2, "pair=2", "pair=1"),
                (3, "order=1", "order=0"), (4, "radix=1", "radix=0"),
                (5, "calls=50", "calls=5"), (55, "calls=5", "calls=50"),
                (6, "EXACT", "FAIL"), (7, "9.175040", "nan"),
                (8, "9.175040", "0.000000"), (9, "15.523840", "15.52384"),
                (10, "15.523840", "15.523841"), (10, "radix=9.175040", "radix=9.195520"),
                (54, "262144", "65536"), (109, "CPU exact", "CPU mismatch")]:
            bad = lines.copy()
            bad[i] = bad[i].replace(old, new)
            self.assertNotEqual(bad, lines)
            with self.subTest(index=i, edit=new), self.assertRaises(ValueError):
                list(timing.qsa(bad))

    def test_raw_key_samples(self):
        lines = samples("recheck/keys")
        self.assertEqual(len(lines), 84)
        a, b = timing.keys(lines)
        self.assertGreater(min(a.speedup, b.speedup), 1)
        for i, old, new in [(1, "round=1 ", "round=2 "), (2, "integer=0", "integer=1"),
                            (3, "calls=500", "calls=499"), (4, "EXACT", "FAIL"),
                            (41, "reference=", "reference=1"), (42, "248320", "98304"),
                            (81, "us=", "us=nan")]:
            bad = lines.copy()
            bad[i] = bad[i].replace(old, new)
            self.assertNotEqual(bad, lines)
            with self.subTest(index=i), self.assertRaises(ValueError):
                list(timing.keys(bad))

    def test_speed_and_slowdown(self):
        draft, suffix, sampled, _ = timing.swift(samples("swift"))
        self.assertAlmostEqual(draft.speedup, 1.205, places=3)
        self.assertGreater(sampled.speedup, 1)
        self.assertLess(suffix.speedup, 1)
        dspark, _, _, arithmetic = timing.inkling(samples("inkling"))
        self.assertAlmostEqual(dspark.before, 88.58, places=2)
        self.assertAlmostEqual(dspark.after, 76.56, places=2)
        self.assertGreater(arithmetic.speedup, 1)

    def test_duplicates_missing_or_failed_parity(self):
        for name, reader in timing.READERS.items():
            data = samples(name)
            for bad in (data[1:], data + [data[0]], [s.replace("EXACT", "FAIL") for s in data]):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    list(reader(bad))

    def test_incompatible_runs(self):
        data = samples("unbound")
        data[1] = data[1][:-2] + "ff"
        with self.assertRaisesRegex(ValueError, "Different IDs"):
            list(timing.unbound(data))
        for edit in ("DSpark=63", "accepted=190/120", "finish=stop/length", "spec_ms=nan"):
            data = samples("inkling")
            fields = data[0].split()
            index = next(i for i, s in enumerate(fields) if s.startswith(edit.split("=")[0] + "="))
            fields[index] = edit
            data[0] = " ".join(fields)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                list(timing.inkling(data))

    def test_inkling_completion_contract(self):
        for old, new in (("stop/stop", "length/length"),
                         ("length/length", "stop/stop"),
                         ("greedy=39 DSpark=39", "greedy=40 DSpark=40")):
            data = [s.replace(old, new) for s in samples("inkling")]
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "count or finish"):
                list(timing.inkling(data))

    def test_unbound_step_and_rate_rounding(self):
        lines = samples("unbound")
        # The serial mean is 128/127. Depth two can give 128/61
        # or 128/62, but no integer count gives a rounded 2.08.
        for index, old, new in [(0, "1.01 tok/step", "1.10 tok/step"),
                                (2, "2.10 tok/step", "2.08 tok/step"),
                                (4, "2.37 tok/step", "5.00 tok/step"),
                                (0, "224.8 tok/s", "226.7 tok/s")]:
            bad = lines.copy()
            bad[index] = bad[index].replace(old, new)
            self.assertNotEqual(lines, bad)
            with self.subTest(new=new), self.assertRaises(ValueError):
                list(timing.unbound(bad))

    def test_inkling_draft_counts(self):
        lines = samples("inkling")
        for old, new in [("41/154", "41/155"), ("41/154", "41/168"),
                         ("41/154", "0/448"), ("29/70", "29/56")]:
            data = [s.replace(old, new) for s in lines]
            self.assertNotEqual(lines, data)
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "Invalid acceptance"):
                list(timing.inkling(data))
        # A stop can be an accepted proposal (29) or a bonus (28).
        bonus = [s.replace("29/70", "28/70") for s in lines]
        self.assertEqual(list(timing.inkling(bonus)), list(timing.inkling(lines)))

    def test_qwen_draft_counts(self):
        lines = samples("pi")
        # 255 full or partial calls could cover 1260 transitions in
        # aggregate, but each of the 20 prompts needs at least 13 calls.
        for new in ("795/1921", "1/5044", "795/1856", "795/1944", "1005/1020"):
            data = [s.replace("795/1920", new) for s in lines]
            self.assertNotEqual(lines, data)
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "Invalid MTP acceptance"):
                list(timing.qwen(data, "pi"))
        # With 795 accepted, 465 calls include all 20 final bonuses
        # and 485 calls skip every one of those bonuses.
        for count in ("795/1860", "795/1940"):
            data = [s.replace("795/1920", count) for s in lines]
            self.assertEqual(list(timing.qwen(data, "pi")), list(timing.qwen(lines, "pi")))

    def test_qwen_decode_count(self):
        # Scale elapsed times too, so the shorter run still matches every rate.
        def shorter(match):
            return f"ms={float(match[1]) * 251 / 252:.6f}"

        for name in ("pi-first", "pi", "terminal", "cyber"):
            data = [re.sub(r"ms=(\d+\.\d+)", shorter, s)
                    .replace("tokens=252 ", "tokens=251 ")
                    .replace("252 decode tokens", "251 decode tokens") for s in samples(name)]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "token count"):
                list(timing.qwen(data, name))

    def test_swift_verification_counts(self):
        # 63 full acceptances plus two serial steps can finish 191
        # transitions. With 62 the schedule must verify again.
        for edit in ("62 steps 3.00", "191 steps 8.00", "1 steps 1.00",
                     "63 steps 3.01", "63 steps 3.0", "0 steps 0.00"):
            data = [s.replace("63 steps 3.00", edit) for s in samples("swift")]
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                list(timing.swift(data))
        for mode in ("sampled", "greedy"):
            data = [re.sub(r"\d+ verifies", "0 verifies", s) if mode in s else s
                    for s in samples("swift")]
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "Missing suffix"):
                list(timing.swift(data))
        data = samples("swift")
        data[0] = re.sub(r"\d+ verifies", "64 verifies", data[0])
        with self.assertRaisesRegex(ValueError, "Invalid suffix count"):
            list(timing.swift(data))

    def test_swift_initial_credit(self):
        # With only misses, the first pause follows three verifications,
        # then every two. Seven 24-token pauses fit before the final pair
        # of misses. Six more serial tokens finish the 191 transitions.
        lines = samples("swift")

        def replace_count(value):
            return [s.replace("63 steps 3.00", value) for s in lines]

        self.assertEqual(list(timing.swift(replace_count("17 steps 1.00"))), list(timing.swift(lines)))
        # 190 verified IDs in 97 steps lose four credits. Starting at one
        # forces a pause before the last step, yet only one serial ID fits.
        # Starting at four would allow four misses followed by 93 pairs.
        for value in ("16 steps 1.00", "97 steps 1.96"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Infeasible draft count"):
                list(timing.swift(replace_count(value)))

    def test_vision_parity_is_distinct_from_repeatability(self):
        lines = samples("vision")
        qwen, qwen4, inkling = timing.vision(lines)
        self.assertTrue(all(r.label.endswith("exact") for r in (qwen, qwen4)))
        self.assertTrue(inkling.label.endswith("changed"))
        self.assertAlmostEqual(inkling.speedup, 3.713, places=3)
        for index, old, new in [(0, "order=0", "order=1"), (0, "5120", "2048"),
                                (10, "16.411032", "91"), (13, "0.9968386", "nan"),
                                (39, "False", "True")]:
            data = lines.copy()
            data[index] = data[index].replace(old, new)
            with self.subTest(index=index), self.assertRaises(ValueError):
                list(timing.vision(data))

    def test_corrupt_rates(self):
        for x in ("nan", "inf", "0", "-5", "1e1000"):
            with self.subTest(x=x), self.assertRaises(ValueError):
                timing.positive(x)
        data = samples("pi-first")
        with self.assertRaises(ValueError):
            list(timing.qwen([data[0], data[1].replace("2.078", "3.1")], "pi-first"))
        with self.assertRaises(ValueError):
            list(timing.qwen(data, "pi"))


if __name__ == "__main__":
    unittest.main()
