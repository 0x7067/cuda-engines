"""Reject incomplete parity, hidden drift, and mismatched timing workloads."""

import unittest

import workers as w


def capture(name):
    return (w.ROOT / "workers" / (name + ".txt")).read_text()


class WorkerTests(unittest.TestCase):
    def corrupt(self, reader, text, edits):
        for old, new in edits:
            with self.subTest(field=old):
                self.assertIn(old, text)
                self.assertRaises(ValueError, reader, text.replace(old, new, 1))

    def test_pages(self):
        for name in w.PACKS:
            w.pages(name, capture(name))
        self.corrupt(lambda s: w.pages("dense", s), capture("dense"), [
            ("dense8=1", "dense8=0"), ("ID_drift=0", "ID_drift=1"),
            ("cells=0", "cells=3"), ("batch_replays=56", "batch_replays=55"),
            ("page_crossings=8", "page_crossings=0"), ("two retry rows EXACT", "two retry rows DIFF"),
            ("need 3 blocks", "need 4 blocks")])

    def test_historical_drift(self):
        for name in w.OLD:
            text = capture(name + "-before")
            w.pages(name, text, before=True)
            self.assertRaises(ValueError, w.pages, name, text)
            self.assertRaises(ValueError, w.pages, name, text.replace("DIFFERENT", "EXACT"), True)
        self.assertRaises(ValueError, w.pages, "dense", capture("dense-before").split("FAIL")[0], True)

    def test_proposals(self):
        self.assertEqual(w.draft(capture("mtp-qwen4")), 2)
        self.assertEqual(w.draft(capture("mtp-unbound")), 1)
        self.assertRaises(ValueError, w.draft, capture("mtp-before"))
        self.corrupt(w.draft, capture("mtp-unbound"), [
            ("P=2050", "P=16"), ("cells=993280", "cells=993279"), ("restored=1", "restored=0"),
            ("accepted=1", "accepted=0"), ("accepted=1", "accepted=6"), ("guards=2", "guards=0")])

    def test_batch(self):
        for name in w.PACKS:
            text = capture("batch-" + name)
            by_width = w.batch(name, text)
            self.assertEqual(tuple(by_width), (2, 4, 8))
            for b, (serial, grouped) in by_width.items():
                ns = [int(row.split("ns=")[1].split()[0]) for row in text.splitlines()
                      if row.startswith(f"batch_decode B={b} ")]
                self.assertEqual(serial, [ns[i] for i in (1, 2, 5, 6, 9)])
                self.assertEqual(grouped, [ns[i] for i in (0, 3, 4, 7, 8)])
        text = capture("batch-unbound")
        ns = text.split("ns=")[1].split()[0]
        self.corrupt(lambda s: w.batch("unbound", s), text, [
            ("pool_tokens=1024", "pool_tokens=512"), ("continuation=7", "continuation=0"),
            ("batch_parity B=5", "batch_parity B=4"), ("vocab=248320", "vocab=98304"),
            ("pair=2", "pair=1"), ("order=1", "order=0"), ("steps=32", "steps=31"),
            ("order=0 batch=1", "order=0 batch=0"), ("ns=" + ns, "ns=0"),
            ("ns=" + ns, "ns=-1"), ("ns=" + ns, "ns=12.5"), ("EXACT", "FAIL")])
        self.assertRaises(ValueError, w.batch, "unbound", text + text)
