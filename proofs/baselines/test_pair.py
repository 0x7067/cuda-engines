"""Exercise the Make gate's argument routing without loading a model or compiler."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class PairGate(unittest.TestCase):
    def test_generation_never_silently_reduces_a_requested_contract(self):
        for request in ("PARITY=bytes", "SOURCE_PARITY=top1", "STAGE=prefill"):
            with self.subTest(request=request):
                result = subprocess.run(
                    ["make", "--no-print-directory", "check-generation-pair", request],
                    cwd=Path(__file__).resolve().parents[2], text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Generation logs support PARITY=top1 SOURCE_PARITY=report STAGE=decode only",
                              result.stdout)

    def test_source_requests_need_a_paired_recording_and_a_known_policy(self):
        for target, policy in (("check-candidate", "top1"), ("check-pair", "typo")):
            result = subprocess.run(["make", "--no-print-directory", target, f"SOURCE_PARITY={policy}"],
                                    cwd=Path(__file__).resolve().parents[2], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SOURCE_PARITY", result.stdout)

    def test_pair_uses_the_verified_roots_for_both_orders_and_the_joint_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "Makefile").symlink_to(Path(__file__).resolve().parents[2] / "Makefile")
            scripts = root / "proofs/baselines"
            scripts.mkdir(parents=True)
            (scripts / "check_rows.sh").write_text('echo "rows $1"\n')
            # Exercise the nonempty proof-file check as well as argument routing.
            lean = root / "lean"
            lean.write_text(
                '#!/bin/sh\n'
                'echo "$@"\n'
                'if [ "$2" = "--run" ]; then\n'
                '  echo "example : Timing.Mock := trivial" >> "$CUDA_TIMING_LEAN"\n'
                'fi\n')
            lean.chmod(0o755)
            actual = root / "actual"
            (actual / "nested").mkdir(parents=True)
            (root / "alias").symlink_to(actual / "nested", target_is_directory=True)
            # A logical cd would find the decoys after reducing alias/..
            # to the current directory before following the symlink.
            for name in ("forward", "reverse"):
                (root / name).mkdir()
                (actual / name).mkdir()

            def run(target, *options):
                result = subprocess.run([
                    "make", "--no-print-directory", target, "PYTHON=echo", f"LEAN={lean}", "PROOF_OUT=",
                    "CHANGE_DIR=alias/../forward", "REVERSE_DIR=alias/../reverse",
                    "PACK=pack", "BEFORE_BUILD=old", "AFTER_BUILD=new", "TOKENIZER=tokenizer",
                    "ENGINE=inkling", "MODE=wht4-swa-bf16", "STAGE=prefill", "PARITY=bytes",
                    "NUM=101", "DEN=100", *options,
                ], cwd=root, text=True, capture_output=True, check=True)
                return result.stdout.splitlines()

            fwd, rev = actual / "forward", actual / "reverse"
            self.assertIn(f"rows {fwd}", run("check-candidate"))
            lines = run("check-pair")
            self.assertIn(f"-B proofs/baselines/record_change.py {fwd} inkling pack old new "
                          f"--tokenizer tokenizer --verify-pair {rev}", lines)
            self.assertEqual([s for s in lines if s.startswith("rows ")], [f"rows {fwd}", f"rows {rev}"])
            checks = [s.split("CheckChange.lean ")[1] for s in lines if "CheckChange.lean " in s]
            claim = "wht4-swa-bf16 prefill 101 100 inkling"
            self.assertEqual(checks, [f"{fwd} {claim}", f"{rev} {claim}", f"{fwd} {claim} {rev}"])
            lines = run("check-generation-pair", "PARITY=top1", "STAGE=decode",
                        "EXPERIMENT=inkling", "POLICY=serial")
            self.assertIn(f"-DwarningAsError=true --run baselines/CheckSpeedups.lean baselines "
                          f"{fwd} inkling serial 101 100", lines)
            lines = run("check-score-pair", "NUM=1", "DEN=1")
            self.assertEqual(lines, [
                f"-B proofs/baselines/record_change.py {fwd} inkling pack old new "
                f"--tokenizer tokenizer --check-scores wht4-swa-bf16 --verify-pair {rev}"])
            for options in ([], ["NUM=1", "DEN=1", "PARITY=top1"], ["NUM=1", "DEN=1", "SOURCE_PARITY=top1"]):
                with self.subTest(options=options), self.assertRaises(subprocess.CalledProcessError):
                    run("check-score-pair", *options)
