"""Contract of scripts/with-gpu, against a fake cluster whose Flux undoes unsuspended edits."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("with-gpu")
KUBECTL = """#!{python}
import json, os, sys, time
path = os.environ["FAKE_STATE"]
state = json.load(open(path))
args = " ".join(sys.argv[1:])
applying = time.time() < state["applying_until"]
if not state["suspend"]:
    state["replicas"] = 1
if state["applying_until"] and not applying:
    state["replicas"], state["applying_until"] = 1, 0
if '"suspend":false' in args and state["failed_resumes"]:
    state["failed_resumes"] -= 1
    json.dump(state, open(path, "w"))
    sys.exit("connection refused")
if "patch kustomization llama" in args:
    state["suspend"] = '"suspend":true' in args
elif "scale deployment llama" in args:
    state["replicas"] = int(args.split("--replicas=")[1].split()[0])
elif "Reconciling" in args:
    print("Progressing" if applying else "")
elif "get kustomization llama" in args:
    print(str(state["suspend"]).lower())
elif "get pods" in args and state["broken"] == "pods":
    sys.exit("connection refused")
elif "get pods" in args and state["broken"] == "hang":
    time.sleep(60)
elif "get pods" in args:
    print("pod/llama" if state["replicas"] else "")
else:
    sys.exit("unexpected kubectl call: " + args)
json.dump(state, open(path, "w"))
"""
NVIDIA_SMI = """#!{python}
import json, os, sys
state = json.load(open(os.environ["FAKE_STATE"]))
if state["broken"] == "gpu":
    sys.exit("driver mismatch")
print(state["pid"] if state["replicas"] or state["stuck"] else "")
"""


class WithGpu(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        for name, body in (("kubectl", KUBECTL), ("nvidia-smi", NVIDIA_SMI)):
            (self.dir / name).write_text(body.replace("{python}", sys.executable))
            (self.dir / name).chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.dir}:{os.environ['PATH']}",
            "FAKE_STATE": str(self.dir / "state"),
            "WITH_GPU_LOCK": str(self.dir / "lock"),
            "WITH_GPU_TIMEOUT": "2",
            "WITH_GPU_PROBE_TIMEOUT": "3",
            "KUBECONFIG": str(self.dir / "kubeconfig"),
        }
        # BASH_ENV can put the real kubectl back in front of the fake. The dead
        # kubeconfig keeps a real one from reaching the live cluster regardless.
        self.env.pop("BASH_ENV", None)
        (self.dir / "kubeconfig").write_text(json.dumps({
            "apiVersion": "v1", "kind": "Config", "current-context": "none",
            "clusters": [{"name": "none", "cluster": {"server": "https://127.0.0.1:1"}}],
            "contexts": [{"name": "none", "context": {"cluster": "none", "user": "none"}}],
            "users": [{"name": "none", "user": {}}],
        }))
        self.set_state()

    def set_state(self, **changes):
        state = {"suspend": False, "replicas": 1, "stuck": False, "broken": "",
                 "applying_until": 0, "failed_resumes": 0, "pid": 2**31 - 1, **changes}
        (self.dir / "state").write_text(json.dumps(state))

    def state(self):
        return json.loads((self.dir / "state").read_text())

    def start(self, *command):
        return subprocess.Popen(
            [str(SCRIPT), *command], env=self.env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def finish(self, *command):
        process = self.start(*command)
        out, err = process.communicate(timeout=30)
        return process.returncode, out, err

    def assert_serving(self):
        state = self.state()
        self.assertEqual((state["suspend"], state["replicas"]), (False, 1))

    def wait_for(self, path):
        deadline = time.monotonic() + 10
        while not path.exists():
            self.assertLess(time.monotonic(), deadline, f"{path} never appeared")
            time.sleep(0.05)

    def test_command_runs_with_llama_stopped_and_flux_paused(self):
        code, out, err = self.finish("cat", self.env["FAKE_STATE"])
        self.assertEqual(code, 0, err)
        during = json.loads(out)
        self.assertEqual((during["suspend"], during["replicas"]), (True, 0))
        self.assert_serving()

    def test_failing_command_keeps_its_exit_code_and_restores_serving(self):
        code, _, _ = self.finish("sh", "-c", "exit 7")
        self.assertEqual(code, 7)
        self.assert_serving()

    def test_restore_retries_until_the_api_answers(self):
        self.set_state(failed_resumes=1)
        code, _, err = self.finish("true")
        self.assertEqual(code, 0, err)
        self.assert_serving()

    def test_a_failed_restore_says_how_to_resume(self):
        self.set_state(failed_resumes=99)
        code, _, err = self.finish("true")
        self.assertEqual(code, 70)
        self.assertIn("flux resume kustomization llama", err)

    def test_termination_stops_the_whole_command_before_restoring(self):
        ready, survived = self.dir / "ready", self.dir / "survived"
        process = self.start("sh", "-c", f"(sleep 3; touch {survived}) & touch {ready}; wait")
        self.wait_for(ready)
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=30)
        self.assertEqual(process.returncode, 143)
        self.assert_serving()
        time.sleep(3.2)
        self.assertFalse(survived.exists(), "a child outlived the wrapper")

    def test_command_never_starts_when_the_gpu_stays_busy(self):
        self.set_state(stuck=True)
        ran = self.dir / "ran"
        code, _, err = self.finish("touch", str(ran))
        self.assertNotEqual(code, 0)
        self.assertIn("GPU", err)
        self.assertFalse(ran.exists())
        self.assert_serving()

    def test_llama_keeps_running_when_another_process_holds_the_gpu(self):
        self.set_state(pid=os.getpid())
        ran = self.dir / "ran"
        code, _, err = self.finish("touch", str(ran))
        self.assertNotEqual(code, 0)
        self.assertIn(f"process {os.getpid()}", err)
        self.assertFalse(ran.exists())
        self.assert_serving()

    def test_command_never_starts_when_a_check_fails_or_hangs(self):
        for broken in ("pods", "gpu", "hang"):
            with self.subTest(broken=broken):
                self.set_state(broken=broken)
                ran = self.dir / "ran"
                code, _, err = self.finish("touch", str(ran))
                self.assertNotEqual(code, 0)
                self.assertIn("could not check", err)
                self.assertFalse(ran.exists())
                self.assert_serving()

    def test_a_reconcile_already_running_finishes_before_llama_stops(self):
        self.set_state(applying_until=time.time() + 1)
        code, out, err = self.finish("sh", "-c", "sleep 1.5; kubectl -n apps get pods")
        self.assertEqual((code, out.strip()), (0, ""), err)
        self.assert_serving()

    def test_existing_maintenance_is_left_alone(self):
        self.set_state(suspend=True, replicas=0)
        ran = self.dir / "ran"
        code, _, err = self.finish("touch", str(ran))
        self.assertNotEqual(code, 0)
        self.assertIn("suspended", err)
        self.assertFalse(ran.exists())
        state = self.state()
        self.assertEqual((state["suspend"], state["replicas"]), (True, 0))

    def test_second_caller_is_refused_while_the_first_runs(self):
        ready, release = self.dir / "ready", self.dir / "release"
        first = self.start("sh", "-c", f"touch {ready}; while [ ! -e {release} ]; do sleep .05; done")
        self.wait_for(ready)
        code, _, _ = self.finish("true")
        self.assertNotEqual(code, 0)
        self.assertTrue(self.state()["suspend"])
        release.touch()
        first.communicate(timeout=30)
        self.assertEqual(first.returncode, 0)
        self.assert_serving()

    def test_malformed_timeout_is_refused_before_anything_changes(self):
        self.env["WITH_GPU_TIMEOUT"] = "08"
        code, _, err = self.finish("true")
        self.assertEqual(code, 1)
        self.assertIn("whole seconds", err)
        self.assert_serving()

    def test_no_command_is_a_usage_error(self):
        code, _, err = self.finish()
        self.assertEqual(code, 64)
        self.assertIn("usage", err)
        self.assert_serving()


if __name__ == "__main__":
    unittest.main()
