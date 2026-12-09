# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU regression tests for DeepSeek-V4.1 multi-host TPU verification script bugs."""

import json
import os
import pathlib
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_STAGE_SCRIPT_PATH = REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/2_test_deepseek41_mm.sh"


class DeepSeek41E2EScriptTest(unittest.TestCase):
  """Regression tests for startup barrier races and worker-ID / loss gating bugs."""

  def setUp(self):
    super().setUp()
    self.tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ds41_e2e_script_test_")  # pylint: disable=consider-using-with
    self.tmp_dir = pathlib.Path(self.tmp_dir_obj.name)
    self.hf_ckpt_dir = self.tmp_dir / "hf_clean"
    self.hf_ckpt_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self):
    self.tmp_dir_obj.cleanup()
    super().tearDown()

  def test_barrier_self_heals_and_rejects_stale_attempt_and_epoch(self) -> None:
    """Verifies startup barrier rejects stale attempt/epoch markers and self-heals on stale cleanup races."""
    ready_dir = self.tmp_dir / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    now_epoch = int(time.time())

    def run_barrier(  # pylint: disable=too-many-positional-arguments
        target_dir: Path,
        num_workers: int = 4,
        worker_id: int = 0,
        run_attempt_id: str = "",
        barrier_start_epoch: int | None = None,
        max_skew_sec: int = 180,
        timeout_sec: int = 2,
        poll_sec: int = 1,
    ) -> subprocess.CompletedProcess[str]:
      if barrier_start_epoch is None:
        barrier_start_epoch = int(time.time())
      env = os.environ.copy()
      env["PYTHON_BIN"] = sys.executable
      return subprocess.run(
          [
              "bash",
              "-c",
              f'source "{_STAGE_SCRIPT_PATH.as_posix()}" && wait_for_workers_ready "$@"',
              "--",
              target_dir.as_posix(),
              str(num_workers),
              str(worker_id),
              run_attempt_id,
              str(barrier_start_epoch),
              str(max_skew_sec),
              str(timeout_sec),
              str(poll_sec),
          ],
          capture_output=True,
          text=True,
          env=env,
          check=False,
      )

    # 1. Negative control: stale attempt_id blocks attempt_new.
    for w in range(4):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_old", "epoch": now_epoch}),
          encoding="utf-8",
      )
    for w in range(3):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_new", "epoch": now_epoch}),
          encoding="utf-8",
      )
    res_stale_att = run_barrier(ready_dir, num_workers=4, worker_id=0, run_attempt_id="attempt_new", timeout_sec=2)
    self.assertNotEqual(res_stale_att.returncode, 0, msg=f"stderr={res_stale_att.stderr}")
    self.assertIn("Timed out waiting for 4 workers", res_stale_att.stderr)

    # 2. Negative control: stale epoch blocks when attempt_id is empty.
    stale_epoch = now_epoch - 3600
    for w in range(4):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "", "epoch": stale_epoch}),
          encoding="utf-8",
      )
    fresh_epoch = int(time.time())
    for w in range(3):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "", "epoch": fresh_epoch}),
          encoding="utf-8",
      )
    res_stale_epoch = run_barrier(
        ready_dir,
        num_workers=4,
        worker_id=0,
        run_attempt_id="",
        barrier_start_epoch=fresh_epoch,
        max_skew_sec=180,
        timeout_sec=2,
    )
    self.assertNotEqual(res_stale_epoch.returncode, 0, msg=f"stderr={res_stale_epoch.stderr}")
    self.assertIn("Timed out waiting for 4 workers", res_stale_epoch.stderr)

    # 3. Positive control: barrier passes once all workers report current attempt and fresh epoch.
    current_epoch = int(time.time())
    for w in range(4):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_new", "epoch": current_epoch}),
          encoding="utf-8",
      )
    res_ok = run_barrier(
        ready_dir,
        num_workers=4,
        worker_id=0,
        run_attempt_id="attempt_new",
        barrier_start_epoch=current_epoch,
        max_skew_sec=180,
        timeout_sec=5,
    )
    self.assertEqual(res_ok.returncode, 0, msg=f"stderr={res_ok.stderr}")
    self.assertIn("All 4 workers ready", res_ok.stdout)

    # 4. Self-heal race: worker 1 re-publishes its marker if worker 0 deletes ready files during cleanup.
    race_dir = self.tmp_dir / "ready_race"
    race_dir.mkdir(parents=True, exist_ok=True)
    barrier_epoch = int(time.time())
    env = os.environ.copy()
    env["PYTHON_BIN"] = sys.executable

    w1_cmd = (
        f'source "{_STAGE_SCRIPT_PATH.as_posix()}" && '
        f'wait_for_workers_ready "{race_dir.as_posix()}" 2 1 att_race {barrier_epoch} 180 6 1'
    )
    with subprocess.Popen(
        ["bash", "-c", w1_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as w1_proc:
      w1_marker = race_dir / "worker_1.ready"
      deadline = time.time() + 4.0
      while not w1_marker.is_file() and time.time() < deadline:
        time.sleep(0.05)
      self.assertTrue(w1_marker.is_file(), "Worker 1 did not write its initial marker in time")

      w0_cmd = (
          f'source "{_STAGE_SCRIPT_PATH.as_posix()}" && '
          f'rm -f "{race_dir.as_posix()}"/worker_*.ready && '
          f'wait_for_workers_ready "{race_dir.as_posix()}" 2 0 att_race {barrier_epoch} 180 6 1'
      )
      w0_res = subprocess.run(["bash", "-c", w0_cmd], capture_output=True, text=True, env=env, check=False)
      w1_stdout, w1_stderr = w1_proc.communicate(timeout=10)
      self.assertEqual(w0_res.returncode, 0, msg=f"w0 failed: {w0_res.stdout}\n{w0_res.stderr}")
      self.assertEqual(w1_proc.returncode, 0, msg=f"w1 failed: {w1_stdout}\n{w1_stderr}")

  def test_stage_script_worker0_gcs_upload_and_nan_or_zero_loss_gate(self) -> None:
    """Verifies 3-stage wiring, worker-0-only canonical GCS archival, and NaN/zero-loss rejection."""
    self.assertTrue(os.access(_STAGE_SCRIPT_PATH, os.X_OK))

    tmp_dir = self.tmp_dir.as_posix()
    shim_bin = os.path.join(tmp_dir, "bin")
    os.makedirs(shim_bin, exist_ok=True)
    calls_log = os.path.join(tmp_dir, "python_calls.jsonl")
    gcloud_log = os.path.join(tmp_dir, "gcloud_calls.jsonl")
    mm_staged_log = os.path.join(tmp_dir, "mm_staged.jsonl")

    shim_py = os.path.join(shim_bin, "python3")
    shim_code = f"""#!{sys.executable}
import json
import os
from pathlib import Path
import sys

if len(sys.argv) > 1 and sys.argv[1] == "-":
  os.execv({sys.executable!r}, [{sys.executable!r}] + sys.argv[1:])

with open({calls_log!r}, "a", encoding="utf-8") as f:
  print(json.dumps(sys.argv[1:]), file=f)

is_mp = "masked_prefill_runner" in " ".join(sys.argv[1:])
if is_mp:
  mm_arg = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--mm_golden_dir=")), "")
  if mm_arg:
    with open({mm_staged_log!r}, "a", encoding="utf-8") as mf:
      print(json.dumps({{"dir": mm_arg, "files": sorted(os.listdir(mm_arg))}}), file=mf)

for arg in sys.argv[2:]:
  if arg.startswith(("--summary_json=", "--output_json=", "--output_logits_path=")):
    if is_mp and os.environ.get("SHIM_MP_SKIP_JSONL") == "1" and arg.startswith("--output_logits_path="):
      continue
    dest = Path(arg.split("=", 1)[1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    obj = {{"passed": True, "text_only_summary": {{"num_samples": 1}}, "multimodal_summary": {{"num_samples": 1}}}}
    dest.write_text(json.dumps(obj), encoding="utf-8")

joined = " ".join(sys.argv[1:])
if "train.py" in joined:
  for arg in sys.argv[2:]:
    if arg.startswith("metrics_file="):
      mpath = Path(arg.split("=", 1)[1])
      mpath.parent.mkdir(parents=True, exist_ok=True)
      loss_base = float("nan") if os.environ.get("SHIM_NAN_LOSS") == "1" else (0.0 if os.environ.get("SHIM_ZERO_LOSS") == "1" else 10.0)
      loss_step = 0.0 if os.environ.get("SHIM_ZERO_LOSS") == "1" else 0.1
      lines = [json.dumps({{"step": s, "learning/loss": loss_base - loss_step * s}}) for s in range(20)]
      mpath.write_text("\\n".join(lines) + "\\n", encoding="utf-8")

sys.exit(int(os.environ.get("SHIM_MP_EXIT", "0")) if is_mp else 0)
"""
    Path(shim_py).write_text(shim_code, encoding="utf-8")
    os.chmod(shim_py, stat.S_IRWXU)

    real_cp, shim_cp = shutil.which("cp"), os.path.join(shim_bin, "cp")
    Path(shim_cp).write_text(
        f"#!{sys.executable}\nimport os, pathlib, sys\ns = os.environ.get('SHIM_CP_FAIL_SUBSTR', '')\n"
        f"if s and any(s in a for a in sys.argv[1:]): sys.exit(5)\n"
        f"m = os.environ.get('SHIM_CP_BLOCK_MARKER', '')\n"
        f"if m and pathlib.Path(sys.argv[-1]).name == m:\n"
        f"  for d in pathlib.Path(sys.argv[-1]).parent.glob('.ds41_inv.*'): os.makedirs(d / m, exist_ok=True)\n"
        f"os.execv({real_cp!r}, [{real_cp!r}] + sys.argv[1:])\n",
        encoding="utf-8",
    )
    os.chmod(shim_cp, stat.S_IRWXU)

    shim_gcloud = os.path.join(shim_bin, "gcloud")
    gcloud_code = f"""#!{sys.executable}
import json
import os
from pathlib import Path
import shutil
import sys

with open({gcloud_log!r}, "a", encoding="utf-8") as f:
  print(json.dumps(sys.argv[1:]), file=f)

if os.environ.get("SHIM_GCLOUD_FAIL") == "1":
  sys.exit(9)
if len(sys.argv) >= 5 and sys.argv[2] == "cp":
  src, dst, root = sys.argv[3], sys.argv[4], Path({tmp_dir!r}).resolve()
  fsub = os.environ.get("SHIM_GCLOUD_FAIL_SUBSTR", "")
  if fsub and fsub in (src + dst): sys.exit(9)
  if not dst.startswith("gs://") and not Path(dst).resolve().is_relative_to(root): sys.exit(8)
  if os.environ.get("SHIM_STAGE_MOCK_MM") == "1" and src.endswith("/*"):
    os.makedirs(dst, exist_ok=True)
    open(os.path.join(dst, "L1.npz"), "wb").write(b"l1")
    if os.environ.get("SHIM_STAGE_ONLY_L1") != "1" and src.endswith("mm_v3/*"):
      open(os.path.join(dst, "M1.npz"), "wb").write(b"m1")
  elif os.environ.get("SHIM_COPY_LOCAL_DEST") == "1" and not src.startswith("gs://") and not dst.startswith("gs://"):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
sys.exit(0)
"""
    Path(shim_gcloud).write_text(gcloud_code, encoding="utf-8")
    os.chmod(shim_gcloud, stat.S_IRWXU)

    mm_dir = os.path.join(tmp_dir, "mm_goldens")
    os.makedirs(mm_dir, exist_ok=True)
    Path(mm_dir, "L1.npz").write_bytes(b"mock_L1")

    base_env = os.environ.copy()
    base_env["PATH"] = f"{shim_bin}:{base_env['PATH']}"
    base_env["HF_CKPT_PATH"] = self.hf_ckpt_dir.as_posix()
    base_env["OUTPUT_DIR"] = os.path.join(tmp_dir, "out")
    base_env["GOLDEN_TEXT_PKL"] = os.path.join(tmp_dir, "golden_full.pkl")
    base_env["GOLDEN_MM_DIR"] = mm_dir
    base_env["STAGES"] = "scanned_logits,unscanned_logits,train_e2e"
    base_env.pop("WORKER_ID", None)
    base_env.pop("JOB_COMPLETION_INDEX", None)
    base_env.pop("TPU_WORKER_ID", None)

    proc = subprocess.run(
        ["bash", "-x", _STAGE_SCRIPT_PATH.as_posix()],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr} stdout={proc.stdout}")
    for stg in ("scanned_logits", "unscanned_logits", "train_e2e"):
      self.assertIn(f"=== STAGE {stg} START ", proc.stdout)
      self.assertIn(f"=== STAGE {stg} END ", proc.stdout)

    calls = [json.loads(line) for line in Path(calls_log).read_text(encoding="utf-8").splitlines()]
    self.assertEqual(len(calls), 3)
    for stage_call in calls:
      self.assertIn("source_checkpoint_layout=safetensors_dynamic", stage_call)
      self.assertIn("safetensors_dynamic_streaming=true", stage_call)
    self.assertEqual(calls[0][:2], ["-m", "tests.utils.deepseek_v41.logit_runner"])
    self.assertIn("scan_layers=true", calls[0])
    self.assertEqual(calls[1][:2], ["-m", "tests.utils.deepseek_v41.logit_runner"])
    self.assertIn("scan_layers=false", calls[1])
    for logit_call in calls[:2]:
      joined_logit = " ".join(logit_call)
      self.assertNotIn("--run_ds41_mm_audit", joined_logit)
      self.assertNotIn("--hf_checkpoint_dir_for_audit", joined_logit)
      self.assertNotIn("--export_orbax_dir", joined_logit)
      self.assertIn("--require_frozen_topk_gate=true", logit_call)
    self.assertTrue(any("train.py" in a for a in calls[2]))
    train_summary = json.loads((Path(base_env["OUTPUT_DIR"]) / "train_e2e_summary.json").read_text(encoding="utf-8"))
    self.assertTrue(train_summary["passed"])
    self.assertEqual(train_summary["expected_steps"], 20)
    self.assertEqual(train_summary["recorded_steps"], 20)

    def run_clean(env_map, **kw):
      for lp in (calls_log, gcloud_log, mm_staged_log):
        Path(lp).write_text("", encoding="utf-8")
      return subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=env_map, capture_output=True, text=True, check=False, **kw
      )

    # Default MM_GOLDEN_GCS_PREFIX and gs:// GOLDEN_TEXT_PKL stage once into OUTPUT_DIR across logit stages.
    gcs_stage_out = os.path.join(tmp_dir, "out_gcs_stage")
    Path(calls_log).write_text("", encoding="utf-8")
    Path(gcloud_log).write_text("", encoding="utf-8")
    gcs_stage_env = dict(base_env)
    gcs_stage_env.pop("GOLDEN_MM_DIR", None)
    gcs_stage_env.pop("MM_GOLDEN_GCS_PREFIX", None)
    gcs_stage_env.pop("GCS_LOG_PREFIX", None)
    gcs_stage_env["OUTPUT_DIR"] = gcs_stage_out
    gcs_ds = "gs://maxtext-deepseek/deepseek4.1-flash"
    gcs_stage_env["GOLDEN_TEXT_PKL"] = f"{gcs_ds}/golden/golden_full.pkl"
    gcs_stage_env["STAGES"] = "scanned_logits,unscanned_logits"
    res_gcs_stage = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=gcs_stage_env, capture_output=True, text=True, check=False
    )
    self.assertEqual(res_gcs_stage.returncode, 0, msg=f"stderr={res_gcs_stage.stderr}")
    gc_calls = [json.loads(ln) for ln in Path(gcloud_log).read_text(encoding="utf-8").splitlines()]
    expected_text_dst = f"{gcs_stage_out}/golden_text/golden_full.pkl"
    self.assertEqual(len(gc_calls), 2)
    self.assertEqual(gc_calls[0], ["storage", "cp", f"{gcs_ds}/golden/golden_full.pkl", expected_text_dst])
    self.assertEqual(gc_calls[1][:3], ["storage", "cp", f"{gcs_ds}/golden/mm_v3/*"])
    staged_mm_dir = gc_calls[1][3].rstrip("/")
    self.assertEqual(Path(staged_mm_dir).parent, Path(gcs_stage_out))
    self.assertTrue(Path(staged_mm_dir).name.startswith("golden_mm_staged."))
    stage_py_calls = [json.loads(ln) for ln in Path(calls_log).read_text(encoding="utf-8").splitlines()]
    self.assertEqual(len(stage_py_calls), 2)
    for stage_call in stage_py_calls:
      self.assertIn(f"--golden_logits_path={expected_text_dst}", stage_call)
      self.assertIn(f"--mm_golden_logits_path={staged_mm_dir}/mm_logit.pkl", stage_call)
      self.assertIn("safetensors_dynamic_streaming=true", stage_call)
    self.assertFalse(list(Path(gcs_stage_out).glob("golden_mm_staged*")))

    # Non-zero TPU_WORKER_ID must upload only worker_<id>_* files and never write canonical train_e2e_summary.json.
    w1_out_dir = os.path.join(tmp_dir, "out_tpu_worker_1")
    Path(gcloud_log).write_text("", encoding="utf-8")
    w1_env = dict(base_env)
    w1_env["TPU_WORKER_ID"] = "1"
    w1_env["OUTPUT_DIR"] = w1_out_dir
    w1_env["STAGES"] = "scanned_logits,train_e2e"
    w1_env["GCS_LOG_PREFIX"] = "gs://example-bucket/ds41_w1_logs"
    res_w1 = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=w1_env, capture_output=True, text=True, check=False
    )
    self.assertEqual(res_w1.returncode, 0, msg=f"stderr={res_w1.stderr}")
    self.assertFalse((Path(w1_out_dir) / "train_e2e_summary.json").exists())
    w1_gcs_lines = Path(gcloud_log).read_text(encoding="utf-8").splitlines()
    w1_dsts = [json.loads(ln)[-1] for ln in w1_gcs_lines if ln.strip()]
    self.assertTrue(w1_dsts)
    self.assertTrue(
        all(Path(d).name.startswith("worker_1_") for d in w1_dsts),
        msg=f"Non-worker0 canonical upload: {w1_dsts}",
    )

    # Negative controls: failed gcloud, missing gcloud, invalid STAGES, missing GOLDEN_TEXT_PKL, NaN & zero losses.
    gcs_fail_env = dict(base_env)
    gcs_fail_env["STAGES"] = "scanned_logits"
    gcs_fail_env["GCS_LOG_PREFIX"] = "gs://example-bucket/ds41_mm_logs"
    gcs_fail_env["OUTPUT_DIR"] = os.path.join(tmp_dir, "out_gcs_fail")
    gcs_fail_env["SHIM_GCLOUD_FAIL"] = "1"
    res_gcs_fail = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=gcs_fail_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_gcs_fail.returncode, 0)

    no_gcloud_bin = os.path.join(tmp_dir, "no_gcloud_bin")
    os.makedirs(no_gcloud_bin, exist_ok=True)
    os.symlink(shim_py, os.path.join(no_gcloud_bin, "python3"))
    for tool_name in ("dirname", "mkdir", "date", "tee"):
      resolved = shutil.which(tool_name)
      if resolved:
        os.symlink(resolved, os.path.join(no_gcloud_bin, tool_name))
    no_gcloud_env = dict(gcs_fail_env)
    no_gcloud_env.pop("SHIM_GCLOUD_FAIL", None)
    no_gcloud_env["PATH"] = no_gcloud_bin
    res_no_gcloud = subprocess.run(
        ["/bin/bash", _STAGE_SCRIPT_PATH.as_posix()], env=no_gcloud_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_no_gcloud.returncode, 0)
    self.assertIn("gcloud was not found", res_no_gcloud.stderr)

    for bad_stages in ("unknown_stage", "scanned_logits, unscanned_logits"):
      bad_stage_env = dict(base_env)
      bad_stage_env["STAGES"] = bad_stages
      res_bad_st = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=bad_stage_env, capture_output=True, text=True, check=False
      )
      self.assertNotEqual(res_bad_st.returncode, 0)
      self.assertIn("ERROR: Invalid stage token", res_bad_st.stderr)

    missing_env = dict(base_env)
    del missing_env["GOLDEN_TEXT_PKL"]
    res_missing = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=missing_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_missing.returncode, 0)
    self.assertNotIn("=== STAGE scanned_logits START ", res_missing.stdout)

    nan_out_dir = os.path.join(tmp_dir, "out_nan")
    nan_env = dict(base_env)
    nan_env["OUTPUT_DIR"] = nan_out_dir
    nan_env["STAGES"] = "train_e2e"
    nan_env["SHIM_NAN_LOSS"] = "1"
    res_nan = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=nan_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_nan.returncode, 0, msg=res_nan.stderr)
    nan_summary = json.loads((Path(nan_out_dir) / "train_e2e_summary.json").read_text(encoding="utf-8"))
    self.assertFalse(nan_summary["passed"])
    self.assertFalse(nan_summary["all_losses_finite"])

    zero_out_dir = os.path.join(tmp_dir, "out_zero")
    res_zero = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()],
        env={**nan_env, "OUTPUT_DIR": zero_out_dir, "SHIM_NAN_LOSS": "0", "SHIM_ZERO_LOSS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertNotEqual(res_zero.returncode, 0)
    zero_summary = json.loads((Path(zero_out_dir) / "train_e2e_summary.json").read_text(encoding="utf-8"))
    self.assertFalse(zero_summary["passed"])

    def rd(p, parse=True):
      lns = Path(p).read_text(encoding="utf-8").splitlines()
      return [json.loads(ln) for ln in lns] if parse else lns

    # Opt-in masked_prefill keeps default STAGES unchanged, stages gs:// goldens cleanly, sets streaming=true.
    mp_out = Path(tmp_dir, "out_masked_prefill")
    mp_env = dict(base_env, OUTPUT_DIR="out_masked_prefill", STAGES="masked_prefill", SHIM_STAGE_MOCK_MM="1")
    for k in ("GOLDEN_MM_DIR", "MM_GOLDEN_GCS_PREFIX", "GCS_LOG_PREFIX", "GOLDEN_PREFILL_TEXT_PKL", "TIE_BRANCH_DIR"):
      mp_env.pop(k, None)
    run_mp = lambda odir, **kw: run_clean({**mp_env, "OUTPUT_DIR": str(odir), **kw})  # pylint: disable=unnecessary-lambda-assignment

    res_mp = run_clean(mp_env, cwd=tmp_dir)
    self.assertEqual(res_mp.returncode, 0, msg=f"stderr={res_mp.stderr}")
    mp_gc, txt_dst = rd(gcloud_log), "out_masked_prefill/golden_prefill_text/prefill_goldens_v2.pkl"
    self.assertEqual(mp_gc[0], ["storage", "cp", f"{gcs_ds}/golden/prefill_v2/prefill_goldens_v2.pkl", txt_dst])
    self.assertTrue(len(mp_gc) == 2 and mp_gc[1][:3] == ["storage", "cp", f"{gcs_ds}/golden/mm_v3/*"])
    self.assertTrue(mp_gc[1][3].startswith("out_masked_prefill/golden_mm_staged."))
    self.assertFalse(list(mp_out.glob("golden_mm_staged*")))
    mp_py = rd(calls_log)
    mp_mm_dir = next(a.split("=", 1)[1] for a in mp_py[0] if a.startswith("--mm_golden_dir="))
    self.assertTrue(len(mp_py) == 1 and mp_py[0][:2] == ["-m", "tests.utils.deepseek_v41.masked_prefill_runner"])
    self.assertTrue("safetensors_dynamic_streaming=true" in mp_py[0] and f"--golden_logits_path={txt_dst}" in mp_py[0])
    self.assertTrue(mp_mm_dir.startswith("out_masked_prefill/masked_prefill_mm_m_only."))
    self.assertIn(f"--tie_branch_dir={gcs_ds}/prefill_goldens_v2_alt_branches", mp_py[0])
    self.assertTrue(rd(mm_staged_log) == [{"dir": mp_mm_dir, "files": ["M1.npz"]}] and not list(mp_out.glob("*_m_only*")))

    # Failing mktemp aborts before storage cp/checker; stale golden_mm/summary stay unuploaded.
    (mk_bin := Path(tmp_dir, "fail_mktemp_bin")).mkdir(parents=True, exist_ok=True)
    (mk_bin / "mktemp").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    os.chmod(mk_bin / "mktemp", stat.S_IRWXU)
    res_mk = run_mp(f"{tmp_dir}/out_fail_mk", RUN_TEXT_PREFILL="0", PATH=f"{mk_bin}:{mp_env['PATH']}")
    self.assertTrue(res_mk.returncode != 0 and not rd(gcloud_log, False) and not rd(calls_log, False))

    (reuse_out := Path(tmp_dir, "out_stale_reuse")).joinpath("golden_mm").mkdir(parents=True, exist_ok=True)
    (remote_dst := Path(tmp_dir, "remote_stale_dst")).mkdir(parents=True, exist_ok=True)
    stale_m3, stale_sum = reuse_out / "golden_mm/M3.npz", reuse_out / "masked_prefill_summary.json"
    stale_m3.write_bytes(b"old")
    sp0 = {"passed": True, "text_only_summary": {"num_samples": 1}, "multimodal_summary": {"num_samples": 1}}
    stale_sum.write_text(json.dumps(sp0), encoding="utf-8")
    s0 = {"MM_GOLDEN_GCS_PREFIX": "gs://new", "RUN_TEXT_PREFILL": "0", "SHIM_STAGE_ONLY_L1": "1"}
    s_kw = {**s0, "GCS_LOG_PREFIX": f"{remote_dst}", "SHIM_COPY_LOCAL_DEST": "1"}
    self.assertNotEqual(run_mp(reuse_out, **s_kw).returncode, 0)
    self.assertEqual((stale_m3.read_bytes(), json.loads(stale_sum.read_text(encoding="utf-8"))), (b"old", sp0))
    self.assertFalse((remote_dst / "masked_prefill_summary.json").exists() or list(reuse_out.glob("golden_mm_staged*")))
    self.assertTrue(run_mp(reuse_out, RESUME_PASSED_STAGES="1", **s_kw).returncode != 0 and not rd(calls_log, False))

    (late_mm := Path(tmp_dir, "late_mm")).mkdir(parents=True, exist_ok=True)
    (late_mm / "M3.npz").write_bytes(b"m3")
    late_base = {"GOLDEN_MM_DIR": f"{late_mm}", "RUN_TEXT_PREFILL": "0", "SHIM_COPY_LOCAL_DEST": "1"}
    for tag, flt in (
        ("chk_no_jsonl", {"SHIM_MP_EXIT": "1", "SHIM_MP_SKIP_JSONL": "1"}),
        ("cp_fail_jsonl", {"SHIM_CP_FAIL_SUBSTR": "masked_prefill_sample_reports.jsonl"}),
        ("gcs_fail_jsonl", {"SHIM_GCLOUD_FAIL_SUBSTR": "masked_prefill_sample_reports.jsonl"}),
    ):
      l_out, l_rem = Path(tmp_dir, f"out_{tag}"), Path(tmp_dir, f"rem_{tag}")
      l_rem.mkdir(parents=True, exist_ok=True)
      lk = {**late_base, "GCS_LOG_PREFIX": f"{l_rem}", **flt}
      self.assertNotEqual(run_mp(l_out, **lk).returncode, 0, msg=tag)
      self.assertFalse((l_rem / "masked_prefill_summary.json").exists(), msg=tag)
      if tag == "chk_no_jsonl":
        self.assertTrue((l_rem / "masked_prefill_failed_summary.json").is_file())
      self.assertTrue(run_mp(l_out, RESUME_PASSED_STAGES="1", **lk).returncode != 0 and len(rd(calls_log, False)) == 1)
    p42_k = {"STAGES": "masked_prefill,train_e2e", "SHIM_MP_EXIT": "42", "SHIM_CP_FAIL_SUBSTR": "masked_prefill"}
    res_p42, p42_txt = run_mp(f"{tmp_dir}/out_p42", **p42_k, **late_base), rd(calls_log, False)
    self.assertTrue(res_p42.returncode == 42 and len(p42_txt) == 1 and "train.py" not in p42_txt[0])

    # Direct/symlink GOLDEN_MM_DIR preserve M3.npz; single-pass upload ordering, collision, marker-fail & fresh checks hold.
    mp_fs = ("masked_prefill_summary.json", "masked_prefill_sample_reports.jsonl", "masked_prefill.log")
    for tag, use_symlink in (("direct", False), ("symlink", True)):
      a_out, r_pass = Path(tmp_dir, f"out_alias_{tag}"), Path(tmp_dir, "remote_mp_pass")
      (real_mm := a_out / "masked_prefill_mm_m_only").mkdir(parents=True, exist_ok=True)
      (m3_file := real_mm / "M3.npz").write_bytes(b"keep_m3")
      (real_mm / "L1.npz").write_bytes(b"ignore_l1")
      g_dir = Path(tmp_dir, f"mm_link_{tag}") if use_symlink else real_mm
      if use_symlink:
        os.symlink(real_mm, g_dir)
      a_x = {"GCS_LOG_PREFIX": f"{r_pass}", "SHIM_COPY_LOCAL_DEST": "1"} if not use_symlink else {}
      self.assertEqual(run_mp(a_out, GOLDEN_MM_DIR=f"{g_dir}", RUN_TEXT_PREFILL="0", **a_x).returncode, 0)
      self.assertTrue(m3_file.exists() and not m3_file.is_symlink() and m3_file.read_bytes() == b"keep_m3")
      st = rd(mm_staged_log)
      self.assertTrue([s["files"] for s in st] == [["M3.npz"]] and Path(st[0]["dir"]).resolve() != real_mm.resolve())
      pats = ("masked_prefill_mm_m_only.*", "masked_prefill_run.*", ".ds41_inv.*")
      self.assertFalse([q for p in pats for q in a_out.glob(p)])
      if not use_symlink:
        self.assertTrue(all((a_out / fn).is_file() and (r_pass / fn).is_file() for fn in mp_fs))
        up_dsts = [c[-1] for c in rd(gcloud_log)]
        self.assertEqual(sorted(up_dsts), sorted([f"{r_pass}/{fn}" for fn in (*mp_fs, f"worker_0_{mp_fs[0]}")]))
        self.assertTrue(all(up_dsts.index(f"{r_pass}/{mp_fs[0]}") > up_dsts.index(f"{r_pass}/{fn}") for fn in mp_fs[1:]))

    d_col = Path(tmp_dir, "out_dir_col/masked_prefill_sample_reports.jsonl")
    d_col.mkdir(parents=True, exist_ok=True)
    (d_rem := Path(tmp_dir, "rem_dir_col")).mkdir(parents=True, exist_ok=True)
    self.assertNotEqual(run_mp(d_col.parent, GCS_LOG_PREFIX=f"{d_rem}", **late_base).returncode, 0)
    self.assertFalse((d_rem / "masked_prefill_summary.json").exists() or list(d_col.iterdir()))

    m_out, m_rem = Path(tmp_dir, "out_mark_fail"), Path(tmp_dir, "rem_mark_fail")
    m_rem.mkdir(parents=True, exist_ok=True)
    mk_k = {"SHIM_CP_BLOCK_MARKER": "masked_prefill_sample_reports.jsonl", "GCS_LOG_PREFIX": f"{m_rem}", **late_base}
    for exp_rc, extra in ((1, {}), (42, {"STAGES": "masked_prefill,train_e2e", "SHIM_MP_EXIT": "42"})):
      res_m = run_mp(m_out, **mk_k, **extra)
      self.assertTrue(res_m.returncode == exp_rc and (m_out / "masked_prefill_sample_reports.jsonl").is_file())
      self.assertTrue("Is a directory" in res_m.stderr and not (m_out / "masked_prefill_summary.json").exists())
      self.assertFalse((m_rem / "masked_prefill_summary.json").exists())

    (local_tpkl := Path(tmp_dir, "local_prefill.pkl")).write_bytes(b"pkl")
    for tag, use_local in (("remote", False), ("local", True)):
      r_out, r_up = Path(tmp_dir, f"out_fresh_{tag}"), Path(tmp_dir, f"res_up_{tag}")
      (r_pre := r_out if use_local else Path(tmp_dir, f"res_pre_{tag}")).mkdir(parents=True, exist_ok=True)
      for fn in ("scanned_logits_summary.json", "masked_prefill_summary.json"):
        (r_pre / fn).write_text(json.dumps({"passed": True}), encoding="utf-8")
      fk0 = {"GOLDEN_MM_DIR": f"{late_mm}", "STAGES": "scanned_logits,masked_prefill", "RUN_TEXT_PREFILL": "1"}
      fk1 = {"GOLDEN_PREFILL_TEXT_PKL": f"{local_tpkl}", "RESUME_PASSED_STAGES": "1", "SHIM_COPY_LOCAL_DEST": "1"}
      res_f = run_mp(r_out, **fk0, **fk1, GCS_RESUME_SUMMARY_PREFIX=f"{r_pre}", GCS_LOG_PREFIX=f"{r_up}")
      f_c = rd(calls_log, False)
      self.assertTrue((res_f.returncode, len(f_c)) == (0, 1) and "masked_prefill_runner" in f_c[0])
      self.assertTrue("always runs fresh" in res_f.stdout and "Stage scanned_logits already passed" in res_f.stdout)
      self.assertTrue(all((r_up / fn).is_file() for fn in mp_fs[:2]))
    res_bad_rt = run_clean({**mp_env, "OUTPUT_DIR": "out_bad_rt", "RUN_TEXT_PREFILL": "true"}, cwd=tmp_dir)
    self.assertTrue(res_bad_rt.returncode != 0 and "Invalid RUN_TEXT_PREFILL=true" in res_bad_rt.stderr)
    res_def = run_clean({**{k: v for k, v in base_env.items() if k != "STAGES"}, "OUTPUT_DIR": f"{tmp_dir}/out_def"})
    def_t = rd(calls_log, False)
    self.assertTrue(
        res_def.returncode == 0 and len(def_t) == 3 and not any("masked_prefill_runner" in ln for ln in def_t)
    )


if __name__ == "__main__":
  unittest.main()
