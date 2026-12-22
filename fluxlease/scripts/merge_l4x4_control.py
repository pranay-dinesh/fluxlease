"""Collect a complete, independently calibrated retry of all three controls."""

import json
from pathlib import Path
import shutil
import sys
from modal_vllm_fluxlease_l4x4 import CONTROL, ROOT, save


def merge(main_id, control_id):
    base = ROOT / "results/modal_l4x4"
    dest, retry = base / main_id, base / control_id
    original = json.loads((dest / "summary.json").read_text())
    fresh = json.loads((retry / "summary.json").read_text())
    main = [r for r in original["runs"] if r["workload"] == "main"]
    assert len(main) == 18 and [r["policy"] for r in fresh["runs"]] == list(CONTROL)
    assert all(
        r["workload"] == "control" and r["usage_hits"] == r["prefix_hits"] == 0
        for r in fresh["runs"]
    )
    for name in (
        "policies.py",
        "modal_vllm_fluxlease_asymmetric.py",
        "modal_vllm_fluxlease_pilot.py",
    ):
        assert (dest / name).read_bytes() == (retry / name).read_bytes()
    prior = dest / "excluded_control_attempt"
    prior.mkdir(exist_ok=False)
    for path in list(dest.glob("control_*")) + [
        dest / "error.txt",
        dest / "summary.json",
        dest / "summary.md",
    ]:
        path.rename(prior / path.name)
    for path in retry.glob("control_*"):
        shutil.copyfile(path, dest / path.name)
    for name in (
        "devices.txt",
        "calibration.json",
        "modal_vllm_fluxlease_l4x4.py",
        *[f"worker_{i}_1.log" for i in range(4)],
    ):
        shutil.copyfile(retry / name, dest / ("retry_" + name))
    shutil.copyfile(Path(__file__), dest / Path(__file__).name)
    save(dest, main + fresh["runs"])
    summary = json.loads((dest / "summary.json").read_text())
    summary["control_retry"] = dict(
        run=control_id,
        capacities=fresh["capacities"],
        devices=(retry / "devices.txt").read_text().splitlines(),
        calibration=json.loads((retry / "calibration.json").read_text()),
        spacing_ms=300,
        excluded="excluded_control_attempt",
        reason="At 200 ms spacing one preemption coincided with usage reporting 1296 cached tokens despite zero Prometheus hits. All three controls were repeated on a new allocation.",
    )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    merge(*sys.argv[1:])
