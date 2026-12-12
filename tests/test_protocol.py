"""Regression checks for protocol isolation, output integrity and selection failures."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fl_core as core
import sweep
import analyze
from test_core import synthetic, small_cfg, CPU


def test_validation_only_never_constructs_test_dataset(monkeypatch, tmp_path):
    import torchvision.datasets
    calls = []
    class FakeCifar:
        def __init__(self, root, train, download):
            calls.append(train)
            assert train, "held-out dataset was accessed during tuning"
            self.data = np.zeros((20, 32, 32, 3), dtype=np.uint8)
            self.targets = list(range(10)) * 2
    monkeypatch.setattr(torchvision.datasets, "CIFAR10", FakeCifar)
    data = core.load_cifar10_tensors(str(tmp_path), CPU, n_val_per_class=1)
    assert calls == [True]
    assert set(data) == {"x_train", "y_train", "x_val", "y_val"}


def test_validation_only_has_no_test_access_columns_or_stdout(tmp_path, capsys):
    data = synthetic()
    del data["x_test"], data["y_test"]
    out = tmp_path / "validation"
    core.run_experiment(small_cfg(rounds=1, phase="tuning"), data, str(out), CPU)
    with (out / "rounds.csv").open() as f:
        row = next(csv.DictReader(f))
    assert "test_acc" not in row and "test_loss" not in row
    assert "test_acc" not in capsys.readouterr().out
    assert "test_acc" not in analyze.load_runs(tmp_path)[0]["curve"]


def test_explicit_final_phase_logs_test_metrics(tmp_path):
    out = tmp_path / "final"
    core.run_experiment(small_cfg(rounds=1, phase="final", evaluate_test=True), synthetic(), str(out), CPU, quiet=True)
    with (out / "rounds.csv").open() as f:
        assert "test_acc" in next(csv.DictReader(f))


@pytest.mark.parametrize("phase", ["pilot", "tuning", "sensitivity"])
def test_nonfinal_test_evaluation_rejected(phase):
    with pytest.raises(ValueError, match="test evaluation"):
        core.normalized_config({"phase": phase, "evaluate_test": True})


def test_existing_run_cannot_be_overwritten_or_reused_with_new_config(tmp_path):
    cfg, data = small_cfg(rounds=1), synthetic()
    out = tmp_path / "run"
    core.run_experiment(cfg, data, str(out), CPU, quiet=True)
    before = (out / "rounds.csv").read_bytes()
    with pytest.raises(FileExistsError):
        core.run_experiment(cfg, data, str(out), CPU, quiet=True)
    with pytest.raises(ValueError, match="mismatch"):
        core.run_experiment({**cfg, "rounds": 2}, data, str(out), CPU, quiet=True)
    assert (out / "rounds.csv").read_bytes() == before


def test_interrupted_run_is_explicitly_archived_before_restart(tmp_path):
    out = tmp_path / "run"
    cfg, data = small_cfg(rounds=1), synthetic()
    core.run_experiment(cfg, data, str(out), CPU, quiet=True)
    (out / "status.json").unlink()  # simulate loss of terminal record
    old = (out / "rounds.csv").read_bytes()
    with pytest.raises(FileExistsError, match="interrupted"):
        core.run_experiment(cfg, data, str(out), CPU, quiet=True)
    core.run_experiment(cfg, data, str(out), CPU, quiet=True, restart_incomplete=True)
    archives = list((tmp_path / "_interrupted").glob("*/rounds.csv"))
    assert len(archives) == 1 and archives[0].read_bytes() == old


def test_source_and_device_mismatch_rejected(tmp_path, monkeypatch):
    out, cfg = tmp_path / "run", small_cfg(rounds=1)
    core.run_experiment(cfg, synthetic(), str(out), CPU, quiet=True)
    with pytest.raises(ValueError, match="device mismatch"):
        core.inspect_run(out, cfg, "mps")
    monkeypatch.setattr(core, "source_fingerprint", lambda: "changed")
    with pytest.raises(ValueError, match="source mismatch"):
        core.inspect_run(out, cfg, CPU)


def fake_grid(root, methods=None):
    """Small log fixture, not real training data; keep only in pytest tmp storage."""
    methods = methods or sweep.CORE_METHODS
    jobs = sweep.base_jobs(methods, 5)
    manifest = {"phase": "tuning", "source_sha256": core.source_fingerprint(),
                "jobs": {core.run_name(c, tag): c for c, tag in jobs}}
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(manifest))
    for i, (cfg, tag) in enumerate(jobs):
        out = root / core.run_name(cfg, tag)
        out.mkdir()
        (out / "config.json").write_text(json.dumps({"cfg": cfg, "source_sha256": core.source_fingerprint(),
            "config_sha256": core.fingerprint(cfg), "runtime_sha256": core.runtime_fingerprint(), "device": "cpu"}))
        (out / "status.json").write_text(json.dumps({"status": "complete", "rounds_done": 5}))
        (out / "partition.csv").write_text("client,n\n0,1\n")
        (out / "rounds.csv").write_text("round,val_acc,val_loss,train_loss,client_drift\n" +
            "".join(f"{t},{0.2+(i%9)*0.01},1,1,0.1\n" for t in range(1,6)))
    return jobs


def test_primary_selection_has_exact_equal_budget(tmp_path):
    root = tmp_path / "base"
    jobs = fake_grid(root)
    best = sweep.select_primary(root, sweep.CORE_METHODS, 5)
    assert len(jobs) == 36
    assert best["_meta"]["selection"] == "primary-nine-only"
    assert all(best[m]["val_score"] == pytest.approx(0.28) for m in sweep.CORE_METHODS)
    (root / "unexpected-followup").mkdir()
    with pytest.raises(ValueError, match="unexpected"):
        sweep.select_primary(root, sweep.CORE_METHODS, 5)


@pytest.mark.parametrize("failure", ["missing", "interrupted", "all_diverged", "nan", "short", "test_exposed"])
def test_invalid_primary_grid_cannot_produce_winners(tmp_path, failure):
    root = tmp_path / "base"
    jobs = fake_grid(root, ["fedavg"])
    out = root / core.run_name(*jobs[0])
    if failure == "missing":
        out.rename(root / "_missing")
    elif failure == "interrupted":
        (out / "status.json").unlink()
    elif failure == "all_diverged":
        for cfg, tag in jobs:
            (root / core.run_name(cfg, tag) / "status.json").write_text(json.dumps({"status": "diverged", "rounds_done": 1}))
    elif failure == "nan":
        p = out / "rounds.csv"
        p.write_text(p.read_text().replace("0.2,", "nan,"))
    elif failure == "short":
        (out / "rounds.csv").write_text("round,val_acc\n1,0.2\n")
    else:
        p = out / "rounds.csv"
        p.write_text(p.read_text().replace("client_drift", "test_acc"))
    with pytest.raises(ValueError):
        sweep.select_primary(root, ["fedavg"], 5)


def test_dry_run_never_loads_data_or_writes_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(core, "load_cifar10_tensors", lambda *a, **k: pytest.fail("data loaded"))
    args = SimpleNamespace(dry_run=True, restart_incomplete=False)
    root = tmp_path / "planned"
    sweep.run_all(sweep.base_jobs(sweep.CORE_METHODS, 50), args, root, CPU)
    assert "36 runs requested" in capsys.readouterr().out
    assert not root.exists()


def test_final_manifest_rejects_missing_runs(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"phase": "final", "source_sha256": core.source_fingerprint(), "jobs": {"missing": core.normalized_config({})}}))
    with pytest.raises(ValueError, match="missing"):
        analyze.validate_final_manifest(tmp_path)


def test_target_binding_rejects_wrong_winners(tmp_path):
    best = {"test-fixture": True}
    (tmp_path / "best.json").write_text(json.dumps(best))
    target = tmp_path / "targets.json"
    target.write_text(json.dumps({"targets": [0.2, 0.3, 0.4], "primary_best_sha256": "wrong"}))
    with pytest.raises(ValueError, match="bound"):
        sweep.validate_targets(target, tmp_path / "best.json")
    target.write_text(json.dumps({"targets": [0.2, 0.3, 0.4], "primary_best_sha256": core.fingerprint(best)}))
    assert sweep.validate_targets(target, tmp_path / "best.json") == [0.2, 0.3, 0.4]


def test_diverged_curve_does_not_truncate_completed_curve(tmp_path, monkeypatch):
    completed = {"cfg": {"method": "fedavg", "alpha": 0.5}, "status": "complete",
                 "curve": {"test_acc": np.array([.1,.2,.3,.4,.5,.6])}}
    failed = {"cfg": completed["cfg"], "status": "diverged", "curve": {"test_acc": np.array([.1,.2])}}
    from matplotlib.axes import Axes
    original = Axes.plot
    plotted = []
    def capture(self, x, y, *args, **kwargs):
        plotted.append((len(x), kwargs.get("label")))
        return original(self, x, y, *args, **kwargs)
    monkeypatch.setattr(Axes, "plot", capture)
    analyze.fig_curves([completed, failed], str(tmp_path))
    assert plotted == [(6, "FedAvg (1/2 complete)")]
    assert analyze.rounds_to_target(failed, 0.1) == np.inf


def test_uncommitted_freeze_file_is_rejected(tmp_path):
    path = Path.cwd() / "scratch" / "uncommitted-freeze-test.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text("{}")
    try:
        with pytest.raises(ValueError, match="commit"):
            core.require_committed_file(path)
    finally:
        path.unlink()


def test_runtime_change_rejected_for_execution(tmp_path, monkeypatch):
    cfg, out = small_cfg(rounds=1), tmp_path / "run"
    core.run_experiment(cfg, synthetic(), str(out), CPU, quiet=True)
    monkeypatch.setattr(core, "runtime_fingerprint", lambda: "different")
    with pytest.raises(ValueError, match="runtime mismatch"):
        core.inspect_run(out, cfg, CPU)


def test_nonfinite_evaluation_records_divergence(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "evaluate", lambda *args, **kwargs: (float("nan"), .1))
    out = tmp_path / "run"
    result = core.run_experiment(small_cfg(rounds=1), synthetic(), str(out), CPU, quiet=True)
    assert result["status"] == "diverged"
    assert json.loads((out / "status.json").read_text())["failure_reason"] == "non-finite evaluation metrics"


def test_target_rule_uses_actual_thirty_round_horizon(monkeypatch):
    best = {"_meta": {"tuning_root": "unused"}, "fedavg": {"run": "winner"}}
    monkeypatch.setattr(analyze, "load_runs", lambda root: [{"dir": "winner", "curve": {"val_acc": np.linspace(.1, .7, 30)}}])
    payload = analyze.suggested_targets(best)
    assert payload["validation_rounds"] == [9, 18, 27]
    assert payload["targets"] == [.2, .4, .55]


def test_collapsed_targets_stop_instead_of_fabricating_values(monkeypatch):
    best = {"_meta": {"tuning_root": "unused"}, "fedavg": {"run": "winner"}}
    monkeypatch.setattr(analyze, "load_runs", lambda root: [{"dir": "winner", "curve": {"val_acc": np.full(50, .1)}}])
    with pytest.raises(ValueError, match="distinct"):
        analyze.suggested_targets(best)


def test_followups_cannot_share_primary_root(tmp_path, monkeypatch):
    root = tmp_path / "base"
    fake_grid(root)
    best = sweep.select_primary(root, sweep.CORE_METHODS, 5)
    path = tmp_path / "best.json"
    path.write_text(json.dumps(best))
    monkeypatch.setattr("sys.argv", ["sweep.py", "tau", "--best", str(path), "--tune_rounds", "5", "--followup_root", str(root), "--dry_run"])
    with pytest.raises(ValueError, match="separate"):
        sweep.main()


def test_final_cli_rejects_missing_frozen_inputs_before_loading_data(tmp_path, monkeypatch):
    root = tmp_path / "base"
    fake_grid(root)
    best = sweep.select_primary(root, sweep.CORE_METHODS, 5)
    path = tmp_path / "best.json"
    path.write_text(json.dumps(best))
    monkeypatch.setattr(core, "load_cifar10_tensors", lambda *args, **kwargs: pytest.fail("test data loaded before gate"))
    monkeypatch.setattr("sys.argv", ["sweep.py", "final", "--best", str(path), "--targets", str(tmp_path / "missing-targets.json")])
    with pytest.raises(FileNotFoundError):
        sweep.main()
