"""Run before any CIFAR-10 job:   python -m pytest -q tests

Uses tiny synthetic data so it finishes in about a minute on a laptop CPU.
"""
import csv
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fl_core as core  # noqa: E402

CPU = torch.device("cpu")


def synthetic(n_train=800, n_val=100, n_test=100, seed=0):
    g = torch.Generator().manual_seed(seed)

    def mk(n):
        y = torch.arange(n) % 10
        x = torch.randn(n, 3, 32, 32, generator=g) + y.view(-1, 1, 1, 1).float() * 0.15
        return x, y.long()

    xt, yt = mk(n_train)
    xv, yv = mk(n_val)
    xe, ye = mk(n_test)
    return {"x_train": xt, "y_train": yt, "x_val": xv, "y_val": yv, "x_test": xe, "y_test": ye}


def small_cfg(**kw):
    base = dict(method="fedavg", alpha=0.5, seed=0, rounds=2, n_clients=5, clients_per_round=3, width=8,
                client_lr=0.05, batch_size=16)
    base.update(kw)
    return base


def read_rounds(d):
    with open(os.path.join(d, "rounds.csv")) as f:
        return list(csv.DictReader(f))


def test_model_has_no_batchnorm_state():
    m = core.make_model(8, 0)
    assert len(list(m.buffers())) == 0
    assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in m.modules())


def test_partition_properties():
    y = np.repeat(np.arange(10), 4500)
    p = core.dirichlet_partition(y, 20, 0.5, seed=3)
    assert sum(len(x) for x in p) == len(y)
    assert len(np.unique(np.concatenate(p))) == len(y)          # every sample exactly once
    assert min(len(x) for x in p) >= 10
    p2 = core.dirichlet_partition(y, 20, 0.5, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip(p, p2))     # deterministic


def test_smaller_alpha_is_more_skewed():
    y = np.repeat(np.arange(10), 4500)

    def skew(alpha):
        c = core.class_count_matrix(y, core.dirichlet_partition(y, 20, alpha, seed=1))
        return float(np.mean(c.max(1) / c.sum(1)))

    assert skew(0.1) > skew(0.5) > skew(1.0)


def reference_server(method, deltas, lr, b1, b2, tau, dim):
    """Independent numpy transcription of Algorithm 2 in Reddi et al. (2021)."""
    w = np.zeros(dim)
    m = np.zeros(dim)
    v = np.full(dim, tau ** 2)
    for d in deltas:
        m = b1 * m + (1 - b1) * d
        if method == "fedadam":
            v = b2 * v + (1 - b2) * d ** 2
        else:
            v = v - (1 - b2) * d ** 2 * np.sign(v - d ** 2)
        w = w + lr * m / (np.sqrt(v) + tau)
    return w


@pytest.mark.parametrize("method", ["fedadam", "fedyogi"])
def test_server_optimiser_matches_reference(method):
    rng = np.random.RandomState(0)
    deltas = [rng.randn(50) * 0.05 for _ in range(6)]
    s = core.ServerOpt(method, 50, CPU, lr=0.03, beta1=0.9, beta2=0.99, tau=1e-3)
    w = torch.zeros(50)
    for d in deltas:
        w = s.step(w, torch.tensor(d, dtype=torch.float32))
    ref = reference_server(method, deltas, 0.03, 0.9, 0.99, 1e-3, 50)
    assert np.allclose(w.numpy(), ref, rtol=1e-4, atol=1e-6)


def test_fedavg_server_lr_one_is_plain_averaging():
    s = core.ServerOpt("fedavg", 4, CPU, lr=1.0)
    w = torch.ones(4)
    assert torch.allclose(s.step(w, torch.full((4,), 0.5)), torch.full((4,), 1.5))


def test_fedprox_mu_zero_equals_fedavg(tmp_path):
    data = synthetic()
    a = core.run_experiment(small_cfg(method="fedavg"), data, str(tmp_path / "a"), CPU, quiet=True)
    b = core.run_experiment(small_cfg(method="fedprox", mu=0.0), data, str(tmp_path / "b"), CPU, quiet=True)
    assert torch.equal(a["w"], b["w"]), "FedProx with mu = 0 must reproduce FedAvg exactly under the same seed"


def test_fedprox_keeps_local_models_closer_to_global(tmp_path):
    data = synthetic()
    core.run_experiment(small_cfg(method="fedprox", mu=0.0), data, str(tmp_path / "m0"), CPU, quiet=True)
    core.run_experiment(small_cfg(method="fedprox", mu=5.0), data, str(tmp_path / "m5"), CPU, quiet=True)
    d0 = float(np.mean([float(r["client_drift"]) for r in read_rounds(tmp_path / "m0")]))
    d5 = float(np.mean([float(r["client_drift"]) for r in read_rounds(tmp_path / "m5")]))
    assert d5 < d0, f"mu=5 drift {d5} should be below mu=0 drift {d0}"


def test_same_seed_same_curve_and_different_seed_differs(tmp_path):
    data = synthetic()
    core.run_experiment(small_cfg(), data, str(tmp_path / "x"), CPU, quiet=True)
    core.run_experiment(small_cfg(), data, str(tmp_path / "y"), CPU, quiet=True)
    core.run_experiment(small_cfg(seed=1), data, str(tmp_path / "z"), CPU, quiet=True)
    strip = lambda rows: [[v for k, v in r.items() if k not in ("wall_s", "run_id")] for r in rows]
    assert strip(read_rounds(tmp_path / "x")) == strip(read_rounds(tmp_path / "y"))
    assert strip(read_rounds(tmp_path / "x")) != strip(read_rounds(tmp_path / "z"))


def test_all_methods_run_and_log_expected_files(tmp_path):
    data = synthetic()
    for m in core.METHODS:
        out = str(tmp_path / m)
        core.run_experiment(small_cfg(method=m, mu=0.01, server_lr=0.05 if m in ("fedadam", "fedyogi", "fedavgm") else 1.0), data, out, CPU, quiet=True)
        assert {"rounds.csv", "config.json", "partition.csv", "status.json"} <= set(os.listdir(out))
        rows = read_rounds(out)
        assert len(rows) == 2 and float(rows[0]["val_loss"]) != 0.0
        assert int(rows[0]["bytes_up"]) == sum(p.numel() for p in core.make_model(8, 0).parameters()) * 4 * 3


def test_divergence_is_recorded_not_raised(tmp_path):
    data = synthetic()
    out = str(tmp_path / "boom")
    res = core.run_experiment(small_cfg(client_lr=1e6, rounds=3), data, out, CPU, quiet=True)
    assert res["status"] == "diverged"
    assert os.path.exists(os.path.join(out, "status.json"))
