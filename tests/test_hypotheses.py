"""Decision-rule checks for hypotheses.py on synthetic run records (no CIFAR-10 data)."""
import numpy as np
import pytest

import hypotheses as H


def run(method, alpha=0.5, seed=100, phase="tuning", status="complete", acc=0.5, rounds=10, key="val_acc", **hp):
    cfg = {"method": method, "alpha": alpha, "seed": seed, "phase": phase,
           "client_lr": 0.03, "server_lr": 1.0, "mu": 0.0, "tau": 1e-3, **hp}
    curve = acc if isinstance(acc, np.ndarray) else np.full(rounds, float(acc))
    return {"dir": f"{method}_{alpha}_{seed}", "cfg": cfg, "status": status, "curve": {key: curve}}


def grid(method, scores, second="server_lr", values=(0.3, 1.0, 3.0), **fixed):
    out, it = [], iter(scores)
    for cl in (0.01, 0.03, 0.1):
        for v in values:
            out.append(run(method, client_lr=cl, **{second: v}, acc=next(it), **fixed))
    return out


def tuning_set(fedavg_scores=None, adam_best=0.6, yogi_best=0.55):
    fa = fedavg_scores or [0.4, 0.5, 0.1, 0.4, 0.53, 0.14, 0.37, 0.5, 0.15]
    fp = grid("fedprox", [0.5] * 9, second="mu", values=(1e-3, 1e-2, 1e-1))
    ad = grid("fedadam", [0.5] * 8 + [adam_best], values=(0.01, 0.03, 0.1))
    yo = grid("fedyogi", [0.5] * 8 + [yogi_best], values=(0.01, 0.03, 0.1))
    return grid("fedavg", fa) + fp + ad + yo


BEST = {"fedavg": {"client_lr": 0.03, "server_lr": 1.0}, "fedadam": {"client_lr": 0.1, "server_lr": 0.1},
        "fedyogi": {"client_lr": 0.1, "server_lr": 0.1}}


def finals(fedavg, fedprox, alpha=0.1, adaptive=0.55):
    rs = [run("fedavg", alpha, s, "final", acc=v, key="test_acc") for s, v in enumerate(fedavg)]
    rs += [run("fedprox", alpha, s, "final", acc=v, key="test_acc") for s, v in enumerate(fedprox)]
    rs += [run(m, alpha, s, "final", acc=adaptive, key="test_acc") for m in ("fedadam", "fedyogi") for s in range(3)]
    return rs


def test_h2_uses_only_the_nine_grid_and_rule():
    res = H.h2(tuning_set(), finals([0.5] * 3, [0.5] * 3))
    assert res["G_points"] == pytest.approx(13.0)      # 0.53 best - 0.40 median
    assert res["A_points"] == pytest.approx(7.0)       # 0.60 best adaptive - 0.53
    assert res["criterion_met"] and res["verdict"].startswith("Met")
    assert H.h2(tuning_set(adam_best=0.70), finals([0.5] * 3, [0.5] * 3))["criterion_met"] is False


def test_h2_rejects_incomplete_grid():
    with pytest.raises(ValueError):
        H.h2(tuning_set()[1:], finals([0.5] * 3, [0.5] * 3))


def test_h3_overlap_and_inconclusive_when_seed_missing():
    assert H.h3(finals([0.50, 0.55, 0.60], [0.52, 0.54, 0.56]))["verdict"].startswith("Met")
    assert H.h3(finals([0.50, 0.55, 0.60], [0.70, 0.70, 0.70]))["verdict"].startswith("Not met")
    rs = finals([0.50, 0.55, 0.60], [0.52, 0.54, 0.56])
    rs[3]["status"] = "diverged"
    assert H.h3(rs)["verdict"].startswith("Inconclusive")


def test_h4_requires_three_tau_values_and_compares_ranges():
    tuning = tuning_set()
    fu = [run(m, phase="sensitivity", client_lr=0.1, server_lr=0.1, tau=t, acc=a)
          for m in ("fedadam", "fedyogi") for t, a in ((1e-4, 0.45), (1e-2, 0.40))]
    res = H.h4(tuning, fu, BEST)
    assert res["fedavg"]["range_points"] == pytest.approx(39.0)   # client lr 0.03 row: 0.40, 0.53, 0.14
    assert res["fedadam"]["range_points"] == pytest.approx(20.0)
    assert not res["fedadam"]["more_sensitive_than_fedavg"]
    missing = H.h4(tuning, fu[1:], BEST)
    assert missing["fedadam"]["complete"] is False and "inconclusive" in missing["verdict"]
    fu[1]["status"] = "diverged"
    assert "FedAdam: inconclusive" in H.h4(tuning, fu, BEST)["verdict"]


def test_h1_partial_without_alpha_one_and_censoring_not_counted():
    ramp = np.linspace(0.1, 0.6, 50)
    slow = np.linspace(0.1, 0.45, 50)
    rs = [run("fedavg", 0.1, s, "final", acc=slow, key="test_acc") for s in range(3)]
    rs += [run(m, 0.1, s, "final", acc=ramp, key="test_acc") for m in ("fedadam", "fedyogi") for s in range(3)]
    res = H.h1(rs, [0.35, 0.40, 0.50])
    assert res["alphas_missing"] == [1.0]
    assert res["verdict"].startswith("Partially evaluated")
    # FedAvg never reaches 0.50, so that target is censored and cannot count as a win.
    assert res["per_method"]["fedadam"]["targets_faster_at_low_alpha"] == [0.35, 0.40]
