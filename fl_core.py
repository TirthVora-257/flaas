"""Deterministic federated-learning simulator for the FLaaS study.

One process, no network: clients are simulated one after another on a single device.
Server strategies follow Reddi et al. (2021), Algorithm 2: the averaged client update
Delta_t is treated as a pseudo-gradient and passed to a server optimiser.

    fedavg   w <- w + lr * Delta                      (McMahan et al., 2017; lr = 1 is plain FedAvg)
    fedprox  same server step; clients add mu/2 * ||w - w_global||^2 to the local loss
    fedavgm  server momentum (Hsu et al., 2019)       v <- b*v + Delta ; w <- w + lr * v
    fedadam  m <- b1*m + (1-b1)*Delta ; v <- b2*v + (1-b2)*Delta^2 ; w <- w + lr*m/(sqrt(v)+tau)
    fedyogi  same, with v <- v - (1-b2)*Delta^2*sign(v - Delta^2)

Everything an experiment needs to be reproduced is written to its run folder.
"""
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ("fedavg", "fedprox", "fedavgm", "fedadam", "fedyogi")
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

ROUND_COLUMNS = [
    "run_id", "method", "alpha", "seed", "round",
    "val_acc", "val_loss", "test_acc", "test_loss",
    "train_loss", "update_norm", "client_drift", "bytes_up", "wall_s",
]


# --------------------------------------------------------------------------- data
def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_cifar10_tensors(root="./data", device="cpu", n_val_per_class=500, split_seed=0, include_test=False):
    """CIFAR-10 -> normalised float tensors on `device`.

    Fixed, class-balanced split: 45,000 train / 5,000 validation (taken from the official
    training set with a fixed seed that never changes between runs) and the official
    10,000-image test set.
    """
    from torchvision.datasets import CIFAR10

    tr = CIFAR10(root, train=True, download=True)
    x_all, y_all = np.asarray(tr.data), np.asarray(tr.targets)

    rng = np.random.RandomState(split_seed)
    val_idx = []
    for k in range(10):
        idx = np.where(y_all == k)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[:n_val_per_class].tolist())
    val_mask = np.zeros(len(y_all), dtype=bool)
    val_mask[val_idx] = True

    mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)

    def prep(x):
        t = torch.from_numpy(x).permute(0, 3, 1, 2).float().div(255.0)
        return ((t - mean) / std).contiguous().to(device)

    data = {
        "x_train": prep(x_all[~val_mask]), "y_train": torch.from_numpy(y_all[~val_mask]).long().to(device),
        "x_val": prep(x_all[val_mask]), "y_val": torch.from_numpy(y_all[val_mask]).long().to(device),
    }
    if include_test:
        te = CIFAR10(root, train=False, download=True)
        data.update(x_test=prep(np.asarray(te.data)),
                    y_test=torch.tensor(te.targets, dtype=torch.long, device=device))
    return data


def dirichlet_partition(labels, n_clients, alpha, seed, min_size=10, num_classes=10, max_tries=1000):
    """Dirichlet label skew: for every class, split its samples across clients with
    proportions drawn from Dirichlet(alpha, ..., alpha). Redraw until every client holds
    at least `min_size` samples. Smaller alpha means more skew. Client sizes are unequal."""
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)
    for _ in range(max_tries):
        parts = [[] for _ in range(n_clients)]
        for k in range(num_classes):
            idx_k = np.where(labels == k)[0]
            rng.shuffle(idx_k)
            p = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(p) * len(idx_k)).astype(int)[:-1]
            for part, chunk in zip(parts, np.split(idx_k, cuts)):
                part.extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p), dtype=np.int64) for p in parts]
    raise RuntimeError("could not draw a partition with the requested minimum client size")


def class_count_matrix(labels, parts, num_classes=10):
    labels = np.asarray(labels)
    return np.stack([np.bincount(labels[p], minlength=num_classes) for p in parts])


# -------------------------------------------------------------------------- model
class SmallCNN(nn.Module):
    """Five 3x3 conv layers with GroupNorm (no BatchNorm, hence no running statistics)."""

    def __init__(self, num_classes=10, width=32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.GroupNorm(8, cout),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, width), block(width, width), nn.MaxPool2d(2),
            block(width, 2 * width), block(2 * width, 2 * width), nn.MaxPool2d(2),
            block(2 * width, 4 * width), nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(4 * width, num_classes)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def make_model(width, init_seed):
    torch.manual_seed(init_seed)
    model = SmallCNN(width=width)
    assert len(list(model.buffers())) == 0, "model has buffers (BatchNorm?); use GroupNorm only"
    return model


def get_vec(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_vec(model, vec):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[i:i + n].view_as(p))
        i += n


# ------------------------------------------------------------------ local training
def client_update(model, w_global, x, y, lr, epochs, batch_size, use_prox, mu, order_seed):
    """Plain local SGD from the global weights. Returns (Delta_i = w_i - w_global, mean loss).

    FedProx adds mu/2 * ||w - w_global||^2 against a frozen copy of the weights received at
    the start of the round. It is applied whenever use_prox is True, even if mu == 0, so that
    "FedProx with mu = 0 equals FedAvg" is a real test of the code path.
    """
    set_vec(model, w_global)
    model.train()
    params = list(model.parameters())
    frozen = [p.detach().clone() for p in params] if use_prox else None
    opt = torch.optim.SGD(params, lr=lr)
    gen = torch.Generator()
    gen.manual_seed(int(order_seed))
    n = x.shape[0]
    loss_sum = torch.zeros((), device=x.device)
    steps = 0
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(x.device)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[b]), y[b])
            total = loss
            if use_prox:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(params, frozen))
                total = loss + 0.5 * mu * prox
            total.backward()
            opt.step()
            loss_sum += loss.detach()
            steps += 1
    return get_vec(model) - w_global, float(loss_sum / max(steps, 1))


# ----------------------------------------------------------------- server optimiser
class ServerOpt:
    """Server step for the averaged client update `delta` (Reddi et al., 2021, Algorithm 2)."""

    def __init__(self, method, dim, device, lr=1.0, beta1=0.9, beta2=0.99, tau=1e-3, momentum=0.9):
        assert method in METHODS
        self.method, self.lr = method, lr
        self.beta1, self.beta2, self.tau, self.momentum = beta1, beta2, tau, momentum
        self.m = torch.zeros(dim, device=device)
        # v_{-1} >= tau^2 in Algorithm 2 of Reddi et al. (2021); we use exactly tau^2.
        self.v = torch.full((dim,), tau * tau, device=device)

    def step(self, w, delta):
        if self.method in ("fedavg", "fedprox"):
            return w + self.lr * delta
        if self.method == "fedavgm":
            self.m = self.momentum * self.m + delta
            return w + self.lr * self.m
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * delta
        d2 = delta * delta
        if self.method == "fedadam":
            self.v = self.beta2 * self.v + (1.0 - self.beta2) * d2
        else:  # fedyogi
            self.v = self.v - (1.0 - self.beta2) * d2 * torch.sign(self.v - d2)
        return w + self.lr * self.m / (torch.sqrt(self.v) + self.tau)


# ------------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(model, w, x, y, batch=2500):
    set_vec(model, w)
    model.eval()
    loss = torch.zeros((), device=x.device)
    correct = torch.zeros((), device=x.device)
    for i in range(0, x.shape[0], batch):
        out = model(x[i:i + batch])
        loss += F.cross_entropy(out, y[i:i + batch], reduction="sum")
        correct += (out.argmax(1) == y[i:i + batch]).sum()
    return float(loss) / x.shape[0], float(correct) / x.shape[0]


# ----------------------------------------------------------------------- experiment
DEFAULTS = dict(
    method="fedavg", alpha=0.5, seed=0, rounds=100,
    n_clients=20, clients_per_round=10, epochs=1, batch_size=32, width=32,
    client_lr=0.03, server_lr=1.0, mu=0.0, tau=1e-3, beta1=0.9, beta2=0.99, momentum=0.9,
    phase="pilot", evaluate_test=False, eval_batch_size=2500, protocol_version="1.0",
)


def normalized_config(cfg):
    cfg = {**DEFAULTS, **cfg}
    if cfg["method"] not in METHODS or cfg["phase"] not in ("pilot", "tuning", "sensitivity", "final"):
        raise ValueError("unknown method or experiment phase")
    if cfg["evaluate_test"] != (cfg["phase"] == "final"):
        raise ValueError("test evaluation is permitted only in the final phase")
    for key in ("rounds", "n_clients", "clients_per_round", "epochs", "batch_size", "width", "eval_batch_size"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["clients_per_round"] > cfg["n_clients"] or cfg["width"] % 8:
        raise ValueError("invalid client count or GroupNorm width")
    for key in ("alpha", "client_lr", "server_lr", "tau"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(cfg["mu"]) or cfg["mu"] < 0:
        raise ValueError("mu must be finite and nonnegative")
    return cfg


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_fingerprint():
    root = Path(__file__).resolve().parent
    paths = ["fl_core.py", "run.py", "sweep.py", "analyze.py", "requirements-lock.txt", "docs/PROTOCOL.md"]
    return fingerprint({p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                        for p in paths if (root / p).exists()})


def runtime_fingerprint():
    return fingerprint({"python": sys.version, "platform": platform.platform(),
                        "packages": {p: importlib.metadata.version(p) for p in
                                     ("torch", "torchvision", "numpy", "matplotlib", "pytest")}})


def inspect_run(out_dir, cfg, device=None):
    """Reject incompatible/corrupt output before any file can be overwritten."""
    out = Path(out_dir)
    if not out.exists() or not any(out.iterdir()):
        return "new"
    if not (out / "config.json").exists():
        raise ValueError(f"unrecognized nonempty output directory: {out}")
    meta = json.loads((out / "config.json").read_text())
    if meta.get("cfg") != normalized_config(cfg) or meta.get("source_sha256") != source_fingerprint():
        raise ValueError(f"configuration/source mismatch: use a new output root ({out})")
    if device is not None and meta.get("device") != str(device):
        raise ValueError(f"device mismatch: use a new output root ({out})")
    if meta.get("config_sha256") != fingerprint(meta["cfg"]):
        raise ValueError(f"invalid configuration fingerprint: {out}")
    if device is not None and meta.get("runtime_sha256") != runtime_fingerprint():
        raise ValueError(f"runtime mismatch: use the original environment or a new root ({out})")
    if not (out / "status.json").exists():
        return "interrupted"
    status = json.loads((out / "status.json").read_text())
    if status.get("status") not in ("complete", "diverged"):
        raise ValueError(f"invalid terminal status: {out}")
    if not (out / "rounds.csv").exists() or not (out / "partition.csv").exists():
        raise ValueError(f"missing run artifacts: {out}")
    if status["status"] == "complete":
        with (out / "rounds.csv").open() as f:
            rows = list(csv.DictReader(f))
        if status.get("rounds_done") != cfg["rounds"] or [int(r["round"]) for r in rows] != list(range(1, cfg["rounds"] + 1)):
            raise ValueError(f"incomplete or corrupt completed run: {out}")
    return status["status"]


def require_committed_file(path):
    """Freeze inputs before test evaluation; tolerate unrelated output changes."""
    path = Path(path).resolve()
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    relative = path.relative_to(root).as_posix()
    try:
        committed = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=root, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"commit {relative} before final evaluation") from exc
    if committed != path.read_bytes():
        raise ValueError(f"commit changes to {relative} before final evaluation")


def derived_seeds(seed):
    """Four separate seeds, all functions of one integer so that every method sees the same
    partition, initial weights, client-sampling sequence and data order for a given seed."""
    return {"partition_seed": seed, "init_seed": seed + 1000, "sample_seed": seed + 2000, "order_seed": seed + 3000}


def run_name(cfg, tag=""):
    return f"{cfg['method']}_a{cfg['alpha']}_s{cfg['seed']}{tag}"


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def run_experiment(cfg, data, out_dir, device, argv=None, quiet=False, restart_incomplete=False):
    """Run one experiment and write config.json, partition.csv, rounds.csv, status.json."""
    cfg = normalized_config(cfg)
    existing = inspect_run(out_dir, cfg, device)
    if existing in ("complete", "diverged"):
        raise FileExistsError(f"terminal run already exists: {out_dir}")
    if existing == "interrupted":
        if not restart_incomplete:
            raise FileExistsError("interrupted run: pass --restart-incomplete to archive and restart it")
        out = Path(out_dir)
        archive = out.parent / "_interrupted" / f"{out.name}_{time.time_ns()}"
        archive.parent.mkdir(exist_ok=True)
        shutil.move(str(out), str(archive))
    seeds = derived_seeds(cfg["seed"])
    os.makedirs(out_dir, exist_ok=True)
    run_id = os.path.basename(os.path.normpath(out_dir))

    parts = dirichlet_partition(data["y_train"].cpu().numpy(), cfg["n_clients"], cfg["alpha"], seeds["partition_seed"])
    counts = class_count_matrix(data["y_train"].cpu().numpy(), parts)
    with open(os.path.join(out_dir, "partition.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["client", "n"] + [f"class{k}" for k in range(counts.shape[1])])
        for c in range(len(parts)):
            wr.writerow([c, len(parts[c])] + counts[c].tolist())
    client_idx = [torch.from_numpy(p).to(device) for p in parts]

    model = make_model(cfg["width"], seeds["init_seed"]).to(device)
    w = get_vec(model).clone()
    n_params = w.numel()
    server = ServerOpt(cfg["method"], n_params, device, cfg["server_lr"], cfg["beta1"], cfg["beta2"], cfg["tau"], cfg["momentum"])
    use_prox = cfg["method"] == "fedprox"
    start = time.time()

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({
            "run_id": run_id, "cfg": cfg, "seeds": seeds, "n_params": n_params, "model": f"SmallCNN(width={cfg['width']}, GroupNorm)",
            "git_commit": _git_commit(), "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "config_sha256": fingerprint(cfg), "source_sha256": source_fingerprint(),
            "runtime_sha256": runtime_fingerprint(),
            "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
            "packages": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "matplotlib", "pytest")},
            "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or platform.machine(),
            "command": " ".join(argv or sys.argv), "started": datetime.now(timezone.utc).isoformat(),
            "client_sizes": [int(len(p)) for p in parts],
        }, f, indent=2)

    status, rounds_done, failure_reason = "complete", 0, None
    rounds_path = os.path.join(out_dir, "rounds.csv")
    with open(rounds_path, "w", newline="") as f:
        wr = csv.writer(f)
        columns = [k for k in ROUND_COLUMNS if cfg["evaluate_test"] or k not in ("test_acc", "test_loss")]
        wr.writerow(columns)
        for t in range(1, cfg["rounds"] + 1):
            t0 = time.time()
            chosen = np.sort(np.random.RandomState(seeds["sample_seed"] * 100003 + t).choice(
                cfg["n_clients"], cfg["clients_per_round"], replace=False))
            acc_delta = torch.zeros_like(w)
            total_n, drifts, losses = 0, [], []
            for cid in chosen:
                idx = client_idx[int(cid)]
                n_i = int(idx.numel())
                d, l = client_update(
                    model, w, data["x_train"][idx], data["y_train"][idx], cfg["client_lr"], cfg["epochs"],
                    cfg["batch_size"], use_prox, cfg["mu"], seeds["order_seed"] * 1000003 + t * 1009 + int(cid))
                acc_delta += n_i * d
                total_n += n_i
                drifts.append(float(d.norm()))
                losses.append(l * n_i)
            delta = acc_delta / total_n
            w = server.step(w, delta)
            rounds_done = t
            if not bool(torch.isfinite(w).all()) or not all(math.isfinite(v) for v in losses + drifts):
                status = "diverged"
                failure_reason = "non-finite weights or local metrics"
                break
            vl, va = evaluate(model, w, data["x_val"], data["y_val"], batch=cfg["eval_batch_size"])
            test_values = []
            if cfg["evaluate_test"]:
                tl, ta = evaluate(model, w, data["x_test"], data["y_test"], batch=cfg["eval_batch_size"])
                test_values = [ta, tl]
            if not all(math.isfinite(v) for v in [vl, va] + test_values):
                status, failure_reason = "diverged", "non-finite evaluation metrics"
                break
            wr.writerow([run_id, cfg["method"], cfg["alpha"], cfg["seed"], t, f"{va:.6f}", f"{vl:.6f}"] + [f"{v:.6f}" for v in test_values] + [
                         f"{sum(losses) / total_n:.6f}", f"{float(delta.norm()):.6f}", f"{float(np.mean(drifts)):.6f}",
                         n_params * 4 * cfg["clients_per_round"], f"{time.time() - t0:.3f}"])
            f.flush()
            if not quiet and (t % 10 == 0 or t == 1):
                test_message = f" test_acc={ta:.4f}" if cfg["evaluate_test"] else ""
                print(f"[{run_id}] round {t}/{cfg['rounds']} val_acc={va:.4f}{test_message} ({time.time() - t0:.1f}s)", flush=True)

    temporary_status = os.path.join(out_dir, "status.json.tmp")
    with open(temporary_status, "w") as f:
        json.dump({"status": status, "rounds_done": rounds_done, "failure_reason": failure_reason,
                   "wall_total_s": round(time.time() - start, 3)}, f)
    os.replace(temporary_status, os.path.join(out_dir, "status.json"))
    return {"status": status, "rounds_done": rounds_done, "w": w}
