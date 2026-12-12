"""Run one federated experiment.

Time one round first (about 3 rounds is enough):
    python run.py --method fedavg --alpha 0.5 --seed 0 --rounds 3 --out_root scratch
and read the wall_s column of scratch/fedavg_a0.5_s0/rounds.csv.
"""
import argparse
import os
import sys

import fl_core as core


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=core.METHODS, default="fedavg")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--client_lr", type=float, default=core.DEFAULTS["client_lr"])
    p.add_argument("--server_lr", type=float, default=core.DEFAULTS["server_lr"])
    p.add_argument("--mu", type=float, default=0.0)
    p.add_argument("--tau", type=float, default=core.DEFAULTS["tau"])
    p.add_argument("--momentum", type=float, default=core.DEFAULTS["momentum"])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--out_root", default="scratch/pilot_v1")
    p.add_argument("--eval_batch_size", type=int, default=2500)
    p.add_argument("--restart-incomplete", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    cfg = dict(method=a.method, alpha=a.alpha, seed=a.seed, rounds=a.rounds, client_lr=a.client_lr,
               server_lr=a.server_lr, mu=a.mu, tau=a.tau, momentum=a.momentum, epochs=a.epochs, width=a.width,
               eval_batch_size=a.eval_batch_size)
    cfg = core.normalized_config(cfg)
    device = core.pick_device(a.device)
    print("device:", device)
    out = os.path.join(a.out_root, core.run_name(cfg, a.tag))
    state = core.inspect_run(out, cfg, device)
    if state in ("complete", "diverged"):
        raise FileExistsError("run exists; use a new root or tag")
    if state == "interrupted" and not a.restart_incomplete:
        raise FileExistsError("pass --restart-incomplete to archive and restart")
    data = core.load_cifar10_tensors(a.data_root, device, include_test=False)
    res = core.run_experiment(cfg, data, out, device, argv=sys.argv, restart_incomplete=a.restart_incomplete)
    print(res["status"], "after", res["rounds_done"], "rounds ->", out)


if __name__ == "__main__":
    main()
