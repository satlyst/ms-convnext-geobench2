"""GEO-Bench-2 protocol on top of ``gb2.train``: hyperparameter search, then repeated seeds.

Protocol (paper, section 3.1): per dataset, 16 Optuna TPE trials (10 for detection) over the
learning rate (1e-6 to 1e-3, log scale) and the batch size (8, 16, 32); the setting with the best
validation metric is then run with 5 seeds and the test metric of each is reported.

Every call runs exactly one training run, so runs are independent jobs for the queue runners and
several can work on the same study at once (shared journal file, TPE with constant-liar):

    python -m gb2.sweep trial  --dataset burn_scars          # one search trial
    python -m gb2.sweep seed   --dataset burn_scars --seed 0 # one repeat at the best setting
    python -m gb2.sweep status                               # progress of every study
    python -m gb2.sweep jobs   --dataset burn_scars --out ../queue   # write job files

Studies live in ``sweeps/<name>/<dataset>/`` next to ``runs/``; nothing is shared between machines,
so a dataset's whole sweep must stay on one machine.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from gb2.data import DATASETS

SEEDS = (0, 1, 2, 3, 4)
LR_RANGE = (1e-6, 1e-3)
BATCH_SIZES = (8, 16, 32)
LOWER_IS_BETTER = {"RMSE"}
MEM_GUARD = (
    "# wait for memory: heavy jobs started together can exhaust host memory\n"
    "sleep $((RANDOM % 90)); while [ \"$(bash tools/memfree.sh)\" -lt 14 ]; do sleep 30; done\n"
)


N_TRIALS_OVERRIDE: int | None = None   # dry runs only
EPOCHS = 50


def n_trials_for(dataset: str) -> int:
    if N_TRIALS_OVERRIDE:
        return N_TRIALS_OVERRIDE
    return 10 if DATASETS[dataset].task in ("detection", "instance") else 16


def submission_config(dataset: str, name: str, backbone: str, num_workers: int):
    """The fixed part of a run: everything except learning rate, batch size and seed."""
    from gb2.train import RunConfig

    spec = DATASETS[dataset]
    return RunConfig(
        dataset=dataset, backbone=backbone, bands="all", stem_init="cyclic",
        drop_path=0.3 if spec.task in ("classification", "multilabel") else 0.0,
        num_workers=num_workers, out_dir=f"runs_{name}", tag=f"_{name}", epochs=EPOCHS,
    )


def study_dir(name: str, dataset: str) -> Path:
    d = Path("sweeps") / name / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_study(name: str, dataset: str):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    path = str(study_dir(name, dataset) / "journal.log")
    storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    direction = "minimize" if DATASETS[dataset].metric in LOWER_IS_BETTER else "maximize"
    sampler = optuna.samplers.TPESampler(constant_liar=True)   # sensible with parallel workers
    return optuna.create_study(study_name=f"{name}-{dataset}", storage=storage, direction=direction,
                               sampler=sampler, load_if_exists=True)


def counts(study) -> dict:
    from optuna.trial import TrialState

    c = {s.name: 0 for s in TrialState}
    for t in study.get_trials(deepcopy=False):
        c[t.state.name] += 1
    return c


def cmd_trial(args) -> int:
    import optuna
    from gb2.train import run

    study = load_study(args.name, args.dataset)
    c = counts(study)
    target = n_trials_for(args.dataset)
    if c["COMPLETE"] + c["RUNNING"] >= target:
        print(f"study already has {c['COMPLETE']} complete and {c['RUNNING']} running trials of {target}; nothing to do")
        return 0
    trial = study.ask()
    lr = trial.suggest_float("lr", *LR_RANGE, log=True)
    bs = trial.suggest_categorical("batch_size", list(BATCH_SIZES))
    cfg = replace(submission_config(args.dataset, args.name, args.backbone, args.num_workers),
                  lr=lr, batch_size=bs, seed=1000 + trial.number, tag=f"_{args.name}_hpo")
    try:
        result = run(cfg)
    except BaseException as e:  # a crashed or killed trial must not stay RUNNING
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
        print(f"TRIAL_FAILED {trial.number}: {type(e).__name__}: {e}")
        raise
    study.tell(trial, result["val metric"])
    print(f"TRIAL_DONE {trial.number} lr={lr:.3e} bs={bs} val={result['val metric']:.4f}")
    return 0


def best_params(name: str, dataset: str) -> dict:
    study = load_study(name, dataset)
    c = counts(study)
    if c["COMPLETE"] < n_trials_for(dataset):
        raise RuntimeError(f"{dataset}: search not finished ({c['COMPLETE']}/{n_trials_for(dataset)} trials complete)")
    return {**study.best_params, "n_trials": c["COMPLETE"], "best_val": study.best_value}


def ensure_search_done(args, poll: int = 60, stale_after: int = 72 * 3600) -> None:
    """Block until the search has its full number of finished trials.

    Lets seed jobs be queued together with the trials. A seed job that starts early waits; if
    trials failed it runs replacements itself; trials left RUNNING by a killed process are
    marked failed after `stale_after` seconds without progress.
    """
    import time
    import optuna

    target = n_trials_for(args.dataset)
    time.sleep(20 * (args.seed % 10))          # stagger seed jobs that start together
    waited, last = 0, None
    while True:
        study = load_study(args.name, args.dataset)
        c = counts(study)
        if c["COMPLETE"] >= target:
            return
        if (c["COMPLETE"], c["RUNNING"]) != last:
            last, waited = (c["COMPLETE"], c["RUNNING"]), 0
            print(f"waiting for search: {c['COMPLETE']}/{target} complete, {c['RUNNING']} running", flush=True)
        if c["RUNNING"] == 0:
            try:
                cmd_trial(args)                # replacement for a failed trial
            except Exception as e:             # noqa: BLE001  keep going; the next loop retries
                print(f"replacement trial failed: {e}", flush=True)
                time.sleep(poll)
            continue
        if waited >= stale_after:
            for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
                study.tell(t.number, state=optuna.trial.TrialState.FAIL)
                print(f"marked stale trial {t.number} as failed", flush=True)
            continue
        time.sleep(poll)
        waited += poll


def cmd_seed(args) -> int:
    from gb2.train import run

    ensure_search_done(args)
    best = best_params(args.name, args.dataset)
    cfg = replace(submission_config(args.dataset, args.name, args.backbone, args.num_workers),
                  lr=best["lr"], batch_size=best["batch_size"], seed=args.seed, tag=f"_{args.name}_final")
    result = run(cfg)
    out = study_dir(args.name, args.dataset) / f"seed_{args.seed}.json"
    out.write_text(json.dumps({**result, "n_trials": best["n_trials"]}, indent=1))
    print(f"SEED_DONE {args.seed} test={result['test metric']:.4f}")
    return 0


def cmd_status(args) -> int:
    root = Path("sweeps") / args.name
    for d in sorted(p.name for p in root.iterdir()) if root.exists() else []:
        study = load_study(args.name, d)
        c = counts(study)
        seeds = sorted(root.glob(f"{d}/seed_*.json"))
        tests = [json.loads(s.read_text())["test metric"] for s in seeds]
        best = f"best val {study.best_value:.4f} lr {study.best_params['lr']:.2e} bs {study.best_params['batch_size']}" \
            if c["COMPLETE"] else "no finished trial"
        mean = f" | seeds {len(tests)}/5 mean test {sum(tests) / len(tests):.4f}" if tests else ""
        print(f"{d:18s} trials {c['COMPLETE']}/{n_trials_for(d)} (running {c['RUNNING']}, failed {c['FAIL']}) | {best}{mean}")
    return 0


def cmd_jobs(args) -> int:
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    common = f"--name {args.name} --dataset {args.dataset} --backbone {args.backbone} --num-workers {args.num_workers}"
    guard = MEM_GUARD if args.mem_guard else ""
    written = []
    if args.phase in ("trials", "both"):
        for i in range(n_trials_for(args.dataset)):
            f = out / f"{args.prefix}_{args.dataset}_t{i:02d}.sh"
            f.write_text(f"{guard}python -u -m gb2.sweep trial {common}\n")
            written.append(f.name)
    if args.phase in ("seeds", "both"):
        for s in SEEDS:
            f = out / f"{args.prefix}_{args.dataset}_zseed{s}.sh"
            f.write_text(f"{guard}python -u -m gb2.sweep seed {common} --seed {s}\n")
            written.append(f.name)
    print(f"wrote {len(written)} job files to {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["trial", "seed", "status", "jobs"])
    ap.add_argument("--name", default="xl_v1", help="name of this sweep (one per submission)")
    ap.add_argument("--dataset")
    ap.add_argument("--backbone", default="convnext_xlarge.fb_in22k")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="jobs")
    ap.add_argument("--prefix", default="600")
    ap.add_argument("--phase", default="trials", choices=["trials", "seeds", "both"])
    ap.add_argument("--mem-guard", action="store_true")
    ap.add_argument("--n-trials", type=int, help="dry runs only: override the protocol's trial count")
    ap.add_argument("--epochs", type=int, default=50, help="dry runs only")
    args = ap.parse_args()
    global N_TRIALS_OVERRIDE, EPOCHS
    N_TRIALS_OVERRIDE, EPOCHS = args.n_trials, args.epochs
    if args.command != "status" and args.dataset not in DATASETS:
        ap.error(f"--dataset must be one of {sorted(DATASETS)}")
    return {"trial": cmd_trial, "seed": cmd_seed, "status": cmd_status, "jobs": cmd_jobs}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
