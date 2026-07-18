"""
run_experiments.py -- reproduce Tables 4 and 7 of the paper.

Usage
-----
    export MVC_DATA_DIR=/path/to/datasets      # directory holding <name>.mat
    python run_experiments.py --table 4
    python run_experiments.py --table 7

Each .mat file must contain a label variable (Y / gt / y / label / labels /
truth) and a view variable (X / data / fea / features); views may be given as a
cell array or as a single matrix. Results are appended to a CSV so an
interrupted run can simply be restarted.
"""
import argparse
import os

import numpy as np
import pandas as pd

from ag_glntd import BEST, CORE, EXTRA, N_SEED, SEED0, ag_glntd, evalB, load_dataset


def _append(path, row):
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def _done(path, keys):
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    if not all(k in df.columns for k in keys):
        return set()
    return {tuple(str(r[k]) for k in keys) for _, r in df.iterrows()}


def table4(out="table4_seeds.csv"):
    """Ten-seed run of AG-GLNTD at the cross-validated hyperparameters, all
    five benchmarks (Table 4 of the paper: three core datasets plus Reuters
    and Caltech101-all, reported for completeness/scale only -- see Table 5
    for the three-dataset baseline comparison)."""
    seen = _done(out, ["dataset", "seed"])
    for ds in CORE + EXTRA:
        m, beta, gamma = BEST[ds]
        views, labels = load_dataset(ds)
        k = len(np.unique(labels))
        for seed in range(SEED0, SEED0 + N_SEED):
            if (ds, str(seed)) in seen:
                continue
            B = ag_glntd(views, k, m, beta, gamma, seed=seed,
                         big=len(labels) > 5000)
            acc, nmi, ari = evalB(B, labels, k, seed)
            _append(out, {"dataset": ds, "seed": seed, "m": m, "beta": beta,
                          "gamma": gamma, "ACC": round(acc, 4),
                          "NMI": round(nmi, 4), "ARI": round(ari, 4)})
            print(f"{ds} seed={seed}: ACC={acc:.4f} NMI={nmi:.4f}", flush=True)
    print(_summary(out))


def table7(out="table7_ablation.csv"):
    """Component ablation: full model, global term removed, orthogonality removed."""
    variants = [("full", True, True),
                ("w/o global", False, True),
                ("w/o orthogonality", True, False)]
    seen = _done(out, ["dataset", "variant", "seed"])
    for ds in CORE:
        m, beta, gamma = BEST[ds]
        views, labels = load_dataset(ds)
        k = len(np.unique(labels))
        for name, use_global, use_orth in variants:
            for seed in range(SEED0, SEED0 + N_SEED):
                if (ds, name, str(seed)) in seen:
                    continue
                B = ag_glntd(views, k, m, beta, gamma, seed=seed,
                             use_global=use_global, use_orth=use_orth,
                             big=len(labels) > 5000)
                acc, nmi, ari = evalB(B, labels, k, seed)
                _append(out, {"dataset": ds, "variant": name, "seed": seed,
                              "ACC": round(acc, 4), "NMI": round(nmi, 4),
                              "ARI": round(ari, 4)})
                print(f"{ds} {name} seed={seed}: ACC={acc:.4f}", flush=True)
    print(_summary(out, group=["dataset", "variant"]))


def _summary(path, group=("dataset",)):
    df = pd.read_csv(path)
    g = df.groupby(list(group))[["ACC", "NMI"]].agg(["mean", "std"]) * 100
    return g.round(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=int, choices=[4, 7], required=True)
    a = ap.parse_args()
    {4: table4, 7: table7}[a.table]()
