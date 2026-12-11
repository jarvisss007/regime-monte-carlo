"""
run_joint_scores.py -- joint VaR/ES scoring and nine-model confidence sets.

Reuses the walk-forward code of run_full_study_v2.py (seven models) and
run_hybrid_study.py (the two MS-GARCH variants) without modifying either.

Joint loss: FZ0 of Patton, Ziegel and Chen (2019), a member of the
Fissler-Ziegel class, for return y, VaR v < 0 and ES e < 0 at level a:

    L = -1{y <= v} (v - y) / (a e) + v / e + log(-e) - 1

Usage (from the repository root): python run_joint_scores.py --asset SP500
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import run_full_study_v2 as v2          # noqa: E402
import run_hybrid_study as hy           # noqa: E402
from evaluate import dm_test            # noqa: E402
from evaluate2 import model_confidence_set  # noqa: E402

LABELS = dict(v2.LABELS, msg_t="MS-GARCH-t", msg_n="MS-GARCH-N")
ALPHAS = [0.01, 0.025]


def fz0(y, var, es, a):
    hit = (y <= var).astype(float)
    return -hit * (var - y) / (a * es) + var / es + np.log(-es) - 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True, choices=["SP500", "NASDAQ", "WTI"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rv, dates = v2.load_assets()[args.asset]
    v2._init_norm_ppf()
    P = v2.walk_forward(rv)
    H = hy.walk(rv)
    for m in ["msg_t", "msg_n"]:
        P[m] = H[m]
        for a in ALPHAS:                      # hybrid script names ES "e10"
            P[m][f"es{int(a*1000)}"] = P[m][f"e{int(a*1000)}"]

    models = list(v2.MODELS) + ["msg_t", "msg_n"]
    oos = ~np.isnan(P["hmm_n"]["var"])
    for m in models:
        oos &= ~np.isnan(P[m]["var"])
    y = rv[oos]

    daily = {"date": dates[oos], "ret": y}
    for m in models:
        for k in ["var", "ls", "q10", "q25", "es10", "es25"]:
            daily[f"{m}_{k}"] = P[m][k][oos]
    pd.DataFrame(daily).to_csv(
        os.path.join(args.out, f"forecasts_{args.asset}.csv.gz"), index=False)

    r2 = y ** 2 + 1e-12
    losses = {
        "QLIKE": {m: np.log(np.maximum(P[m]["var"][oos], 1e-12))
                  + r2 / np.maximum(P[m]["var"][oos], 1e-12) for m in models},
        "neg_logscore": {m: -P[m]["ls"][oos] for m in models},
    }
    for a in ALPHAS:
        k = int(a * 1000)
        losses[f"FZ0_{a}"] = {
            m: fz0(y, P[m][f"q{k}"][oos], P[m][f"es{k}"][oos], a)
            for m in models}

    rows = []
    for name, L in losses.items():
        mcs = model_confidence_set({LABELS[m]: L[m] for m in models})
        for m in models:
            rows.append(dict(
                asset=args.asset, loss=name, model=LABELS[m],
                mean_loss=float(np.mean(L[m])),
                DM_t_vs_GARCHt=(dm_test(L[m], L["garch_t"])
                                if m != "garch_t" else np.nan),
                in_MCS=mcs[LABELS[m]][0], MCS_p=mcs[LABELS[m]][1]))
    pd.DataFrame(rows).to_csv(
        os.path.join(args.out, f"joint_{args.asset}.csv"), index=False)
    print(f"DONE {args.asset}: {int(oos.sum())} OOS days")


if __name__ == "__main__":
    main()
