"""Markdown report of every measured result (out-of-time test set)."""
from __future__ import annotations

import pandas as pd

from .data import generate, out_of_time_split
from .evaluate import approval_tradeoff, decile_table, evaluate
from .explain import permutation_importance
from .features import xy
from .models import MODELS
from .monitor import by_quarter
from .scorecard import pd_to_score, score_bands


def build_report(seed: int = 11) -> str:
    df = generate(seed=seed)
    tr, va, te = out_of_time_split(df)
    Xt, yt = xy(te)
    rows, fitted = {}, {}
    for name, make in MODELS.items():
        m = make().fit(*xy(tr))
        rows[name] = {"val_auc": evaluate(xy(va)[1], m.predict_proba(xy(va)[0])[:, 1])["roc_auc"],
                      **evaluate(yt, m.predict_proba(Xt)[:, 1])}
        fitted[name] = m
    table = pd.DataFrame(rows).T
    best = table["val_auc"].idxmax()
    final = MODELS[best]().fit(*xy(pd.concat([tr, va])))
    p = final.predict_proba(Xt)[:, 1]
    final_metrics = evaluate(yt, p)

    L = [f"# Results (synthetic loans, seed {seed})", "",
         f"{len(df):,} loans issued 2022-2024, default rate {df['default'].mean():.1%}. Train: "
         f"{len(tr):,} loans to 2023-12; validation: {len(va):,} (2024 H1); test: {len(te):,} (2024 H2, "
         f"default rate {yt.mean():.1%}). Regenerate with `python -m creditrisk report --write`.", "",
         "## Models (trained on 2022-2023, scored on 2024 H2)", "",
         "| Model | Val AUC | Test AUC | Gini | KS | PR-AUC | Brier |", "|---|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        L.append(f"| {name} | {r.val_auc:.3f} | {r.roc_auc:.3f} | {r.gini:.3f} | {r.ks:.3f} | "
                 f"{r.pr_auc:.3f} | {r.brier:.4f} |")
    L += ["", f"Selected on validation AUC: **{best}**, refitted on train + validation: test AUC "
          f"{final_metrics['roc_auc']:.3f}, KS {final_metrics['ks']:.3f}, mean predicted PD "
          f"{final_metrics['mean_predicted']:.3f} vs observed {final_metrics['default_rate']:.3f}.", "",
          "## Risk deciles (selected model, test set)", "",
          "| Decile | Loans | Predicted PD | Observed default rate |", "|---|---|---|---|"]
    for b, r in decile_table(yt, p).iterrows():
        L.append(f"| {b} | {int(r.n)} | {r.predicted:.3f} | {r.observed:.3f} |")
    L += ["", "## Score bands (600 = 10:1 odds, 20 points to double)", "",
          "| Band | Loans | Share | Default rate |", "|---|---|---|---|"]
    for band, r in score_bands(pd_to_score(p), yt).iterrows():
        L.append(f"| {band} | {int(r.loans)} | {r.share:.1%} | {r.default_rate:.3f} |")
    L += ["", "## Approval trade-off", "",
          "| Approve lowest-risk | PD cut-off | Default rate of approved | Defaults avoided |", "|---|---|---|---|"]
    for r in approval_tradeoff(yt, p).itertuples():
        L.append(f"| {r.approve_rate:.0%} | {r.cutoff_pd:.3f} | {r.bad_rate_approved:.3f} | {r.defaults_avoided:.0%} |")
    imp = permutation_importance(final, Xt, yt, n_repeats=5)
    L += ["", "## Permutation importance (selected model, test set; SHAP not installed)", "",
          "| Input | AUC drop | sd |", "|---|---|---|"]
    for r in imp.head(10).itertuples():
        L.append(f"| {r.feature} | {r.auc_drop:.4f} | {r.sd:.4f} |")
    q = by_quarter(df, final.predict_proba(xy(df)[0])[:, 1])
    L += ["", "## Predicted vs observed default rate by issue quarter", "",
          "| Quarter | Loans | Predicted | Observed | Gap |", "|---|---|---|---|---|"]
    for quarter, r in q.iterrows():
        L.append(f"| {quarter} | {int(r.loans)} | {r.predicted:.3f} | {r.observed:.3f} | {r.gap:+.3f} |")
    return "\n".join(L) + "\n"
