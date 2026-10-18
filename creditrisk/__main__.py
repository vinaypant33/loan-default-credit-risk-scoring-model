"""Command line: python -m creditrisk {generate,train,explain,monitor,score,serve,report} ..."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd


def _load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["issue_date"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="creditrisk", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write synthetic loan applications")
    g.add_argument("--n", type=int, default=20000)
    g.add_argument("--seed", type=int, default=11)
    g.add_argument("--out", default="out/loans.csv")

    t = sub.add_parser("train", help="fit every model, compare on the out-of-time test set, save the best")
    t.add_argument("--data", default="out/loans.csv")
    t.add_argument("--out", default="out/model.pkl")

    e = sub.add_parser("explain", help="permutation importance of the saved model on the test set")
    e.add_argument("--data", default="out/loans.csv")
    e.add_argument("--model", default="out/model.pkl")
    e.add_argument("--repeats", type=int, default=5)

    mo = sub.add_parser("monitor", help="input drift (PSI) and predicted vs observed default by quarter")
    mo.add_argument("--data", default="out/loans.csv")
    mo.add_argument("--model", default="out/model.pkl")

    sc = sub.add_parser("score", help="score applications from a JSON file (or the built-in example)")
    sc.add_argument("file", nargs="?", default=None)
    sc.add_argument("--model", default="out/model.pkl")
    sc.add_argument("--cutoff", type=float, default=0.15, help="refer applications with PD at or above this")

    sv = sub.add_parser("serve", help="run the scoring API")
    sv.add_argument("--model", default="out/model.pkl")
    sv.add_argument("--cutoff", type=float, default=0.15)
    sv.add_argument("--port", type=int, default=5000)

    rp = sub.add_parser("report", help="all results as markdown")
    rp.add_argument("--write", action="store_true", help="write docs/results.md")

    args = p.parse_args(argv)
    pd.set_option("display.width", 120)
    from .data import generate, out_of_time_split
    from .features import xy

    if args.command == "generate":
        df = generate(n=args.n, seed=args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df)} loans (default rate {df['default'].mean():.3f}) to {args.out}")

    elif args.command == "train":
        from .evaluate import evaluate
        from .models import MODELS

        tr, va, te = out_of_time_split(_load(args.data))
        print(f"train {len(tr)} (to {tr['issue_date'].max().date()}), val {len(va)}, test {len(te)}")
        results, fitted = {}, {}
        for name, make in MODELS.items():
            model = make().fit(*xy(tr))
            Xv, yv = xy(va)
            Xt, yt = xy(te)
            results[name] = {"val_auc": evaluate(yv, model.predict_proba(Xv)[:, 1])["roc_auc"],
                             **evaluate(yt, model.predict_proba(Xt)[:, 1])}
            fitted[name] = model
        table = pd.DataFrame(results).T
        print(table[["val_auc", "roc_auc", "gini", "ks", "pr_auc", "brier", "mean_predicted",
                     "default_rate"]].round(3).to_string())
        best = table["val_auc"].idxmax()  # chosen on validation, never on test
        # the chosen model is refitted on train + validation so the saved model
        # has seen the most recent six months of loans
        X_all, y_all = xy(pd.concat([tr, va]))
        final = MODELS[best]().fit(X_all, y_all)
        Xt, yt = xy(te)
        refit = evaluate(yt, final.predict_proba(Xt)[:, 1])
        print(f"{best} refitted on train+val: test AUC {refit['roc_auc']:.3f}, "
              f"mean predicted {refit['mean_predicted']:.3f} vs observed {refit['default_rate']:.3f}")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "wb") as f:
            from .scorecard import reference_point

            # reason codes always come from the (exactly decomposable) logistic model
            reasons_model = MODELS["logistic"]().fit(X_all, y_all)
            pickle.dump({"name": best, "model": final, "trained_to": str(va["issue_date"].max().date()),
                         "reasons_model": reasons_model,
                         "reasons_reference": reference_point(reasons_model, X_all)}, f)
        print(f"saved {best} (best validation AUC) to {args.out}")

    elif args.command == "explain":
        from .explain import permutation_importance

        with open(args.model, "rb") as f:
            saved = pickle.load(f)
        _, _, te = out_of_time_split(_load(args.data))
        X, y = xy(te)
        imp = permutation_importance(saved["model"], X, y, n_repeats=args.repeats)
        print(f"permutation importance for {saved['name']} (ROC-AUC drop on the test set)")
        print(imp.round(4).to_string(index=False))

    elif args.command == "monitor":
        from .features import NUMERIC
        from .monitor import by_quarter, feature_psi, psi

        with open(args.model, "rb") as f:
            model = pickle.load(f)["model"]
        df = _load(args.data)
        tr, _, te = out_of_time_split(df)
        Xr, _ = xy(tr)
        Xt, _ = xy(te)
        score_psi = psi(model.predict_proba(Xr)[:, 1], model.predict_proba(Xt)[:, 1])
        print(f"score PSI, train window vs test window: {score_psi:.4f}")
        print(feature_psi(Xr, Xt, NUMERIC).head(8).round(4).to_string(index=False))
        print("\npredicted vs observed default rate by issue quarter:")
        print(by_quarter(df, model.predict_proba(xy(df)[0])[:, 1]).round(3).to_string())

    elif args.command in ("score", "serve"):
        from .service import Scorer, create_app, example_application

        with open(args.model, "rb") as f:
            scorer = Scorer(pickle.load(f), cutoff_pd=args.cutoff)
        if args.command == "serve":
            create_app(scorer).run(port=args.port)
        else:
            apps = json.loads(Path(args.file).read_text()) if args.file else [example_application()]
            apps = apps if isinstance(apps, list) else [apps]
            bad = {i: e for i, a in enumerate(apps) if (e := Scorer.validate(a))}
            if bad:
                print(json.dumps({"invalid": bad}, indent=2))
                return 2
            print(json.dumps(scorer.score(apps), indent=2))

    elif args.command == "report":
        from .report import build_report

        md = build_report()
        if args.write:
            out = Path(__file__).resolve().parent.parent / "docs" / "results.md"
            out.parent.mkdir(exist_ok=True)
            out.write_text(md, encoding="utf-8")
            print(f"wrote {out}")
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
