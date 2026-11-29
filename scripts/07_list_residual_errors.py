"""List the takes the cascade still gets wrong, and what the gate did with CamFormer's errors.

This is the qualitative side of Section 5.2 of the report. We look at the summary point (threshold gate, cost rule,
beta = 0.05) on the takes not used to pre-train CamFormer. In each repeat of the nested cross-validation a take is
wrong if it stays on CamFormer and CamFormer is wrong, or if it goes to EgoVLP and EgoVLP is wrong.

It only reads results/nested_cv/report_n38_cal/takes.csv.gz and, for labels and sessions, the predictions of the
feature run in results/features/official_v2/heads/camformer/. It writes to results/report/:
    residual_errors.csv    one row per take and repeat that the cascade gets wrong
    residual_errors.md     the same rows, plus CamFormer's errors class by class: sent to EgoVLP or left
Nothing is rerun.

Run it from the repository root:
    python scripts/07_list_residual_errors.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

RUN = Path("results/nested_cv/report_n38_cal")
PRED = Path("results/features/official_v2/heads/camformer")
OUT = Path("results/report")
BETA = 0.05  # the summary point of the cost rule
CLASSES = ["Basketball", "Dance", "Soccer", "Cooking", "Health", "Bike repair"]  # order of the heads' outputs
ORDER = ["Dance", "Basketball", "Soccer", "Cooking", "Health", "Bike repair"]  # physical, then procedural


def primary_takes(root: Path) -> pd.DataFrame:
    """One row per take and repeat of the primary subset, with the decision of the cascade at beta = 0.05."""
    takes = pd.read_csv(root / RUN / "takes.csv.gz")
    pred = pd.concat(
        [pd.read_csv(root / PRED / "predictions.csv"), pd.read_csv(root / PRED / "sealed/predictions.csv")]
    )
    info = pred.drop_duplicates("take_name").set_index("take_name")[["session", "label", "camformer_pretrain"]]
    t = takes.join(info, on="take_name")
    t = t[t.camformer_pretrain != "train"].copy()
    t["y"] = t.label.map({c: i for i, c in enumerate(CLASSES)})
    t["sent_to_egovlp"] = t.rup__thr_maxprob >= BETA  # the cost rule, on the conservative risk
    t["camformer_right"] = t.pred0 == t.y
    t["egovlp_right"] = t.pred1 == t.y
    t["cascade_right"] = np.where(t.sent_to_egovlp, t.egovlp_right, t.camformer_right)
    return t


def residual_errors(t: pd.DataFrame) -> pd.DataFrame:
    wrong = t[~t.cascade_right].sort_values(["take_name", "repeat"])
    return pd.DataFrame(
        {
            "take_name": wrong.take_name,
            "session": wrong.session,
            "label": wrong.label,
            "repeat": wrong.repeat,
            "outer_fold": wrong.fold,
            "sent_to_egovlp": wrong.sent_to_egovlp,
            "camformer_pred": [CLASSES[int(i)] for i in wrong.pred0],
            "camformer_p_max": wrong.p_max,
            "risk": wrong.rhat__thr_maxprob,
            "conservative_risk": wrong.rup__thr_maxprob,
            "egovlp_pred": [CLASSES[int(i)] for i in wrong.pred1],
        }
    ).reset_index(drop=True)


def camformer_errors_by_class(t: pd.DataFrame) -> pd.DataFrame:
    """CamFormer's errors per repeat, split into those the gate sent to EgoVLP and those it kept."""
    n_repeats = t.repeat.nunique()
    rows = []
    for c in ORDER + ["All"]:
        g = t if c == "All" else t[t.label == c]
        err = ~g.camformer_right
        rows.append(
            {
                "class": c,
                "camformer_errors": err.sum() / n_repeats,
                "sent_to_egovlp": (err & g.sent_to_egovlp).sum() / n_repeats,
                "left_on_camformer": (err & ~g.sent_to_egovlp).sum() / n_repeats,
            }
        )
    return pd.DataFrame(rows)


def markdown(res: pd.DataFrame, by_class: pd.DataFrame) -> str:
    out = [
        "# Errors left by the cascade",
        "",
        "Made by `scripts/07_list_residual_errors.py` from `results/nested_cv/report_n38_cal/`. Takes not used to "
        f"pre-train CamFormer (n = 337), threshold gate with the cost rule at β = {BETA}, all three repeats.",
        "",
        "## CamFormer's errors, class by class (per repeat)",
        "",
        "| Class | CamFormer errors | Sent to EgoVLP | Left on CamFormer |",
        "|---|---|---|---|",
    ]
    for r in by_class.itertuples():
        out.append(f"| {r._1} | {r.camformer_errors:.1f} | {r.sent_to_egovlp:.1f} | {r.left_on_camformer:.1f} |")
    out += [
        "",
        "## Takes the cascade gets wrong",
        "",
        "| Take | Label | Repeat | Sent to EgoVLP | CamFormer says | p_max | Risk | Conservative risk |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res.itertuples():
        out.append(
            f"| `{r.take_name}` | {r.label} | {r.repeat} | {'yes' if r.sent_to_egovlp else 'no'} | "
            f"{r.camformer_pred} | {r.camformer_p_max:.3f} | {r.risk:.3f} | {r.conservative_risk:.3f} |"
        )
    if len(res) and not res.sent_to_egovlp.any():
        out += [
            "",
            f"None of them goes to EgoVLP: CamFormer is confident and wrong, so their conservative risk stays below "
            f"β = {BETA}. Section 5.2 of the report argues that no gate reading only CamFormer's output can tell such "
            "errors apart from confident correct predictions.",
        ]
    return "\n".join(out) + "\n"


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out", type=Path, default=None, help="output folder (default: results/report/)")
    args = p.parse_args(argv)
    root = args.repo_root
    out = args.out or root / OUT
    out.mkdir(parents=True, exist_ok=True)

    t = primary_takes(root)
    res, by_class = residual_errors(t), camformer_errors_by_class(t)
    res.to_csv(out / "residual_errors.csv", index=False, float_format="%.6f")
    (out / "residual_errors.md").write_text(markdown(res, by_class), encoding="utf-8")
    print(f"{len(res)} wrong take-repeat pairs written to {out}")


if __name__ == "__main__":
    main()
