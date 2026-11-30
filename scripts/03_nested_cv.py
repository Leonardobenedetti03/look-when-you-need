"""Step 3 of the README: nested cross-validation of the cascade, by session, on all the takes (CPU, about an hour).

What it does:
    It redoes the evaluation of the cascade with a protocol that depends neither on the official split nor on
    the test half we had already opened (decision log, N34). All the takes of the 6 classes are split into folds
    by session. For each outer fold, the linear heads of CamFormer and EgoVLP are retrained on the other folds,
    the gate is trained on out-of-sample CamFormer predictions (inner CV), the calibrator and the thresholds are
    fitted by cross-fitting, and everything is applied, frozen, to the outer fold. We repeat this for
    ``gate_v2.repeats`` partitions and average the decisions per take.

    The gate only sees CamFormer's output and the trajectory. Labels and EgoVLP are used as targets and to
    count errors. This is not a blind evaluation: the official val and test had already been analysed (decision
    log, N33 and N34). The method and its values were fixed in the decision log (N37) before the first run.

Input:
    --scenario-run DIR: a run of step 1 with index/takes.csv, features/{camformer,egovlp}.npz,
    configs/heads.json and traj/<take>.npz (for motion; without it, group C = NaN, imputed)

Output (<run_dir>/56_gate_v2/<tag>/; the folder keeps the stage number of our first pipeline):
    takes.csv.gz (out-of-sample score, risk and predictions per repeat and take), thresholds.csv, heads.csv,
    importance.csv, outer_folds.csv, metrics.csv, models.csv, curves.csv, auc.csv, comparisons.csv,
    calibration.csv, procedural.csv, cost_sensitivity.csv, cost_vs_egovlp.csv, summary.json, config.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cascade.data.gate_inputs import check_subsets, load_scenario_run  # noqa: E402
from src.cascade.evaluation.metrics import evaluate, primary_result  # noqa: E402
from src.cascade.evaluation.nested_cv import run_all  # noqa: E402
from src.cascade.models.gates import check_scorers  # noqa: E402
from src.cascade.utils.cli import open_stage, stage_parser  # noqa: E402
from src.cascade.utils.config import dump_config  # noqa: E402
from src.cascade.utils.io import write_json  # noqa: E402

STAGE = "56_gate_v2"
TABLES = (
    "metrics",
    "models",
    "curves",
    "auc",
    "comparisons",
    "calibration",
    "procedural",
    "cost_sensitivity",
    "cost_vs_egovlp",
)
RAW = ("thresholds", "heads", "importance", "outer_folds")


def check_config(g) -> None:
    if g.primary_scorer not in g.scorers:
        raise ValueError(f"gate_v2.primary_scorer {g.primary_scorer!r} is not in gate_v2.scorers")
    rules = {
        "cost": g.betas,
        "cost_hat": g.betas,
        "risk": g.alphas,
        "acc_target": g.max_error_rates,
        "budget": g.budgets,
    }
    if g.primary_rule not in rules or not any(abs(v - g.primary_param) < 1e-12 for v in rules[g.primary_rule]):
        raise ValueError(f"primary point {g.primary_rule}={g.primary_param} is not in the pre-registered grid")
    for a, b in g.comparisons:
        if a not in g.scorers or b not in g.scorers:
            raise ValueError(f"comparison [{a}, {b}] uses a scorer not listed in gate_v2.scorers")
    if g.calibration_population not in ("all", "pretrain_unseen"):
        raise ValueError(f"unknown gate_v2.calibration_population: {g.calibration_population!r}")
    if g.reliability_folds < 2:
        raise ValueError("gate_v2.reliability_folds must be at least 2")
    if min(g.outer_folds, g.inner_folds, g.gate_folds) < 2:
        raise ValueError("each level of the nested CV needs at least 2 folds")


def main(argv: Optional[List[str]] = None) -> None:
    p = stage_parser(__doc__)
    p.add_argument("--scenario-run", type=Path, required=True, help="run_dir of the feature run (step 1)")
    p.add_argument("--tag", type=str, default="main", help="output subfolder")
    p.add_argument("--n-jobs", type=int, default=1, help="outer folds in parallel (joblib)")
    p.add_argument("--no-motion", action="store_true", help="do not read the trajectories (group C = NaN)")
    args = p.parse_args(argv)
    ctx = open_stage(args, STAGE, make_stage_dir=False)
    g = ctx.cfg.gate_v2
    check_config(g)
    out_dir = ctx.run_dir / STAGE / args.tag
    outs = [out_dir / f"{k}.csv" for k in TABLES + RAW] + [
        out_dir / n for n in ("takes.csv.gz", "summary.json", "config.yaml")
    ]
    if ctx.done(outs, part=args.tag):
        return
    labels = ctx.labels
    check_scorers(list(g.scorers), g, labels.procedural_mask)
    scen = args.scenario_run.expanduser().resolve()
    data = load_scenario_run(
        scen, list(labels.names), labels.procedural_mask, int(ctx.cfg.data.vertical_axis), motion=not args.no_motion
    )
    check_subsets(data.takes, list(g.subsets), g.primary_subset)
    ctx.log.warning(
        "nested CV on %d takes and %d sessions, including the official val and test (already evaluated in N34): "
        "analysis declared in N37, not a blind evaluation",
        len(data),
        data.takes.session.nunique(),
    )
    res = run_all(data, g, n_jobs=args.n_jobs)
    tables = evaluate(data, res, g)
    out_dir.mkdir(parents=True, exist_ok=True)
    res["takes"].to_csv(out_dir / "takes.csv.gz", index=False)
    for k in RAW:
        res[k].to_csv(out_dir / f"{k}.csv", index=False)
    for k in TABLES:
        tables[k].to_csv(out_dir / f"{k}.csv", index=False)
    summary = primary_result(tables, g)
    summary.update(
        {"counts": data.counts, "n_windows": data.n_windows, "scenario_run": str(scen), "repeats": list(g.repeats)}
    )
    if summary["l1_always_correct"] is False:
        ctx.log.warning("EgoVLP is wrong on some takes: the target e = 1 − c0 is no longer the expected benefit")
    write_json(out_dir / "summary.json", summary)
    dump_config(ctx.cfg, out_dir / "config.yaml")
    ctx.finish(outs, part=args.tag, extra={"scenario_run": str(scen)})
    pr = summary["primary"]
    ctx.log.info(
        "primary result (%s, %s, %s=%s): acc %.4f [%.4f, %.4f], share sent to EgoVLP %.4f [%.4f, %.4f]",
        pr["subset"],
        pr["scorer"],
        pr["rule"],
        pr["param"],
        pr.get("acc", float("nan")),
        pr.get("acc_ci_low", float("nan")),
        pr.get("acc_ci_high", float("nan")),
        pr.get("rho", float("nan")),
        pr.get("rho_ci_low", float("nan")),
        pr.get("rho_ci_high", float("nan")),
    )
    cp = summary.get("cost_vs_egovlp_primary", {})
    if cp and not cp.get("missing"):
        ctx.log.info(
            "cost at the main β: %.1f GMACs per take against %.1f for EgoVLP alone (%.1f%%, %.1f times less)",
            cp["gmacs_per_take_cascade"],
            cp["gmacs_per_take_egovlp_only"],
            100 * cp["cost_frac_of_egovlp_only"],
            cp["speedup"],
        )
    ctx.log.info("output in %s", out_dir)


if __name__ == "__main__":
    main()
