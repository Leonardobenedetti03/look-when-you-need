"""Stage manifests: a completion marker plus a check that the config has not changed (steps 2 and 3).

When a stage has written all its outputs, it writes ``<run_dir>/_manifest/<stage>[.<part>].json`` last. The
file holds the effective config, the config keys that determine the output (``STAGE_KEYS``), the list of
outputs, the commit, the library versions, the command line and the seed. ``part`` tells shards
(``shard003of020``) and folds (``fold2``) apart.

Rules:
- a stage is skipped only if both the manifest and the outputs exist and the current config matches the
  manifest on the stage keys. If it differs we stop, so outputs of different configs never end up in the
  same run_dir;
- outputs without a manifest mean the run was interrupted, so the stage runs again;
- a downstream stage checks that the upstream stages are complete (all shards, all folds) and match the
  current config on their keys.
"""

from __future__ import annotations

import logging
import platform
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from src.cascade.utils.io import read_json, write_json

log = logging.getLogger(__name__)

MANIFEST_DIR = "_manifest"

# Config keys (dotted prefixes) that determine the output of each stage.
STAGE_KEYS: Dict[str, List[str]] = {
    "00_inventory": [
        "paths.scenario_csv",
        "paths.takes_json",
        "paths.takes_root",
        "paths.video_pattern",
        "paths.video_glob",
        "paths.traj_pattern",
        "paths.traj_dir",
        "data.traj_source",
        "data.window_s",
        "data.n_windows",
        "data.window_stride_s",
        "data.window_placement",
        "data.duration_source",
        "data.short_take",
        "alignment.mode",
        "alignment.video_start_key",
        "alignment.traj_start_key",
    ],
    "05_folds": ["paths.scenario_csv", "paths.split_sha256", "folds"],
    "10_frames": ["frames", "data.out_of_range"],
    "01_traj": [
        "paths.scenario_csv",
        "paths.split_sha256",
        "paths.pose_roots",
        "paths.video_pattern",
        "paths.video_glob",
        "paths.traj_dir",
        "data.traj_fps",
        "data.pose_src_fps",
        "data.pose_max_gap_frames",
    ],
    "20_camformer": [
        "seed",
        "camformer.seed",
        "data.traj_source",
        "data.traj_fps",
        "data.min_traj_coverage",
        "data.out_of_range",
        "alignment",
        "camformer",
        "paths.camformer_ckpt",
    ],
    "25_egovlp": [
        "egovlp.arch",
        "egovlp.frame_indices",
        "egovlp.norm_mean",
        "egovlp.norm_std",
        "egovlp.pretrained",
        "egovlp.zero_shot",
        "paths.egovlp_ckpt",
    ],
    "28_frame_baseline": ["frame_baseline", "paths.frame_baseline_ckpt"],
    "30_l1_heads": ["seed", "heads"],
    "35_fusion": ["fusion", "camformer.eval_source", "gate.bootstrap", "gate.bootstrap_seed"],
    "40_cost": [
        "cost",
        "camformer.arch",
        "camformer.context_s",
        "egovlp.arch",
        "data.window_s",
        "data.traj_fps",
        "frame_baseline",
    ],
    "45_cache": [
        "data.vertical_axis",
        "data.max_missing_frac",
        "data.window_s",
        "data.min_traj_coverage",
        "data.traj_fps",
        "camformer.eval_source",
        "fusion",
        "frame_baseline",
    ],
    "27_site": ["site_diag", "gate.bacc_min_takes"],
    "50_gate": ["gate", "fusion.mode"],
    "52_seeds": ["gate", "fusion.mode"],
}

# Stages of the first pipeline: a change of split or folds must invalidate everything that depends on it.
# Without these keys, is_done() would treat a downstream stage computed on the old folds as "already done" and skip it.
SPLIT_KEYS = ["paths.scenario_csv", "paths.split_sha256", "folds"]
SPLIT_DEPENDENT_STAGES = (
    "20_camformer",
    "28_frame_baseline",
    "30_l1_heads",
    "35_fusion",
    "45_cache",
    "50_gate",
    "27_site",
)
for _stage in SPLIT_DEPENDENT_STAGES:
    STAGE_KEYS[_stage] = STAGE_KEYS[_stage] + [k for k in SPLIT_KEYS if k not in STAGE_KEYS[_stage]]

# Same problem for the clip definition of the first pipeline: another window, duration or trajectory source
# must invalidate frames, features, predictions and caches. The inventory stage also takes the hash of the split
# (a changed CSV with the same name changes clips.csv).
STAGE_KEYS["00_inventory"].append("paths.split_sha256")
# Step 3 (folder 56_gate_v2): without these keys a run with a changed gate_v2 section would look "already
# complete". The path of the feature run is in the manifest's extra field.
STAGE_KEYS["56_gate_v2"] = ["gate_v2", "data.vertical_axis"]
STAGE_KEYS["41_cost_e2e"] = [
    "cost_e2e",
    "cost.device",
    "frames",
    "camformer.arch",
    "camformer.context_s",
    "egovlp.arch",
    "egovlp.frame_indices",
    "data.traj_fps",
]
CLIP_KEYS = list(STAGE_KEYS["00_inventory"])
CLIP_DEPENDENT_STAGES = (
    "10_frames",
    "20_camformer",
    "25_egovlp",
    "27_site",
    "28_frame_baseline",
    "30_l1_heads",
    "35_fusion",
    "41_cost_e2e",
    "45_cache",
    "50_gate",
)
for _stage in CLIP_DEPENDENT_STAGES:
    STAGE_KEYS[_stage] = STAGE_KEYS[_stage] + [k for k in CLIP_KEYS if k not in STAGE_KEYS[_stage]]


class ConfigMismatch(RuntimeError):
    """Existing outputs that were produced with a config different from the current one."""


def _get(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def config_subset(cfg_dict: dict, keys: Sequence[str]) -> Dict[str, object]:
    return {k: _get(cfg_dict, k) for k in keys}


def diff_subsets(old: dict, new: dict) -> List[str]:
    return [f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]


def manifest_path(run_dir: Path, stage: str, part: Optional[str] = None) -> Path:
    name = stage if part is None else f"{stage}.{part}"
    return run_dir / MANIFEST_DIR / f"{name}.json"


def library_versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "pyarrow", "sklearn", "lightgbm", "torch", "scipy", "av", "fvcore"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "?")
    return out


def write_manifest(
    run_dir: Path,
    stage: str,
    cfg_dict: dict,
    outputs: Iterable[Path],
    *,
    part: Optional[str] = None,
    commit: str = "unknown",
    extra: Optional[dict] = None,
) -> Path:
    keys = STAGE_KEYS.get(stage, [])
    outs = [str(p) for p in outputs]
    missing = [o for o in outs if not Path(o).exists()]
    if missing:
        raise RuntimeError(f"{stage}: manifest required but outputs are missing {missing[:3]}")
    info = {
        "stage": stage,
        "part": part,
        "commit": commit,
        "argv": sys.argv,
        "keys": config_subset(cfg_dict, keys),
        "config": cfg_dict,
        "outputs": outs,
        "versions": library_versions(),
        "seed": cfg_dict.get("seed"),
    }
    if extra:
        info.update(extra)
    p = manifest_path(run_dir, stage, part)
    write_json(p, info)
    return p


def read_manifest(run_dir: Path, stage: str, part: Optional[str] = None) -> Optional[dict]:
    p = manifest_path(run_dir, stage, part)
    return read_json(p) if p.exists() else None


def check_keys(stage: str, manifest: dict, cfg_dict: dict, *, ignore: Sequence[str] = ()) -> None:
    keys = [k for k in STAGE_KEYS.get(stage, []) if not any(k == i or k.startswith(i + ".") for i in ignore)]
    old = {k: v for k, v in manifest.get("keys", {}).items() if k in keys}
    new = config_subset(cfg_dict, keys)
    diff = diff_subsets(old, new)
    if diff:
        raise ConfigMismatch(
            f"stage {stage} (part {manifest.get('part')}) was run with a different config: "
            + "; ".join(diff[:6])
            + ". Use the same config, a different --run-name, or redo the stage with --overwrite."
        )


def is_done(run_dir: Path, stage: str, cfg_dict: dict, outputs: Iterable[Path], *, part: Optional[str] = None) -> bool:
    """True if the stage (or the part) is complete and matches the current config."""
    m = read_manifest(run_dir, stage, part)
    outs = list(outputs)
    if m is None:
        if outs and any(Path(o).exists() for o in outs):
            log.warning(
                "%s%s: outputs present but no manifest (interrupted run?): redoing them",
                stage,
                f" [{part}]" if part else "",
            )
        return False
    if not all(Path(o).exists() for o in outs):
        return False
    check_keys(stage, m, cfg_dict)
    return True


_SHARD = re.compile(r"\.shard(\d{3})of(\d{3})\.json$")


def require_stage(
    run_dir: Path,
    stage: str,
    cfg_dict: dict,
    *,
    parts: Optional[Sequence[str]] = None,
    sharded: bool = False,
    ignore: Sequence[str] = (),
) -> List[dict]:
    """Check that an upstream stage is complete and consistent, and return its manifests.

    ``parts``: the expected parts (e.g. the folds). ``sharded``: all the parts ``shardXXXofNNN`` with the same
    NNN must be present.
    """
    mdir = run_dir / MANIFEST_DIR
    if sharded:
        found = sorted(mdir.glob(f"{stage}.shard*of*.json")) if mdir.exists() else []
        single = manifest_path(run_dir, stage)
        if not found and single.exists():
            ms = [read_json(single)]
        else:
            if not found:
                raise FileNotFoundError(f"stage {stage} not run (no manifest in {mdir})")
            nums = {}
            for f in found:
                g = _SHARD.search(f.name)
                nums.setdefault(int(g.group(2)), set()).add(int(g.group(1)))
            if len(nums) > 1:
                raise RuntimeError(
                    f"stage {stage}: manifests with different shard counts {sorted(nums)}: "
                    "clean _manifest/ or redo the stage with a single --num-shards"
                )
            ((n, ids),) = nums.items()
            missing = sorted(set(range(n)) - ids)
            if missing:
                raise RuntimeError(f"stage {stage}: shards {missing} missing out of {n} (failed jobs?)")
            ms = [read_json(f) for f in found]
    elif parts is not None:
        ms = []
        for p in parts:
            m = read_manifest(run_dir, stage, p)
            if m is None:
                raise FileNotFoundError(f"stage {stage}: part {p} not completed (manifest missing)")
            ms.append(m)
    else:
        m = read_manifest(run_dir, stage)
        if m is None:
            raise FileNotFoundError(f"stage {stage} not completed (missing {manifest_path(run_dir, stage)})")
        ms = [m]
    for m in ms:
        check_keys(stage, m, cfg_dict, ignore=ignore)
    return ms


def build_run_manifest(run_dir: Path) -> dict:
    """Summary of the run from the manifests of all stages: for each stage and part, the commit, the command,
    the seed, the library versions, the config keys and the outputs. It goes to ``<run_dir>/run_manifest.json``
    (first pipeline, not used in the report)."""
    mdir = Path(run_dir) / MANIFEST_DIR
    stages: Dict[str, dict] = {}
    commits, versions = set(), {}
    for f in sorted(mdir.glob("*.json")) if mdir.exists() else []:
        m = read_json(f)
        commits.add(m.get("commit"))
        versions = m.get("versions", versions)
        stages.setdefault(m["stage"], {})[m.get("part") or "-"] = {
            "commit": m.get("commit"),
            "argv": m.get("argv"),
            "seed": m.get("seed"),
            "keys": m.get("keys"),
            "outputs": m.get("outputs"),
            "versions": m.get("versions"),
        }
    return {
        "run_dir": str(run_dir),
        "commits": sorted(c for c in commits if c),
        "stages": stages,
        "latest_versions": versions,
        "mixed_commits": len({c for c in commits if c}) > 1,
    }


def write_run_manifest(run_dir: Path) -> Path:
    p = Path(run_dir) / "run_manifest.json"
    write_json(p, build_run_manifest(run_dir))
    return p


if __name__ == "__main__":  # python -m src.cascade.utils.manifest <run_dir>
    print(write_run_manifest(Path(sys.argv[1])))
