#!/bin/bash
# hpc/nested_cv.sbatch - run by hpc/nested_cv.sh: step 3, the nested CV (scripts/03_nested_cv.py).
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?start it with hpc/nested_cv.sh}"
source hpc/env.sh
source "$VENV/bin/activate"
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # one thread per joblib process
echo "[$(date -u +%FT%TZ)] nested CV on the features in $SCEN_RUN -> run $RUN_NAME"
CFG_ARGS=""
if [[ -n "${CONFIG:-}" ]]; then CFG_ARGS="--config $CONFIG"; fi
# shellcheck disable=SC2086
python scripts/03_nested_cv.py --run-name "$RUN_NAME" --scenario-run "$SCEN_RUN" --n-jobs "$N_JOBS" \
    --tag "${TAG:-main}" $CFG_ARGS
echo "[$(date -u +%FT%TZ)] done"
