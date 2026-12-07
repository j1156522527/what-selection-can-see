#!/usr/bin/env bash
# ==============================================================================
# Targeted Rebuttal Re-runs for Artificial Life Resubmission (ARTL-2026-0366)
# ==============================================================================
# Requires a CUDA GPU (do not run full queues on CPU). Verified against baseline
# f3_popart_l4/progress.json, s1/s3 25y ES logs, and experiments/why_no_give.py.
#
# Measured Wall-Clock Estimates (from actual logged GPU timings):
#   Job 1 (Colab Pro L4): --civilisation PPO, 3 lineages (s0,s1,s4)
#     - Train 40M: ~17-20 min/seed (~54 min total)
#     - Evals (why_hungry + why_no_give --repeats 5 + --evaluate): ~28 min/seed
#     - Job 1 total on 1x L4:                                     ~ 2.2 - 2.4 h
#   Job 2 (Colab Pro L4): --entropy 0 PPO, 3 lineages (s0,s1,s4)
#     - Job 2 total on 1x L4:                                     ~ 2.2 - 2.4 h
#     (Run Job 1 + Job 2 on 2 Colab L4 tabs in parallel -> ~2.3 h wall clock;
#      or serially on 1 Colab L4 -> ~4.5 h.)
#   Job 3 (Kaggle T4 x2): 25y ES +40 gens (Gen 40 -> 80) on s1 & s3
#     - ~58-63 s/gen on T4 -> 40 gens = ~41 min + evals ~40 min = ~1.4 h/seed
#     - Parallel on Kaggle T4 x2 (s1 on GPU0, s3 on GPU1):        ~ 1.5 h wall
#   Job 4 (Local RTX 4080 Laptop 12GB): Isolated homogeneous 250y 3-arm evals
#     - 3 separate arm sweeps x 400 worlds (--repeats 5) per checkpoint
#     - ~35-40 min/ckpt on RTX 4080 -> 10 ckpts (A0..A4 + ES s0..s4): ~ 6.0 h
#       (Run REPEATS=5 A0..A4 only -> ~3.0 h; quick REPEATS=2 check -> ~2.4 h)
#   ---------------------------------------------------------------------------
#   WHOLE-BATCH SERIAL TOTAL (if all 4 run on a single GPU):      ~ 13.0 - 13.8 h
#   RECOMMENDED PARALLEL DISPATCH:
#     * Colab Pro L4 : job1 & job2 (see experiments/queues/kaggle_rebuttal_ppo_civ_ent0.json)
#     * Kaggle T4 x2 : job3        (see experiments/queues/kaggle_rebuttal_25y_g80.json)
#     * Local GPU    : bash scripts/rebuttal_reruns.sh job4
# ==============================================================================
set -euo pipefail

PYTHON="${PYTHON:-python3}"
STAGE="${1:-all}"
REPEATS="${REPEATS:-5}"
mkdir -p results/era_diag

# ------------------------------------------------------------------------------
# JOB 1: Matched PPO + scale-only PopArt + --civilisation (s0, s1, s4)
# Baseline cmd (results/colab/f3_popart_l4/progress.json):
#   experiments/era_diagnose.py 40e6 --trained-only --instinct --direct --cue \
#     --two-weights --gamma 0.9999 --popart \
#     --start-from t4_instinct_s{s}_direct_y100 --seed {s} --out ...
# Single ablated flag added: --civilisation
# Resolves % TODO[RERUN: civilisation_ppo] (Major Issue #1)
# ------------------------------------------------------------------------------
run_job1() {
  echo "=== JOB 1: Matched PPO + scale-only PopArt + --civilisation (s0, s1, s4) ==="
  for s in 0 1 4; do
    OUT="t4_instinct_s${s}_ppo_two_g9999_popart_civ"
    "$PYTHON" -u experiments/era_diagnose.py 40e6 \
      --trained-only --instinct --direct --cue --two-weights \
      --gamma 0.9999 --popart --civilisation \
      --start-from "t4_instinct_s${s}_direct_y100" \
      --seed "${s}" --out "${OUT}" \
      2>&1 | tee "results/era_diag/${OUT}_train.log"

    "$PYTHON" -u experiments/why_hungry.py --instinct "${OUT}" \
      2>&1 | tee "results/era_diag/age_${OUT}.log"

    "$PYTHON" -u experiments/why_no_give.py "${OUT}" \
      --steps 4000 --repeats "${REPEATS}" --lifespan 30 \
      2>&1 | tee "results/era_diag/why_no_give_${OUT}.log"

    "$PYTHON" -u experiments/era_diagnose.py 0 --instinct \
      --evaluate "results/era_diag/${OUT}.pt" \
      2>&1 | tee "results/era_diag/${OUT}_eval.log"
  done
}

# ------------------------------------------------------------------------------
# JOB 2: Matched PPO + scale-only PopArt + --entropy 0 (s0, s1, s4)
# Single ablated flag added vs. f3_popart_l4 baseline: --entropy 0
# Resolves % TODO[RERUN: entropy_zero] (Major Issue #3)
# ------------------------------------------------------------------------------
run_job2() {
  echo "=== JOB 2: Matched PPO + scale-only PopArt + --entropy 0 (s0, s1, s4) ==="
  for s in 0 1 4; do
    OUT="t4_instinct_s${s}_ppo_two_g9999_popart_ent0"
    "$PYTHON" -u experiments/era_diagnose.py 40e6 \
      --trained-only --instinct --direct --cue --two-weights \
      --gamma 0.9999 --popart --entropy 0 \
      --start-from "t4_instinct_s${s}_direct_y100" \
      --seed "${s}" --out "${OUT}" \
      2>&1 | tee "results/era_diag/${OUT}_train.log"

    "$PYTHON" -u experiments/why_hungry.py --instinct "${OUT}" \
      2>&1 | tee "results/era_diag/age_${OUT}.log"

    "$PYTHON" -u experiments/why_no_give.py "${OUT}" \
      --steps 4000 --repeats "${REPEATS}" --lifespan 30 \
      2>&1 | tee "results/era_diag/why_no_give_${OUT}.log"

    "$PYTHON" -u experiments/era_diagnose.py 0 --instinct \
      --evaluate "results/era_diag/${OUT}.pt" \
      2>&1 | tee "results/era_diag/${OUT}_eval.log"
  done
}

# ------------------------------------------------------------------------------
# JOB 3: 25-year ES +40 additional generations (Gen 40 -> 80) on s1 and s3
# Resolves % TODO[RERUN: es_25y_80g] (Major Issue #5)
#   * s3: EXACT resume (policy + theta + Adam state) from saved Gen-40 archive
#         results/era_diag/t4_instinct_s3_two_y25_state.pt (--generations 80 -> Gens 41..80)
#   * s1: No Gen-40 _state.pt optimizer archive exists in results/kaggle/two_weights/
#         (only weights t4_instinct_s1_two_y25.pt: w_cue=+0.4655, b_16=-1.0256).
#         Warm-starts DIRECTLY from Gen-40 weights for 40 additional generations
#         with --seed 101 (preventing replay of Gens 0..39 noise draws) and fresh Adam.
# ------------------------------------------------------------------------------
run_job3() {
  echo "=== JOB 3: 25y ES +40 gens from Gen-40 checkpoints (s1 and s3) ==="
  S1_G40="results/era_diag/t4_instinct_s1_two_y25.pt"
  if [[ ! -f "$S1_G40" ]]; then
    S1_G40="results/kaggle/two_weights/results/era_diag/t4_instinct_s1_two_y25.pt"
  fi

  # Lineage 1: 40 additional generations directly from Gen-40 policy weights (fresh Adam)
  "$PYTHON" -u experiments/era_evolve.py \
    --generations 40 --years 25 --sigma 0.5 --lr 0.1 \
    --direct --cue \
    --evolve "direct_head.weight[16][-1],direct_head.bias[16]" \
    --weight-decay 0 --chunk 16 --seed 101 \
    --start-from "${S1_G40}" \
    --out "t4_instinct_s1_two_y25_g80" \
    2>&1 | tee "results/era_diag/t4_instinct_s1_two_y25_g80.log"

  "$PYTHON" -u experiments/why_hungry.py --instinct "t4_instinct_s1_two_y25_g80" \
    2>&1 | tee "results/era_diag/age_t4_instinct_s1_two_y25_g80.log"

  "$PYTHON" -u experiments/why_no_give.py "t4_instinct_s1_two_y25_g80" \
    --steps 4000 --repeats "${REPEATS}" --lifespan 30 \
    2>&1 | tee "results/era_diag/why_no_give_t4_instinct_s1_two_y25_g80.log"

  "$PYTHON" -u experiments/era_diagnose.py 0 --instinct \
    --evaluate "results/era_diag/t4_instinct_s1_two_y25_g80.pt" \
    2>&1 | tee "results/era_diag/t4_instinct_s1_two_y25_g80_eval.log"

  # Lineage 3: exact resume Gen 41 -> Gen 80 from saved Gen-40 optimizer archive
  "$PYTHON" -u experiments/era_evolve.py \
    --generations 80 --years 25 --sigma 0.5 --lr 0.1 \
    --direct --cue \
    --evolve "direct_head.weight[16][-1],direct_head.bias[16]" \
    --weight-decay 0 --chunk 16 --seed 3 \
    --resume "results/era_diag/t4_instinct_s3_two_y25_state.pt" \
    --out "t4_instinct_s3_two_y25_g80" \
    2>&1 | tee "results/era_diag/t4_instinct_s3_two_y25_g80.log"

  "$PYTHON" -u experiments/why_hungry.py --instinct "t4_instinct_s3_two_y25_g80" \
    2>&1 | tee "results/era_diag/age_t4_instinct_s3_two_y25_g80.log"

  "$PYTHON" -u experiments/why_no_give.py "t4_instinct_s3_two_y25_g80" \
    --steps 4000 --repeats "${REPEATS}" --lifespan 30 \
    2>&1 | tee "results/era_diag/why_no_give_t4_instinct_s3_two_y25_g80.log"

  "$PYTHON" -u experiments/era_diagnose.py 0 --instinct \
    --evaluate "results/era_diag/t4_instinct_s3_two_y25_g80.pt" \
    2>&1 | tee "results/era_diag/t4_instinct_s3_two_y25_g80_eval.log"
}

# ------------------------------------------------------------------------------
# JOB 4: Isolated homogeneous-world 250-year 3-arm causal evaluations (SUTVA)
# Exact parity with experiments/why_no_give.py (all 20 maps.MAPS, copies=4,
# repeats=5 -> 400 worlds/arm, seeds 7..11, steps=4000, lifespan=30, restart=True).
# Resolves % TODO[RERUN: homogeneous_3arm] (Major Issue #8)
# ------------------------------------------------------------------------------
run_job4() {
  echo "=== JOB 4: Isolated homogeneous-world 250y 3-arm evals (A0..A4 & 100y ES) ==="
  for s in 0 1 2 3 4; do
    "$PYTHON" -u experiments/eval_homogeneous_3arm.py \
      "results/era_diag/t4_instinct_s${s}_direct_y100.pt" \
      --steps 4000 --repeats "${REPEATS}" --copies 4 --lifespan 30 \
      --out "results/era_diag/homog_3arm_A${s}.json"
  done
  for s in 0 1 2 3 4; do
    ES_CK="results/era_diag/t4_instinct_s${s}_two_y100.pt"
    if [[ ! -f "$ES_CK" && "$s" -eq 0 ]]; then
      ES_CK="results/kaggle/two_replicate/results/era_diag/t4_instinct_s0_two_y100.pt"
    elif [[ ! -f "$ES_CK" && "$s" -eq 1 ]]; then
      ES_CK="results/kaggle/two_weights/results/era_diag/t4_instinct_s1_two_y100.pt"
    fi
    "$PYTHON" -u experiments/eval_homogeneous_3arm.py \
      "${ES_CK}" \
      --steps 4000 --repeats "${REPEATS}" --copies 4 --lifespan 30 \
      --out "results/era_diag/homog_3arm_ES100_s${s}.json"
  done
}

case "$STAGE" in
  job1) run_job1 ;;
  job2) run_job2 ;;
  job3) run_job3 ;;
  job4) run_job4 ;;
  all)  run_job1; run_job2; run_job3; run_job4 ;;
  *)    echo "Usage: $0 [all|job1|job2|job3|job4]" >&2; exit 2 ;;
esac
