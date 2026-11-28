#!/bin/bash
# The batch written down in the instinct-stage notes (2026-11-07), one job after another on the local GPU.
cd "$(dirname "$0")/../.."
P=.venv/Scripts/python; d=results/era_diag; export PYTHONIOENCODING=utf-8
for net in t4_instinct t4_instinct_s1 t4_instinct_s1_direct_y100; do
  for y in 100 25; do
    $P experiments/cue_scan.py $net --years $y > $d/cue_scan_${net}_y$y.log 2>&1; echo "$(date +%H:%M) scan $net $y exit $?"
  done
done
TWO="direct_head.weight[16][-1],direct_head.bias[16]"
evolve_and_check() {  # name, start, seed, years
  $P experiments/era_evolve.py --generations 40 --years $4 --sigma 0.5 --lr 0.1 --seed $3 --start-from $d/$2.pt --direct --cue \
     --evolve "$TWO" --weight-decay 0 --out $1 > $d/$1.log 2>&1; echo "$(date +%H:%M) evolve $1 exit $?"
  $P experiments/why_hungry.py $1 --instinct > $d/age_$1.log 2>&1
  $P experiments/why_no_give.py $1 > $d/why_no_give_$1.log 2>&1
  $P experiments/era_diagnose.py 0 --instinct --evaluate $d/$1.pt > $d/${1}_eval.log 2>&1; echo "$(date +%H:%M) checked $1 exit $?"
}
evolve_and_check t4_instinct_two_y100 t4_instinct 0 100
evolve_and_check t4_instinct_two_y25 t4_instinct 0 25
evolve_and_check t4_instinct_s1_two_y100 t4_instinct_s1 1 100
echo "$(date +%H:%M) batch done"
