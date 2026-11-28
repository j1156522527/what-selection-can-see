#!/bin/bash
# The key run written down in the instinct-stage notes (2026-11-07), one job after another on the local GPU. Members choose
# 16 at a time (--chunk, same choices, less memory): all 65 at once outgrew the 12GB card. E1 carries on from its
# saved generation if there is one.
cd "$(dirname "$0")/../.."
P=.venv/Scripts/python; d=results/era_diag; export PYTHONIOENCODING=utf-8
TWO="direct_head.weight[16][-1],direct_head.bias[16]"
for y in 100 25; do
  n=t4_instinct_s1_two_y$y
  more=""; log=$d/$n.log
  if [ -f $d/${n}_state.pt ]; then more="--resume $d/${n}_state.pt"; log=$d/${n}_part2.log; fi
  $P experiments/era_evolve.py --generations 40 --years $y --sigma 0.5 --lr 0.1 --seed 1 --start-from $d/t4_instinct_s1_direct_y100.pt \
     --direct --cue --evolve "$TWO" --weight-decay 0 --chunk 16 $more --out $n > $log 2>&1; echo "$(date +%H:%M) evolve $n exit $?"
  $P experiments/why_hungry.py $n --instinct > $d/age_$n.log 2>&1
  $P experiments/why_no_give.py $n > $d/why_no_give_$n.log 2>&1
  $P experiments/era_diagnose.py 0 --instinct --evaluate $d/$n.pt > $d/${n}_eval.log 2>&1; echo "$(date +%H:%M) checked $n exit $?"
done
echo "$(date +%H:%M) done"
