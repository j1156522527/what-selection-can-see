#!/bin/bash
# Experiment F: PPO reading the hungry-child cue (F2, five seeds), then PPO trained ten times longer (F1, two seeds).
cd "$(dirname "$0")/../.."
P=.venv/Scripts/python; d=results/era_diag; export PYTHONIOENCODING=utf-8
for k in 0 1 2 3 4; do
  o=t4_instinct_cue_ppo_s$k
  $P experiments/era_diagnose.py 40e6 --trained-only --instinct --cue --seed $k --out $o > $d/$o.log 2>&1
  $P experiments/why_hungry.py --instinct $o > $d/age_$o.log 2>&1
  $P experiments/why_no_give.py $o > $d/why_no_give_$o.log 2>&1
done
for k in 0 1; do
  if [ $k = 0 ]; then o=t4_instinct_400m; else o=t4_instinct_s${k}_400m; fi
  $P experiments/era_diagnose.py 400e6 --trained-only --instinct --seed $k --out $o > $d/$o.log 2>&1
  $P experiments/why_hungry.py --instinct $o > $d/age_$o.log 2>&1
  $P experiments/why_no_give.py $o > $d/why_no_give_$o.log 2>&1
done
echo done
