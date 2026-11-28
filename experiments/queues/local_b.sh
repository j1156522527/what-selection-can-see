#!/bin/bash
# Experiment B: is "a hungry child is near" still in the PPO network's layers? One run
# per seed chain: the chain's PPO network acts and is probed, then its A_k where there is one (same layers, a check),
# then an untrained network of the same shape drawn from seed k.
cd "$(dirname "$0")/../.."
P=.venv/Scripts/python; d=results/era_diag; export PYTHONIOENCODING=utf-8
for k in 0 1 2 3 4; do
  if [ $k = 0 ]; then ppo=t4_instinct; a=t4_instinct_direct_y100; else ppo=t4_instinct_s$k; a=t4_instinct_s${k}_direct_y100; fi
  [ -f $d/$a.pt ] || a=
  $P experiments/probe_give.py $ppo $a random_s$k > $d/probe_b_s$k.log 2>&1
done
echo done
