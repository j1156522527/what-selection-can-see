#!/bin/bash
# Experiment C: at how long an evaluation does the gain from giving to a hungry child
# show? Each network, each length, the hungry-child weight set by hand to 0, 0, 1, 2, 3, 5, 10, three runs. Shorter
# lengths first so the early part is usable on its own. Logs cue_c_<network>_y<years>.log; the pilot logs
# (cue_scan_*) are kept as they are.
cd "$(dirname "$0")/../.."
P=.venv/Scripts/python; d=results/era_diag; export PYTHONIOENCODING=utf-8
nets="t4_instinct t4_instinct_s1 t4_instinct_s2 t4_instinct_s3 t4_instinct_s4 t4_instinct_s0_direct_y100 t4_instinct_s1_direct_y100"
for y in 25 50 100 200; do
  for n in $nets; do
    $P experiments/cue_scan.py $n --years $y --weights 0,0,1,2,3,5,10 --repeats 3 > $d/cue_c_${n}_y$y.log 2>&1
    echo "$(date +%H:%M) $n ${y}y: $(grep -E '^ +5 ' $d/cue_c_${n}_y$y.log | head -1)"
  done
done
echo done
