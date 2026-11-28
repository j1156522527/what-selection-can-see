# Experiment C, the rest: A_1 at 200 years (stopped on 11-10 when GPU memory spilled), then A_2 and A_3 at every length.
# Same settings as local_c.sh; --chunk 1 has the members choose one at a time (less memory, same choices).
cd "$(dirname "$0")/../.."
P=.venv/Scripts/python
d=results/era_diag
run() {
  $P experiments/cue_scan.py $1 --years $2 --weights 0,0,1,2,3,5,10 --repeats 3 --chunk 1 > $d/cue_c_$1_y$2.log 2>&1
  echo "$(date +%H:%M) $1 $2y: $(grep -E '^ +5 ' $d/cue_c_$1_y$2.log | head -1)"
}
run t4_instinct_s1_direct_y100 200
for n in t4_instinct_s2_direct_y100 t4_instinct_s3_direct_y100; do
  for y in 25 50 100 200; do run $n $y; done
done
echo done
