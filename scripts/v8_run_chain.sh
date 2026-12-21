#!/usr/bin/env bash
# Chunk 3 long jobs, run one after another (2-core CPU box). Each step is resumable or cheap.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
R=results/v8
while pgrep -f "v6_eval --data data/v6/t1_d14" > /dev/null; do sleep 30; done
echo "T1 pass done $(date)"
CAL="--model C_value_s0=runs/v6/C_value_s0/best.pt --model att_hard_ray_s0=runs/v6/att_hard_ray_s0/best.pt \
 --model v7_S_pure_sf=runs/v7/v7_S_pure_sf/best.pt --model scale_L_1M=runs/v6/scale_L_1M/best.pt \
 --model v7_L_az_s0=runs/v7/v7_L_az_s0/best.pt --model v7_S_distill_L=runs/v7/v7_S_distill_L/best.pt"
[ -f $R/calibration_dev.json ] || python3 scripts/v7_value_calibration.py --data data/v6/dev_d10 $CAL --out $R/calibration_dev.json > $R/calibration_dev.log 2>&1
[ -f $R/calibration_t1.json ] || python3 scripts/v7_value_calibration.py --data data/v6/t1_d14 $CAL --out $R/calibration_t1.json > $R/calibration_t1.log 2>&1
echo "calibration done $(date)"
python3 scripts/v8_search_scaling.py --data data/v6/t1_d14 --stride 20 --model runs/v6/scale_L_1M/best.pt \
  --sims 32 64 128 200 400 --out $R/search_scaling_t1_L.json > $R/search_scaling_t1_L.log 2>&1 &
python3 scripts/v8_search_scaling.py --data data/v6/dev_d10 --stride 75 --model runs/v6/scale_L_1M/best.pt \
  --sims 32 64 128 200 --out $R/search_scaling_dev_L.json > $R/search_scaling_dev_L.log 2>&1 &
wait
echo "search scaling done $(date)"
cd geochesszero/prototypes/03_method_comparison
[ -f ../../../$R/tournament_v8.json ] || python3 tournament.py --config tournament_v8.json --openings 8 --workers 2 \
  --out ../../../$R/tournament_v8.json > ../../../$R/tournament_v8.log 2>&1
echo "tournament done $(date)"
