#!/usr/bin/env bash
# Full pipeline, M1 -> M5. Every number in reports/ comes from running this script.
set -euo pipefail
PY=${PY:-python}
EPI=${EPI:-3}   # closed-loop episodes per eval track
CFG=${CONFIG:-configs/default.yaml}   # CONFIG=configs/smoke.yaml bash run_all.sh  -> 5-minute end-to-end check

# M1: data collection + stats
$PY -m data.collect --config $CFG --out datasets/v1
$PY -m data.stats datasets/v1 --out reports/m1_dataset_stats.md

# M2: ablation (single frame -> video -> video + auxiliary tasks)
$PY -m model.train --config $CFG --data datasets/v1 --out runs/single --frames 1 --no-aux
$PY -m model.train --config $CFG --data datasets/v1 --out runs/video --frames 3 --no-aux
$PY -m model.train --config $CFG --data datasets/v1 --out runs/video_aux --frames 3

# M3: closed-loop on unseen tracks (expert = upper bound)
$PY -m eval.closed_loop --config $CFG --out reports/m3/expert --episodes-per-track $EPI --videos 0
for r in single video video_aux; do
  $PY -m eval.closed_loop --config $CFG --ckpt runs/$r/model.pt --out reports/m3/$r --episodes-per-track $EPI
done

# M4: data engine (DAgger + hard examples), starting from the best M2 model
$PY -m data.engine --config $CFG --ckpt runs/video_aux/model.pt --out runs/engine
$PY -m eval.closed_loop --config $CFG --ckpt runs/engine/iter1_model/model.pt --out reports/m4/engine --episodes-per-track $EPI

# M5: ONNX, INT8, latency, INT8 closed-loop check
$PY -m deploy.export_onnx --ckpt runs/engine/iter1_model/model.pt --out artifacts/policy_fp32.onnx
$PY -m deploy.quantize --fp32 artifacts/policy_fp32.onnx --out artifacts/policy_int8.onnx
$PY -m deploy.benchmark --ckpt runs/engine/iter1_model/model.pt --fp32 artifacts/policy_fp32.onnx \
    --int8 artifacts/policy_int8.onnx --out reports/m5/latency.json
for r in single:runs/single/model.pt video_aux:runs/video_aux/model.pt engine:runs/engine/iter1_model/model.pt; do
  $PY -m eval.closed_loop --config $CFG --ckpt ${r#*:} --out reports/stress/${r%%:*} --episodes-per-track 10 --videos 0
done
$PY -m eval.closed_loop --config $CFG --out reports/stress/expert --episodes-per-track 10 --videos 0
for q in fp32 int8; do
  $PY -m eval.closed_loop --config $CFG --ckpt runs/engine/iter1_model/model.pt --onnx artifacts/policy_$q.onnx \
      --out reports/m5/closed_loop_$q --episodes-per-track $EPI --videos 0
done
# Final test on held-out tracks (never used for training or model selection) + harder stress test
if [ "$CFG" = "configs/default.yaml" ]; then
  for r in single:runs/single/model.pt video_aux:runs/video_aux/model.pt engine:runs/engine/iter1_model/model.pt; do
    $PY -m eval.closed_loop --config configs/heldout.yaml --ckpt ${r#*:} --out reports/test/heldout_${r%%:*} --episodes-per-track 5 --videos 0
    $PY -m eval.closed_loop --config configs/hard.yaml --ckpt ${r#*:} --out reports/test/hard_${r%%:*} --episodes-per-track 5 --videos 0
  done
  $PY -m eval.closed_loop --config configs/heldout.yaml --ckpt runs/engine/iter1_model/model.pt \
      --onnx artifacts/policy_int8.onnx --out reports/test/heldout_int8 --episodes-per-track 5 --videos 0
fi
$PY -m eval.report
