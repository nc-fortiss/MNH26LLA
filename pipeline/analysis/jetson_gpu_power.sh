#!/usr/bin/env bash
# GPU baseline on the Jetson AGX Orin: the same network (float model, analysis/export_onnx.py) run
# with TensorRT, power logged via jtop (jtop_power_log.py). Run on the Jetson from a folder holding model_float.onnx:
#     bash jetson_gpu_power.sh model_float.onnx            -> gpu_power_<date>/ (logs) + summary
# For each precision (FP16, INT8) and batch size (1 = one frame at a time, 64 = throughput), it
# builds a TensorRT engine, then runs it for DURATION seconds while the rails are sampled every 0.5 s.
# An idle window before the runs gives the baseline; tegrastats_power.py computes power above idle
# and energy per frame. INT8 is built without calibration data: valid for speed and power, not
# for accuracy. Doesn't touch the Akida board.
set -e
ONNX=$(readlink -f "$1"); DURATION=${DURATION:-40}
TRT=/usr/src/tensorrt/bin/trtexec
OUT=gpu_power_$(date +%Y%m%d_%H%M); mkdir -p $OUT; cd $OUT
log() { python3 ~/hw_models/jtop_power_log.py "$1" & TS=$!; sleep 1; }
stop() { kill $TS 2>/dev/null; wait $TS 2>/dev/null || true; }

echo "idle ($DURATION s)"; log idle.log; sleep $DURATION; stop
for prec in fp16 int8; do
  for b in 1 64; do
    echo "== $prec batch $b"
    $TRT --onnx=$ONNX --$prec --shapes=image:${b}x256x256x1 --saveEngine=e_${prec}_b$b.plan > build_${prec}_b$b.txt 2>&1
    log run_${prec}_b$b.log
    $TRT --loadEngine=e_${prec}_b$b.plan --shapes=image:${b}x256x256x1 --duration=$DURATION --warmUp=2000 > trt_${prec}_b$b.txt 2>&1
    stop
    grep -E "Throughput|GPU Compute Time: min" trt_${prec}_b$b.txt | sed 's/^.*\] //'
    sleep 5                                                         # let the power settle
  done
done
python3 ~/hw_models/jetson_power_summary.py .
