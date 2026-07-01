#!/bin/bash
# Runs the SoftPreempt latency benchmark in three scenarios:
#   no_preempt  - background + foreground both talk directly to the vendor OpenCL
#                 driver (no shim, no scheduler, no priority differentiation)
#   preempt     - both talk through the SoftPreempt shim + kernel scheduler,
#                 background at default (lowest) priority, foreground at a
#                 real-time priority via chrt
#
# Usage: run_benchmark.sh <label> <mode: vendor|shim> <scheduler_binary> <out_dir>
set -e

LABEL="$1"
MODE="$2"          # vendor | shim
SCHEDULER_BIN="$3" # path to opencl_kernel_scheduler (ignored for vendor mode)
OUT_DIR="$4"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HARNESS="$SCRIPT_DIR/dnn_workload"
VENDOR_LIB="/lib/aarch64-linux-gnu/libOpenCL.so.1"
SHIM_LIB="$REPO_DIR/libOpenCL_shim.so"

FG_ITERS=40
BG_DURATION_SEC=25

mkdir -p "$OUT_DIR"

cleanup() {
    if [ -n "$BG_PID" ]; then kill "$BG_PID" 2>/dev/null || true; fi
    if [ -n "$SCHED_PID" ]; then sudo kill -9 "$SCHED_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

if [ "$MODE" = "shim" ]; then
    rm -f /tmp/opencl_scheduler.sock
    "$SCHEDULER_BIN" > "$OUT_DIR/${LABEL}_scheduler.log" 2>&1 &
    SCHED_PID=$!
    for i in $(seq 1 50); do
        [ -S /tmp/opencl_scheduler.sock ] && break
        sleep 0.1
    done
    OPENCL_LIB="$SHIM_LIB"
else
    OPENCL_LIB="$VENDOR_LIB"
fi

# Background workload: heavier SSD-MobileNetV1-shaped load, continuous for BG_DURATION_SEC,
# lowest priority (no chrt => SCHED_OTHER => priority 0 in the shim's priority scheme)
"$HARNESS" --manifest "$SCRIPT_DIR/models/ssd_mobilenet_v1.manifest" \
    --opencl-lib "$OPENCL_LIB" \
    --output "$OUT_DIR/${LABEL}_background.csv" \
    --duration-sec "$BG_DURATION_SEC" \
    --label background &
BG_PID=$!

sleep 1.5  # let the background workload actually start contending for the GPU

# Foreground workload: lighter MobileNetV2-shaped load, latency-sensitive,
# real-time priority (only meaningful in shim mode; harmless in vendor mode)
if [ "$MODE" = "shim" ]; then
    sudo chrt -f 50 "$HARNESS" --manifest "$SCRIPT_DIR/models/mobilenet_v2.manifest" \
        --opencl-lib "$OPENCL_LIB" \
        --output "$OUT_DIR/${LABEL}_foreground.csv" \
        --iterations "$FG_ITERS" \
        --label foreground
else
    "$HARNESS" --manifest "$SCRIPT_DIR/models/mobilenet_v2.manifest" \
        --opencl-lib "$OPENCL_LIB" \
        --output "$OUT_DIR/${LABEL}_foreground.csv" \
        --iterations "$FG_ITERS" \
        --label foreground
fi

kill "$BG_PID" 2>/dev/null || true
wait "$BG_PID" 2>/dev/null || true
echo "[$LABEL] done -> $OUT_DIR/${LABEL}_foreground.csv"
