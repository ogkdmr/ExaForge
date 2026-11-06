#!/bin/bash -l
# Per-node launcher for the multi-node vLLM spike (run via mpiexec, one per node).
#
#   vllm_node.sh OUT_DIR MODEL_DIR [FRAMEWORKS_MODULE]
#
# Starts 3 TP=4 gpt-oss instances (tiles 0-3, 4-7, 8-11; ports 8000-8002),
# records per-instance time-to-healthy and endpoints under OUT_DIR/node_<host>/,
# waits for OUT_DIR/GO_BENCH to run a local simultaneous load test, and tears
# everything down when OUT_DIR/STOP appears.
OUT=$1
MODEL_DIR=$2
FW=${3:-frameworks/2026.1.0}
MODEL_NAME=openai/gpt-oss-120b
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-1800}
HOST=$(hostname)
FQDN=$HOST.hsn.cm.aurora.alcf.anl.gov
ND=$OUT/node_$HOST
mkdir -p "$ND"
nlog() { echo "[$(date +%H:%M:%S)] $*" >>"$ND/node.log"; }
fail() { nlog "FATAL: $*"; echo "$*" >"$ND/FAILED"; touch "$ND/ready"; exit 1; }

export HTTP_PROXY=http://proxy.alcf.anl.gov:3128 HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY
export no_proxy=localhost,127.0.0.1,.hsn.cm.aurora.alcf.anl.gov,.cm.aurora.alcf.anl.gov

module load "$FW" >>"$ND/node.log" 2>&1 || fail "cannot load $FW"
module list >>"$ND/node.log" 2>&1

export ZE_FLAT_DEVICE_HIERARCHY=FLAT
unset ONEAPI_DEVICE_SELECTOR
python - >>"$ND/node.log" 2>&1 <<'EOF' || fail "preflight failed (torch + 12 XPU tiles)"
import sys, torch, vllm
n = torch.xpu.device_count()
print(f"torch={torch.__version__} vllm={vllm.__version__} xpu_devices={n}")
sys.exit(0 if n >= 12 else 3)
EOF

export CCL_PROCESS_LAUNCHER=None VLLM_WORKER_MULTIPROC_METHOD=spawn
export FI_MR_CACHE_MONITOR=userfaultfd TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf_home TMPDIR=/tmp TIKTOKEN_CACHE_DIR=/tmp/tiktoken_cache
export VLLM_HOST_IP=$(getent hosts "$FQDN" | awk '{print $1}' | sort | head -n 1)
mkdir -p /tmp/hf_home "$TIKTOKEN_CACHE_DIR"
python -c "from openai_harmony import load_harmony_encoding, HarmonyEncodingName as H; load_harmony_encoding(H.HARMONY_GPT_OSS)" \
  >>"$ND/node.log" 2>&1 || nlog "warning: harmony prewarm failed"

MASKS=("0,1,2,3" "4,5,6,7" "8,9,10,11")
PIDS=()
T0=$(date +%s)
for k in 0 1 2; do
  port=$((8000 + k))
  (
    export ZE_AFFINITY_MASK=${MASKS[$k]} VLLM_CACHE_ROOT=/tmp/vllm_cache_$k
    exec numactl --cpunodebind=0 --membind=0 vllm serve "$MODEL_DIR" \
      --served-model-name "$MODEL_NAME" --dtype bfloat16 --tensor-parallel-size 4 \
      --port $port --enforce-eager --distributed-executor-backend mp --trust-remote-code \
      --max-model-len 131072 --enable-auto-tool-choice --tool-call-parser openai \
      >"$ND/inst$k.log" 2>&1
  ) &
  PIDS[$k]=$!
done
nlog "launched 3 instances: ${PIDS[*]}"

# Poll all instances together so each time-to-healthy is accurate.
PENDING="0 1 2"
HEALTHY=""
while [ -n "$PENDING" ]; do
  NEXT=""
  for k in $PENDING; do
    port=$((8000 + k))
    if curl -sf -o /dev/null "http://localhost:$port/health"; then
      echo "healthy $(( $(date +%s) - T0 ))" >"$ND/inst$k.status"
      echo "$FQDN:$port" >"$ND/inst$k.endpoint"
      HEALTHY="$HEALTHY $k"
    elif ! kill -0 "${PIDS[$k]}" 2>/dev/null; then
      echo "failed: exited after $(( $(date +%s) - T0 ))s" >"$ND/inst$k.status"
    elif [ $(( $(date +%s) - T0 )) -gt "$HEALTH_TIMEOUT" ]; then
      echo "failed: timeout ${HEALTH_TIMEOUT}s" >"$ND/inst$k.status"
    else
      NEXT="$NEXT $k"
    fi
  done
  PENDING=$NEXT
  [ -n "$PENDING" ] && sleep 5
done
nlog "healthy instances:${HEALTHY:- none}"
touch "$ND/ready"

# Wait for the head node's go signal, then load all local instances at once.
while [ ! -f "$OUT/GO_BENCH" ] && [ ! -f "$OUT/STOP" ]; do sleep 3; done
if [ -f "$OUT/GO_BENCH" ] && [ -n "$HEALTHY" ]; then
  BP=()
  for k in $HEALTHY; do
    python "$OUT/../../scripts/vllm_probe.py" bench "http://localhost:$((8000 + k))" "$MODEL_NAME" \
      --levels 32 --max-tokens 256 --prompt-tokens 3000 >"$ND/bench$k.json" 2>"$ND/bench$k.err" &
    BP+=($!)
  done
  wait "${BP[@]}"
  touch "$ND/bench_done"
fi

while [ ! -f "$OUT/STOP" ]; do sleep 3; done
nlog "stopping instances"
kill "${PIDS[@]}" 2>/dev/null
wait 2>/dev/null
exit 0
