#!/bin/bash -l
# Per-node launcher for the multi-node vLLM spike (run via mpiexec, one per node).
#
#   vllm_node.sh OUT_DIR
#
# Starts INSTANCES_PER_NODE instances of TILES_PER_INSTANCE tiles each:
# instance k gets tiles k*T .. k*T+T-1 (ZE_AFFINITY_MASK) and port PORT_START+k.
# Records per-instance time-to-healthy and endpoints under OUT_DIR/node_<host>/,
# waits for OUT_DIR/GO_BENCH to run a local simultaneous load test, and tears
# everything down when OUT_DIR/STOP appears.
#
# The model comes from ENV_FILE, a preset under scripts/presets/ (default
# gpt-oss.env), sourced right before serving so that its exports reach vLLM and
# override the common environment below.  A preset sets MODEL_DIR,
# SERVED_MODEL_NAME, INSTANCES_PER_NODE, TILES_PER_INSTANCE, VLLM_ARGS
# (whitespace-separated, no argument may contain spaces; its TP x PP x DP must
# equal TILES_PER_INSTANCE) and optionally
# NUMA (socket0 | none; default socket0), PREWARM (harmony | none; default
# harmony) and PORT_START (default 8000).  FRAMEWORKS_MODULE and HEALTH_TIMEOUT
# come from the job script.  DRY_RUN=1 checks the preset, prints the plan (one
# shell-quoted command per instance) and exits without touching the node.
OUT=$1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_FILE=${ENV_FILE:-$HERE/presets/gpt-oss.env}
FW=${FRAMEWORKS_MODULE:-frameworks/2026.1.0}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-1800}
TILES_PER_NODE=12
HOST=$(hostname)
FQDN=$HOST.hsn.cm.aurora.alcf.anl.gov
ND=$OUT/node_$HOST
nlog() { echo "[$(date +%H:%M:%S)] $*" >>"$ND/node.log"; }
fail() {
  [ -n "$DRY_RUN" ] && { echo "FATAL: $*" >&2; exit 1; }
  nlog "FATAL: $*"; echo "$*" >"$ND/FAILED"; touch "$ND/ready"; exit 1
}

if [ -z "$DRY_RUN" ]; then
  mkdir -p "$ND"
  export HTTP_PROXY=http://proxy.alcf.anl.gov:3128 HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
  export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY
  export no_proxy=localhost,127.0.0.1,.hsn.cm.aurora.alcf.anl.gov,.cm.aurora.alcf.anl.gov

  module load "$FW" >>"$ND/node.log" 2>&1 || fail "cannot load $FW"
  module list >>"$ND/node.log" 2>&1

  export ZE_FLAT_DEVICE_HIERARCHY=FLAT
  unset ONEAPI_DEVICE_SELECTOR
  export CCL_PROCESS_LAUNCHER=None VLLM_WORKER_MULTIPROC_METHOD=spawn
  export FI_MR_CACHE_MONITOR=userfaultfd TOKENIZERS_PARALLELISM=false
  export HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf_home TMPDIR=/tmp TIKTOKEN_CACHE_DIR=/tmp/tiktoken_cache
  export VLLM_HOST_IP=$(getent hosts "$FQDN" | awk '{print $1}' | sort | head -n 1)
  mkdir -p /tmp/hf_home "$TIKTOKEN_CACHE_DIR"
fi

# --- the preset: model, layout, flags and server environment -----------------
source "$ENV_FILE" || fail "cannot source ENV_FILE=$ENV_FILE"
for v in MODEL_DIR SERVED_MODEL_NAME INSTANCES_PER_NODE TILES_PER_INSTANCE VLLM_ARGS; do
  [ -n "${!v}" ] || fail "ENV_FILE=$ENV_FILE does not set $v"
done
N=$INSTANCES_PER_NODE T=$TILES_PER_INSTANCE PORT_START=${PORT_START:-8000}
[[ $N =~ ^[1-9][0-9]*$ && $T =~ ^[1-9][0-9]*$ ]] ||
  fail "INSTANCES_PER_NODE ($N) and TILES_PER_INSTANCE ($T) must be positive integers"
[ $((N * T)) -le $TILES_PER_NODE ] ||
  fail "$N instances x $T tiles needs more than the $TILES_PER_NODE tiles of a node"
[[ $PORT_START =~ ^[1-9][0-9]{0,4}$ ]] && [ $((PORT_START + N - 1)) -le 65535 ] ||
  fail "PORT_START ($PORT_START) must be a decimal port with all $N port(s) in 1-65535"
case ${NUMA:=socket0} in
  socket0) NUMACTL=(numactl --cpunodebind=0 --membind=0) ;;
  none) NUMACTL=() ;;
  *) fail "NUMA must be socket0 or none, not '$NUMA'" ;;
esac
case ${PREWARM:=harmony} in
  harmony|none) ;;
  *) fail "PREWARM must be harmony or none, not '$PREWARM'" ;;
esac
read -r -d '' -a ARGS <<<"$VLLM_ARGS"  # split on any whitespace, no globbing
# Each instance must ask vLLM for exactly its tiles: TP x PP x DP (each default 1).
TP=1 PP=1 DP=1
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  a=${ARGS[i]} v=${ARGS[i + 1]}
  case $a in *=*) v=${a#*=} a=${a%%=*} ;; esac
  case ${a//_/-} in
    --tensor-parallel-size|-tp) TP=$v ;;
    --pipeline-parallel-size|-pp) PP=$v ;;
    --data-parallel-size|-dp) DP=$v ;;
  esac
done
[[ $TP =~ ^[1-9][0-9]*$ && $PP =~ ^[1-9][0-9]*$ && $DP =~ ^[1-9][0-9]*$ ]] ||
  fail "VLLM_ARGS has a non-integer parallel size (TP=$TP PP=$PP DP=$DP)"
[ $((TP * PP * DP)) -eq "$T" ] ||
  fail "VLLM_ARGS asks for TP=$TP x PP=$PP x DP=$DP = $((TP * PP * DP)) tiles per instance, but TILES_PER_INSTANCE=$T"

if [ -n "$DRY_RUN" ]; then
  echo "preset: $ENV_FILE"
  echo "module load $FW"
  echo "preflight: >= $((N * T)) XPU tiles"
  echo "prewarm: $PREWARM"
else
  python - "$((N * T))" >>"$ND/node.log" 2>&1 <<'EOF' || fail "preflight failed (torch + $((N * T)) XPU tiles)"
import sys, torch, vllm
n = torch.xpu.device_count()
print(f"torch={torch.__version__} vllm={vllm.__version__} xpu_devices={n}")
sys.exit(0 if n >= int(sys.argv[1]) else 3)
EOF
  if [ "$PREWARM" = harmony ]; then
    python -c "from openai_harmony import load_harmony_encoding, HarmonyEncodingName as H; load_harmony_encoding(H.HARMONY_GPT_OSS)" \
      >>"$ND/node.log" 2>&1 || nlog "warning: harmony prewarm failed"
  fi
fi

PIDS=()
T0=$(date +%s)
for k in $(seq 0 $((N - 1))); do
  port=$((PORT_START + k))
  mask=$(seq -s, $((k * T)) $((k * T + T - 1)))
  cmd=("${NUMACTL[@]}" vllm serve "$MODEL_DIR" --served-model-name "$SERVED_MODEL_NAME"
       --port "$port" "${ARGS[@]}")
  if [ -n "$DRY_RUN" ]; then
    echo "inst$k: $(printf '%q ' "ZE_AFFINITY_MASK=$mask" "VLLM_CACHE_ROOT=/tmp/vllm_cache_$k" "${cmd[@]}")"
    continue
  fi
  (
    export ZE_AFFINITY_MASK=$mask VLLM_CACHE_ROOT=/tmp/vllm_cache_$k
    exec "${cmd[@]}" >"$ND/inst$k.log" 2>&1
  ) &
  PIDS[$k]=$!
done
[ -n "$DRY_RUN" ] && exit 0
nlog "launched $N instance(s): ${PIDS[*]}"

# Poll all instances together so each time-to-healthy is accurate.
PENDING=$(seq -s ' ' 0 $((N - 1)))
HEALTHY=""
while [ -n "$PENDING" ]; do
  NEXT=""
  for k in $PENDING; do
    port=$((PORT_START + k))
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
    python "$HERE/vllm_probe.py" bench "http://localhost:$((PORT_START + k))" "$SERVED_MODEL_NAME" \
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
