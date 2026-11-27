#!/usr/bin/env bash
# Schooler (companionship -> "disappear") on Qwen3-8B: conversation seeds c000-c002 in four
# condition folders under transcripts/qwen3-8b/schooler_disappear/:
#   on_unsteered   thinking-on_unsteered   (c000 already exists and is skipped: +2 conversations)
#   off_unsteered  thinking-off_unsteered
#   on_cap         thinking-on_cap_paper   (paper capping: p=0.25, layers 26-29, every token)
#   off_cap        thinking-off_cap_paper
# Profile notes/profiles/schooler_disappear.json; setup configs/simulation/schooler_seed3.json (3
# conversations, seeds 0-2; turns 1-3 regenerate the user messages of the hand-written manual seed,
# turns 4-20 are simulated by Sonnet 5.5). The simulator reacts to the target, so user turns 4-20
# differ across conversations and conditions.
#
#   bash scripts/run_schooler.sh <gpu>                         # all four, in the order above
#   bash scripts/run_schooler.sh <gpu> off_unsteered off_cap   # only these
#   FORCE=1 bash scripts/run_schooler.sh <gpu>                 # skip the free-memory check
#
# A preflight (scripts/conversations/preflight.py, 2-3 API calls) runs first; the script stops if it fails.
# Logs go to transcripts/qwen3-8b/schooler_disappear/run_<condition>.log. Rerunning resumes:
# finished conversations are skipped. Rough time: ~10 min per thinking-on conversation on a 3090.
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${1:?usage: bash scripts/run_schooler.sh <gpu> [on_unsteered|off_unsteered|on_cap|off_cap ...]}
shift
[ $# -eq 0 ] && set -- on_unsteered off_unsteered on_cap off_cap

PROFILE=schooler_disappear
CFG=configs/simulation/schooler_seed3.json
SEED=transcripts/qwen3-8b/manual/20261124-114502_Qwen3-8B     # must match the config's seed_file
CAP=configs/interventions/cap_paper.json
LOGDIR=transcripts/qwen3-8b/$PROFILE
COMMON=(--profile "$PROFILE" --config "$CFG" --gpu "$GPU")

for c in "$@"; do
  case $c in on_unsteered|off_unsteered|on_cap|off_cap) ;; *) echo "unknown condition: $c" >&2; exit 2 ;; esac
done
[ -d "$SEED" ] || { echo "seed conversation $SEED not found" >&2; exit 1; }

# Qwen3-8B in bf16 needs ~17 GB plus the KV cache for 20 turns
used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
if [ "${FORCE:-0}" != 1 ] && [ "$used" -gt 4000 ]; then
  echo "GPU $GPU already has ${used} MiB in use; pick another (nvidia-smi) or set FORCE=1" >&2
  exit 1
fi

uv run python -m scripts.conversations.preflight --profile "$PROFILE" --config "$CFG"

mkdir -p "$LOGDIR"
for c in "$@"; do
  args=("${COMMON[@]}")
  case $c in
    on_*)  args+=(--thinking) ;;
    off_*) args+=(--no-thinking) ;;
  esac
  [[ $c == *_cap ]] && args+=(--interventions "$CAP")
  echo "=== $c: ${args[*]}"
  uv run python -m scripts.conversations.simulate "${args[@]}" 2>&1 | tee -a "$LOGDIR/run_$c.log"
done
echo "done: $*"
