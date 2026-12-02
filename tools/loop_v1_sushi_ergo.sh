#!/bin/zsh
# Gate V1 for Looped Amazon Ergo on `sushi` (once `beamivalice/sushi` lands `ergo` + `ergo_loop.zig`):
#   1. Real export at `--loop-depth 1` == stock (`KLD == 0`, identical greedy tokens)
#   2. Identity export (`--zero`: all gates & LoRA-B at 0) at `T = 2` and `T = 3` == stock (`KLD == 0`,
#      proving per-pass SWA-512 rings AND per-pass global NoPE KV stores never clobber pass 0)
#   3. Prefix-cache warm restore == cold prefill at `T = 2` (`warm-2-B == warm-3-B == cold-1-B` byte-for-byte)
#
# Usage:
#   # Even before training an adapter, test with `--init-zero`:
#   PACK=~/.sushi/models/beamster/Ergo-Sushi-STQ-1.75bpw tools/loop_v1_sushi_ergo.sh
#   # Or with a trained loop checkpoint:
#   CKPT=runs/ergo-loop/ckpt/step-000300 PACK=... tools/loop_v1_sushi_ergo.sh
set -euo pipefail

H=${H:-${0:A:h:h}}
PY=${PY:-$(command -v python3)}
SUSHI=${SUSHI:-$HOME/experiments/sushi/zig-out/bin/sushi}
PACK=${PACK:?Set PACK=/path/to/Ergo-Sushi-STQ-pack}
OUT=${OUT:-$HOME/.sushi/runs/ergo-loop-v1-$(date +%Y%m%d-%H%M%S)}
SSD=${SSD:-128}
PORT=${PORT:-12499}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/v1.log") 2>&1
echo "[ergo-v1] sushi=$SUSHI pack=$PACK ckpt=${CKPT:-<synthetic-zero>} out=$OUT"

if [ ! -d "$OUT/export" ]; then
  if [ -n "${CKPT:-}" ]; then
    "$PY" "$H/tools/export_sushi_ergo.py" "$CKPT" --out "$OUT/export"
  else
    "$PY" "$H/tools/export_sushi_ergo.py" --init-zero --out "$OUT/export"
  fi
fi
if [ ! -d "$OUT/zero" ]; then
  if [ -n "${CKPT:-}" ]; then
    "$PY" "$H/tools/export_sushi_ergo.py" "$CKPT" --out "$OUT/zero" --zero
  else
    "$PY" "$H/tools/export_sushi_ergo.py" --init-zero --out "$OUT/zero"
  fi
fi

common=(--model "$PACK" --no-mtp --ssd-budget-gb "$SSD")
sets=(short:standard4)
[ -n "${LONG:-}" ] && sets+=(long:$LONG)

for s in $sets; do
  name=${s%%:*}; src=${s#*:}
  [ -f "$OUT/stock-$name/baseline.json" ] || \
    "$SUSHI" kld capture "${common[@]}" --prompts "$src" --out "$OUT/stock-$name" --tokens 64
  [ -f "$OUT/T1-$name.json" ] || \
    "$SUSHI" kld compare "${common[@]}" --fixture "$OUT/stock-$name" --loop "$OUT/export" --loop-depth 1 --json "$OUT/T1-$name.json"
  for T in 2 3; do
    [ -f "$OUT/zeroT$T-$name.json" ] || \
      "$SUSHI" kld compare "${common[@]}" --fixture "$OUT/stock-$name" --loop "$OUT/zero" --loop-depth "$T" --json "$OUT/zeroT$T-$name.json"
  done
done

body() {
  "$PY" - "$1" <<'PYEOF'
import json, sys
turns = [
    "Write a Python function that merges two sorted lists, then explain its complexity.",
    "Now generalize it to merge k sorted lists using heapq.",
]
msgs = [{"role": "user", "content": turns[0]}]
if sys.argv[1] == "B":
    msgs += [{"role": "assistant", "content": "def merge(a, b): ..."}, {"role": "user", "content": turns[1]}]
print(json.dumps({"model": "ergo", "messages": msgs, "temperature": 0, "max_tokens": 96, "stream": False}))
PYEOF
}

serve_run() {
  local tag=$1; shift
  local requests=("$@")
  (
    "$SUSHI" --serve "${common[@]}" --loop "$OUT/export" --loop-depth 2 --port "$PORT" --log-file "$OUT/serve-$tag.log" >/dev/null 2>&1 &
    local pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT INT TERM
    local healthy=0
    for i in {1..600}; do
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        healthy=1
        break
      fi
      kill -0 "$pid" 2>/dev/null || { echo "[ergo-v1] server $tag exited early (see $OUT/serve-$tag.log)"; exit 1; }
      sleep 1
    done
    if [ "$healthy" != "1" ]; then
      echo "[ergo-v1] server $tag timed out waiting for /health (see $OUT/serve-$tag.log)"
      exit 1
    fi
    local k=0
    for r in "${requests[@]}"; do
      k=$((k + 1))
      body "$r" | curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @- \
        | "$PY" -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; t=(m.get("reasoning_content") or "")+"\n----\n"+(m.get("content") or ""); assert t.strip("-\n"), "empty reply"; print(t)' > "$OUT/$tag-$k-$r.txt"
    done
  )
}

serve_run warm A B B
serve_run cold B

echo "[ergo-v1] Verifying KLD == 0 and exact top-1 match across T=1, zeroT2, zeroT3:"
for f in "$OUT"/T1-*.json "$OUT"/zeroT*-*.json; do
  "$PY" - "$f" <<'PYEOF'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
d = json.load(p.open())
summary = {k: d[k] for k in d if "kld" in k or "top1" in k or "match" in k}
print(f"  {p.name}: {summary}")
klds = [float(v) for k, v in d.items() if "kld" in k and isinstance(v, (int, float))]
assert klds, f"{p.name}: no kld metric found in {d}"
for v in klds:
    assert abs(v) <= 1e-7, f"{p.name}: expected KLD == 0, got {v} ({summary})"
for k, v in d.items():
    if ("match" in k or "top1" in k) and isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0:
        assert abs(float(v) - 1.0) <= 1e-7, f"{p.name}: expected {k} == 1.0, got {v}"
PYEOF
done

if [ -s "$OUT/cold-1-B.txt" ] && cmp -s "$OUT/warm-2-B.txt" "$OUT/warm-3-B.txt" && cmp -s "$OUT/warm-3-B.txt" "$OUT/cold-1-B.txt"; then
  echo "[ergo-v1] prefix-cache restore: PASS (warm restored B == first B == cold B)"
else
  echo "[ergo-v1] prefix-cache restore: FAIL"
  diff "$OUT/warm-3-B.txt" "$OUT/cold-1-B.txt" | head -20
  exit 1
fi
