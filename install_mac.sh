#!/usr/bin/env bash
# Apple Silicon Mac launcher & prep installer for Looped Amazon Ergo (`sushi` STQ).
#
# Ready for `beamivalice/sushi` once upstream Ergo (`src/ergo/`) + `sushi_ergo_loop` land
# and `STQ-1.75bpw` / `STQ-2.7bpw` Ergo packs are published.
#
# Options (via env vars):
#   SUSHI_BIN=/path/to/sushi   Sushi binary with `ergo` + `--loop` support
#   STQ_PACK_DIR=/path         Local Ergo STQ pack directory (0 GB re-downloaded if cached)
#   LOOP_CKPT=/path            `sushi-ergo-loop-v1` export dir (defaults to zero-identity check)
#   LOOP_DEPTH=2               Recurrent core passes T (1..8)
#   LOOP_CD_OMEGA=0.0          LoopCD-Hidden strength (`0.0` = off)
#   SSD_BUDGET_GB=auto|<GiB>   NVMe expert-streaming RAM budget
#   PORT=11434                 Local OpenAI/Anthropic HTTP port (`NO_SERVE=1` to write launcher only)
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "ERROR: install_mac.sh requires an Apple Silicon Mac (macOS arm64)." >&2
  exit 1
fi

INSTALL_DIR="${INSTALL_DIR:-$HOME/.ergo-loop}"
BIN_LINK_DIR="${BIN_LINK_DIR:-$HOME/.local/bin}"
mkdir -p "$INSTALL_DIR/adapters" "$BIN_LINK_DIR"

# Generate a SHA-256 verified `sushi-ergo-loop-v1` zero-identity adapter atomically using
# ONLY Python stdlib (`json`, `struct`, `hashlib`) so fresh Macs need zero `torch`/`safetensors`!
ZERO_ADAPTER_DIR="$INSTALL_DIR/adapters/zero-identity"
if [ ! -f "$ZERO_ADAPTER_DIR/loop.json" ]; then
  TMP_ZERO="$ZERO_ADAPTER_DIR.tmp.$$"
  rm -rf "$TMP_ZERO"
  mkdir -p "$TMP_ZERO"
  python3 - "$TMP_ZERO" <<'PY'
import hashlib, json, pathlib, struct, sys

out = pathlib.Path(sys.argv[1])
hidden, rank = 8192, 64
shapes = {
    "entry.p1.a": (2 * hidden, rank),
    "entry.p1.b": (rank, hidden),
    "entry.p1.gm": (1, hidden),
    "entry.p1.gs": (1, hidden),
}
header = {}
offset = 0
for name in sorted(shapes):
    r, c = shapes[name]
    nbytes = r * c * 4
    header[name] = {"dtype": "F32", "shape": [r, c], "data_offsets": [offset, offset + nbytes]}
    offset += nbytes
hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
pad = (-len(hdr_bytes)) % 8
hdr_bytes += b" " * pad
payload = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * offset)
(out / "entry.safetensors").write_bytes(payload)
entry_sha = hashlib.sha256(payload).hexdigest()
meta = {
    "format": "sushi-ergo-loop-v1",
    "core": [32, 48],
    "coda": [],
    "passes": 2,
    "entry_rank": rank,
    "hidden": hidden,
    "hc_mult": 1,
    "lora_rank": 16,
    "lora_scale": 2.0,
    "lora_round": "trainer",
    "control": False,
    "zero_gates": {"p1": True},
    "entry_sha256": entry_sha,
    "adapters": {},
    "source": {"source": "install_mac.sh:stdlib-zero", "zeroed": True},
}
(out / "loop.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
  rm -rf "$ZERO_ADAPTER_DIR"
  mv "$TMP_ZERO" "$ZERO_ADAPTER_DIR"
  echo "[ergo-mac] Generated SHA-256 verified sushi-ergo-loop-v1 zero-identity adapter at $ZERO_ADAPTER_DIR"
fi

has_pack_files() {
  local d="${1:-}"
  [ -n "$d" ] && [ -d "$d" ] && { [ -f "$d/config.json" ] || [ -f "$d/model.safetensors.index.json" ]; }
}

find_existing_ergo_pack() {
  local cand
  for cand in \
    "${STQ_PACK_DIR:-}" \
    "$HOME/.sushi/models/beamster/Ergo-Sushi-STQ-2.7bpw" \
    "$HOME/.sushi/models/beamster/Ergo-Sushi-STQ-1.75bpw" \
    "$HOME/.sushi/models/Amazon-FMR/Ergo" \
    "$HOME/.cache/huggingface/hub/models--beamster--Ergo-Sushi-STQ-2.7bpw/snapshots"/* \
    "$HOME/.cache/huggingface/hub/models--beamster--Ergo-Sushi-STQ-1.75bpw/snapshots"/*; do
    if has_pack_files "$cand"; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

FOUND_PACK="$(find_existing_ergo_pack || true)"
DEFAULT_PACK="${FOUND_PACK:-$HOME/.sushi/models/beamster/Ergo-Sushi-STQ-1.75bpw}"

LAUNCHER="$BIN_LINK_DIR/ergo-loop-serve"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail

SBIN="\${SUSHI_BIN:-\$(command -v sushi || echo "\$HOME/experiments/sushi/zig-out/bin/sushi")}"
if [ ! -x "\$SBIN" ]; then
  echo "ERROR: sushi binary not found at \$SBIN." >&2
  echo "       Once beamivalice/sushi lands Ergo support, drop sushi_ergo_loop/*.zig into src/ergo/," >&2
  echo "       build sushi, and run with SUSHI_BIN=/path/to/sushi." >&2
  exit 1
fi

PACK="\${STQ_PACK_DIR:-$DEFAULT_PACK}"
if [ ! -d "\$PACK" ]; then
  echo "ERROR: Ergo STQ pack not found at \$PACK." >&2
  echo "       Pull the STQ pack with '\$SBIN pull <ergo-stq-repo>' or set STQ_PACK_DIR=/path/to/pack." >&2
  exit 1
fi

CKPT="\${LOOP_CKPT:-$ZERO_ADAPTER_DIR}"
DEPTH="\${LOOP_DEPTH:-2}"
OMEGA="\${LOOP_CD_OMEGA:-0.0}"
REF="\${LOOP_CD_REF:-prev}"
PORT="\${PORT:-11434}"
CTX="\${CTX_SIZE:-65536}"
BUDGET="\${SSD_BUDGET_GB:-auto}"

EXTRA_ARGS=(--no-update-check)
if [ "\$BUDGET" != "auto" ] && [ -n "\$BUDGET" ]; then
  EXTRA_ARGS+=(--ssd-budget-gb "\$BUDGET")
fi
if awk "BEGIN {exit !((\$OMEGA + 0.0) > 0.0)}"; then
  EXTRA_ARGS+=(--loopcd-omega "\$OMEGA" --loopcd-ref "\$REF")
fi

echo "[ergo-loop-serve] Serving Looped Amazon Ergo via sushi on http://127.0.0.1:\$PORT"
echo "  pack=\$PACK | adapter=\$CKPT | depth=\$DEPTH | loopcd_omega=\$OMEGA | ssd_budget=\$BUDGET"
exec "\$SBIN" --serve --model "\$PACK" --port "\$PORT" --ctx-size "\$CTX" \\
  --loop "\$CKPT" --loop-depth "\$DEPTH" \\
  "\${EXTRA_ARGS[@]}" "\$@"
EOF
chmod +x "$LAUNCHER"

echo "========================================================================"
echo " Looped Amazon Ergo Mac prep installed!"
echo "   Zero-init adapter: $ZERO_ADAPTER_DIR"
echo "   Launcher         : $LAUNCHER"
echo "========================================================================"

if [ "${NO_SERVE:-0}" != "1" ]; then
  exec "$LAUNCHER" </dev/null
fi
