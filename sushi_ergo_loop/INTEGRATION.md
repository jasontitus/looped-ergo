# Integrating `sushi-ergo-loop-v1` into `beamivalice/sushi` Once `src/ergo/` Lands

When upstream [`beamivalice/sushi`](https://github.com/beamivalice/sushi) lands native `Amazon-FMR/Ergo` (`model_type == "ergo"`) support under `src/ergo/`, drop [`ergo_loop.zig`](ergo_loop.zig) and [`ergo_lora.zig`](ergo_lora.zig) into `src/ergo/` and wire the 6 hook points below (mirroring `beamivalice/sushi#280` for `src/dsv41/`):

## 1. CLI Flags (`src/ergo/ergo_flags.zig`)
Share or dispatch `--loop <dir>`, `--loop-depth <1..8>`, `--loopcd-omega <0..4>`, and `--loopcd-ref <first|prev>` to `ergo_loop.applyDir`, `ergo_loop.applyDepth`, `ergo_loop.applyCdOmega`, and `ergo_loop.applyCdRef`. Refuse launch early via `ergo_loop.refusal(cfg.layers, cfg.num_dense_blocks)`.

## 2. Memory & Admission Bills (`src/ergo/ergo_config.zig`)
Unlike `deepseek_v41` (whose consumer layers `21..39` only write 128-row SWA rings and share layer `20`'s compressed KV), Ergo's 64 layers alternate `3` local SWA-512 layers (`(li + 1) % 4 != 0`) and `1` global causal NoPE layer (`(li + 1) % 4 == 0`):
- **`Config.stateFixedBytes`**: add `ergo_loop.extraLocalRings(cfg.global_every) * ringBytes(cfg)` (`512` rows (+ DSpark `ring_slack`) × `2 * 8 * 128 * 2B` = `~2.0 MiB` per extra local visit; `24 MiB` at `T=2` for `core=[32,48)`).
- **`Config.stateBytesPerToken`**: add `ergo_loop.extraGlobalStores(cfg.global_every) * globalKvBytesPerToken(cfg)` (`2 * 8 * 128 * 2B = 4,096 B/token` per extra global visit; `16 KiB/token` at `T=2` for `core=[32,48)`).
- **Cooler Guard**: just like `dsv41_borrow.coolerGap`, route `--loop` loads onto the MLX / width-exact side until fused Cooler kernels expose LoRA & boundary hooks.

## 3. Per-Pass KV State Addressing (`src/ergo/ergo_model.zig`)
In `State`:
- Allocate `base_local_rings + ergo_loop.extraLocalRings(4)` SWA-512 rings (`48 + 12*(T-1)`).
- Allocate `base_global_stores + ergo_loop.extraGlobalStores(4)` global NoPE KV stores (`16 + 4*(T-1)`).
- On core pass `q`, resolve each core layer `li`'s KV slot via `ergo_loop.passLocalRing(...)` (if `isLocalLayer(li, 4)`) or `ergo_loop.passGlobalStore(...)` (if global NoPE).
- Because `finishVerify` in DSpark rewinds global stores and position-addressed rings by `st.n`, make sure `finishVerify` rewinds all `base_global_stores + extraGlobalStores` stores!

## 4. FP32 Residual Boundary & `runLayers` (`src/ergo/ergo_model.zig`)
Ergo's inter-layer residual `r` is natively `f32 [rows, 8192]` (`hc_mult == 1`):
1. Run Prelude `0 .. core_start - 1` -> save `anchor_r` (`f32 [rows, 8192]`) and `anchor_x` (`bf16` normed input to `layers[core_start]`).
2. Pass `0`: run `core_start .. core_end - 1` on `(anchor_r, anchor_x)` with pass-0 KV slots and no LoRA (unless `meta.control`) -> `s_0`.
3. Pass `q = 1 .. T - 1`:
   - `e = export.entries[meta.entryOf(q)]`
   - If `e.zero`: `r_in = anchor_r`, `x_in = anchor_x` (exact identity short-circuit).
   - Else: `r_in = entryApply(anchor_r, s_{q-1}, e)` in `f32`, `x_in = bf16(rmsNorm(r_in, layers[core_start].attention_norm, 1e-12))`.
   - Run `core_start .. core_end - 1` with pass-`q` KV slots and `export.core` LoRA -> `s_q`.
4. If `cdRefPass(cd_omega, cd_ref, T)` is `ref_q` and `cdApplies(ctx.thinking, ctx.carries_request)`:
   - `coda_first_norm = if (mt.core_end < layers) layers[mt.core_end].attention_norm else model.norm`
   - `r_coda = loopCd(s_{T-1}, s_{ref_q}, cd_omega)` in `f32` (`eps = 1e-6`), recompute `x_coda = bf16(rmsNorm(r_coda, coda_first_norm, 1e-12))`.
5. Run Coda `for (mt.core_end..layers)` (half-open, so `core_end == layers` is a clean 0-layer Coda) with `export.coda` LoRA when `T > 1` (or `meta.control`).

## 5. Expert Prefetch & Route Speculation (`ergo_loop.prefetchLayer`)
Index route speculation by **visit** (`ergo_loop.visitOf(mt, T, q, li)`), using `ergo_loop.prefetchLayer(mt, T, 64, v, lead)` so the last layers of pass `q` prefetch the first layers of pass `q + 1` (`32..`) and the last layers of pass `T - 1` prefetch Coda (`48..`). Settle the last core layer `core_end - 1` at the end of each pass before `entryApply`, `loopCd`, or Coda reads `s_q`.

## 6. Prefix Cache Namespace (`src/ergo/ergo_prefix.zig`)
Include `export.digest(T)` (and `-cd<omega_bits><ref>` when `cd_omega != 0`) in the prefix-cache key, and snapshot both `extraLocalRings` and `extraGlobalStores` in restore points so multi-turn agentic coding sessions restore looped state with `KLD == 0` (verified by [`tools/loop_v1_sushi_ergo.sh`](../tools/loop_v1_sushi_ergo.sh)).
