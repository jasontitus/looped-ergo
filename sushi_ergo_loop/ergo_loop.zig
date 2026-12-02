//! Looped decoder export (`--loop <dir>`, `--loop-depth T`) for Amazon Ergo (`model_type == "ergo"`),
//! modeled directly on `src/dsv41/dsv41_loop.zig` (beamivalice/sushi#280).
//!
//! Key architectural differences from `dsv41_loop.zig` handled here:
//!   1. Single-stream FP32 gated residual (`hc == 1`, `dim == 8192`): `entryReference` and `cdReference`
//!      operate directly on `[rows, dim]` FP32 before `attention_norm` rounds to BF16.
//!   2. 3:1 Hybrid SWA-512 + Global NoPE KV cache inside the core (`isLocalLayer(li, global_every)`
//!      is `(li + 1) % global_every != 0`):
//!        * Local core layers (`3/4` of core) allocate one extra 512-row ring per pass `q >= 1`
//!          (`extraLocalRings`, billed in `Config.stateFixedBytes`).
//!        * Global NoPE core layers (`1/4` of core, `(li + 1) % 4 == 0`) allocate one extra full
//!          causal KV store per pass `q >= 1` (`extraGlobalStores`, billed in
//!          `Config.stateBytesPerToken` and captured in prefix-cache restore points).
const std = @import("std");
const lora = @import("ergo_lora.zig");

pub const format = "sushi-ergo-loop-v1";
pub const max_depth = 8;
pub const max_dim = 65536;
pub const max_entry_rank = 4096;
const max_json_bytes = 1 << 20;
const max_entry_bytes = 1 << 30;

pub const Round = enum { trainer, sushi };

pub const Meta = struct {
    core_start: u32,
    core_end: u32,
    /// Trained passes: pass p >= passes reuses entry `passes - 1` (`_clamp_slot`).
    passes: u32,
    entry_rank: u32,
    dim: u32,
    hc: u32,
    lora_scale: f32,
    round: Round,
    control: bool,
    entry_sha256: [32]u8,
    has_core: bool,
    has_coda: bool,

    pub fn coreLen(self: Meta) u32 {
        return self.core_end - self.core_start;
    }

    pub fn entryOf(self: Meta, pass: usize) usize {
        return @min(pass, self.passes - 1);
    }

    /// Count of local SWA-512 layers inside `[core_start, core_end)` (`(li + 1) % global_every != 0`).
    pub fn coreLocalCount(self: Meta, global_every: u32) usize {
        var n: usize = 0;
        var li = self.core_start;
        while (li < self.core_end) : (li += 1) {
            if (isLocalLayer(li, global_every)) n += 1;
        }
        return n;
    }

    /// Count of global causal NoPE layers inside `[core_start, core_end)` (`(li + 1) % global_every == 0`).
    pub fn coreGlobalCount(self: Meta, global_every: u32) usize {
        return @as(usize, self.coreLen()) - self.coreLocalCount(global_every);
    }
};

pub fn isLocalLayer(layer_id: u32, global_every: u32) bool {
    std.debug.assert(global_every > 0);
    return (layer_id + 1) % global_every != 0;
}

/// Ordinal of local core layer `li` among local layers in `[mt.core_start, mt.core_end)`.
pub fn localCoreOrdinal(mt: Meta, global_every: u32, li: u32) usize {
    std.debug.assert(li >= mt.core_start and li < mt.core_end and isLocalLayer(li, global_every));
    var ord: usize = 0;
    var k = mt.core_start;
    while (k < li) : (k += 1) {
        if (isLocalLayer(k, global_every)) ord += 1;
    }
    return ord;
}

/// Ordinal of global NoPE core layer `li` among global layers in `[mt.core_start, mt.core_end)`.
pub fn globalCoreOrdinal(mt: Meta, global_every: u32, li: u32) usize {
    std.debug.assert(li >= mt.core_start and li < mt.core_end and !isLocalLayer(li, global_every));
    var ord: usize = 0;
    var k = mt.core_start;
    while (k < li) : (k += 1) {
        if (!isLocalLayer(k, global_every)) ord += 1;
    }
    return ord;
}

/// Index into `State.local_rings` for local core layer `li` (`base_local_slot` in pass 0) on pass `q`.
pub fn passLocalRing(mt: Meta, global_every: u32, base_local_rings: usize, base_local_slot: usize, q: usize, li: u32) usize {
    if (q == 0) return base_local_slot;
    const per_pass = mt.coreLocalCount(global_every);
    return base_local_rings + (q - 1) * per_pass + localCoreOrdinal(mt, global_every, li);
}

/// Index into `State.global_stores` for global NoPE core layer `li` (`base_global_slot` in pass 0) on pass `q`.
pub fn passGlobalStore(mt: Meta, global_every: u32, base_global_stores: usize, base_global_slot: usize, q: usize, li: u32) usize {
    if (q == 0) return base_global_slot;
    const per_pass = mt.coreGlobalCount(global_every);
    return base_global_stores + (q - 1) * per_pass + globalCoreOrdinal(mt, global_every, li);
}

/// Total layer visits of one forward at `depth_t` passes over `layers` backbone layers.
pub fn visits(mt: Meta, depth_t: usize, layers: usize) usize {
    return layers + (depth_t - 1) * mt.coreLen();
}

pub fn visitLayer(mt: Meta, depth_t: usize, v: usize) usize {
    const cs: usize = mt.core_start;
    const n: usize = mt.coreLen();
    if (v < cs) return v;
    if (v < cs + depth_t * n) return cs + (v - cs) % n;
    return v - (depth_t - 1) * n;
}

pub fn visitOf(mt: Meta, depth_t: usize, q: usize, li: usize) usize {
    if (li < mt.core_start) return li;
    if (li < mt.core_end) return li + q * mt.coreLen();
    return li + (depth_t - 1) * mt.coreLen();
}

/// Expert-prefetch target `lead` visits ahead, or null if out of range or revisited earlier.
pub fn prefetchLayer(mt: Meta, depth_t: usize, layers: usize, v: usize, lead: usize) ?usize {
    const t = v + lead;
    if (lead == 0 or t >= visits(mt, depth_t, layers)) return null;
    const j = visitLayer(mt, depth_t, t);
    for (v..t) |w| if (visitLayer(mt, depth_t, w) == j) return null;
    return j;
}

pub var dir: ?[]const u8 = null;
pub var meta: ?Meta = null;
pub var depth_flag: u8 = 0;
pub var refused: []const u8 = "";

pub fn depth() usize {
    const mt = meta orelse return 1;
    if (depth_flag != 0) return depth_flag;
    return if (mt.control) 1 else mt.passes;
}

pub fn active() bool {
    const mt = meta orelse return false;
    return depth() > 1 or mt.control;
}

/// Extra 512-token SWA rings billed in `Config.stateFixedBytes`.
pub fn extraLocalRings(global_every: u32) usize {
    const mt = meta orelse return 0;
    return (depth() - 1) * mt.coreLocalCount(global_every);
}

/// Extra global NoPE KV stores billed in `Config.stateBytesPerToken` (`4096 B/tok` each at BF16 8 KV x 128).
pub fn extraGlobalStores(global_every: u32) usize {
    const mt = meta orelse return 0;
    return (depth() - 1) * mt.coreGlobalCount(global_every);
}

/// `--loop <dir>`: reads and validates `loop.json` immediately so invalid exports fail before weight loading.
pub fn applyDir(value: []const u8) bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = std.heap.page_allocator;
    const json_path = std.fs.path.join(gpa, &.{ value, "loop.json" }) catch return false;
    defer gpa.free(json_path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, json_path, gpa, .limited(max_json_bytes)) catch {
        refused = "no readable loop.json in the directory";
        return false;
    };
    defer gpa.free(raw);
    meta = parseMeta(gpa, raw) catch |e| {
        refused = describe(e);
        return false;
    };
    dir = value;
    return true;
}

pub fn applyDepth(value: []const u8) bool {
    const n = std.fmt.parseInt(u8, value, 10) catch return false;
    if (n < 1 or n > max_depth) return false;
    depth_flag = n;
    return true;
}

pub fn refusal(layers: usize, num_dense_blocks: usize) ?[]const u8 {
    const mt = meta orelse return if (depth_flag != 0)
        "--loop-depth needs --loop <dir>"
    else if (cd_omega != 0 or cd_ref_given)
        "--loopcd-omega and --loopcd-ref need --loop <dir>"
    else
        null;
    if (mt.core_start < num_dense_blocks) return "--loop: the export's core enters Ergo's leading dense block";
    if (mt.core_end > layers) return "--loop: the export's core runs past this model's layers";
    if (mt.control and depth() > 1) return "--loop: a control export runs at --loop-depth 1 only (its adapters are the T = 1 arm)";
    if (cd_omega != 0 and depth() < 2) return "--loopcd-omega acts between passes: it needs --loop-depth 2 or more";
    return null;
}

pub const CdRef = enum { first, prev };
pub const max_cd_omega = 4;
pub var cd_omega: f32 = 0;
pub var cd_ref: CdRef = .prev;
pub var cd_ref_given = false;

pub fn applyCdOmega(value: []const u8) bool {
    const x = std.fmt.parseFloat(f64, value) catch return false;
    if (!std.math.isFinite(x) or x < 0 or x > max_cd_omega) return false;
    cd_omega = @floatCast(x);
    return true;
}

pub fn applyCdRef(value: []const u8) bool {
    cd_ref = std.meta.stringToEnum(CdRef, value) orelse return false;
    cd_ref_given = true;
    return true;
}

pub fn cdRefPass(omega: f32, ref: CdRef, depth_t: usize) ?usize {
    if (omega == 0 or depth_t < 2) return null;
    return switch (ref) {
        .first => 0,
        .prev => depth_t - 2,
    };
}

pub fn cdApplies(thinking: bool, carries_request: bool) bool {
    return thinking or !carries_request;
}

/// Reference LoopCD-Hidden on one `[dim]` FP32 row (`eps = 1e-6`).
pub fn cdReference(out: []f32, final: []const f32, ref: []const f32, omega: f32) void {
    std.debug.assert(final.len > 0 and final.len == ref.len and out.len == final.len);
    if (omega == 0) {
        @memcpy(out, final);
        return;
    }
    const n: f64 = @floatFromInt(final.len);
    var sf: f64 = 0;
    var sh: f64 = 0;
    for (final, ref) |f, r| {
        const h = @as(f64, f) + @as(f64, omega) * (@as(f64, f) - @as(f64, r));
        sf += @as(f64, f) * f;
        sh += h * h;
    }
    const scale = @sqrt(sf / n + 1e-6) / @sqrt(sh / n + 1e-6);
    for (out, final, ref) |*o, f, r| {
        o.* = @floatCast((@as(f64, f) + @as(f64, omega) * (@as(f64, f) - @as(f64, r))) * scale);
    }
}

/// Reference WorkspaceEntry on one `[dim]` FP32 row (`hc == 1`, `eps == 1e-6`).
pub fn entryReference(
    out: []f32,
    anchor: []const f32,
    s: []const f32,
    gs: []const f32,
    gm: []const f32,
    a: []const f32,
    b: []const f32,
    rank: usize,
) void {
    const dim = anchor.len;
    std.debug.assert(dim > 0 and s.len == dim and out.len == dim and gs.len == dim and gm.len == dim);
    var zero = true;
    for (gs) |v| zero = zero and (v == 0);
    for (gm) |v| zero = zero and (v == 0);
    if (zero) {
        @memcpy(out, anchor);
        return;
    }
    const n: f64 = @floatFromInt(dim);
    var sa: f64 = 0;
    var ss: f64 = 0;
    for (anchor, s) |av, sv| {
        sa += @as(f64, av) * av;
        ss += @as(f64, sv) * sv;
    }
    const rms_a = @sqrt(sa / n + 1e-6);
    const rms_s = @sqrt(ss / n + 1e-6);
    var sns: f64 = 0;
    for (s) |sv| {
        const ns_i = @as(f64, sv) / rms_s;
        sns += ns_i * ns_i;
    }
    const rms_ns = @sqrt(sns / n + 1e-6);
    const shat_scale = rms_a / rms_ns;

    for (0..dim) |j| {
        var delta_j: f64 = 0;
        for (0..rank) |k| {
            var mid_k: f64 = 0;
            for (0..dim) |i| {
                const ns_i = @as(f64, s[i]) / rms_s;
                const na_i = @as(f64, anchor[i]) / rms_a;
                mid_k += ns_i * @as(f64, a[i * rank + k]) + na_i * @as(f64, a[(dim + i) * rank + k]);
            }
            delta_j += mid_k * @as(f64, b[k * dim + j]);
        }
        const ns_j = @as(f64, s[j]) / rms_s;
        const s_hat_j = ns_j * shat_scale;
        const t_gs = std.math.tanh(@as(f64, gs[j]));
        out[j] = @floatCast(@as(f64, anchor[j]) + t_gs * (s_hat_j - @as(f64, anchor[j])) + @as(f64, gm[j]) * delta_j);
    }
}

pub const Error = error{
    LoopFormat,
    LoopMalformed,
    LoopCore,
    LoopHcMult,
    LoopModelDim,
    LoopDenseCore,
    LoopPasses,
    LoopRound,
    LoopScale,
    LoopEntryMissing,
    LoopEntryChecksum,
    LoopEntryKeys,
    LoopEntryShape,
    LoopEntryNonFinite,
    LoopAdapterScale,
    LoopAdapterLayers,
    OutOfMemory,
};

pub fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.LoopFormat => "loop.json format is not " ++ format,
        error.LoopMalformed => "loop.json is not a JSON object with valid dimensions and fields",
        error.LoopCore => "loop.json core is not [start, end) with start < end within model layers",
        error.LoopHcMult => "loop.json hc_mult must be 1 for Ergo's single-stream FP32 residual",
        error.LoopModelDim => "loop.json hidden does not match this Ergo model's hidden_size",
        error.LoopDenseCore => "loop.json core enters Ergo's leading dense block",
        error.LoopPasses => "loop.json passes is not 2.." ++ std.fmt.comptimePrint("{d}", .{max_depth}),
        error.LoopRound => "loop.json lora_round is neither trainer nor sushi",
        error.LoopScale => "loop.json lora_scale is not a finite positive number",
        error.LoopEntryMissing => "no readable entry.safetensors in the loop directory",
        error.LoopEntryChecksum => "entry.safetensors does not match loop.json entry_sha256",
        error.LoopEntryKeys => "entry.safetensors does not hold exactly entry.p<q>.{gs,gm,a,b} for q = 1..passes-1",
        error.LoopEntryShape => "an entry tensor's shape does not fit loop.json (gates [1, dim], a [2 dim, r], b [r, dim]) or is not F32",
        error.LoopEntryNonFinite => "an entry tensor holds a NaN or an infinity",
        error.LoopAdapterScale => "an adapter's alpha / rank is not loop.json lora_scale",
        error.LoopAdapterLayers => "the core adapter names a layer outside the core, or the coda adapter one before core_end",
        error.OutOfMemory => "out of memory reading the loop export",
        else => lora.describe(err),
    };
}

fn uint(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

pub fn parseMeta(gpa: std.mem.Allocator, raw: []const u8) Error!Meta {
    const p = std.json.parseFromSlice(std.json.Value, gpa, raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMalformed,
    };
    defer p.deinit();
    if (p.value != .object) return error.LoopMalformed;
    const o = p.value.object;
    const f = o.get("format") orelse return error.LoopFormat;
    if (f != .string or !std.mem.eql(u8, f.string, format)) return error.LoopFormat;
    const core = o.get("core") orelse return error.LoopCore;
    if (core != .array or core.array.items.len != 2) return error.LoopCore;
    const cs = uint(core.array.items[0]) orelse return error.LoopCore;
    const ce = uint(core.array.items[1]) orelse return error.LoopCore;
    if (cs >= ce) return error.LoopCore;
    const hc = uint(o.get("hc_mult")) orelse return error.LoopMalformed;
    if (hc != 1) return error.LoopHcMult;
    const dim = uint(o.get("hidden")) orelse return error.LoopMalformed;
    if (dim < 1 or dim > max_dim) return error.LoopMalformed;
    const entry_rank = uint(o.get("entry_rank")) orelse return error.LoopMalformed;
    if (entry_rank < 1 or entry_rank > max_entry_rank) return error.LoopMalformed;
    const passes = uint(o.get("passes")) orelse return error.LoopPasses;
    if (passes < 2 or passes > max_depth) return error.LoopPasses;
    const rv = o.get("lora_round") orelse return error.LoopRound;
    if (rv != .string) return error.LoopRound;
    const round = std.meta.stringToEnum(Round, rv.string) orelse return error.LoopRound;
    const sv = o.get("lora_scale") orelse return error.LoopScale;
    const scale: f64 = switch (sv) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => return error.LoopScale,
    };
    if (!std.math.isFinite(scale) or scale <= 0) return error.LoopScale;
    const control = if (o.get("control")) |v| (if (v == .bool) v.bool else return error.LoopMalformed) else false;
    const sha_v = o.get("entry_sha256") orelse return error.LoopMalformed;
    if (sha_v != .string or sha_v.string.len != 64) return error.LoopMalformed;
    var sha: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&sha, sha_v.string) catch return error.LoopMalformed;
    const ad = o.get("adapters") orelse return error.LoopMalformed;
    if (ad != .object) return error.LoopMalformed;
    return .{
        .core_start = cs,
        .core_end = ce,
        .passes = passes,
        .entry_rank = entry_rank,
        .dim = dim,
        .hc = hc,
        .lora_scale = @floatCast(scale),
        .round = round,
        .control = control,
        .entry_sha256 = sha,
        .has_core = ad.object.contains("core"),
        .has_coda = ad.object.contains("coda"),
    };
}

pub const Entry = struct {
    gs: []f32,
    gm: []f32,
    a: []f32,
    b: []f32,
    zero: bool,
};

pub const Export = struct {
    gpa: std.mem.Allocator,
    meta: Meta,
    entries: []Entry,
    core: ?lora.Adapter = null,
    coda: ?lora.Adapter = null,

    pub fn deinit(self: *Export) void {
        for (self.entries) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| self.gpa.free(t);
        self.gpa.free(self.entries);
        if (self.core) |*c| c.deinit();
        if (self.coda) |*c| c.deinit();
        self.* = undefined;
    }

    pub fn digest(self: *const Export, depth_t: usize) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("sushi-ergo-loop-v1\x00");
        h.update(std.mem.asBytes(&self.meta.core_start));
        h.update(std.mem.asBytes(&self.meta.core_end));
        h.update(&[_]u8{@intFromBool(self.meta.control)});
        h.update(&self.meta.entry_sha256);
        if (self.core) |x| {
            h.update(&[_]u8{1});
            h.update(&x.sha256);
        } else {
            h.update(&[_]u8{0});
        }
        if (self.coda) |x| {
            h.update(&[_]u8{1});
            h.update(&x.sha256);
        } else {
            h.update(&[_]u8{0});
        }
        h.update(std.mem.asBytes(&self.meta.lora_scale));
        h.update(@tagName(self.meta.round));
        const d: u32 = @intCast(depth_t);
        h.update(std.mem.asBytes(&d));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }
};

/// Reads the export in `dir_path` and validates all dimensions, SHA-256s, and layer ranges against `geom`.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, geom: lora.Geometry) !Export {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMalformed;
    defer d.close(io);
    const raw = d.readFileAlloc(io, "loop.json", gpa, .limited(max_json_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMalformed,
    };
    defer gpa.free(raw);
    const mt = try parseMeta(gpa, raw);
    if (mt.dim != geom.dim) return error.LoopModelDim;
    if (mt.core_start < geom.num_dense_blocks) return error.LoopDenseCore;
    if (mt.core_end > geom.layers) return error.LoopCore;

    const payload = d.readFileAlloc(io, "entry.safetensors", gpa, .limited(max_entry_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopEntryMissing,
    };
    defer gpa.free(payload);
    var ex: Export = .{ .gpa = gpa, .meta = mt, .entries = try parseEntries(gpa, mt, payload) };
    errdefer ex.deinit();

    const sub = [2]struct { []const u8, bool, *?lora.Adapter }{
        .{ "core", mt.has_core, &ex.core },
        .{ "coda", mt.has_coda, &ex.coda },
    };
    for (sub) |s| if (s[1]) {
        const path = try std.fs.path.join(gpa, &.{ dir_path, s[0] });
        defer gpa.free(path);
        s[2].* = try lora.load(gpa, io, path, geom);
    };
    try checkAdapters(&ex, geom.layers);
    return ex;
}

pub fn checkAdapters(ex: *const Export, total_layers: usize) Error!void {
    const mt = ex.meta;
    if (ex.core) |a| {
        if (a.scale != mt.lora_scale) return error.LoopAdapterScale;
        for (a.layers) |l| if (l.index < mt.core_start or l.index >= mt.core_end) return error.LoopAdapterLayers;
    }
    if (ex.coda) |a| {
        if (a.scale != mt.lora_scale) return error.LoopAdapterScale;
        for (a.layers) |l| if (l.index < mt.core_end or l.index >= total_layers) return error.LoopAdapterLayers;
    }
}

pub fn parseEntries(gpa: std.mem.Allocator, mt: Meta, payload: []const u8) Error![]Entry {
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    if (!std.mem.eql(u8, &sha, &mt.entry_sha256)) return error.LoopEntryChecksum;
    if (payload.len < 8) return error.LoopEntryKeys;
    const hn = std.mem.readInt(u64, payload[0..8], .little);
    if (hn > max_json_bytes or hn > payload.len - 8) return error.LoopEntryKeys;
    const start: usize = 8 + @as(usize, @intCast(hn));
    const hp = std.json.parseFromSlice(std.json.Value, gpa, payload[8..start], .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopEntryKeys,
    };
    defer hp.deinit();
    if (hp.value != .object) return error.LoopEntryKeys;
    const h = hp.value.object;
    const n = mt.passes - 1;
    const count = h.count() - @as(usize, if (h.contains("__metadata__")) 1 else 0);
    if (count != 4 * n) return error.LoopEntryKeys;
    const data = payload[start..];
    const out = try gpa.alloc(Entry, n);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| gpa.free(t);
        gpa.free(out);
    }
    const D: usize = mt.dim;
    const R: usize = mt.entry_rank;
    const shapes = [4][2]usize{ .{ 1, D }, .{ 1, D }, .{ 2 * D, R }, .{ R, D } };
    const names = [4][]const u8{ "gs", "gm", "a", "b" };
    for (out, 1..) |*e, q| {
        var ts: [4][]f32 = undefined;
        var got: usize = 0;
        errdefer for (ts[0..got]) |t| gpa.free(t);
        for (names, shapes, 0..) |nm, sh, i| {
            var kb: [48]u8 = undefined;
            const k = std.fmt.bufPrint(&kb, "entry.p{d}.{s}", .{ q, nm }) catch return error.LoopEntryKeys;
            ts[i] = try readF32(gpa, h, data, k, sh);
            got += 1;
        }
        var zero = true;
        for ([_][]f32{ ts[0], ts[1] }) |t| for (t) |v| {
            zero = zero and v == 0;
        };
        e.* = .{ .gs = ts[0], .gm = ts[1], .a = ts[2], .b = ts[3], .zero = zero };
        made += 1;
    }
    return out;
}

fn readF32(gpa: std.mem.Allocator, h: std.json.ObjectMap, data: []const u8, key: []const u8, shape: [2]usize) Error![]f32 {
    const t = h.get(key) orelse return error.LoopEntryKeys;
    if (t != .object) return error.LoopEntryKeys;
    const dt = t.object.get("dtype") orelse return error.LoopEntryShape;
    if (dt != .string or !std.mem.eql(u8, dt.string, "F32")) return error.LoopEntryShape;
    const sh = t.object.get("shape") orelse return error.LoopEntryShape;
    if (sh != .array or sh.array.items.len != 2) return error.LoopEntryShape;
    const r0 = uint(sh.array.items[0]) orelse return error.LoopEntryShape;
    const c0 = uint(sh.array.items[1]) orelse return error.LoopEntryShape;
    if (r0 != shape[0] or c0 != shape[1]) return error.LoopEntryShape;
    const off = t.object.get("data_offsets") orelse return error.LoopEntryShape;
    if (off != .array or off.array.items.len != 2) return error.LoopEntryShape;
    const lo = uint(off.array.items[0]) orelse return error.LoopEntryShape;
    const hi = uint(off.array.items[1]) orelse return error.LoopEntryShape;
    const bytes: u64 = @as(u64, shape[0]) * shape[1] * 4;
    if (lo > hi or hi > data.len or hi - lo != bytes) return error.LoopEntryShape;
    const dst = try gpa.alloc(f32, shape[0] * shape[1]);
    errdefer gpa.free(dst);
    for (dst, 0..) |*v, j| {
        const x: f32 = @bitCast(std.mem.readInt(u32, data[lo + 4 * j ..][0..4], .little));
        if (!std.math.isFinite(x)) return error.LoopEntryNonFinite;
        v.* = x;
    }
    return dst;
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

pub const FakeLoop = struct {
    json: []u8,
    entry: []u8,

    pub fn deinit(self: FakeLoop, a: std.mem.Allocator) void {
        a.free(self.json);
        a.free(self.entry);
    }
};

pub fn fakeLoop(a: std.mem.Allocator, core: [2]u32, passes: u32, dim: usize, r: usize, gate: f32) !FakeLoop {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    try hdr.append(a, '{');
    const shapes = [4][2]usize{ .{ 1, dim }, .{ 1, dim }, .{ 2 * dim, r }, .{ r, dim } };
    const names = [4][]const u8{ "a", "b", "gm", "gs" };
    const order = [4]usize{ 2, 3, 1, 0 };
    for (1..passes) |q| for (names, order) |nm, t| {
        const lo = data.items.len;
        for (0..shapes[t][0] * shapes[t][1]) |j| {
            const v: f32 = if (t < 2) gate * @as(f32, @floatFromInt(q)) else 0.01 * @as(f32, @floatFromInt((j + q) % 9));
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(v), .little);
            try data.appendSlice(a, &b);
        }
        if (hdr.items.len > 1) try hdr.append(a, ',');
        try hdr.print(a, "\"entry.p{d}.{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ q, nm, shapes[t][0], shapes[t][1], lo, data.items.len });
    };
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    const entry = try a.alloc(u8, 8 + hdr.items.len + data.items.len);
    std.mem.writeInt(u64, entry[0..8], hdr.items.len, .little);
    @memcpy(entry[8 .. 8 + hdr.items.len], hdr.items);
    @memcpy(entry[8 + hdr.items.len ..], data.items);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(entry, &sha, .{});
    const hex = std.fmt.bytesToHex(sha, .lower);
    const json = try std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"core\":[{d},{d}],\"passes\":{d},\"entry_rank\":{d},\"hidden\":{d},\"hc_mult\":1,\"lora_rank\":2,\"lora_scale\":2.0,\"lora_round\":\"trainer\",\"control\":false,\"entry_sha256\":\"{s}\",\"adapters\":{{}}}}", .{ format, core[0], core[1], passes, r, dim, &hex });
    return .{ .json = json, .entry = entry };
}

test "ergo loop: 3:1 hybrid core splits extra passes cleanly into SWA-512 rings and global NoPE KV stores" {
    const mt: Meta = .{
        .core_start = 32,
        .core_end = 48,
        .passes = 3,
        .entry_rank = 64,
        .dim = 8192,
        .hc = 1,
        .lora_scale = 2.0,
        .round = .trainer,
        .control = false,
        .entry_sha256 = @splat(0),
        .has_core = true,
        .has_coda = true,
    };
    try testing.expectEqual(@as(usize, 12), mt.coreLocalCount(4));
    try testing.expectEqual(@as(usize, 4), mt.coreGlobalCount(4));
    try testing.expectEqual(@as(usize, 48), passLocalRing(mt, 4, 48, 24, 1, 32));
    try testing.expectEqual(@as(usize, 59), passLocalRing(mt, 4, 48, 35, 1, 46));
    try testing.expectEqual(@as(usize, 60), passLocalRing(mt, 4, 48, 24, 2, 32));
    try testing.expectEqual(@as(usize, 16), passGlobalStore(mt, 4, 16, 8, 1, 35));
    try testing.expectEqual(@as(usize, 19), passGlobalStore(mt, 4, 16, 11, 1, 47));
    try testing.expectEqual(@as(usize, 20), passGlobalStore(mt, 4, 16, 8, 2, 35));
}

test "ergo loop: meta and entries parse, hc_mult != 1 and dense-layer core are refused, and zero gates return anchor" {
    const a = testing.allocator;
    const f = try fakeLoop(a, .{ 2, 6 }, 3, 8, 2, 0.25);
    defer f.deinit(a);
    const mt = try parseMeta(a, f.json);
    const es = try parseEntries(a, mt, f.entry);
    defer {
        for (es) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| a.free(t);
        a.free(es);
    }
    try testing.expectEqual(@as(usize, 2), es.len);
    try testing.expect(!es[0].zero);

    const bad_hc = try std.mem.replaceOwned(u8, a, f.json, "\"hc_mult\":1", "\"hc_mult\":4");
    defer a.free(bad_hc);
    try testing.expectError(error.LoopHcMult, parseMeta(a, bad_hc));

    const anc = [_]f32{ 1.5, -2.0, 0.5, 3.0 };
    const s = [_]f32{ -0.5, 4.0, 1.0, -1.0 };
    const z4 = [_]f32{ 0, 0, 0, 0 };
    const dummy_a = [_]f32{0.1} ** 16;
    const dummy_b = [_]f32{0.1} ** 8;
    var out: [4]f32 = undefined;
    entryReference(&out, &anc, &s, &z4, &z4, &dummy_a, &dummy_b, 2);
    try testing.expectEqualSlices(f32, &anc, &out);
}
