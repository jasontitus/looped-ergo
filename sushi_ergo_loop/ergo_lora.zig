//! LoRA adapters for Amazon Ergo (`--lora <dir>` and `--loop <dir>` `core/` + `coda/`),
//! modeled directly on `src/dsv41/dsv41_lora.zig` (beamivalice/sushi#280).
//!
//! Targets match Ergo's exact sublayer projections (`vllm/models/ergo/nvidia/{attention,moe}.py`):
//!   * Attention: `wqkv` (`[dim, q_out + 2*kv_out]`), or split `wq` (`[dim, q_out]`),
//!     `wk` (`[dim, kv_out]`), `wv` (`[dim, kv_out]`), `wkv` (`[dim, 2*kv_out]`), and
//!     `wo` (`[q_out, dim]`).
//!   * MoE router (`L >= num_dense_blocks`): `router` (`blocks.{L}.feed_forward.gate_kernel`,
//!     `[dim, num_experts]`), added in FP32 to router logits before sigmoid top-8 selection.
//!   * Shared expert (`L >= num_dense_blocks`, non-gated ReLU²): `shexp_up`
//!     (`shared_up_proj`, `[dim, shared_inter]`) and `shexp_down` (`shared_down_proj`,
//!     `[shared_inter, dim]`).
//!   * Optional shared-across-experts routed targets (`L >= num_dense_blocks`): `rexp_up`
//!     (`[dim, moe_inter]`), `rexp_down` (`[moe_inter, dim]`).
//!
//! Every file, checksum, dtype, shape, finiteness, and byte-offset tiling invariant is
//! verified before returning an `Adapter`.
const std = @import("std");

pub const format = "exl3-mlx-ergo-short-text-v1";
pub const format_wide = format ++ "-wide1";
pub const engine_semantics = "ergo-fp32-gated-residual-hybrid-swa-nope-v1";
pub const routed_semantics = "shared-across-experts";
pub const max_rank = 128;
const max_config_bytes = 1 << 20;
const max_payload_bytes = 1 << 30;

/// Sorted target names (`targets` in `adapter_config.json`).
pub const Target = enum(u4) {
    rexp_down,
    rexp_up,
    router,
    shexp_down,
    shexp_up,
    wk,
    wkv,
    wo,
    wq,
    wqkv,
    wv,

    pub fn isMoeOnly(self: Target) bool {
        return switch (self) {
            .router, .shexp_up, .shexp_down, .rexp_up, .rexp_down => true,
            .wqkv, .wq, .wk, .wv, .wkv, .wo => false,
        };
    }
};
pub const TargetSet = std.EnumSet(Target);

pub const Tensor = struct {
    data: []f32,
    rows: usize,
    cols: usize,
    /// True iff every value is `0.0` (a zero `B` makes the pair a runtime no-op).
    zero: bool,
};

pub const Pair = struct { a: Tensor, b: Tensor };

pub const Layer = struct {
    index: u32,
    wqkv: ?Pair = null,
    wq: ?Pair = null,
    wk: ?Pair = null,
    wv: ?Pair = null,
    wkv: ?Pair = null,
    wo: ?Pair = null,
    router: ?Pair = null,
    shexp_up: ?Pair = null,
    shexp_down: ?Pair = null,
    rexp_up: ?Pair = null,
    rexp_down: ?Pair = null,

    pub fn pairs(self: *const Layer) [11]?Pair {
        return .{
            self.wqkv,     self.wq,       self.wk,      self.wv,      self.wkv, self.wo,
            self.router,   self.shexp_up, self.shexp_down, self.rexp_up, self.rexp_down,
        };
    }

    pub fn tensors(self: *const Layer, out: *[22]Tensor) []Tensor {
        var n: usize = 0;
        for (self.pairs()) |op| if (op) |p| {
            out[n] = p.a;
            out[n + 1] = p.b;
            n += 2;
        };
        return out[0..n];
    }
};

pub const Geometry = struct {
    dim: usize,                  // 8192
    q_out: usize,                // 64 * 128 = 8192
    kv_out: usize,               // 8 * 128 = 1024
    num_experts: usize,          // 256
    shared_inter: usize,         // 8192
    moe_inter: usize,            // 4096
    layers: usize,               // 64
    num_dense_blocks: usize = 1, // Layer 0 is dense ErgoMLP

    pub fn of(c: anytype) Geometry {
        return .{
            .dim = c.dim,
            .q_out = @as(usize, c.heads) * c.head_dim,
            .kv_out = @as(usize, c.kv_heads) * c.head_dim,
            .num_experts = c.num_experts,
            .shared_inter = c.shared_inter,
            .moe_inter = c.moe_inter,
            .layers = c.layers,
            .num_dense_blocks = c.num_dense_blocks,
        };
    }

    pub fn shape(self: Geometry, t: Target) [2]usize {
        return switch (t) {
            .wqkv => .{ self.dim, self.q_out + 2 * self.kv_out },
            .wq => .{ self.dim, self.q_out },
            .wk, .wv => .{ self.dim, self.kv_out },
            .wkv => .{ self.dim, 2 * self.kv_out },
            .wo => .{ self.q_out, self.dim },
            .router => .{ self.dim, self.num_experts },
            .shexp_up => .{ self.dim, self.shared_inter },
            .shexp_down => .{ self.shared_inter, self.dim },
            .rexp_up => .{ self.dim, self.moe_inter },
            .rexp_down => .{ self.moe_inter, self.dim },
        };
    }
};

pub fn keyPrefix(buf: []u8, layer: usize, t: Target) ![]const u8 {
    return switch (t) {
        .wqkv, .wq, .wk, .wv, .wkv, .wo => std.fmt.bufPrint(buf, "blocks.{d}.attention.{s}", .{ layer, @tagName(t) }),
        .router => std.fmt.bufPrint(buf, "blocks.{d}.feed_forward.gate_kernel", .{layer}),
        .shexp_up => std.fmt.bufPrint(buf, "blocks.{d}.feed_forward.shared_up_proj", .{layer}),
        .shexp_down => std.fmt.bufPrint(buf, "blocks.{d}.feed_forward.shared_down_proj", .{layer}),
        .rexp_up => std.fmt.bufPrint(buf, "blocks.{d}.feed_forward.experts_shared.up_proj", .{layer}),
        .rexp_down => std.fmt.bufPrint(buf, "blocks.{d}.feed_forward.experts_shared.down_proj", .{layer}),
    };
}

pub const Adapter = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    alpha: f64,
    /// `f32(alpha / rank)` applied at runtime.
    scale: f32,
    /// Sorted ascending by layer index.
    layers: []Layer,
    /// SHA-256 of `adapter.safetensors`.
    sha256: [32]u8,
    targets: TargetSet = TargetSet.initMany(&.{ .wo, .wqkv }),

    pub fn deinit(self: *Adapter) void {
        var buf: [22]Tensor = undefined;
        for (self.layers) |*l| for (l.tensors(&buf)) |t| self.gpa.free(t.data);
        self.gpa.free(self.layers);
        self.* = undefined;
    }

    pub fn digest(self: *const Adapter) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("sushi-ergo-lora-v1\x00");
        h.update(&self.sha256);
        h.update(std.mem.asBytes(&self.scale));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }

    pub fn residentBytes(self: *const Adapter) u64 {
        var n: u64 = 0;
        var buf: [22]Tensor = undefined;
        for (self.layers) |*l| for (l.tensors(&buf)) |t| {
            n += t.data.len * @sizeOf(f32);
        };
        return n;
    }

    pub fn isZero(self: *const Adapter) bool {
        var buf: [22]Tensor = undefined;
        for (self.layers) |*l| {
            const ts = l.tensors(&buf);
            var i: usize = 1;
            while (i < ts.len) : (i += 2) if (!ts[i].zero) return false;
        }
        return true;
    }

    pub fn hasRouted(self: *const Adapter) bool {
        return self.targets.contains(.rexp_up) or self.targets.contains(.rexp_down);
    }
};

pub const Error = error{
    LoraConfigMissing,
    LoraPayloadMissing,
    LoraConfigMalformed,
    LoraFormat,
    LoraEngineSemantics,
    LoraActivationMode,
    LoraRank,
    LoraAlpha,
    LoraLayers,
    LoraLayerOutOfRange,
    LoraDenseLayerMoeTarget,
    LoraExpertLayers,
    LoraTargets,
    LoraRoutedConfig,
    LoraChecksumMissing,
    LoraChecksum,
    LoraTrainerState,
    LoraPayloadMalformed,
    LoraKeys,
    LoraDtype,
    LoraShape,
    LoraOffsets,
    LoraNonFinite,
    OutOfMemory,
};

pub fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.LoraConfigMissing => "no readable adapter_config.json in the adapter directory",
        error.LoraPayloadMissing => "no readable adapter.safetensors in the adapter directory",
        error.LoraConfigMalformed => "adapter_config.json is not a JSON object with the trainer's fields",
        error.LoraFormat => "adapter_config.json format is neither " ++ format ++ " nor " ++ format_wide,
        error.LoraEngineSemantics => "adapter_config.json engine_semantics is not " ++ engine_semantics,
        error.LoraActivationMode => "adapter_config.json activation_mode is not checkpoint",
        error.LoraRank => "adapter_config.json rank is not an integer in 1..128",
        error.LoraAlpha => "adapter_config.json alpha is not a finite positive number",
        error.LoraLayers => "adapter_config.json adapter_layers is not a non-empty list of distinct layer indices",
        error.LoraLayerOutOfRange => "adapter_config.json names a layer this model does not have",
        error.LoraDenseLayerMoeTarget => "adapter_config.json applies an MoE target (router/shexp/rexp) to Ergo's leading dense block",
        error.LoraExpertLayers => "the adapter trains routed experts without the " ++ format_wide ++ " format",
        error.LoraTargets => "adapter_config.json targets must be a non-empty sorted list of known Ergo target names",
        error.LoraRoutedConfig => "adapter_config.json expert_adapter_layers / routed_expert_lora disagree with rexp_* targets",
        error.LoraChecksumMissing => "adapter_config.json carries no adapter_sha256",
        error.LoraChecksum => "adapter.safetensors does not match adapter_sha256 of adapter_config.json",
        error.LoraTrainerState => "trainer_state.json checksums disagree with the adapter files",
        error.LoraPayloadMalformed => "adapter.safetensors is not a valid safetensors file",
        error.LoraKeys => "adapter.safetensors does not hold exactly the lora_a/lora_b of every target on every adapter layer",
        error.LoraDtype => "an adapter tensor is not F32",
        error.LoraShape => "an adapter tensor's shape does not fit the rank and this model's projection",
        error.LoraOffsets => "adapter.safetensors tensor data overlaps, leaves gaps, or runs past the file",
        error.LoraNonFinite => "an adapter tensor holds a NaN or an infinity",
        error.OutOfMemory => "out of memory reading the adapter",
        else => "the adapter could not be read",
    };
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, geom: Geometry) Error!Adapter {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoraConfigMissing;
    defer dir.close(io);
    const config = dir.readFileAlloc(io, "adapter_config.json", gpa, .limited(max_config_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraConfigMissing,
    };
    defer gpa.free(config);
    const payload = dir.readFileAlloc(io, "adapter.safetensors", gpa, .limited(max_payload_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraPayloadMissing,
    };
    defer gpa.free(payload);
    const state: ?[]u8 = dir.readFileAlloc(io, "trainer_state.json", gpa, .limited(max_config_bytes)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.FileNotFound => null,
        else => return error.LoraTrainerState,
    };
    defer if (state) |s| gpa.free(s);
    return parse(gpa, config, payload, state, geom);
}

fn field(obj: std.json.ObjectMap, k: []const u8) ?std.json.Value {
    return obj.get(k);
}

fn hexDigest(v: std.json.Value) ?[32]u8 {
    if (v != .string or v.string.len != 64) return null;
    var d: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&d, v.string) catch return null;
    return d;
}

fn uint(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |i| std.math.cast(u64, i),
        else => null,
    };
}

fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn parseTargets(c: std.json.ObjectMap, wide: bool) Error!TargetSet {
    const tv = field(c, "targets") orelse return if (wide) error.LoraTargets else TargetSet.initMany(&.{ .wo, .wqkv });
    if (tv != .array or tv.array.items.len == 0) return error.LoraTargets;
    var set = TargetSet.initMany(&.{});
    var prev: ?[]const u8 = null;
    for (tv.array.items) |item| {
        if (item != .string) return error.LoraTargets;
        const t = std.meta.stringToEnum(Target, item.string) orelse return error.LoraTargets;
        if (prev) |p| if (std.mem.order(u8, p, item.string) != .lt) return error.LoraTargets;
        prev = item.string;
        set.insert(t);
    }
    if (!wide) {
        // Base format accepts either omitted targets or exactly `["wo", "wqkv"]`.
        const basic = TargetSet.initMany(&.{ .wo, .wqkv });
        if (!set.eql(basic)) return error.LoraTargets;
    }
    return set;
}

const Payload = struct {
    header: std.json.ObjectMap,
    data: []const u8,
    spans: std.ArrayList([2]usize) = .empty,

    fn read(self: *Payload, gpa: std.mem.Allocator, key: []const u8, rows: usize, cols: usize, dst: []f32) Error!bool {
        const t = self.header.get(key) orelse return error.LoraKeys;
        if (t != .object) return error.LoraPayloadMalformed;
        const dt = t.object.get("dtype") orelse return error.LoraPayloadMalformed;
        if (dt != .string or !std.mem.eql(u8, dt.string, "F32")) return error.LoraDtype;
        const sh = t.object.get("shape") orelse return error.LoraPayloadMalformed;
        if (sh != .array or sh.array.items.len != 2) return error.LoraShape;
        const r = uint(sh.array.items[0]) orelse return error.LoraShape;
        const cc = uint(sh.array.items[1]) orelse return error.LoraShape;
        if (r != rows or cc != cols) return error.LoraShape;
        const off = t.object.get("data_offsets") orelse return error.LoraPayloadMalformed;
        if (off != .array or off.array.items.len != 2) return error.LoraPayloadMalformed;
        const lo = uint(off.array.items[0]) orelse return error.LoraOffsets;
        const hi = uint(off.array.items[1]) orelse return error.LoraOffsets;
        const bytes: u64 = @as(u64, rows) * cols * @sizeOf(f32);
        if (lo > hi or hi > self.data.len or hi - lo != bytes) return error.LoraOffsets;
        try self.spans.append(gpa, .{ @intCast(lo), @intCast(hi) });
        const src = self.data[@intCast(lo)..@intCast(hi)];
        var zero = true;
        for (dst, 0..) |*v, j| {
            const f: f32 = @bitCast(std.mem.readInt(u32, src[4 * j ..][0..4], .little));
            if (!std.math.isFinite(f)) return error.LoraNonFinite;
            zero = zero and f == 0;
            v.* = f;
        }
        return zero;
    }
};

fn readPair(gpa: std.mem.Allocator, p: *Payload, owned: *std.ArrayList([]f32), layer: usize, t: Target, rank: usize, geom: Geometry) Error!Pair {
    const sh = geom.shape(t);
    if (sh[0] == 0 or sh[1] == 0) return error.LoraShape;
    var out: Pair = undefined;
    var kbuf: [96]u8 = undefined;
    var nbuf: [112]u8 = undefined;
    inline for (.{ "a", "b" }, 0..) |part, i| {
        const rows = if (i == 0) sh[0] else rank;
        const cols = if (i == 0) rank else sh[1];
        const data = try gpa.alloc(f32, rows * cols);
        owned.append(gpa, data) catch |e| {
            gpa.free(data);
            return e;
        };
        const prefix = keyPrefix(&kbuf, layer, t) catch return error.LoraKeys;
        const key = std.fmt.bufPrint(&nbuf, "{s}.lora_{s}", .{ prefix, part }) catch return error.LoraKeys;
        const z = try p.read(gpa, key, rows, cols, data);
        const ten: Tensor = .{ .data = data, .rows = rows, .cols = cols, .zero = z };
        if (i == 0) out.a = ten else out.b = ten;
    }
    return out;
}

pub fn parse(gpa: std.mem.Allocator, config_json: []const u8, payload: []const u8, trainer_state: ?[]const u8, geom: Geometry) Error!Adapter {
    const cp = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraConfigMalformed,
    };
    defer cp.deinit();
    if (cp.value != .object) return error.LoraConfigMalformed;
    const c = cp.value.object;

    const fmt_v = field(c, "format") orelse return error.LoraFormat;
    if (fmt_v != .string) return error.LoraFormat;
    const wide = std.mem.eql(u8, fmt_v.string, format_wide);
    if (!wide and !std.mem.eql(u8, fmt_v.string, format)) return error.LoraFormat;
    if (field(c, "engine_semantics")) |v| if (v != .string or !std.mem.eql(u8, v.string, engine_semantics)) return error.LoraEngineSemantics;
    if (field(c, "activation_mode")) |v| if (v != .string or !std.mem.eql(u8, v.string, "checkpoint")) return error.LoraActivationMode;

    const rank64 = uint(field(c, "rank") orelse return error.LoraRank) orelse return error.LoraRank;
    if (rank64 < 1 or rank64 > max_rank) return error.LoraRank;
    const rank: usize = @intCast(rank64);
    const alpha = number(field(c, "alpha") orelse return error.LoraAlpha) orelse return error.LoraAlpha;
    if (!std.math.isFinite(alpha) or alpha <= 0) return error.LoraAlpha;

    const targets = try parseTargets(c, wide);
    const routed = targets.contains(.rexp_up) or targets.contains(.rexp_down);
    var has_moe_target = false;
    {
        var mit = targets.iterator();
        while (mit.next()) |t| has_moe_target = has_moe_target or t.isMoeOnly();
    }

    const lv = field(c, "adapter_layers") orelse return error.LoraLayers;
    if (lv != .array or lv.array.items.len == 0) return error.LoraLayers;
    var present = try gpa.alloc(bool, @max(geom.layers, 1));
    defer gpa.free(present);
    @memset(present, false);
    for (lv.array.items) |item| {
        const l = uint(item) orelse return error.LoraLayers;
        if (l >= geom.layers) return error.LoraLayerOutOfRange;
        if (has_moe_target and l < geom.num_dense_blocks) return error.LoraDenseLayerMoeTarget;
        if (present[@intCast(l)]) return error.LoraLayers;
        present[@intCast(l)] = true;
    }
    const n_layers = lv.array.items.len;

    if (field(c, "expert_adapter_layers")) |v| {
        if (v != .array) return error.LoraConfigMalformed;
        if (!wide and v.array.items.len != 0) return error.LoraExpertLayers;
        if (wide and v.array.items.len != (if (routed) n_layers else 0)) return error.LoraRoutedConfig;
        for (v.array.items, 0..) |item, i| {
            const l = uint(item) orelse return error.LoraRoutedConfig;
            if (l >= geom.layers or !present[@intCast(l)] or uint(lv.array.items[i]) != l) return error.LoraRoutedConfig;
        }
    } else if (routed) return error.LoraRoutedConfig;

    if (field(c, "routed_expert_lora")) |v| {
        if (!routed or v != .string or !std.mem.eql(u8, v.string, routed_semantics)) return error.LoraRoutedConfig;
    } else if (routed) return error.LoraRoutedConfig;

    var file_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &file_sha, .{});
    const want = hexDigest(field(c, "adapter_sha256") orelse return error.LoraChecksumMissing) orelse return error.LoraChecksumMissing;
    if (!std.mem.eql(u8, &want, &file_sha)) return error.LoraChecksum;
    if (trainer_state) |raw| try checkTrainerState(gpa, raw, config_json, file_sha);

    if (payload.len < 8) return error.LoraPayloadMalformed;
    const hn = std.mem.readInt(u64, payload[0..8], .little);
    if (hn > max_config_bytes or hn > payload.len - 8) return error.LoraPayloadMalformed;
    const start: usize = 8 + @as(usize, @intCast(hn));
    const hp = std.json.parseFromSlice(std.json.Value, gpa, payload[8..start], .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraPayloadMalformed,
    };
    defer hp.deinit();
    if (hp.value != .object) return error.LoraPayloadMalformed;
    const h = hp.value.object;
    const per_layer: usize = 2 * targets.count();
    const count = h.count() - @as(usize, if (h.contains("__metadata__")) 1 else 0);
    if (count != per_layer * n_layers) return error.LoraKeys;

    var pl: Payload = .{ .header = h, .data = payload[start..] };
    defer pl.spans.deinit(gpa);
    var owned: std.ArrayList([]f32) = .empty;
    defer owned.deinit(gpa);
    errdefer for (owned.items) |d| gpa.free(d);
    const layers = try gpa.alloc(Layer, n_layers);
    errdefer gpa.free(layers);

    var li: usize = 0;
    for (present, 0..) |on, layer| {
        if (!on) continue;
        var ly: Layer = .{ .index = @intCast(layer) };
        var tit = targets.iterator();
        while (tit.next()) |t| {
            const pr = try readPair(gpa, &pl, &owned, layer, t, rank, geom);
            switch (t) {
                .wqkv => ly.wqkv = pr,
                .wq => ly.wq = pr,
                .wk => ly.wk = pr,
                .wv => ly.wv = pr,
                .wkv => ly.wkv = pr,
                .wo => ly.wo = pr,
                .router => ly.router = pr,
                .shexp_up => ly.shexp_up = pr,
                .shexp_down => ly.shexp_down = pr,
                .rexp_up => ly.rexp_up = pr,
                .rexp_down => ly.rexp_down = pr,
            }
        }
        layers[li] = ly;
        li += 1;
    }

    // Verify exact non-overlapping, gap-free byte tiling of `adapter.safetensors`.
    std.mem.sort([2]usize, pl.spans.items, {}, struct {
        fn less(_: void, x: [2]usize, y: [2]usize) bool {
            return x[0] < y[0];
        }
    }.less);
    var cursor: usize = 0;
    for (pl.spans.items) |s| {
        if (s[0] != cursor) return error.LoraOffsets;
        cursor = s[1];
    }
    if (cursor != pl.data.len) return error.LoraOffsets;

    return .{
        .gpa = gpa,
        .rank = @intCast(rank),
        .alpha = alpha,
        .scale = @floatCast(alpha / @as(f64, @floatFromInt(rank))),
        .layers = layers,
        .sha256 = file_sha,
        .targets = targets,
    };
}

fn checkTrainerState(gpa: std.mem.Allocator, raw: []const u8, config_json: []const u8, file_sha: [32]u8) Error!void {
    const p = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraTrainerState,
    };
    defer p.deinit();
    if (p.value != .object) return error.LoraTrainerState;
    const files = p.value.object.get("files") orelse return error.LoraTrainerState;
    if (files != .object) return error.LoraTrainerState;
    const ad = hexDigest(files.object.get("adapter.safetensors") orelse return error.LoraTrainerState) orelse return error.LoraTrainerState;
    if (!std.mem.eql(u8, &ad, &file_sha)) return error.LoraTrainerState;
    if (files.object.get("adapter_config.json")) |v| {
        const want = hexDigest(v) orelse return error.LoraTrainerState;
        var got: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(config_json, &got, .{});
        if (!std.mem.eql(u8, &want, &got)) return error.LoraTrainerState;
    }
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

pub const toy_geom: Geometry = .{
    .dim = 8,
    .q_out = 8,
    .kv_out = 4,
    .num_experts = 4,
    .shared_inter = 8,
    .moe_inter = 6,
    .layers = 6,
    .num_dense_blocks = 1,
};

pub const Fake = struct {
    payload: []u8,
    config: []u8,

    pub fn deinit(self: Fake) void {
        testing.allocator.free(self.payload);
        testing.allocator.free(self.config);
    }
};

pub fn fakeWide(r: usize, layers: []const u32, targets: []const Target, zero_b: bool) !Fake {
    const a = testing.allocator;
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    try hdr.append(a, '{');
    var first = true;
    var kbuf: [96]u8 = undefined;
    for (layers) |l| for (targets) |t| {
        const sh = toy_geom.shape(t);
        for ([_]bool{ false, true }) |is_b| {
            const rows = if (is_b) r else sh[0];
            const cols = if (is_b) sh[1] else r;
            const lo = data.items.len;
            for (0..rows * cols) |j| {
                const v: f32 = if (is_b and zero_b) 0 else 0.01 * @as(f32, @floatFromInt((j + l + 1) % 7 + 1));
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, @bitCast(v), .little);
                try data.appendSlice(a, &b);
            }
            if (!first) try hdr.append(a, ',');
            first = false;
            try hdr.print(a, "\"{s}.lora_{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ try keyPrefix(&kbuf, l, t), if (is_b) "b" else "a", rows, cols, lo, data.items.len });
        }
    };
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    const payload = try a.alloc(u8, 8 + hdr.items.len + data.items.len);
    std.mem.writeInt(u64, payload[0..8], hdr.items.len, .little);
    @memcpy(payload[8 .. 8 + hdr.items.len], hdr.items);
    @memcpy(payload[8 + hdr.items.len ..], data.items);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    var ll: std.ArrayList(u8) = .empty;
    defer ll.deinit(a);
    for (layers, 0..) |l, i| try ll.print(a, "{s}{d}", .{ if (i == 0) "" else ",", l });
    var tl: std.ArrayList(u8) = .empty;
    defer tl.deinit(a);
    for (targets, 0..) |t, i| try tl.print(a, "{s}\"{s}\"", .{ if (i == 0) "" else ",", @tagName(t) });
    const hex = std.fmt.bytesToHex(sha, .lower);
    const config = try std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"adapter_sha256\":\"{s}\",\"rank\":{d},\"alpha\":4.0,\"adapter_layers\":[{s}],\"targets\":[{s}],\"activation_mode\":\"checkpoint\",\"engine_semantics\":\"{s}\"}}", .{ format_wide, &hex, r, ll.items, tl.items, engine_semantics });
    return .{ .payload = payload, .config = config };
}

test "ergo lora: wide 5-site adapter parses cleanly, zero-B is detected, and MoE targets on dense layer 0 are refused" {
    const tgts = [_]Target{ .router, .shexp_down, .shexp_up, .wo, .wqkv };
    const f = try fakeWide(2, &.{ 4, 2 }, &tgts, false);
    defer f.deinit();
    var ad = try parse(testing.allocator, f.config, f.payload, null, toy_geom);
    defer ad.deinit();
    try testing.expectEqual(@as(u32, 2), ad.rank);
    try testing.expectEqual(@as(f32, 2.0), ad.scale);
    try testing.expectEqual(@as(usize, 2), ad.layers.len);
    try testing.expectEqual(@as(u32, 2), ad.layers[0].index);
    try testing.expectEqual(@as(u32, 4), ad.layers[1].index);
    try testing.expect(!ad.isZero());

    const fz = try fakeWide(2, &.{1}, &tgts, true);
    defer fz.deinit();
    var adz = try parse(testing.allocator, fz.config, fz.payload, null, toy_geom);
    defer adz.deinit();
    try testing.expect(adz.isZero());

    // Layer 0 is dense (num_dense_blocks == 1): router/shexp must be refused!
    const f_bad = try fakeWide(2, &.{0}, &tgts, false);
    defer f_bad.deinit();
    try testing.expectError(error.LoraDenseLayerMoeTarget, parse(testing.allocator, f_bad.config, f_bad.payload, null, toy_geom));
}
