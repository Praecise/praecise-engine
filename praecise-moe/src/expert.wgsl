// Specialize once per format pair and activation. Keeping these as runtime
// branches makes even the dense inner loop carry all dequantization code.
override up_kind: u32 = 0u;
override gate_kind: u32 = 0u;
override activation: u32 = 0u;
struct Dims { k: u32, m: u32 };
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> gate: array<u32>;
var<workgroup> partial: array<vec2<f32>, 128>;

// Read little-endian GGUF weights. The 34 and 210 byte blocks alternate
// between the two 16-bit lanes of the containing word.
fn word_at(idx: u32, is_gate: bool) -> u32 {
    if (is_gate) { return gate[idx]; }
    return w[idx];
}

fn byte_at(pos: u32, is_gate: bool) -> u32 {
    return (word_at(pos >> 2u, is_gate) >> (8u * (pos & 3u))) & 255u;
}

fn signed_byte(pos: u32, is_gate: bool) -> f32 {
    return f32(i32(byte_at(pos, is_gate) << 24u) >> 24u);
}

fn half_at(pos: u32, is_gate: bool) -> f32 {
    return unpack2x16float(word_at(pos >> 2u, is_gate))[(pos >> 1u) & 1u];
}

fn weight(index: u32, format: u32, is_gate: bool) -> f32 {
    if (format == 0u) { return bitcast<f32>(word_at(index, is_gate)); }
    if (format == 8u) {
        let start = (index >> 5u) * 34u;
        return half_at(start, is_gate) * signed_byte(start + 2u + (index & 31u), is_gate);
    }
    let block = index >> 8u;
    let offset = index & 255u;
    let lane = offset & 31u;
    if (format == 4u) {
        let start = block * 144u;
        let scales = unpack2x16float(word_at(start >> 2u, is_gate));
        let group = offset >> 5u;
        let k = start + 4u + (group & 3u);
        let a = byte_at(k, is_gate);
        let b = byte_at(k + 4u, is_gate);
        let c = byte_at(k + 8u, is_gate);
        let scale = select(a & 63u, (c & 15u) | ((a >> 6u) << 4u), group >= 4u);
        let minimum = select(b & 63u, (c >> 4u) | ((b >> 6u) << 4u), group >= 4u);
        let bits = byte_at(start + 16u + (group >> 1u) * 32u + lane, is_gate);
        let q = (bits >> (4u * (group & 1u))) & 15u;
        return scales.x * f32(scale * q) - scales.y * f32(minimum);
    }
    // Q6_K stores four groups of 32 in each 128-weight half-block.
    let start = block * 210u;
    let side = offset >> 7u;
    let group = (offset >> 5u) & 3u;
    let lo = byte_at(start + side * 64u + (offset & 63u), is_gate);
    let hi = byte_at(start + 128u + side * 32u + lane, is_gate);
    let q = ((lo >> (4u * (group >> 1u))) & 15u) | (((hi >> (group * 2u)) & 3u) << 4u);
    let scale = signed_byte(start + 192u + (offset >> 4u), is_gate);
    return half_at(start + 208u, is_gate) * scale * f32(i32(q) - 32);
}

@compute @workgroup_size(32, 4)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) lane: vec3<u32>,
        @builtin(local_invocation_index) idx: u32) {
    let i = group.x;
    let j = group.y * 4u + lane.y;
    var acc = vec2<f32>(0.0);
    // Tail lanes still participate in every barrier.
    if (j < dims.m) {
        for (var t = lane.x; t < dims.k; t += 32u) {
            let v = x[i * dims.k + t];
            let wi = j * dims.k + t;
            acc.x += v * weight(wi, up_kind, false);
            if (activation == 1u) { acc.y += v * weight(wi, gate_kind, true); }
        }
    }
    partial[idx] = acc;
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if (lane.x < stride) {
            partial[idx] += partial[idx + stride];
        }
    }
    if (lane.x == 0u && j < dims.m) {
        let v = partial[idx];
        var result = v.x;
        if (activation == 1u) { result *= v.y / (1.0 + exp(-v.y)); }
        if (activation == 2u) { let r = max(0.0, v.x); result = r * r; }
        y[i * dims.m + j] = result;
    }
}
