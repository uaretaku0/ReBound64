const LEAF_FLAG: u32 = 0x80000000u;
const PLANE_D_MAX: f32 = 0.875;
const TREE_CAPACITY_F: f32 = 1024.0;
const PI: f32 = 3.14159265;
const INV_PI: f32 = 0.31830989;
const MAX_TOTAL_BOUNCES: u32 = 6u;

const FLAG_BINNING_ENABLED: u32 = 1u << 1u;
const FLAG_CACHE_ENABLED: u32 = 1u << 2u;
const FLAG_RESTIR_ENABLED: u32 = 1u << 3u;
const FLAG_SVGF_ENABLED: u32 = 1u << 4u;
const FLAG_RT_MODE: u32 = 1u << 5u;

const COUNTER_LIVE_BASE: u32 = 0u;
const COUNTER_HIT_BASE: u32 = 8u;
const COUNTER_MISS_BASE: u32 = 16u;
const COUNTER_SHADOW_BASE: u32 = 24u;
const COUNTER_CACHE_HITS: u32 = 30u;
const COUNTER_CACHE_QUERIES: u32 = 31u;

// RayState high-16 flags:
const RAY_FLAG_PREV_SPECULAR: u32 = 1u << 0u;
const RAY_FLAG_PRIMARY_DIFFUSE: u32 = 1u << 1u;
const RAY_FLAG_PRIMARY_SPECULAR: u32 = 1u << 2u;
const RAY_EXT_SHIFT: u32 = 3u;
const RAY_EXT_MASK: u32 = 3u;

// ShadowRay channel tags packed into bits 28..29 of payload.z:
const CH_DIFF_DIR: u32 = 0u;
const CH_GI_IND: u32 = 1u;
const CH_SPEC: u32 = 2u;
const CACHE_SLOT_MASK: u32 = 0x0FFFFFFFu;
const CACHE_INVALID: u32 = 0x0FFFFFFFu; // fits alongside 2-bit channel tag

struct Node64 {
    mask_lo: u32,
    mask_hi: u32,
    child_ptr: u32,
    coarse_sdf: u32,
}

struct CellGeo {
    packed_normal_d: u32,
}

struct CellMat {
    albedo_roughness: u32,
    emission_metallic: u32,
}

struct RayGeo {
    orig_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
}

struct RayState {
    pixel_idx: u32,
    throughput_rg: u32,
    throughput_b_flags: u32,
    rng_state: u32,
    pdf_prev: f32,
    parent_cache_slot: u32,
}

struct HitRecord {
    t: f32,
    cell_index: u32,
    normal_oct: u32,
    ray_id: u32,
}

struct ShadowRay {
    orig_tmax: vec4<f32>,
    dir_contrib_rg: vec4<f32>,
    payload: vec4<u32>,
}

struct Reservoir {
    sample_pos_m: vec4<f32>,
    sample_norm_wsum: vec4<f32>,
    sample_rad_w: vec4<f32>,
}

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    light_pos: vec4<f32>,    // xyz = center, w = intensity
    light_size: vec4<f32>,   // xyz = half_extents, w = elapsed_time
    light_color: vec4<f32>,  // xyz = RGB emission, w = cache_min_alpha
    light_dir: vec4<f32>,    // xyz = emission normal, w = is_dynamic_light (0/1)
    params0: vec4<u32>, // x = width, y = height, z = active_res, w = debug_mode
    params1: vec4<u32>, // x = frame_index, y = flags, z = max_bounces, w = accum_count
    params2: vec4<f32>, // x = world_size, y = cell_size, z = tan_half_fov, w = aspect
}

struct BounceUniforms {
    bounce: u32,
    use_sorted: u32,
    bin_enabled: u32,
    _pad: u32,
}

struct AtrousUniforms {
    step_size: u32,
    is_final: u32,
    _pad0: u32,
    _pad1: u32,
}

fn pack_throughput(tp: vec3<f32>, flags: u32) -> vec2<u32> {
    let rg = pack2x16float(tp.rg);
    let b16 = pack2x16float(vec2<f32>(tp.b, 0.0)) & 0xFFFFu;
    let bf = b16 | ((flags & 0xFFFFu) << 16u);
    return vec2<u32>(rg, bf);
}

fn unpack_throughput(rg: u32, bf: u32) -> vec3<f32> {
    let v_rg = unpack2x16float(rg);
    let v_b = unpack2x16float(bf & 0xFFFFu).x;
    return vec3<f32>(v_rg.x, v_rg.y, v_b);
}

fn unpack_ray_flags(bf: u32) -> u32 {
    return bf >> 16u;
}

fn unpack_rgb_f16(rg: u32, b_word: u32) -> vec3<f32> {
    let v_rg = unpack2x16float(rg);
    let v_b = unpack2x16float(b_word & 0xFFFFu).x;
    return vec3<f32>(v_rg.x, v_rg.y, v_b);
}

fn unpack_oct12_shared(packed: u32) -> vec3<f32> {
    let ix = f32(packed & 0x0FFFu) * (1.0 / 4095.0);
    let iy = f32((packed >> 12u) & 0x0FFFu) * (1.0 / 4095.0);
    let ox = ix * 2.0 - 1.0;
    let oy = iy * 2.0 - 1.0;
    let oz = 1.0 - abs(ox) - abs(oy);
    var x = ox;
    var y = oy;
    if (oz < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        x = (1.0 - abs(oy)) * sx;
        y = (1.0 - abs(ox)) * sy;
    }
    return normalize(vec3<f32>(x, y, oz));
}

fn unpack_rgba8_shared(v: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(v & 0xFFu),
        f32((v >> 8u) & 0xFFu),
        f32((v >> 16u) & 0xFFu),
        f32((v >> 24u) & 0xFFu),
    ) * (1.0 / 255.0);
}

fn pcg_hash(v_in: u32) -> u32 {
    var state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_next_u32(state: ptr<function, u32>) -> u32 {
    *state = pcg_hash(*state);
    return *state;
}

fn rng_next_f32(state: ptr<function, u32>) -> f32 {
    return f32(rng_next_u32(state) >> 8u) * (1.0 / 16777216.0);
}

fn r2_jitter(frame: u32) -> vec2<f32> {
    let g = 1.32471795724;
    let a1 = 1.0 / g;
    let a2 = 1.0 / (g * g);
    let n = f32(frame + 1u);
    return fract(vec2<f32>(0.5) + n * vec2<f32>(a1, a2)) - vec2<f32>(0.5);
}

// Laine-Karras Owen-style hash scrambling for low-discrepancy Sobol sequences.
fn laine_karras_perm(x_in: u32, seed: u32) -> u32 {
    var x = x_in + seed;
    x ^= x * 0x6C50B47Cu;
    x ^= x * 0xB82F1E52u;
    x ^= x * 0xC7AFE638u;
    x ^= x * 0x8D22F6E6u;
    return x;
}

// 2D Owen-scrambled Sobol sample (10-bit Gray/direction-matrix period = 1024 frames).
fn sobol_2d_owen(sample_idx: u32, seed: u32) -> vec2<f32> {
    let s = sample_idx & 0x3FFu;
    let d0 = reverseBits(s);
    var d1 = 0u;
    var v = 0x80000000u;
    var tmp = s;
    for (var bit = 0u; bit < 10u; bit += 1u) {
        if ((tmp & 1u) != 0u) {
            d1 ^= v;
        }
        v ^= v >> 1u;
        tmp >>= 1u;
    }
    let i0 = laine_karras_perm(d0, seed ^ 0x168029A1u);
    let i1 = laine_karras_perm(reverseBits(d1), seed ^ 0x9E3779B9u);
    return vec2<f32>(f32(i0 >> 8u), f32(i1 >> 8u)) * (1.0 / 16777216.0);
}

fn sky_color(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3<f32>(0.025, 0.03, 0.042), vec3<f32>(0.09, 0.12, 0.18), t);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn oct_encode_01(n: vec3<f32>) -> vec2<f32> {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / max(l1, 1e-8);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn pack_oct12_dir(n_in: vec3<f32>) -> u32 {
    let o = oct_encode_01(normalize(n_in));
    let ix = u32(round(o.x * 4095.0)) & 0x0FFFu;
    let iy = u32(round(o.y * 4095.0)) & 0x0FFFu;
    return ix | (iy << 12u);
}

fn morton_expand2(v_in: u32) -> u32 {
    let v = v_in & 3u;
    return (v & 1u) | ((v & 2u) << 2u);
}

fn compute_bin_id(origin: vec3<f32>, dir: vec3<f32>, world_size: f32) -> u32 {
    let oct = oct_encode_01(dir);
    let dx = min(u32(oct.x * 4.0), 3u);
    let dy = min(u32(oct.y * 4.0), 3u);
    let dir_bits = (dy << 2u) | dx;
    let norm_p = clamp(origin / world_size, vec3<f32>(0.0), vec3<f32>(0.9999));
    let pq = vec3<u32>(norm_p * 4.0);
    let morton6 = morton_expand2(pq.x) | (morton_expand2(pq.y) << 1u) | (morton_expand2(pq.z) << 2u);
    let spatial_bits = (morton6 >> 2u) & 0x0Fu;
    return (spatial_bits << 4u) | dir_bits;
}

fn bin_debug_color(bin_id: u32) -> vec3<f32> {
    let h = pcg_hash(bin_id * 73856093u + 19349663u);
    let r = f32((h >> 0u) & 0xFFu) * (1.0 / 255.0);
    let g = f32((h >> 8u) & 0xFFu) * (1.0 / 255.0);
    let b = f32((h >> 16u) & 0xFFu) * (1.0 / 255.0);
    let c = vec3<f32>(r, g, b);
    return clamp(c * c * 1.15, vec3<f32>(0.02), vec3<f32>(0.92));
}

fn reproject_prev_uv(world_pos: vec3<f32>, prev_vp: mat4x4<f32>, w: u32, h: u32) -> vec2<i32> {
    let clip = prev_vp * vec4<f32>(world_pos, 1.0);
    if (clip.w <= 1e-4) {
        return vec2<i32>(-1, -1);
    }
    let ndc = clip.xy / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) {
        return vec2<i32>(-1, -1);
    }
    return vec2<i32>(i32(uv.x * f32(w)), i32(uv.y * f32(h)));
}

fn geom_consistent(pos_a: vec3<f32>, n_a: vec3<f32>, t_a: f32, pos_b: vec3<f32>, n_b: vec3<f32>, t_b: f32) -> bool {
    if (t_a < 0.0 || t_b < 0.0) {
        return false;
    }
    if (dot(n_a, n_b) < 0.90) {
        return false;
    }
    let plane_dist = abs(dot(pos_a - pos_b, n_a));
    let thresh = max(0.03 * max(t_a, 0.5), 0.05);
    return plane_dist <= thresh;
}
