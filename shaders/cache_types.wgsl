const CACHE_CAPACITY: u32 = 1048576u;
const CACHE_MASK: u32 = 1048575u;
const CACHE_PROBE_LIMIT: u32 = 8u;
const CACHE_STALE_FRAMES: u32 = 240u;
const CACHE_BASE_CELL_SIZE: f32 = 0.14;
const RAD_QUANT_SCALE: f32 = 128.0;
const RAD_QUANT_INV: f32 = 1.0 / 128.0;

struct CacheMeta {
    checksum: atomic<u32>,
    frame_and_counts: atomic<u32>, // bits 0..19: last_frame, 20..25: dir_n (0..63), 26..31: ind_n (0..63)
}

struct CacheRad {
    dir_rg: u32,
    dir_b_pad: u32,
    ind_rg: u32,
    ind_b_pad: u32,
}

struct CacheAccum {
    dir_r: atomic<u32>,
    dir_g: atomic<u32>,
    dir_b: atomic<u32>,
    dir_cnt: atomic<u32>,
    ind_r: atomic<u32>,
    ind_g: atomic<u32>,
    ind_b: atomic<u32>,
    ind_cnt: atomic<u32>,
}

fn cache_lod_and_size(pos: vec3<f32>, cam_pos: vec3<f32>) -> vec2<f32> {
    let dist = length(pos - cam_pos);
    let lod = clamp(floor(log2(max(dist * 0.35, 1.0))), 0.0, 4.0);
    let cell_w = CACHE_BASE_CELL_SIZE * exp2(lod);
    return vec2<f32>(lod, cell_w);
}

struct CacheKey {
    base_slot: u32,
    checksum: u32,
    cell_w: f32,
}

fn compute_cache_key_lod(pos: vec3<f32>, normal: vec3<f32>, lod: u32) -> CacheKey {
    let cell_w = CACHE_BASE_CELL_SIZE * exp2(f32(lod));
    let q = vec3<i32>(floor(pos / cell_w));
    let oct = oct_encode_01(normal);
    let nx = min(u32(oct.x * 3.0), 2u);
    let ny = min(u32(oct.y * 3.0), 2u);
    let qn = ny * 3u + nx;

    let key_a = (bitcast<u32>(q.x) * 73856093u) ^ (bitcast<u32>(q.y) * 19349663u) ^ (bitcast<u32>(q.z) * 83492791u);
    let key_b = (qn * 2654435761u) ^ (lod * 2246822519u);
    let base_slot = pcg_hash(key_a ^ key_b) & CACHE_MASK;
    var checksum = pcg_hash(key_a + pcg_hash(key_b ^ 0xA5A5A5A5u));
    if (checksum == 0u) {
        checksum = 1u;
    }
    return CacheKey(base_slot, checksum, cell_w);
}

fn compute_cache_key(pos: vec3<f32>, normal: vec3<f32>, cam_pos: vec3<f32>) -> CacheKey {
    let lc = cache_lod_and_size(pos, cam_pos);
    return compute_cache_key_lod(pos, normal, u32(lc.x));
}
