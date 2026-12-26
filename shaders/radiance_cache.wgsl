// End-of-frame World-Space Spatial Hash Radiance Cache resolve pass.
// Updates direct and indirect irradiance via adaptive EMA (persists across camera motion)
// and clears per-frame fixed-point accumulators.
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read_write> cache_meta: array<CacheMeta>;
@group(0) @binding(2) var<storage, read_write> cache_rad: array<CacheRad>;
@group(0) @binding(3) var<storage, read_write> cache_accum: array<CacheAccum>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= CACHE_CAPACITY) {
        return;
    }

    let d_cnt = atomicLoad(&cache_accum[slot].dir_cnt);
    let i_cnt = atomicLoad(&cache_accum[slot].ind_cnt);
    if (d_cnt == 0u && i_cnt == 0u) {
        return;
    }

    let fc = atomicLoad(&cache_meta[slot].frame_and_counts);
    var dir_n = (fc >> 20u) & 0x3Fu;
    var ind_n = (fc >> 26u) & 0x3Fu;
    var rad = cache_rad[slot];

    let min_alpha = clamp(u.light_color.w, 0.05, 0.50);

    if (d_cnt > 0u) {
        let dr = f32(atomicExchange(&cache_accum[slot].dir_r, 0u)) * RAD_QUANT_INV / f32(d_cnt);
        let dg = f32(atomicExchange(&cache_accum[slot].dir_g, 0u)) * RAD_QUANT_INV / f32(d_cnt);
        let db = f32(atomicExchange(&cache_accum[slot].dir_b, 0u)) * RAD_QUANT_INV / f32(d_cnt);
        atomicStore(&cache_accum[slot].dir_cnt, 0u);
        let cur_d = vec3<f32>(dr, dg, db);
        let prev_d = unpack_rgb_f16(rad.dir_rg, rad.dir_b_pad);
        dir_n = min(dir_n + 1u, 63u);
        let alpha_d = max(1.0 / f32(dir_n), min_alpha);
        let upd_d = select(mix(prev_d, cur_d, alpha_d), cur_d, dir_n == 1u);
        rad.dir_rg = pack2x16float(upd_d.rg);
        rad.dir_b_pad = pack2x16float(vec2<f32>(upd_d.b, 0.0));
    }

    if (i_cnt > 0u) {
        let ir = f32(atomicExchange(&cache_accum[slot].ind_r, 0u)) * RAD_QUANT_INV / f32(i_cnt);
        let ig = f32(atomicExchange(&cache_accum[slot].ind_g, 0u)) * RAD_QUANT_INV / f32(i_cnt);
        let ib = f32(atomicExchange(&cache_accum[slot].ind_b, 0u)) * RAD_QUANT_INV / f32(i_cnt);
        atomicStore(&cache_accum[slot].ind_cnt, 0u);
        let cur_i = vec3<f32>(ir, ig, ib);
        let prev_i = unpack_rgb_f16(rad.ind_rg, rad.ind_b_pad);
        ind_n = min(ind_n + 1u, 63u);
        let alpha_i = max(1.0 / f32(ind_n), min_alpha);
        let upd_i = select(mix(prev_i, cur_i, alpha_i), cur_i, ind_n == 1u);
        rad.ind_rg = pack2x16float(upd_i.rg);
        rad.ind_b_pad = pack2x16float(vec2<f32>(upd_i.b, 0.0));
    }

    cache_rad[slot] = rad;
    let frame_lo = u.params1.x & 0xFFFFFu;
    atomicStore(&cache_meta[slot].frame_and_counts, frame_lo | (dir_n << 20u) | (ind_n << 26u));
}
