// Decoupled Wavefront Any-Hit Shadow Pass.
// Routes unoccluded screen contributions to frame_diff_dir / frame_gi_rad / frame_spec_rad
// and records both lit and occluded samples in cache_accum for exact penumbra convergence.
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> b: BounceUniforms;
@group(0) @binding(2) var<storage, read> nodes: array<Node64>;
@group(0) @binding(3) var<storage, read> cell_geo: array<CellGeo>;
@group(0) @binding(4) var<storage, read> shadow_queue: array<ShadowRay>;
@group(0) @binding(5) var<storage, read> counters: array<u32>;
@group(0) @binding(6) var<storage, read_write> frame_diff_dir: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> frame_gi_rad: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> frame_spec_rad: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> cache_accum: array<CacheAccum>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = counters[COUNTER_SHADOW_BASE + b.bounce];
    let idx = gid.x;
    if (idx >= count) {
        return;
    }

    let sr = shadow_queue[idx];
    let cell_size = u.params2.y;
    let occluded = trace_anyhit_64tree(
        sr.orig_tmax.xyz,
        sr.dir_contrib_rg.xyz,
        cell_size * 0.4,
        sr.orig_tmax.w,
        u.params0.z,
        cell_size,
    );

    let channel = sr.payload.z >> 28u;
    let cache_slot = sr.payload.z & CACHE_SLOT_MASK;
    if (occluded) {
        if (cache_slot != CACHE_INVALID) {
            atomicAdd(&cache_accum[cache_slot].dir_cnt, 1u);
        }
        return;
    }

    let screen_rg = unpack2x16float(bitcast<u32>(sr.dir_contrib_rg.w));
    let sb_ib = unpack2x16float(sr.payload.y);
    let screen_contrib = vec3<f32>(screen_rg.x, screen_rg.y, sb_ib.x);
    let pixel_idx = sr.payload.x;

    if (channel == CH_DIFF_DIR) {
        frame_diff_dir[pixel_idx] += vec4<f32>(screen_contrib, 0.0);
    } else if (channel == CH_GI_IND) {
        frame_gi_rad[pixel_idx] += vec4<f32>(screen_contrib, 0.0);
    } else {
        frame_spec_rad[pixel_idx] += vec4<f32>(screen_contrib, 0.0);
    }

    if (cache_slot != CACHE_INVALID) {
        let ir_ig = unpack2x16float(sr.payload.w);
        let irrad = clamp(vec3<f32>(ir_ig.x, ir_ig.y, sb_ib.y), vec3<f32>(0.0), vec3<f32>(32.0));
        let q = vec3<u32>(irrad * RAD_QUANT_SCALE);
        atomicAdd(&cache_accum[cache_slot].dir_r, q.r);
        atomicAdd(&cache_accum[cache_slot].dir_g, q.g);
        atomicAdd(&cache_accum[cache_slot].dir_b, q.b);
        atomicAdd(&cache_accum[cache_slot].dir_cnt, 1u);
    }
}
