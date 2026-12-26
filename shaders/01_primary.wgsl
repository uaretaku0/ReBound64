@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read_write> rays_out: array<RayGeo>;
@group(0) @binding(2) var<storage, read_write> states_out: array<RayState>;
@group(0) @binding(3) var<storage, read_write> frame_diff_dir: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> frame_gi_rad: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> frame_spec_rad: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> frame_emission: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gi_hit_pos: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> gi_hit_norm: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> gbuf_pos_t: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> gbuf_mat: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read_write> debug_bin_ids: array<u32>;
@group(0) @binding(12) var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.params0.x;
    let h = u.params0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let mode = u.params0.w;
    let use_jitter = (mode == 0u || mode == 6u || mode == 8u);
    let jitter = select(vec2<f32>(0.0), r2_jitter(u.params1.w), use_jitter);

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5) + jitter) / vec2<f32>(f32(w), f32(h));
    let ndc = uv * 2.0 - vec2<f32>(1.0);
    let tan_half_fov = u.params2.z;
    let aspect = u.params2.w;

    let sx = ndc.x * tan_half_fov * aspect;
    let sy = -ndc.y * tan_half_fov;
    let rd = normalize(u.cam_fwd.xyz + u.cam_right.xyz * sx + u.cam_up.xyz * sy);

    let idx = gid.y * w + gid.x;
    rays_out[idx].orig_tmin = vec4<f32>(u.cam_pos.xyz, 0.01);
    rays_out[idx].dir_tmax = vec4<f32>(rd, 100.0);

    let seed = pcg_hash(idx ^ (u.params1.x * 0x9E3779B9u + 0x85EBCA6Bu));
    let packed_tp = pack_throughput(vec3<f32>(1.0), RAY_FLAG_PREV_SPECULAR);
    states_out[idx] = RayState(idx, packed_tp.x, packed_tp.y, seed, 0.0, CACHE_INVALID);

    frame_diff_dir[idx] = vec4<f32>(0.0);
    frame_gi_rad[idx] = vec4<f32>(0.0);
    frame_spec_rad[idx] = vec4<f32>(0.0);
    frame_emission[idx] = vec4<f32>(0.0);
    gi_hit_pos[idx] = vec4<f32>(0.0);
    gi_hit_norm[idx] = vec4<f32>(0.0);
    gbuf_pos_t[idx] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    gbuf_mat[idx] = vec4<u32>(0u);
    debug_bin_ids[idx] = 0u;

    if (idx == 0u) {
        atomicStore(&counters[COUNTER_LIVE_BASE], w * h);
    }
}
