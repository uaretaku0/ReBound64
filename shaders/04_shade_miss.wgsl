// Sky miss resolution routed cleanly into frame_spec_rad / frame_gi_rad / frame_emission.
@group(0) @binding(0) var<uniform> b: BounceUniforms;
@group(0) @binding(1) var<storage, read> rays_in: array<RayGeo>;
@group(0) @binding(2) var<storage, read> states_in: array<RayState>;
@group(0) @binding(3) var<storage, read> miss_queue: array<u32>;
@group(0) @binding(4) var<storage, read> counters: array<u32>;
@group(0) @binding(5) var<storage, read_write> frame_gi_rad: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> frame_spec_rad: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> frame_emission: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let miss_count = counters[COUNTER_MISS_BASE + b.bounce];
    let idx = gid.x;
    if (idx >= miss_count) {
        return;
    }
    let ray_id = miss_queue[idx];
    let ray = rays_in[ray_id];
    let state = states_in[ray_id];
    let tp = unpack_throughput(state.throughput_rg, state.throughput_b_flags);
    let flags = unpack_ray_flags(state.throughput_b_flags);
    let sky = tp * sky_color(ray.dir_tmax.xyz);

    if (b.bounce == 0u) {
        frame_emission[state.pixel_idx] += vec4<f32>(sky, 0.0);
    } else if ((flags & RAY_FLAG_PRIMARY_DIFFUSE) != 0u) {
        frame_gi_rad[state.pixel_idx] += vec4<f32>(sky, 0.0);
    } else {
        frame_spec_rad[state.pixel_idx] += vec4<f32>(sky, 0.0);
    }
}
