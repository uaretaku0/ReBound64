// Reference PT Welford f32 temporal accumulation + Mode 7 Binning Coherence.
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> frame_diff_dir: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> frame_gi_rad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> frame_spec_rad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> frame_emission: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> debug_bin_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> accum_buf: array<vec4<f32>>;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.params0.x;
    let h = u.params0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let idx = gid.y * w + gid.x;
    let mode = u.params0.w;

    if (mode == 6u) {
        let encoded = debug_bin_ids[idx];
        var col = vec3<f32>(0.05, 0.06, 0.09);
        if (encoded > 0u) {
            col = bin_debug_color(encoded - 1u);
        }
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
        return;
    }

    let cur = frame_diff_dir[idx].rgb + frame_gi_rad[idx].rgb + frame_spec_rad[idx].rgb + frame_emission[idx].rgb;
    let is_finite = all(cur == cur) && all(cur >= vec3<f32>(0.0)) && all(cur < vec3<f32>(1e5));
    let accum_count = max(u.params1.w, 1u);
    var result = vec3<f32>(0.0);
    if (accum_count == 1u) {
        result = select(vec3<f32>(0.0), cur, is_finite);
    } else {
        let prev = accum_buf[idx].rgb;
        if (is_finite) {
            result = prev + (cur - prev) * (1.0 / f32(accum_count));
        } else {
            result = prev;
        }
    }
    accum_buf[idx] = vec4<f32>(result, 1.0);
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(result, 1.0));
}
