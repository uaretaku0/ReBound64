// SVGF Temporal Reprojection + Variance Moments + Spatial 3x3 Disocclusion Boost
// + Sharp Specular Temporal Stabilization with 3x3 Neighborhood Color Clamping.
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> gbuf_curr_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf_curr_mat: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> gbuf_prev_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gbuf_prev_mat: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> frame_diff_dir: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> demod_gi: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> frame_spec_rad: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> frame_emission: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> svgf_prev_diff: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> svgf_prev_hist: array<vec4<f32>>; // x=m1, y=m2, z=hist_len, w=disocc
@group(0) @binding(11) var<storage, read> spec_prev: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> svgf_diff_out: array<vec4<f32>>; // xyz=demod_diff, w=variance
@group(0) @binding(13) var<storage, read_write> svgf_hist_out: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> spec_out: array<vec4<f32>>;
@group(0) @binding(15) var out_tex: texture_storage_2d<rgba16float, write>;

fn read_demod_curr(idx: u32, albedo: vec3<f32>) -> vec3<f32> {
    let dir_rad = max(frame_diff_dir[idx].rgb, vec3<f32>(0.0));
    let safe_alb = max(albedo, vec3<f32>(0.03));
    return (dir_rad / safe_alb) + max(demod_gi[idx].rgb, vec3<f32>(0.0));
}

fn variance_heatmap(v_in: f32) -> vec3<f32> {
    let t = clamp(sqrt(max(v_in, 0.0)) * 1.4, 0.0, 1.0);
    let c0 = vec3<f32>(0.04, 0.09, 0.42);
    let c1 = vec3<f32>(0.04, 0.72, 0.78);
    let c2 = vec3<f32>(0.95, 0.85, 0.12);
    let c3 = vec3<f32>(0.95, 0.12, 0.06);
    if (t < 0.33) { return mix(c0, c1, t * 3.0); }
    if (t < 0.66) { return mix(c1, c2, (t - 0.33) * 3.0); }
    return mix(c2, c3, (t - 0.66) * 3.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.params0.x;
    let h = u.params0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let idx = gid.y * w + gid.x;
    let pt = gbuf_curr_pos[idx];
    let gm = gbuf_curr_mat[idx];
    let mode = u.params0.w;
    let svgf_on = (u.params1.y & FLAG_SVGF_ENABLED) != 0u;

    if (pt.w < 0.0 || (gm.w & 2u) != 0u) {
        let em = max(frame_emission[idx].rgb, vec3<f32>(0.0));
        svgf_diff_out[idx] = vec4<f32>(0.0);
        svgf_hist_out[idx] = vec4<f32>(0.0);
        spec_out[idx] = vec4<f32>(0.0);
        if (mode == 8u) {
            textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(0.02, 0.02, 0.04, 1.0));
        } else {
            textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(em, 1.0));
        }
        return;
    }

    let curr_pos = pt.xyz;
    let curr_n = unpack_oct12_shared(gm.x);
    let ar_curr = unpack_rgba8_shared(gm.y);
    let albedo = ar_curr.rgb;
    let roughness_curr = ar_curr.a;
    let safe_alb = max(albedo, vec3<f32>(0.03));
    var diff_cur = read_demod_curr(idx, albedo);
    var lum_cur = luminance(diff_cur);
    var spec_cur = max(frame_spec_rad[idx].rgb, vec3<f32>(0.0));
    let em = max(frame_emission[idx].rgb, vec3<f32>(0.0));
    let dynamic_light = u.light_dir.w > 0.5;

    // Fused 3x3 geometric neighborhood pass:
    // (1) Pre-temporal firefly suppressor via exact neighbor median + 2nd-brightest luminance
    // (2) Spatial variance estimation for newly disoccluded pixels (hist_len < 4).
    var lums = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var n_cnt = 0u;
    var n_max1 = 0.0;
    var n_max2 = 0.0;
    var sum_l = lum_cur;
    var sum_l2 = lum_cur * lum_cur;
    var sum_w = 1.0;

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let qx = i32(gid.x) + dx;
            let qy = i32(gid.y) + dy;
            if (qx < 0 || qy < 0 || qx >= i32(w) || qy >= i32(h)) {
                continue;
            }
            let qi = u32(qy) * w + u32(qx);
            let qpt = gbuf_curr_pos[qi];
            let qgm = gbuf_curr_mat[qi];
            let qn = unpack_oct12_shared(qgm.x);
            if (!geom_consistent(curr_pos, curr_n, pt.w, qpt.xyz, qn, qpt.w)) {
                continue;
            }
            let qa = unpack_rgba8_shared(qgm.y).rgb;
            let ql = luminance(read_demod_curr(qi, qa));
            lums[n_cnt] = ql;
            n_cnt += 1u;
            if (ql > n_max1) {
                n_max2 = n_max1;
                n_max1 = ql;
            } else if (ql > n_max2) {
                n_max2 = ql;
            }
            sum_l += ql;
            sum_l2 += ql * ql;
            sum_w += 1.0;
        }
    }

    if (n_cnt >= 3u) {
        // Insertion-sort valid neighbor luminances in registers for exact median.
        for (var i = 1u; i < n_cnt; i += 1u) {
            let key = lums[i];
            var j = i32(i) - 1;
            while (j >= 0 && lums[u32(j)] > key) {
                lums[u32(j + 1)] = lums[u32(j)];
                j -= 1;
            }
            lums[u32(j + 1)] = key;
        }
        let mid = n_cnt >> 1u;
        let med_lum = select(lums[mid], 0.5 * (lums[mid - 1u] + lums[mid]), (n_cnt & 1u) == 0u);
        let ff_ceil = max(med_lum * 3.0 + 0.35, n_max2 * 1.45 + 0.15);
        if (lum_cur > ff_ceil) {
            diff_cur *= ff_ceil / max(lum_cur, 1e-5);
            lum_cur = ff_ceil;
        }
    }

    // Reproject with strict disocclusion check.
    let prev_xy = reproject_prev_uv(curr_pos, u.prev_view_proj, w, h);
    var valid_prev = false;
    var p_idx = 0u;
    if (prev_xy.x >= 0) {
        p_idx = u32(prev_xy.y) * w + u32(prev_xy.x);
        let ppt = gbuf_prev_pos[p_idx];
        let pgm = gbuf_prev_mat[p_idx];
        let prev_n = unpack_oct12_shared(pgm.x);
        valid_prev = geom_consistent(curr_pos, curr_n, pt.w, ppt.xyz, prev_n, ppt.w);
    }

    // Diffuse temporal accumulation and luminance moments (shorter history when the light moves).
    var diff_acc = diff_cur;
    var m1 = lum_cur;
    var m2 = lum_cur * lum_cur;
    var hist_len = 1.0;
    var disocc = 1.0;
    let max_hist = select(64.0, 8.0, dynamic_light);
    let min_alpha = select(0.08, 0.25, dynamic_light);

    if (valid_prev && svgf_on) {
        let ph = svgf_prev_hist[p_idx];
        if (ph.z >= 1.0) {
            hist_len = min(ph.z + 1.0, max_hist);
            let alpha = max(1.0 / hist_len, min_alpha);
            diff_acc = mix(svgf_prev_diff[p_idx].rgb, diff_cur, alpha);
            m1 = mix(ph.x, lum_cur, alpha);
            m2 = mix(ph.y, lum_cur * lum_cur, alpha);
            disocc = 0.0;
        }
    }

    // Reuse fused 3x3 spatial variance for newly disoccluded pixels (hist_len < 4).
    var variance = max(m2 - m1 * m1, 0.0);
    if (hist_len < 4.0) {
        if (sum_w > 1.0) {
            let mean_l = sum_l / sum_w;
            let sp_var = max(sum_l2 / sum_w - mean_l * mean_l, 0.0);
            variance = max(sp_var, 0.08);
        } else {
            variance = max(variance, 0.12);
        }
    }

    // Specular temporal stabilization with tight 3x3 neighborhood color clamping + glossy outlier clamp.
    var spec_stab = spec_cur;
    if (valid_prev && svgf_on) {
        var s_min = spec_cur;
        var s_max = spec_cur;
        var s_max1 = 0.0;
        var s_max2 = 0.0;
        for (var dy = -1; dy <= 1; dy += 1) {
            for (var dx = -1; dx <= 1; dx += 1) {
                let qx = clamp(i32(gid.x) + dx, 0, i32(w) - 1);
                let qy = clamp(i32(gid.y) + dy, 0, i32(h) - 1);
                let sc = max(frame_spec_rad[u32(qy) * w + u32(qx)].rgb, vec3<f32>(0.0));
                s_min = min(s_min, sc);
                s_max = max(s_max, sc);
                if (dx != 0 || dy != 0) {
                    let sl = luminance(sc);
                    if (sl > s_max1) {
                        s_max2 = s_max1;
                        s_max1 = sl;
                    } else if (sl > s_max2) {
                        s_max2 = sl;
                    }
                }
            }
        }
        if (roughness_curr > 0.08) {
            let cur_sl = luminance(spec_cur);
            let spec_ceil = s_max2 * 2.2 + 0.5;
            if (cur_sl > spec_ceil) {
                spec_cur *= spec_ceil / max(cur_sl, 1e-5);
            }
        }
        let prev_s = clamp(spec_prev[p_idx].rgb, s_min, s_max);
        let spec_alpha = select(0.25, 0.35, dynamic_light);
        spec_stab = mix(prev_s, spec_cur, spec_alpha);
    }

    svgf_diff_out[idx] = vec4<f32>(diff_acc, variance);
    svgf_hist_out[idx] = vec4<f32>(m1, m2, hist_len, disocc);
    spec_out[idx] = vec4<f32>(spec_stab, 1.0);

    if (mode == 8u) {
        // Key 9: SVGF Variance & Disocclusion visualization.
        var dbg = variance_heatmap(variance);
        if (hist_len < 4.0) {
            dbg = mix(dbg, vec3<f32>(0.95, 0.12, 0.92), 0.72);
        }
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(dbg, 1.0));
        return;
    }

    if (!svgf_on) {
        // Raw 1 SPP (ReSTIR OFF) or ReSTIR Only (ReSTIR ON).
        let final_c = diff_cur * safe_alb + spec_cur + em;
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(final_c, 1.0));
    }
}
