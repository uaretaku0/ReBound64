// ReSTIR GI (Temporal + Spatial Reservoir Resampling) over bounce-1 diffuse GI + Radiance Cache.
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> gbuf_curr_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf_curr_mat: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> gbuf_prev_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gbuf_prev_mat: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> gi_hit_pos: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> gi_hit_norm: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> frame_gi_rad: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> res_prev: array<Reservoir>;
@group(0) @binding(9) var<storage, read_write> res_mid: array<Reservoir>;
@group(0) @binding(10) var<storage, read_write> res_curr: array<Reservoir>;
@group(0) @binding(11) var<storage, read_write> demod_gi_out: array<vec4<f32>>;
@group(0) @binding(12) var bn_tex: texture_2d<f32>;

fn bn_stbn_2d(px: u32, py: u32, frame: u32, dim: u32) -> vec2<f32> {
    let sx = (px + dim * 17u) & 63u;
    let sy = (py + dim * 31u) & 63u;
    let t = textureLoad(bn_tex, vec2<i32>(i32(sx), i32(sy)), 0);
    let bn = select(t.rg, t.ba, (dim & 1u) != 0u);
    let sob = sobol_2d_owen(frame, pcg_hash(dim * 0x27D4EB2Du + 0xA511E9B3u));
    return fract(bn + sob);
}

const TEMPORAL_M_CAP: f32 = 20.0;
const SPATIAL_M_CAP: f32 = 40.0;
const SPATIAL_NEIGHBORS: u32 = 5u;
const SPATIAL_RADIUS: f32 = 16.0;

fn empty_reservoir() -> Reservoir {
    return Reservoir(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
}

fn update_reservoir(
    r: ptr<function, Reservoir>,
    cand_pos: vec3<f32>,
    cand_norm: vec3<f32>,
    cand_rad: vec3<f32>,
    weight: f32,
    m_add: f32,
    rng: ptr<function, u32>,
) {
    let w = max(weight, 0.0);
    (*r).sample_norm_wsum.w += w;
    (*r).sample_pos_m.w += m_add;
    if (w > 0.0 && (rng_next_f32(rng) * (*r).sample_norm_wsum.w < w)) {
        (*r).sample_pos_m = vec4<f32>(cand_pos, (*r).sample_pos_m.w);
        (*r).sample_norm_wsum = vec4<f32>(cand_norm, (*r).sample_norm_wsum.w);
        (*r).sample_rad_w = vec4<f32>(cand_rad, (*r).sample_rad_w.w);
    }
}

fn diffuse_factor(albedo: vec3<f32>, metallic: f32, n: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndv = max(dot(n, v), 1e-4);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
    return (vec3<f32>(1.0) - f) * (1.0 - metallic);
}

@compute @workgroup_size(8, 8, 1)
fn restir_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.params0.x;
    let h = u.params0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let idx = gid.y * w + gid.x;
    let flags = u.params1.y;
    let restir_on = (flags & FLAG_RESTIR_ENABLED) != 0u;
    let max_bounces = u.params1.z;
    let pt = gbuf_curr_pos[idx];
    let gm = gbuf_curr_mat[idx];

    if (pt.w < 0.0 || (gm.w & 2u) != 0u) {
        res_mid[idx] = empty_reservoir();
        res_curr[idx] = empty_reservoir();
        demod_gi_out[idx] = vec4<f32>(0.0);
        return;
    }

    let curr_pos = pt.xyz;
    let curr_n = unpack_oct12_shared(gm.x);
    let ar = unpack_rgba8_shared(gm.y);
    let metallic = f32(gm.z) * (1.0 / 255.0);
    let v = normalize(u.cam_pos.xyz - curr_pos);
    let df = diffuse_factor(ar.rgb, metallic, curr_n, v);

    // At B=1 (0 secondary bounces), frame_gi_rad already contains cached indirect irradiance (no albedo).
    if (max_bounces <= 1u || !restir_on || metallic >= 0.98) {
        let raw_gi = frame_gi_rad[idx].rgb * select(df, vec3<f32>(1.0), max_bounces <= 1u);
        res_mid[idx] = empty_reservoir();
        res_curr[idx] = empty_reservoir();
        demod_gi_out[idx] = vec4<f32>(raw_gi, 0.0);
        return;
    }

    let dynamic_light = u.light_dir.w > 0.5;
    let temp_m_cap = select(TEMPORAL_M_CAP, 6.0, dynamic_light);
    let frame_idx = u.params1.x;
    var rng = pcg_hash(idx ^ (frame_idx * 2654435761u + 0x517CC1B7u));
    var r = empty_reservoir();

    // 1) Initial candidate from current frame's bounce-1 hit.
    let gh_p = gi_hit_pos[idx];
    if (gh_p.w > 0.5) {
        let gh_n = gi_hit_norm[idx].xyz;
        let lo = clamp(frame_gi_rad[idx].rgb, vec3<f32>(0.0), vec3<f32>(20.0));
        let to_s = gh_p.xyz - curr_pos;
        let len_s = max(length(to_s), 1e-4);
        let dir_s = to_s / len_s;
        let cos_0 = max(dot(curr_n, dir_s), 0.0);
        if (cos_0 > 0.01) {
            let p_hat = luminance(lo) * cos_0;
            // Cosine-hemisphere sampling pdf = cos_0 / PI -> p_hat / pdf = luminance(lo) * PI.
            let w_init = luminance(lo) * PI;
            if (p_hat >= 0.0) {
                update_reservoir(&r, gh_p.xyz, gh_n, lo, w_init, 1.0, &rng);
            }
        }
    }

    // 2) Temporal reuse via prev_view_proj + strict disocclusion test + M <= 20 cap.
    let prev_xy = reproject_prev_uv(curr_pos, u.prev_view_proj, w, h);
    if (prev_xy.x >= 0) {
        let p_idx = u32(prev_xy.y) * w + u32(prev_xy.x);
        let ppt = gbuf_prev_pos[p_idx];
        let pgm = gbuf_prev_mat[p_idx];
        let prev_n = unpack_oct12_shared(pgm.x);
        if (geom_consistent(curr_pos, curr_n, pt.w, ppt.xyz, prev_n, ppt.w)) {
            let pr = res_prev[p_idx];
            if (pr.sample_pos_m.w > 0.0 && pr.sample_rad_w.w > 0.0) {
                let to_s = pr.sample_pos_m.xyz - curr_pos;
                let dist_s = max(length(to_s), 1e-4);
                let dir_s = to_s / dist_s;
                let cos_0 = max(dot(curr_n, dir_s), 0.0);
                let cos_2 = max(dot(pr.sample_norm_wsum.xyz, -dir_s), 0.0);
                if (cos_0 > 0.02 && cos_2 > 0.02) {
                    let prev_m = min(pr.sample_pos_m.w, temp_m_cap);
                    let p_hat = luminance(pr.sample_rad_w.rgb) * cos_0;
                    let w_prev = p_hat * pr.sample_rad_w.w * prev_m;
                    update_reservoir(&r, pr.sample_pos_m.xyz, pr.sample_norm_wsum.xyz, pr.sample_rad_w.rgb, w_prev, prev_m, &rng);
                }
            }
        }
    }

    // Finalize intermediate reservoir W (preserve w_sum/M ratio if capped).
    if (r.sample_pos_m.w > temp_m_cap) {
        r.sample_norm_wsum.w *= temp_m_cap / r.sample_pos_m.w;
        r.sample_pos_m.w = temp_m_cap;
    }
    if (r.sample_pos_m.w > 0.0 && r.sample_norm_wsum.w > 0.0) {
        let dir_s = normalize(r.sample_pos_m.xyz - curr_pos);
        let cos_0 = max(dot(curr_n, dir_s), 0.0);
        let p_hat = luminance(r.sample_rad_w.rgb) * cos_0;
        let denom = r.sample_pos_m.w * p_hat;
        r.sample_rad_w.w = select(0.0, min(r.sample_norm_wsum.w / denom, 16.0), denom > 1e-5);
    } else {
        r.sample_rad_w.w = 0.0;
    }

    res_mid[idx] = r;
}

@compute @workgroup_size(8, 8, 1)
fn restir_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.params0.x;
    let h = u.params0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let idx = gid.y * w + gid.x;
    let flags = u.params1.y;
    let restir_on = (flags & FLAG_RESTIR_ENABLED) != 0u;
    let max_bounces = u.params1.z;
    if (max_bounces <= 1u || !restir_on) {
        return;
    }

    let pt = gbuf_curr_pos[idx];
    let gm = gbuf_curr_mat[idx];
    if (pt.w < 0.0 || (gm.w & 2u) != 0u) {
        return;
    }

    let curr_pos = pt.xyz;
    let curr_n = unpack_oct12_shared(gm.x);
    let ar = unpack_rgba8_shared(gm.y);
    let metallic = f32(gm.z) * (1.0 / 255.0);
    if (metallic >= 0.98) {
        return;
    }

    let dynamic_light = u.light_dir.w > 0.5;
    let temp_m_cap = select(TEMPORAL_M_CAP, 6.0, dynamic_light);
    let spat_m_cap = select(SPATIAL_M_CAP, 16.0, dynamic_light);
    let frame_idx = u.params1.x;
    var rng = pcg_hash(idx ^ (frame_idx * 1664525u + 0x9E3779B9u));
    var r = res_mid[idx];

    for (var s = 0u; s < SPATIAL_NEIGHBORS; s += 1u) {
        // Spatiotemporal blue-noise offsets eliminate low-frequency flickering across frames.
        let bn_s = bn_stbn_2d(gid.x, gid.y, frame_idx, 24u + s);
        let a = bn_s.x * 2.0 * PI;
        let rad = sqrt(bn_s.y) * SPATIAL_RADIUS;
        let nx = i32(gid.x) + i32(round(cos(a) * rad));
        let ny = i32(gid.y) + i32(round(sin(a) * rad));
        if (nx < 0 || ny < 0 || nx >= i32(w) || ny >= i32(h)) {
            continue;
        }

        let q_idx = u32(ny) * w + u32(nx);
        let qpt = gbuf_curr_pos[q_idx];
        let qgm = gbuf_curr_mat[q_idx];
        let q_n = unpack_oct12_shared(qgm.x);
        if (!geom_consistent(curr_pos, curr_n, pt.w, qpt.xyz, q_n, qpt.w)) {
            continue;
        }

        let qr = res_mid[q_idx];
        if (qr.sample_pos_m.w <= 0.0 || qr.sample_rad_w.w <= 0.0) {
            continue;
        }

        let sp = qr.sample_pos_m.xyz;
        let sn = qr.sample_norm_wsum.xyz;
        let to_p = sp - curr_pos;
        let to_q = sp - qpt.xyz;
        let r2_p = dot(to_p, to_p);
        let r2_q = dot(to_q, to_q);
        if (r2_p < 1e-4 || r2_q < 1e-4) {
            continue;
        }
        let dir_p = to_p * inverseSqrt(r2_p);
        let dir_q = to_q * inverseSqrt(r2_q);
        let cos_1p = dot(curr_n, dir_p);
        let cos_2p = dot(sn, -dir_p);
        let cos_2q = dot(sn, -dir_q);
        if (cos_1p <= 0.02 || cos_2p <= 0.02 || cos_2q <= 0.02) {
            continue;
        }

        // Solid-angle Jacobian clamped to [0.1, 10.0] to prevent fireflies.
        let jac = clamp((cos_2p * r2_q) / max(cos_2q * r2_p, 1e-5), 0.1, 10.0);
        let q_m = min(qr.sample_pos_m.w, temp_m_cap);
        let p_hat_p = luminance(qr.sample_rad_w.rgb) * cos_1p;
        let w_cand = p_hat_p * qr.sample_rad_w.w * q_m * jac;
        update_reservoir(&r, sp, sn, qr.sample_rad_w.rgb, w_cand, q_m, &rng);
    }

    // Cap M while scaling w_sum proportionally so W = w_sum / (M * p_hat) stays unbiased.
    if (r.sample_pos_m.w > spat_m_cap) {
        r.sample_norm_wsum.w *= spat_m_cap / r.sample_pos_m.w;
        r.sample_pos_m.w = spat_m_cap;
    }
    var out_gi = vec3<f32>(0.0);
    if (r.sample_pos_m.w > 0.0 && r.sample_norm_wsum.w > 0.0) {
        let dir_s = normalize(r.sample_pos_m.xyz - curr_pos);
        let cos_0 = max(dot(curr_n, dir_s), 0.0);
        let p_hat = luminance(r.sample_rad_w.rgb) * cos_0;
        let denom = r.sample_pos_m.w * p_hat;
        let w_final = select(0.0, min(r.sample_norm_wsum.w / denom, 16.0), denom > 1e-5);
        r.sample_rad_w.w = w_final;
        let v = normalize(u.cam_pos.xyz - curr_pos);
        let df = diffuse_factor(ar.rgb, metallic, curr_n, v);
        out_gi = clamp(r.sample_rad_w.rgb * cos_0 * w_final * INV_PI * df, vec3<f32>(0.0), vec3<f32>(16.0));
    } else {
        r.sample_rad_w.w = 0.0;
    }

    res_curr[idx] = r;
    demod_gi_out[idx] = vec4<f32>(out_gi, 0.0);
}
