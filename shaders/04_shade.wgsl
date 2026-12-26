// Material, BRDF, G-Buffer, and Radiance Cache wavefront shading kernel.
// Traversal runs in separate intersect/shadow passes without Node64/CellGeo bindings here.
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> b: BounceUniforms;
@group(0) @binding(2) var<storage, read> cell_mat: array<CellMat>;
@group(0) @binding(3) var<storage, read> rays_in: array<RayGeo>;
@group(0) @binding(4) var<storage, read> states_in: array<RayState>;
@group(0) @binding(5) var<storage, read> hit_queue: array<HitRecord>;
@group(0) @binding(6) var<storage, read_write> rays_out: array<RayGeo>;
@group(0) @binding(7) var<storage, read_write> states_out: array<RayState>;
@group(0) @binding(8) var<storage, read_write> shadow_queue: array<ShadowRay>;
@group(0) @binding(9) var<storage, read_write> frame_diff_dir: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> frame_gi_rad: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> frame_spec_rad: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> frame_emission: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> gi_hit_pos: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> gi_hit_norm: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> gbuf_pos_t: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read_write> gbuf_mat: array<vec4<u32>>;
@group(0) @binding(17) var<storage, read_write> debug_bin_ids: array<u32>;
@group(0) @binding(18) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(19) var<storage, read_write> cache_meta: array<CacheMeta>;
@group(0) @binding(20) var<storage, read> cache_rad: array<CacheRad>;
@group(0) @binding(21) var<storage, read_write> cache_accum: array<CacheAccum>;
@group(0) @binding(22) var bn_tex: texture_2d<f32>;

fn bn_stbn_2d(px: u32, py: u32, frame: u32, dim: u32) -> vec2<f32> {
    let sx = (px + dim * 17u) & 63u;
    let sy = (py + dim * 31u) & 63u;
    let t = textureLoad(bn_tex, vec2<i32>(i32(sx), i32(sy)), 0);
    let bn = select(t.rg, t.ba, (dim & 1u) != 0u);
    let sob = sobol_2d_owen(frame, pcg_hash(dim * 0x27D4EB2Du + 0xA511E9B3u));
    return fract(bn + sob);
}

fn bn_stbn_1d(px: u32, py: u32, frame: u32, dim: u32) -> f32 {
    return bn_stbn_2d(px, py, frame, dim).x;
}

const SECONDARY_FIREFLY_LUM: f32 = 10.0;
const DEFAULT_LIGHT_CENTER: vec3<f32> = vec3<f32>(5.0, 8.64, 4.65);

struct CachePair {
    dir: vec3<f32>,
    ind: vec3<f32>,
    dir_n: u32,
    ind_n: u32,
}

fn hit_dynamic_light_rect(
    orig: vec3<f32>,
    rd: vec3<f32>,
    t_min: f32,
    t_max: f32,
    light_c: vec3<f32>,
    hx: f32,
    hy: f32,
    hz: f32,
) -> f32 {
    if (rd.y <= 1e-4) {
        return -1.0;
    }
    let plane_y = light_c.y - hy;
    let t = (plane_y - orig.y) / rd.y;
    if (t <= t_min || t >= t_max) {
        return -1.0;
    }
    let lp = orig + rd * t;
    if (abs(lp.x - light_c.x) <= hx && abs(lp.z - light_c.z) <= hz) {
        return t;
    }
    return -1.0;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn ggx_alpha(roughness: f32) -> f32 {
    return clamp(roughness * roughness, 0.004, 1.0);
}

fn d_ggx(ndh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

fn g1_smith_ggx(ndv: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    return (2.0 * ndv) / max(ndv + sqrt(a2 + (1.0 - a2) * ndv * ndv), 1e-6);
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b_v = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b_v, -s * n.x);
    let bt = vec3<f32>(b_v, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn sample_ggx_vndf(ve: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vh = normalize(vec3<f32>(alpha * ve.x, alpha * ve.y, max(ve.z, 1e-5)));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 1e-7);
    let t2 = cross(vh, t1);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0)) * vh;
    return normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(nh.z, 0.0)));
}

fn sample_cosine_hemisphere(u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
}

fn spec_selection_prob(ndv: f32, albedo: vec3<f32>, metallic: f32, f0: vec3<f32>) -> f32 {
    if (metallic >= 0.99) {
        return 1.0;
    }
    let f = fresnel_schlick(ndv, f0);
    let lum_s = luminance(f);
    let lum_d = luminance(albedo * (vec3<f32>(1.0) - f) * (1.0 - metallic));
    let p = lum_s / max(lum_s + lum_d, 1e-4);
    let min_p = select(0.08, 0.85, metallic > 0.7);
    return clamp(p, min_p, 0.98);
}

struct BrdfSplit {
    diff: vec3<f32>,
    spec: vec3<f32>,
    pdf: f32,
}

fn eval_brdf_split(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    alpha: f32,
    metallic: f32,
    f0: vec3<f32>,
    p_spec: f32,
) -> BrdfSplit {
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 1e-5);
    if (ndl <= 1e-5) {
        return BrdfSplit(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
    }
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);
    let ndf = d_ggx(ndh, alpha);
    let g1v = g1_smith_ggx(ndv, alpha);
    let g1l = g1_smith_ggx(ndl, alpha);
    let f = fresnel_schlick(vdh, f0);
    let spec = (ndf * g1v * g1l * f) / max(4.0 * ndv * ndl, 1e-6);
    let diff = (vec3<f32>(1.0) - f) * (1.0 - metallic) * albedo * INV_PI;
    let pdf = p_spec * ((ndf * g1v) / max(4.0 * ndv, 1e-6)) + (1.0 - p_spec) * (ndl * INV_PI);
    return BrdfSplit(diff, spec, pdf);
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    return a2 / max(a2 + b2, 1e-10);
}

fn clamp_firefly(c: vec3<f32>, max_lum: f32) -> vec3<f32> {
    let l = luminance(c);
    if (l > max_lum) {
        return c * (max_lum / l);
    }
    return c;
}

fn cache_lookup_only_lod(pos: vec3<f32>, normal: vec3<f32>, lod: u32) -> CachePair {
    let key = compute_cache_key_lod(pos, normal, lod);
    for (var probe = 0u; probe < CACHE_PROBE_LIMIT; probe += 1u) {
        let s = (key.base_slot + probe) & CACHE_MASK;
        let cur = atomicLoad(&cache_meta[s].checksum);
        if (cur == key.checksum) {
            let fc = atomicLoad(&cache_meta[s].frame_and_counts);
            let dir_n = (fc >> 20u) & 0x3Fu;
            let ind_n = (fc >> 26u) & 0x3Fu;
            let rad = cache_rad[s];
            return CachePair(
                unpack_rgb_f16(rad.dir_rg, rad.dir_b_pad),
                unpack_rgb_f16(rad.ind_rg, rad.ind_b_pad),
                dir_n,
                ind_n,
            );
        }
        if (cur == 0u) {
            return CachePair(vec3<f32>(0.0), vec3<f32>(0.0), 0u, 0u);
        }
    }
    return CachePair(vec3<f32>(0.0), vec3<f32>(0.0), 0u, 0u);
}

fn cache_lookup_or_insert(pos: vec3<f32>, normal: vec3<f32>, frame_idx: u32) -> vec2<u32> {
    let key = compute_cache_key(pos, normal, u.cam_pos.xyz);
    let frame_lo = frame_idx & 0xFFFFFu;
    for (var probe = 0u; probe < CACHE_PROBE_LIMIT; probe += 1u) {
        let slot = (key.base_slot + probe) & CACHE_MASK;
        let cur = atomicLoad(&cache_meta[slot].checksum);
        if (cur == key.checksum) {
            return vec2<u32>(slot, 1u);
        }
        if (cur == 0u) {
            let res = atomicCompareExchangeWeak(&cache_meta[slot].checksum, 0u, key.checksum);
            if (res.exchanged) {
                atomicStore(&cache_meta[slot].frame_and_counts, frame_lo);
                return vec2<u32>(slot, 0u);
            }
            if (res.old_value == key.checksum) {
                return vec2<u32>(slot, 1u);
            }
            continue;
        }
        let fc = atomicLoad(&cache_meta[slot].frame_and_counts);
        let last_f = fc & 0xFFFFFu;
        let age = (frame_lo + 0x100000u - last_f) & 0xFFFFFu;
        if (age > CACHE_STALE_FRAMES) {
            let res = atomicCompareExchangeWeak(&cache_meta[slot].checksum, cur, key.checksum);
            if (res.exchanged) {
                atomicStore(&cache_meta[slot].frame_and_counts, frame_lo);
                return vec2<u32>(slot, 0u);
            }
            if (res.old_value == key.checksum) {
                return vec2<u32>(slot, 1u);
            }
        }
    }
    return vec2<u32>(CACHE_INVALID, 0u);
}

fn unpack_emission_metallic_shade(v: u32) -> vec4<f32> {
    let rq = f32(v & 0x3Fu);
    let gq = f32((v >> 6u) & 0x3Fu);
    let bq = f32((v >> 12u) & 0x3Fu);
    let biased_exp = (v >> 18u) & 0x3Fu;
    let metallic = f32((v >> 24u) & 0xFFu) * (1.0 / 255.0);
    if (biased_exp == 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, metallic);
    }
    let scale = exp2(f32(i32(biased_exp) - 16 - 5));
    return vec4<f32>(rq * scale, gq * scale, bq * scale, metallic);
}

fn route_radiance(pixel_idx: u32, channel: u32, c: vec3<f32>) {
    if (channel == CH_DIFF_DIR) {
        frame_diff_dir[pixel_idx] += vec4<f32>(c, 0.0);
    } else if (channel == CH_GI_IND) {
        frame_gi_rad[pixel_idx] += vec4<f32>(c, 0.0);
    } else {
        frame_spec_rad[pixel_idx] += vec4<f32>(c, 0.0);
    }
}

fn run_kernel(gid: vec3<u32>, lane_id: u32) {
    let hit_count = atomicLoad(&counters[COUNTER_HIT_BASE + b.bounce]);
    let idx = gid.x;
    let valid = idx < hit_count;

    let cell_size = u.params2.y;
    let max_bounces = u.params1.z;
    let world_size = u.params2.x;
    let frame_idx = u.params1.x;
    let flags_global = u.params1.y;
    let cache_enabled = (flags_global & FLAG_CACHE_ENABLED) != 0u;
    let is_rt_mode = (flags_global & FLAG_RT_MODE) != 0u;

    let light_c = u.light_pos.xyz;
    let light_i = u.light_pos.w;
    let light_rgb = u.light_color.xyz;
    let emit_l = light_rgb * light_i;
    let light_n = u.light_dir.xyz;
    let light_moved = length(light_c - DEFAULT_LIGHT_CENTER) > 0.08;
    let hx = u.light_size.x;
    let hy = u.light_size.y;
    let hz = u.light_size.z;
    let ly = light_c.y - hy - 0.015;
    let light_area = (2.0 * hx * 0.96) * (2.0 * hz * 0.96);

    var did_cache_query = false;
    var did_cache_hit = false;
    var emit_shadow0 = false;
    var out_shadow0 = ShadowRay(vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u));
    var emit_shadow1 = false;
    var out_shadow1 = ShadowRay(vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u));
    var alive = false;
    var next_ray = RayGeo(vec4<f32>(0.0), vec4<f32>(0.0));
    var next_state = RayState(0u, 0u, 0u, 0u, 0.0, CACHE_INVALID);

    if (valid) {
        let hit = hit_queue[idx];
        let ray = rays_in[hit.ray_id];
        let state = states_in[hit.ray_id];
        var rng = state.rng_state;
        let tp = unpack_throughput(state.throughput_rg, state.throughput_b_flags);
        let prev_flags = unpack_ray_flags(state.throughput_b_flags);
        let prev_spec = (prev_flags & RAY_FLAG_PREV_SPECULAR) != 0u;
        let is_prim_diff = (prev_flags & RAY_FLAG_PRIMARY_DIFFUSE) != 0u;
        let spec_ext = (prev_flags >> RAY_EXT_SHIFT) & RAY_EXT_MASK;

        let rd = ray.dir_tmax.xyz;
        let v = -rd;
        let p = ray.orig_tmin.xyz + rd * hit.t;
        var n = unpack_oct12_shared(hit.normal_oct);
        if (dot(n, rd) > 0.0) {
            n = -n;
        }

        let mat = cell_mat[hit.cell_index];
        let ar = unpack_rgba8_shared(mat.albedo_roughness);
        let em = unpack_emission_metallic_shade(mat.emission_metallic);
        let albedo = ar.rgb;
        let roughness = ar.a;
        let emission = em.rgb;
        let metallic = em.a;
        let is_emissive = max(emission.r, max(emission.g, emission.b)) > 0.01;

        // Fill ping-pong G-Buffer on primary hit.
        if (b.bounce == 0u) {
            gbuf_pos_t[state.pixel_idx] = vec4<f32>(p, hit.t);
            let m_u8 = u32(round(clamp(metallic, 0.0, 1.0) * 255.0));
            let hit_bits = 1u | (u32(is_emissive) << 1u);
            gbuf_mat[state.pixel_idx] = vec4<u32>(pack_oct12_dir(n), mat.albedo_roughness, m_u8, hit_bits);
        }

        // Record bounce-1 hit geometry for ReSTIR GI candidate reuse.
        if (b.bounce == 1u && is_prim_diff) {
            gi_hit_pos[state.pixel_idx] = vec4<f32>(p, 1.0);
            gi_hit_norm[state.pixel_idx] = vec4<f32>(n, state.pdf_prev);
        }

        // Determine output channel for this hit's direct / tail radiance.
        // Smooth/glossy/metallic primary reflections stay sharp in CH_SPEC;
        // rough matte dielectric specular bounces (walls/boxes/plinth) route to CH_DIFF_DIR
        // so SVGF À-Trous removes isolated fireflies & speckle without losing energy.
        var out_ch = CH_DIFF_DIR;
        if (b.bounce >= 1u) {
            if (is_prim_diff) {
                out_ch = CH_GI_IND;
            } else if ((prev_flags & RAY_FLAG_PRIMARY_SPECULAR) != 0u) {
                out_ch = CH_SPEC;
            } else {
                out_ch = CH_DIFF_DIR;
            }
        }

        // Visual intersection with the moving area softbox (when animated away from static ceiling panel).
        var hit_moving_lamp = false;
        if (light_moved && (b.bounce == 0u || (b.bounce == 1u && prev_spec))) {
            let tl = hit_dynamic_light_rect(ray.orig_tmin.xyz, rd, ray.orig_tmin.w, hit.t, light_c, hx, hy, hz);
            if (tl > 0.0) {
                hit_moving_lamp = true;
                let lp = ray.orig_tmin.xyz + rd * tl;
                if (b.bounce == 0u) {
                    gbuf_pos_t[state.pixel_idx] = vec4<f32>(lp, tl);
                    gbuf_mat[state.pixel_idx] = vec4<u32>(pack_oct12_dir(vec3<f32>(0.0, -1.0, 0.0)), 0xFFFFFFFFu, 0u, 3u);
                    frame_emission[state.pixel_idx] += vec4<f32>(tp * emit_l, 0.0);
                } else {
                    route_radiance(state.pixel_idx, out_ch, tp * emit_l);
                }
            }
        }

        if (hit_moving_lamp) {
            // Handled above as a crisp emissive rectangle.
        } else if (is_emissive) {
            var w_bsdf = 1.0;
            if (!light_moved && b.bounce > 0u && !prev_spec && rd.y > 0.01 && abs(p.y - (light_c.y - hy)) < 0.06) {
                let pdf_light = (hit.t * hit.t) / max(light_area * rd.y, 1e-5);
                w_bsdf = power_heuristic(state.pdf_prev, pdf_light);
            }
            // When the lamp moves away, dim the recessed static skylight housing to prevent double-lighting.
            let panel_scale = select(1.0, 0.015, light_moved);
            var emit_c = tp * emit_l * panel_scale * w_bsdf;
            if (b.bounce >= 1u && !prev_spec) {
                emit_c = clamp_firefly(emit_c, SECONDARY_FIREFLY_LUM);
            }
            if (b.bounce == 0u) {
                frame_emission[state.pixel_idx] += vec4<f32>(emit_c, 0.0);
            } else {
                route_radiance(state.pixel_idx, out_ch, emit_c);
            }
        } else {
            let px = state.pixel_idx % u.params0.x;
            let py = state.pixel_idx / u.params0.x;
            let bn_dim = b.bounce * 4u;

            let ndv = max(dot(n, v), 1e-5);
            let f0 = mix(vec3<f32>(0.04), albedo, metallic);
            let alpha = ggx_alpha(roughness);
            let p_spec = spec_selection_prob(ndv, albedo, metallic, f0);
            let ray_bias = n * (cell_size * 1.9);

            // Cache lookup / insert for diffuse-capable surfaces.
            var my_cache_slot = CACHE_INVALID;
            var my_cache_hit = false;
            var my_cache_dir = vec3<f32>(0.0);
            var my_cache_ind = vec3<f32>(0.0);
            var my_dir_n = 0u;
            var my_ind_n = 0u;
            if (cache_enabled && metallic < 0.85) {
                did_cache_query = true;
                let res = cache_lookup_or_insert(p, n, frame_idx);
                my_cache_slot = res.x;
                my_cache_hit = res.y != 0u;
                did_cache_hit = my_cache_hit;
                if (my_cache_slot != CACHE_INVALID && my_cache_hit) {
                    let fc = atomicLoad(&cache_meta[my_cache_slot].frame_and_counts);
                    my_dir_n = (fc >> 20u) & 0x3Fu;
                    my_ind_n = (fc >> 26u) & 0x3Fu;
                    let crad = cache_rad[my_cache_slot];
                    my_cache_dir = unpack_rgb_f16(crad.dir_rg, crad.dir_b_pad);
                    my_cache_ind = unpack_rgb_f16(crad.ind_rg, crad.ind_b_pad);
                }
            }

            // Multi-bounce cache feedback into parent diffuse cell.
            if (cache_enabled && state.parent_cache_slot != CACHE_INVALID && my_cache_slot != CACHE_INVALID && my_cache_hit) {
                let e_total = my_cache_dir + my_cache_ind;
                let e_fb = clamp(albedo * (1.0 - metallic) * e_total, vec3<f32>(0.0), vec3<f32>(24.0));
                let qfb = vec3<u32>(e_fb * RAD_QUANT_SCALE);
                atomicAdd(&cache_accum[state.parent_cache_slot].ind_r, qfb.r);
                atomicAdd(&cache_accum[state.parent_cache_slot].ind_g, qfb.g);
                atomicAdd(&cache_accum[state.parent_cache_slot].ind_b, qfb.b);
                atomicAdd(&cache_accum[state.parent_cache_slot].ind_cnt, 1u);
            }

            // Mirror rays hitting matte diffuse surfaces read cached (E_dir + E_ind)
            // directly instead of spawning secondary shadow and diffuse rays.
            var mirror_cached_done = false;
            if (cache_enabled && is_rt_mode && b.bounce >= 1u && prev_spec && metallic < 0.85) {
                var e_dir_c = my_cache_dir;
                var e_ind_c = my_cache_ind;
                var have_dir = my_dir_n > 0u;
                var have_ind = my_ind_n > 0u;
                if (!have_dir || !have_ind) {
                    let lc = cache_lod_and_size(p, u.cam_pos.xyz);
                    let coarse = cache_lookup_only_lod(p, n, min(u32(lc.x) + 1u, 4u));
                    if (!have_dir && coarse.dir_n > 0u) {
                        e_dir_c = coarse.dir;
                        have_dir = true;
                    }
                    if (!have_ind && coarse.ind_n > 0u) {
                        e_ind_c = coarse.ind;
                        have_ind = true;
                    }
                }
                if (have_dir) {
                    if (!have_ind) {
                        e_ind_c = e_dir_c * 0.45 + vec3<f32>(0.42, 0.39, 0.35);
                    }
                    let f_v = fresnel_schlick(ndv, f0);
                    let diff_w = (vec3<f32>(1.0) - f_v) * (1.0 - metallic) * albedo * INV_PI;
                    let refl_c = clamp_firefly(tp * diff_w * (e_dir_c + e_ind_c), SECONDARY_FIREFLY_LUM);
                    route_radiance(state.pixel_idx, out_ch, refl_c);
                    mirror_cached_done = true;
                }
            }

            // 1) Queue decoupled NEE shadow ray(s) using isotropic Void-and-Cluster Blue Noise + Owen-Sobol.
            let bn_nee = bn_stbn_2d(px, py, frame_idx, bn_dim);
            let u_lx = bn_nee.x * 2.0 - 1.0;
            let u_lz = bn_nee.y * 2.0 - 1.0;
            let light_pt = vec3<f32>(light_c.x + u_lx * hx * 0.96, ly, light_c.z + u_lz * hz * 0.96);
            let shadow_orig = p + ray_bias;
            let to_light = light_pt - shadow_orig;
            let dist_sq = dot(to_light, to_light);
            let dist = sqrt(max(dist_sq, 1e-6));
            let l_dir = to_light / dist;
            let l_cos = max(dot(-l_dir, light_n), 0.0);
            let ndl_nee = max(dot(n, l_dir), 0.0);

            if (!mirror_cached_done && ndl_nee > 1e-4 && l_cos > 1e-4 && metallic < 0.995) {
                let bs = eval_brdf_split(n, v, l_dir, albedo, alpha, metallic, f0, p_spec);
                let pdf_light = dist_sq / max(light_area * l_cos, 1e-5);
                let w_light = power_heuristic(pdf_light, bs.pdf);
                let inv_pdf_l = ndl_nee / max(pdf_light, 1e-5);
                let max_lim = select(40.0, SECONDARY_FIREFLY_LUM, b.bounce >= 1u);
                let t_sh = max(dist - cell_size * 2.3, 0.0);

                let cache_irrad = clamp(emit_l * inv_pdf_l, vec3<f32>(0.0), vec3<f32>(32.0));
                let ir_rg = pack2x16float(cache_irrad.rg);

                if (b.bounce == 0u && is_rt_mode) {
                    if (metallic >= 0.70) {
                        // Metals route primary direct NEE straight to sharp specular channel.
                        let sc = clamp_firefly(tp * (bs.diff + bs.spec) * emit_l * inv_pdf_l * w_light, max_lim);
                        emit_shadow0 = true;
                        out_shadow0 = ShadowRay(
                            vec4<f32>(shadow_orig, t_sh),
                            vec4<f32>(l_dir, bitcast<f32>(pack2x16float(sc.rg))),
                            vec4<u32>(state.pixel_idx, pack2x16float(vec2<f32>(sc.b, cache_irrad.b)), my_cache_slot | (CH_SPEC << 28u), ir_rg),
                        );
                    } else {
                        // Dielectrics keep diffuse direct clean for SVGF demodulation...
                        let dc = clamp_firefly(tp * bs.diff * emit_l * inv_pdf_l * w_light, max_lim);
                        emit_shadow0 = true;
                        out_shadow0 = ShadowRay(
                            vec4<f32>(shadow_orig, t_sh),
                            vec4<f32>(l_dir, bitcast<f32>(pack2x16float(dc.rg))),
                            vec4<u32>(state.pixel_idx, pack2x16float(vec2<f32>(dc.b, cache_irrad.b)), my_cache_slot | (CH_DIFF_DIR << 28u), ir_rg),
                        );
                        // ...and split glossy highlights into specular when visibly bright (e.g. ceramic sphere).
                        let sc = clamp_firefly(tp * bs.spec * emit_l * inv_pdf_l * w_light, max_lim);
                        if (roughness < 0.35 && luminance(sc) > 0.015) {
                            emit_shadow1 = true;
                            out_shadow1 = ShadowRay(
                                vec4<f32>(shadow_orig, t_sh),
                                vec4<f32>(l_dir, bitcast<f32>(pack2x16float(sc.rg))),
                                vec4<u32>(state.pixel_idx, pack2x16float(vec2<f32>(sc.b, 0.0)), CACHE_INVALID | (CH_SPEC << 28u), 0u),
                            );
                        }
                    }
                } else {
                    let cc = clamp_firefly(tp * (bs.diff + bs.spec) * emit_l * inv_pdf_l * w_light, max_lim);
                    emit_shadow0 = true;
                    out_shadow0 = ShadowRay(
                        vec4<f32>(shadow_orig, t_sh),
                        vec4<f32>(l_dir, bitcast<f32>(pack2x16float(cc.rg))),
                        vec4<u32>(state.pixel_idx, pack2x16float(vec2<f32>(cc.b, cache_irrad.b)), my_cache_slot | (out_ch << 28u), ir_rg),
                    );
                }
            }

            let is_base_last = (b.bounce + 1u) >= max_bounces;

            // 2) Cache termination on last bounce with coarser-LOD fallback.
            if (!mirror_cached_done && is_base_last && cache_enabled && metallic < 0.85) {
                var e_ind = my_cache_ind;
                if (my_ind_n == 0u) {
                    // Fallback 1: probe coarser LOD + 1 cell for warm neighbor GI.
                    let lc = cache_lod_and_size(p, u.cam_pos.xyz);
                    let coarse = cache_lookup_only_lod(p, n, min(u32(lc.x) + 1u, 4u));
                    if (coarse.ind_n > 0u) {
                        e_ind = coarse.ind;
                    } else if (is_rt_mode && b.bounce >= 1u) {
                        // Fallback 2: prevent dark off-screen ceiling patches inside mirror reflections at B=1/B=2.
                        e_ind = my_cache_dir * 0.45 + vec3<f32>(0.42, 0.39, 0.35);
                    }
                }
                let f_v = fresnel_schlick(ndv, f0);
                let diff_w = (vec3<f32>(1.0) - f_v) * (1.0 - metallic) * albedo * INV_PI;
                let tail = clamp_firefly(tp * diff_w * e_ind, SECONDARY_FIREFLY_LUM);
                if (b.bounce == 0u && is_rt_mode) {
                    // Store B=1 cached indirect into GI channel (factored cleanly without primary albedo).
                    let ind_no_albedo = clamp_firefly(tp * (vec3<f32>(1.0) - f_v) * (1.0 - metallic) * INV_PI * e_ind, SECONDARY_FIREFLY_LUM);
                    frame_gi_rad[state.pixel_idx] += vec4<f32>(ind_no_albedo, 0.0);
                } else {
                    route_radiance(state.pixel_idx, out_ch, tail);
                }
            }

            // 3) Spawn next bounce (or specular continuation up to +2 for smooth surfaces).
            let onb = build_onb(n);
            let pick = bn_stbn_1d(px, py, frame_idx, bn_dim + 1u);
            let bn_brdf = bn_stbn_2d(px, py, frame_idx, bn_dim + 2u);
            let u1 = bn_brdf.x;
            let u2 = bn_brdf.y;
            let is_spec_pick = pick < p_spec;
            let is_smooth_spec = is_spec_pick && (roughness < 0.15 || (roughness < 0.20 && metallic > 0.5));
            let allow_spec_cont = is_rt_mode && is_smooth_spec && (spec_ext < 2u) && (b.bounce + 1u < MAX_TOTAL_BOUNCES);

            if (!mirror_cached_done && (!is_base_last || allow_spec_cont)) {
                var next_dir = vec3<f32>(0.0);
                var step_tp = vec3<f32>(0.0);
                var next_pdf = 0.0;
                var next_flags = 0u;
                var next_parent_slot = CACHE_INVALID;
                var ok = false;

                if (is_spec_pick) {
                    let ve = vec3<f32>(dot(v, onb[0]), dot(v, onb[1]), dot(v, onb[2]));
                    let he = sample_ggx_vndf(ve, alpha, u1, u2);
                    let h = normalize(onb * he);
                    next_dir = reflect(-v, h);
                    let ndl = dot(n, next_dir);
                    if (ndl > 1e-4) {
                        let ndh = max(dot(n, h), 1e-5);
                        let vdh = max(dot(v, h), 1e-5);
                        let f = fresnel_schlick(vdh, f0);
                        let g1l = g1_smith_ggx(ndl, alpha);
                        let g1v = g1_smith_ggx(ndv, alpha);
                        let ndf = d_ggx(ndh, alpha);
                        step_tp = (f * g1l) / max(p_spec, 1e-4);
                        next_pdf = p_spec * ((ndf * g1v) / max(4.0 * ndv, 1e-6)) + (1.0 - p_spec) * (ndl * INV_PI);
                        if (roughness < 0.15 || (roughness < 0.20 && metallic > 0.5)) {
                            next_flags |= RAY_FLAG_PREV_SPECULAR;
                        }
                        if (b.bounce == 0u) {
                            if (!is_rt_mode || roughness < 0.30 || metallic >= 0.70) {
                                next_flags |= RAY_FLAG_PRIMARY_SPECULAR;
                            }
                        } else {
                            next_flags |= prev_flags & (RAY_FLAG_PRIMARY_DIFFUSE | RAY_FLAG_PRIMARY_SPECULAR);
                        }
                        let next_ext = select(spec_ext, spec_ext + 1u, is_base_last);
                        next_flags |= (next_ext & RAY_EXT_MASK) << RAY_EXT_SHIFT;
                        ok = true;
                    }
                } else {
                    let le = sample_cosine_hemisphere(u1, u2);
                    next_dir = normalize(onb * le);
                    let ndl = max(dot(n, next_dir), 0.0);
                    if (ndl > 1e-4) {
                        let h = normalize(v + next_dir);
                        let vdh = max(dot(v, h), 0.0);
                        let ndh = max(dot(n, h), 0.0);
                        let f = fresnel_schlick(vdh, f0);
                        let p_diff = max(1.0 - p_spec, 1e-4);
                        if (b.bounce == 0u && is_rt_mode) {
                            // Factor out primary albedo and cosine pdf so frame_gi_rad holds L_o(p_1).
                            step_tp = vec3<f32>(1.0);
                            next_flags |= RAY_FLAG_PRIMARY_DIFFUSE;
                        } else {
                            step_tp = (vec3<f32>(1.0) - f) * (1.0 - metallic) * albedo / p_diff;
                            next_flags |= prev_flags & (RAY_FLAG_PRIMARY_DIFFUSE | RAY_FLAG_PRIMARY_SPECULAR);
                        }
                        let g1v = g1_smith_ggx(ndv, alpha);
                        let ndf = d_ggx(ndh, alpha);
                        next_pdf = p_spec * ((ndf * g1v) / max(4.0 * ndv, 1e-6)) + (1.0 - p_spec) * (ndl * INV_PI);
                        next_parent_slot = my_cache_slot;
                        ok = true;
                    }
                }

                if (ok) {
                    var new_tp = tp * step_tp;
                    if (b.bounce >= 1u && !is_base_last) {
                        let max_c = max(new_tp.r, max(new_tp.g, new_tp.b));
                        let survive_p = clamp(max_c, 0.05, 0.95);
                        if (rng_next_f32(&rng) > survive_p) {
                            ok = false;
                        } else {
                            new_tp /= survive_p;
                        }
                    }
                    let max_tp = max(new_tp.r, max(new_tp.g, new_tp.b));
                    if (ok && max_tp > 1e-4 && max_tp < 100.0) {
                        let next_orig = p + ray_bias + next_dir * (cell_size * 0.25);
                        next_ray = RayGeo(vec4<f32>(next_orig, cell_size * 0.45), vec4<f32>(next_dir, 60.0));
                        let packed_tp = pack_throughput(new_tp, next_flags);
                        next_state = RayState(state.pixel_idx, packed_tp.x, packed_tp.y, rng, next_pdf, next_parent_slot);
                        alive = true;

                        if (b.bounce == 0u) {
                            debug_bin_ids[state.pixel_idx] = compute_bin_id(next_orig, next_dir, world_size) + 1u;
                        }
                    }
                }
            }
        }
    }

    counter_add_wave(did_cache_query, lane_id, COUNTER_CACHE_QUERIES);
    counter_add_wave(did_cache_hit, lane_id, COUNTER_CACHE_HITS);

    let sh_slot0 = compact_alloc(emit_shadow0, lane_id, COUNTER_SHADOW_BASE + b.bounce);
    if (emit_shadow0) {
        shadow_queue[sh_slot0] = out_shadow0;
    }
    let sh_slot1 = compact_alloc(emit_shadow1, lane_id, COUNTER_SHADOW_BASE + b.bounce);
    if (emit_shadow1) {
        shadow_queue[sh_slot1] = out_shadow1;
    }

    let out_slot = compact_alloc(alive, lane_id, COUNTER_LIVE_BASE + b.bounce + 1u);
    if (alive) {
        rays_out[out_slot] = next_ray;
        states_out[out_slot] = next_state;
    }
}
