// Diagnostic shading pass for Modes 2-6 and Mode 8 (Spatial Hash Radiance Cache cells).
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> nodes: array<Node64>;
@group(0) @binding(2) var<storage, read> cell_geo: array<CellGeo>;
@group(0) @binding(3) var<storage, read> cell_mat: array<CellMat>;
@group(0) @binding(4) var<storage, read> rays: array<RayGeo>;
@group(0) @binding(5) var<storage, read> diag_hits: array<HitRecord>;
@group(0) @binding(6) var<storage, read_write> cache_meta: array<CacheMeta>;
@group(0) @binding(7) var<storage, read> cache_rad: array<CacheRad>;
@group(0) @binding(8) var out_tex: texture_storage_2d<rgba16float, write>;

fn heatmap_color(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.04, 0.09, 0.45);
    let c1 = vec3<f32>(0.02, 0.62, 0.85);
    let c2 = vec3<f32>(0.18, 0.85, 0.30);
    let c3 = vec3<f32>(0.98, 0.82, 0.08);
    let c4 = vec3<f32>(0.95, 0.14, 0.08);
    if (t < 0.25) {
        return mix(c0, c1, t * 4.0);
    } else if (t < 0.50) {
        return mix(c1, c2, (t - 0.25) * 4.0);
    } else if (t < 0.75) {
        return mix(c2, c3, (t - 0.50) * 4.0);
    }
    return mix(c3, c4, (t - 0.75) * 4.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.params0.x;
    let h = u.params0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let idx = gid.y * w + gid.x;
    let ray = rays[idx];
    let hit = diag_hits[idx];
    let mode = u.params0.w;
    let cell_size = u.params2.y;

    if (mode == 2u) {
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(heatmap_color(f32(hit.ray_id) / 96.0), 1.0));
        return;
    }

    if (hit.t < 0.0) {
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(sky_color(ray.dir_tmax.xyz), 1.0));
        return;
    }

    let rd = ray.dir_tmax.xyz;
    let p = ray.orig_tmin.xyz + rd * hit.t;
    var n = unpack_oct12(hit.normal_oct);
    if (dot(n, rd) > 0.0) {
        n = -n;
    }

    if (mode == 1u) {
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0));
        return;
    }

    if (mode == 3u) {
        let p_cell = p / cell_size;
        let cell_f = fract(p_cell);
        let brick_f = fract(p_cell * 0.25);

        let an = abs(n);
        let mask_x = select(1.0, 0.0, an.x > 0.88);
        let mask_y = select(1.0, 0.0, an.y > 0.88);
        let mask_z = select(1.0, 0.0, an.z > 0.88);

        let dc_x = select(1.0, min(cell_f.x, 1.0 - cell_f.x), mask_x > 0.5);
        let dc_y = select(1.0, min(cell_f.y, 1.0 - cell_f.y), mask_y > 0.5);
        let dc_z = select(1.0, min(cell_f.z, 1.0 - cell_f.z), mask_z > 0.5);
        let db_x = select(1.0, min(brick_f.x, 1.0 - brick_f.x), mask_x > 0.5);
        let db_y = select(1.0, min(brick_f.y, 1.0 - brick_f.y), mask_y > 0.5);
        let db_z = select(1.0, min(brick_f.z, 1.0 - brick_f.z), mask_z > 0.5);

        let d_cell = min(dc_x, min(dc_y, dc_z));
        let d_brick = min(db_x, min(db_y, db_z));

        let px_cells = max((hit.t * u.params2.z * 2.0) / (f32(h) * cell_size), 0.03);
        let cell_line = 1.0 - smoothstep(0.0, px_cells * 1.15, d_cell);
        let brick_line = 1.0 - smoothstep(0.0, px_cells * 0.42, d_brick);

        let light_dir = normalize(vec3<f32>(0.35, 0.85, 0.40));
        let lambert = 0.28 + 0.72 * max(dot(n, light_dir), 0.0);
        var col = (n * 0.5 + vec3<f32>(0.5)) * lambert;
        col = mix(col, vec3<f32>(0.06, 0.24, 0.34), cell_line * 0.45);
        col = mix(col, vec3<f32>(1.0, 0.88, 0.32), brick_line * 0.90);
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
        return;
    }

    if (mode == 5u) {
        let vis = exp(-hit.t * 0.085);
        let col = mix(vec3<f32>(0.03, 0.05, 0.12), vec3<f32>(0.90, 0.96, 1.0), vis);
        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
        return;
    }

    if (mode == 7u) {
        // Key 8: World-Space Spatial Hash Radiance Cache visualization (direct + indirect irradiance + LOD grid).
        let key = compute_cache_key(p, n, u.cam_pos.xyz);
        var found = false;
        var slot = 0u;
        for (var probe = 0u; probe < CACHE_PROBE_LIMIT; probe += 1u) {
            let s = (key.base_slot + probe) & CACHE_MASK;
            let csum = atomicLoad(&cache_meta[s].checksum);
            if (csum == key.checksum) {
                found = true;
                slot = s;
                break;
            }
            if (csum == 0u) {
                break;
            }
        }

        var col = vec3<f32>(0.06, 0.04, 0.12); // unpopulated / empty cell
        if (found) {
            let rad = cache_rad[slot];
            let dir_e = unpack_rgb_f16(rad.dir_rg, rad.dir_b_pad);
            let ind_e = unpack_rgb_f16(rad.ind_rg, rad.ind_b_pad);
            // Emphasize indirect color bleeding alongside direct light, soft tonemap into [0,1].
            let e_vis = (dir_e * 0.42 + ind_e * 1.15);
            col = e_vis / (vec3<f32>(1.0) + e_vis);
        }

        // Overlay crisp adaptive LOD cell borders.
        let pf = fract(p / key.cell_w);
        let an = abs(n);
        let ex = select(1.0, min(pf.x, 1.0 - pf.x), an.x <= 0.88);
        let ey = select(1.0, min(pf.y, 1.0 - pf.y), an.y <= 0.88);
        let ez = select(1.0, min(pf.z, 1.0 - pf.z), an.z <= 0.88);
        let d_edge = min(ex, min(ey, ez));
        let line = 1.0 - smoothstep(0.0, 0.035, d_edge);
        col = mix(col, vec3<f32>(0.03, 0.03, 0.04), line * 0.65);

        textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
        return;
    }

    // Key 5: Material albedo inspector.
    let mat = cell_mat[hit.cell_index];
    let ar = unpack_rgba8(mat.albedo_roughness);
    let em = unpack_emission_metallic(mat.emission_metallic);
    let display_c = select(ar.rgb, min(em.rgb * 0.12, vec3<f32>(1.0)), max(em.r, max(em.g, em.b)) > 0.05);
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(display_c, 1.0));
}
