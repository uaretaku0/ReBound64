struct TraceHit {
    t: f32,
    cell_index: u32,
    normal_oct: u32,
    steps: u32,
}

fn unpack_oct12(packed: u32) -> vec3<f32> {
    let ix = f32(packed & 0x0FFFu) * (1.0 / 4095.0);
    let iy = f32((packed >> 12u) & 0x0FFFu) * (1.0 / 4095.0);
    let ox = ix * 2.0 - 1.0;
    let oy = iy * 2.0 - 1.0;
    let oz = 1.0 - abs(ox) - abs(oy);
    var x = ox;
    var y = oy;
    if (oz < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        x = (1.0 - abs(oy)) * sx;
        y = (1.0 - abs(ox)) * sy;
    }
    return normalize(vec3<f32>(x, y, oz));
}

fn unpack_plane_d(packed: u32) -> f32 {
    let raw = (packed >> 24u) & 0xFFu;
    let signed_val = f32(i32(raw << 24u) >> 24u);
    return (signed_val * (1.0 / 127.0)) * PLANE_D_MAX;
}

fn unpack_rgba8(v: u32) -> vec4<f32> {
    let r = f32(v & 0xFFu);
    let g = f32((v >> 8u) & 0xFFu);
    let b = f32((v >> 16u) & 0xFFu);
    let a = f32((v >> 24u) & 0xFFu);
    return vec4<f32>(r, g, b, a) * (1.0 / 255.0);
}

fn unpack_emission_metallic(v: u32) -> vec4<f32> {
    let rq = f32(v & 0x3Fu);
    let gq = f32((v >> 6u) & 0x3Fu);
    let bq = f32((v >> 12u) & 0x3Fu);
    let biased_exp = (v >> 18u) & 0x3Fu;
    let metallic = f32((v >> 24u) & 0xFFu) * (1.0 / 255.0);
    if (biased_exp == 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, metallic);
    }
    let exp_val = f32(i32(biased_exp) - 16 - 5);
    let scale = exp2(exp_val);
    return vec4<f32>(rq * scale, gq * scale, bq * scale, metallic);
}

// Exact IEEE-754 coordinate in [1.0, 2.0] for integer grid coordinate bound_int in [0, 1024].
fn bound_norm(bound_int: u32) -> f32 {
    return bitcast<f32>(0x3F800000u + (bound_int << 13u));
}

fn intersect_vector_cell(
    cell_origin: vec3<f32>,
    ro_cell: vec3<f32>,
    rd: vec3<f32>,
    t_enter: f32,
    t_exit: f32,
    packed: u32,
) -> f32 {
    let n = unpack_oct12(packed);
    let d = unpack_plane_d(packed);
    let denom = dot(rd, n);
    let p_enter_local = (ro_cell + rd * t_enter) - cell_origin - vec3<f32>(0.5);
    let s_enter = dot(p_enter_local, n) + d;
    let span = max(t_exit - t_enter, 0.0);

    if (denom < -1e-6) {
        if (s_enter <= 0.0) {
            return t_enter;
        }
        let t_rel = -s_enter / denom;
        if (t_rel <= span) {
            return t_enter + t_rel;
        }
    } else if (abs(s_enter) <= 0.002 && abs(denom) <= 1e-6) {
        return t_enter;
    }
    return -1.0;
}

// Sparse 64-Tree traversal using a 4-u32 register stack (16 bytes -> stays in VGPRs on RDNA 1 / GCN)
// and Laine & Karras [1.0, 2.0) fixed-exponent cell boundaries.
fn trace_64tree(
    ro_world: vec3<f32>,
    rd_world: vec3<f32>,
    t_min_w: f32,
    t_max_w: f32,
    active_res: u32,
    cell_size: f32,
) -> TraceHit {
    let rd = rd_world;
    let inv_cell = 1.0 / cell_size;
    let ro_cell = ro_world * inv_cell;
    let t_min = t_min_w * inv_cell;
    let t_max = t_max_w * inv_cell;
    let active_f = f32(active_res);

    let safe_x = abs(rd.x) > 1e-8;
    let safe_y = abs(rd.y) > 1e-8;
    let safe_z = abs(rd.z) > 1e-8;
    let inv_dir = vec3<f32>(
        select(1e30, 1.0 / rd.x, safe_x),
        select(1e30, 1.0 / rd.y, safe_y),
        select(1e30, 1.0 / rd.z, safe_z),
    );

    let t0 = (vec3<f32>(0.0) - ro_cell) * inv_dir;
    let t1 = (vec3<f32>(active_f) - ro_cell) * inv_dir;
    let t_small = min(t0, t1);
    let t_big = max(t0, t1);
    let t_box_enter = max(t_small.x, max(t_small.y, t_small.z));
    let t_box_exit = min(min(t_big.x, min(t_big.y, t_big.z)), t_max);

    var miss = TraceHit(-1.0, 0u, 0u, 0u);
    var t_cur = max(t_box_enter, t_min);
    if (t_cur >= t_box_exit) {
        return miss;
    }

    let ro_norm = vec3<f32>(1.0) + ro_cell * (1.0 / TREE_CAPACITY_F);
    let inv_dir_norm = inv_dir * TREE_CAPACITY_F;

    let p_init = clamp(ro_cell + rd * t_cur, vec3<f32>(0.0), vec3<f32>(active_f - 1e-3));
    var cur_pos = vec3<u32>(u32(p_init.x), u32(p_init.y), u32(p_init.z));

    var stack: array<u32, 4>;
    var depth: u32 = 0u;
    var node_idx: u32 = 0u;
    var node = nodes[0u];
    var steps: u32 = 0u;

    let rd_pos_x = rd.x >= 0.0;
    let rd_pos_y = rd.y >= 0.0;
    let rd_pos_z = rd.z >= 0.0;

    loop {
        if (steps >= 512u) {
            break;
        }
        steps += 1u;

        let shift = 2u * (4u - depth);
        let cell_w = 1u << shift;
        let align_mask = ~(cell_w - 1u);
        let base = cur_pos & vec3<u32>(align_mask);

        let cx = (base.x >> shift) & 3u;
        let cy = (base.y >> shift) & 3u;
        let cz = (base.z >> shift) & 3u;
        let bit_idx = (cz << 4u) | (cy << 2u) | cx;
        let is_hi = bit_idx >= 32u;
        let local_bit = bit_idx & 31u;
        let word = select(node.mask_lo, node.mask_hi, is_hi);
        let occupied = ((word >> local_bit) & 1u) != 0u;

        let bx = base.x + select(0u, cell_w, rd_pos_x);
        let by = base.y + select(0u, cell_w, rd_pos_y);
        let bz = base.z + select(0u, cell_w, rd_pos_z);

        let tx = select(1e30, (bound_norm(bx) - ro_norm.x) * inv_dir_norm.x, safe_x);
        let ty = select(1e30, (bound_norm(by) - ro_norm.y) * inv_dir_norm.y, safe_y);
        let tz = select(1e30, (bound_norm(bz) - ro_norm.z) * inv_dir_norm.z, safe_z);
        let t_step = min(tx, min(ty, tz));

        if (occupied) {
            let lower_mask = (1u << local_bit) - 1u;
            let offset = select(
                countOneBits(node.mask_lo & lower_mask),
                countOneBits(node.mask_lo) + countOneBits(node.mask_hi & lower_mask),
                is_hi,
            );
            let child_idx = (node.child_ptr & 0x7FFFFFFFu) + offset;

            if (depth == 4u) {
                let t_cell_exit = min(t_step, t_box_exit);
                let packed = cell_geo[child_idx].packed_normal_d;
                let t_hit = intersect_vector_cell(vec3<f32>(base), ro_cell, rd, t_cur, t_cell_exit, packed);
                if (t_hit >= t_min && t_hit <= t_max) {
                    return TraceHit(t_hit * cell_size, child_idx, packed & 0x00FFFFFFu, steps);
                }
            } else {
                stack[depth] = node_idx;
                depth += 1u;
                node_idx = child_idx;
                node = nodes[node_idx];
                continue;
            }
        }

        if (t_step >= t_box_exit) {
            break;
        }

        let step_x = tx <= t_step;
        let step_y = ty <= t_step;
        let step_z = tz <= t_step;

        var new_base = base;
        if (step_x) {
            if (rd_pos_x) {
                new_base.x += cell_w;
                if (new_base.x >= active_res) { break; }
            } else {
                if (new_base.x < cell_w) { break; }
                new_base.x -= cell_w;
            }
        }
        if (step_y) {
            if (rd_pos_y) {
                new_base.y += cell_w;
                if (new_base.y >= active_res) { break; }
            } else {
                if (new_base.y < cell_w) { break; }
                new_base.y -= cell_w;
            }
        }
        if (step_z) {
            if (rd_pos_z) {
                new_base.z += cell_w;
                if (new_base.z >= active_res) { break; }
            } else {
                if (new_base.z < cell_w) { break; }
                new_base.z -= cell_w;
            }
        }

        let xor_bits = (base.x ^ new_base.x) | (base.y ^ new_base.y) | (base.z ^ new_base.z);
        let hi_bit = 31u - countLeadingZeros(xor_bits);
        let lvl_up = hi_bit >> 1u;
        var target_depth = 0u;
        if (lvl_up < 4u) {
            target_depth = 4u - lvl_up;
        }
        if (target_depth < depth) {
            depth = target_depth;
            node_idx = stack[depth];
            node = nodes[node_idx];
        }

        t_cur = max(t_cur, t_step);
        let p_step = ro_cell + rd * t_cur;

        let hi_x = new_base.x + cell_w - 1u;
        let hi_y = new_base.y + cell_w - 1u;
        let hi_z = new_base.z + cell_w - 1u;

        let ex = select(
            u32(clamp(p_step.x, f32(new_base.x), f32(new_base.x + cell_w) - 1e-3)),
            select(hi_x, new_base.x, rd_pos_x),
            step_x,
        );
        let ey = select(
            u32(clamp(p_step.y, f32(new_base.y), f32(new_base.y + cell_w) - 1e-3)),
            select(hi_y, new_base.y, rd_pos_y),
            step_y,
        );
        let ez = select(
            u32(clamp(p_step.z, f32(new_base.z), f32(new_base.z + cell_w) - 1e-3)),
            select(hi_z, new_base.z, rd_pos_z),
            step_z,
        );
        cur_pos = vec3<u32>(ex, ey, ez);
    }

    miss.steps = steps;
    return miss;
}

// Ultra-light any-hit shadow traversal: exits immediately on the first occupied Vector Cell hit,
// never reads CellMat, never tracks closest t/normals/steps.
fn trace_anyhit_64tree(
    ro_world: vec3<f32>,
    rd_world: vec3<f32>,
    t_min_w: f32,
    t_max_w: f32,
    active_res: u32,
    cell_size: f32,
) -> bool {
    let rd = rd_world;
    let inv_cell = 1.0 / cell_size;
    let ro_cell = ro_world * inv_cell;
    let t_min = t_min_w * inv_cell;
    let t_max = t_max_w * inv_cell;
    let active_f = f32(active_res);

    let safe_x = abs(rd.x) > 1e-8;
    let safe_y = abs(rd.y) > 1e-8;
    let safe_z = abs(rd.z) > 1e-8;
    let inv_dir = vec3<f32>(
        select(1e30, 1.0 / rd.x, safe_x),
        select(1e30, 1.0 / rd.y, safe_y),
        select(1e30, 1.0 / rd.z, safe_z),
    );

    let t0 = (vec3<f32>(0.0) - ro_cell) * inv_dir;
    let t1 = (vec3<f32>(active_f) - ro_cell) * inv_dir;
    let t_small = min(t0, t1);
    let t_big = max(t0, t1);
    let t_box_enter = max(t_small.x, max(t_small.y, t_small.z));
    let t_box_exit = min(min(t_big.x, min(t_big.y, t_big.z)), t_max);

    var t_cur = max(t_box_enter, t_min);
    if (t_cur >= t_box_exit) {
        return false;
    }

    let ro_norm = vec3<f32>(1.0) + ro_cell * (1.0 / TREE_CAPACITY_F);
    let inv_dir_norm = inv_dir * TREE_CAPACITY_F;

    let p_init = clamp(ro_cell + rd * t_cur, vec3<f32>(0.0), vec3<f32>(active_f - 1e-3));
    var cur_pos = vec3<u32>(u32(p_init.x), u32(p_init.y), u32(p_init.z));

    var stack: array<u32, 4>;
    var depth: u32 = 0u;
    var node_idx: u32 = 0u;
    var node = nodes[0u];
    var steps: u32 = 0u;

    let rd_pos_x = rd.x >= 0.0;
    let rd_pos_y = rd.y >= 0.0;
    let rd_pos_z = rd.z >= 0.0;

    loop {
        if (steps >= 256u) {
            break;
        }
        steps += 1u;

        let shift = 2u * (4u - depth);
        let cell_w = 1u << shift;
        let align_mask = ~(cell_w - 1u);
        let base = cur_pos & vec3<u32>(align_mask);

        let cx = (base.x >> shift) & 3u;
        let cy = (base.y >> shift) & 3u;
        let cz = (base.z >> shift) & 3u;
        let bit_idx = (cz << 4u) | (cy << 2u) | cx;
        let is_hi = bit_idx >= 32u;
        let local_bit = bit_idx & 31u;
        let word = select(node.mask_lo, node.mask_hi, is_hi);
        let occupied = ((word >> local_bit) & 1u) != 0u;

        let bx = base.x + select(0u, cell_w, rd_pos_x);
        let by = base.y + select(0u, cell_w, rd_pos_y);
        let bz = base.z + select(0u, cell_w, rd_pos_z);

        let tx = select(1e30, (bound_norm(bx) - ro_norm.x) * inv_dir_norm.x, safe_x);
        let ty = select(1e30, (bound_norm(by) - ro_norm.y) * inv_dir_norm.y, safe_y);
        let tz = select(1e30, (bound_norm(bz) - ro_norm.z) * inv_dir_norm.z, safe_z);
        let t_step = min(tx, min(ty, tz));

        if (occupied) {
            let lower_mask = (1u << local_bit) - 1u;
            let offset = select(
                countOneBits(node.mask_lo & lower_mask),
                countOneBits(node.mask_lo) + countOneBits(node.mask_hi & lower_mask),
                is_hi,
            );
            let child_idx = (node.child_ptr & 0x7FFFFFFFu) + offset;

            if (depth == 4u) {
                let t_cell_exit = min(t_step, t_box_exit);
                let packed = cell_geo[child_idx].packed_normal_d;
                let t_hit = intersect_vector_cell(vec3<f32>(base), ro_cell, rd, t_cur, t_cell_exit, packed);
                if (t_hit >= t_min && t_hit <= t_max) {
                    return true;
                }
            } else {
                stack[depth] = node_idx;
                depth += 1u;
                node_idx = child_idx;
                node = nodes[node_idx];
                continue;
            }
        }

        if (t_step >= t_box_exit) {
            break;
        }

        let step_x = tx <= t_step;
        let step_y = ty <= t_step;
        let step_z = tz <= t_step;

        var new_base = base;
        if (step_x) {
            if (rd_pos_x) {
                new_base.x += cell_w;
                if (new_base.x >= active_res) { break; }
            } else {
                if (new_base.x < cell_w) { break; }
                new_base.x -= cell_w;
            }
        }
        if (step_y) {
            if (rd_pos_y) {
                new_base.y += cell_w;
                if (new_base.y >= active_res) { break; }
            } else {
                if (new_base.y < cell_w) { break; }
                new_base.y -= cell_w;
            }
        }
        if (step_z) {
            if (rd_pos_z) {
                new_base.z += cell_w;
                if (new_base.z >= active_res) { break; }
            } else {
                if (new_base.z < cell_w) { break; }
                new_base.z -= cell_w;
            }
        }

        let xor_bits = (base.x ^ new_base.x) | (base.y ^ new_base.y) | (base.z ^ new_base.z);
        let hi_bit = 31u - countLeadingZeros(xor_bits);
        let lvl_up = hi_bit >> 1u;
        var target_depth = 0u;
        if (lvl_up < 4u) {
            target_depth = 4u - lvl_up;
        }
        if (target_depth < depth) {
            depth = target_depth;
            node_idx = stack[depth];
            node = nodes[node_idx];
        }

        t_cur = max(t_cur, t_step);
        let p_step = ro_cell + rd * t_cur;

        let hi_x = new_base.x + cell_w - 1u;
        let hi_y = new_base.y + cell_w - 1u;
        let hi_z = new_base.z + cell_w - 1u;

        let ex = select(
            u32(clamp(p_step.x, f32(new_base.x), f32(new_base.x + cell_w) - 1e-3)),
            select(hi_x, new_base.x, rd_pos_x),
            step_x,
        );
        let ey = select(
            u32(clamp(p_step.y, f32(new_base.y), f32(new_base.y + cell_w) - 1e-3)),
            select(hi_y, new_base.y, rd_pos_y),
            step_y,
        );
        let ez = select(
            u32(clamp(p_step.z, f32(new_base.z), f32(new_base.z + cell_w) - 1e-3)),
            select(hi_z, new_base.z, rd_pos_z),
            step_z,
        );
        cur_pos = vec3<u32>(ex, ey, ez);
    }

    return false;
}
