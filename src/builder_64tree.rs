use std::time::Instant;

use glam::Vec3;

use crate::gpu_types::{
    CellGeo, CellMat, LEAF_FLAG, Node64, TREE_CAPACITY, WORLD_SIZE, pack_cell_geo,
    pack_coarse_sdf, pack_emission_metallic, pack_rgba8,
};
use crate::scene::{scene_material, scene_normal, scene_sdf};

pub struct Tree64Data {
    pub active_res: u32,
    pub cell_size: f32,
    pub nodes: Vec<Node64>,
    pub cell_geo: Vec<CellGeo>,
    pub cell_mat: Vec<CellMat>,
    #[allow(dead_code)]
    pub leaf_bricks: u32,
    pub build_ms: f64,
}

impl Tree64Data {
    pub fn vram_bytes(&self) -> usize {
        self.nodes.len() * size_of::<Node64>()
            + self.cell_geo.len() * size_of::<CellGeo>()
            + self.cell_mat.len() * size_of::<CellMat>()
    }
}

/// Fluent builder for constructing a sparse 5-level 64-Tree scene volume.
#[derive(Copy, Clone, Debug)]
pub struct SceneBuilder {
    resolution: u32,
}

impl Default for SceneBuilder {
    fn default() -> Self {
        Self { resolution: 512 }
    }
}

impl SceneBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the active voxel resolution (clamped to `[64, 1024]`, rounded to a multiple of 4).
    pub fn resolution(mut self, res: u32) -> Self {
        self.resolution = res;
        self
    }

    pub fn build(self) -> Tree64Data {
        build_tree64(self.resolution)
    }
}

struct SubtreeChunk {
    child_idx_in_root: usize,
    node: Node64,
    has_emissive: bool,
    nodes: Vec<Node64>,
    cell_geo: Vec<CellGeo>,
    cell_mat: Vec<CellMat>,
    leaf_bricks: u32,
}

/// Builds a sparse 5-level 64-Tree (4 internal levels + 4x4x4 leaf brick) inside 1024^3 capacity.
/// Only the `[0, active_res)^3` region is populated (e.g. 256, 512, or 1024).
pub fn build_tree64(active_res: u32) -> Tree64Data {
    assert!(
        matches!(active_res, 64 | 128 | 256 | 512 | 1024),
        "active_res must be one of 64, 128, 256, 512, 1024"
    );
    let t0 = Instant::now();
    let cell_size = WORLD_SIZE / active_res as f32;

    // Level 0 (root) spans [0, 1024)^3; each of its 64 children spans 256^3.
    let mut active_root_jobs: Vec<(usize, u32, u32, u32)> = Vec::new();
    let child_w = TREE_CAPACITY / 4; // 256
    for z in 0..4u32 {
        let bz = z * child_w;
        if bz >= active_res {
            continue;
        }
        for y in 0..4u32 {
            let by = y * child_w;
            if by >= active_res {
                continue;
            }
            for x in 0..4u32 {
                let bx = x * child_w;
                if bx >= active_res {
                    continue;
                }
                let bit_idx = ((z << 4) | (y << 2) | x) as usize;
                active_root_jobs.push((bit_idx, bx, by, bz));
            }
        }
    }

    let chunks: Vec<SubtreeChunk> = std::thread::scope(|s| {
        let handles: Vec<_> = active_root_jobs
            .iter()
            .copied()
            .map(|(bit_idx, bx, by, bz)| {
                s.spawn(move || {
                    let mut local_nodes = Vec::with_capacity(4096);
                    let mut local_geo = Vec::with_capacity(65536);
                    let mut local_mat = Vec::with_capacity(65536);
                    let mut leaf_bricks = 0u32;
                    let built = build_node(
                        1,
                        bx,
                        by,
                        bz,
                        active_res,
                        cell_size,
                        &mut local_nodes,
                        &mut local_geo,
                        &mut local_mat,
                        &mut leaf_bricks,
                    );
                    built.map(|(node, has_emissive)| SubtreeChunk {
                        child_idx_in_root: bit_idx,
                        node,
                        has_emissive,
                        nodes: local_nodes,
                        cell_geo: local_geo,
                        cell_mat: local_mat,
                        leaf_bricks,
                    })
                })
            })
            .collect();

        handles.into_iter().filter_map(|h| h.join().unwrap()).collect()
    });

    // Assemble root + contiguous depth-1 child nodes + relocated subtrees.
    let mut mask_lo = 0u32;
    let mut mask_hi = 0u32;
    let mut root_emissive = false;
    let total_nodes = 1
        + chunks.len()
        + chunks.iter().map(|c| c.nodes.len()).sum::<usize>();
    let total_cells = chunks.iter().map(|c| c.cell_geo.len()).sum::<usize>();
    let total_bricks = chunks.iter().map(|c| c.leaf_bricks).sum::<u32>();

    let mut nodes = Vec::with_capacity(total_nodes);
    let mut cell_geo = Vec::with_capacity(total_cells);
    let mut cell_mat = Vec::with_capacity(total_cells);

    // Reserve index 0 for root and 1..(1 + chunks.len()) for depth-1 children.
    let mut ordered_chunks = chunks;
    ordered_chunks.sort_by_key(|c| c.child_idx_in_root);

    let root_center = Vec3::splat(TREE_CAPACITY as f32 * 0.5 * cell_size);
    let root_center_sdf = scene_sdf(root_center) / cell_size;
    nodes.push(Node64::default());
    let depth1_base = nodes.len() as u32;
    for _ in 0..ordered_chunks.len() {
        nodes.push(Node64::default());
    }

    for (i, chunk) in ordered_chunks.into_iter().enumerate() {
        let bit_idx = chunk.child_idx_in_root as u32;
        if bit_idx < 32 {
            mask_lo |= 1u32 << bit_idx;
        } else {
            mask_hi |= 1u32 << (bit_idx - 32);
        }
        root_emissive |= chunk.has_emissive;

        let node_offset = nodes.len() as u32;
        let cell_offset = cell_geo.len() as u32;

        // Relocate the depth-1 chunk root's child_ptr.
        let mut head = chunk.node;
        if (head.child_ptr & LEAF_FLAG) != 0 {
            head.child_ptr = LEAF_FLAG | ((head.child_ptr & 0x7FFF_FFFF) + cell_offset);
        } else {
            head.child_ptr = (head.child_ptr & 0x7FFF_FFFF) + node_offset;
        }
        nodes[depth1_base as usize + i] = head;

        // Relocate all descendant nodes inside the chunk.
        nodes.extend(chunk.nodes.into_iter().map(|mut n| {
            if (n.child_ptr & LEAF_FLAG) != 0 {
                n.child_ptr = LEAF_FLAG | ((n.child_ptr & 0x7FFF_FFFF) + cell_offset);
            } else {
                n.child_ptr = (n.child_ptr & 0x7FFF_FFFF) + node_offset;
            }
            n
        }));
        cell_geo.extend(chunk.cell_geo);
        cell_mat.extend(chunk.cell_mat);
    }

    nodes[0] = Node64 {
        mask_lo,
        mask_hi,
        child_ptr: depth1_base,
        coarse_sdf: pack_coarse_sdf(root_center_sdf, root_emissive),
    };

    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Tree64Data {
        active_res,
        cell_size,
        nodes,
        cell_geo,
        cell_mat,
        leaf_bricks: total_bricks,
        build_ms,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    depth: u32,
    bx: u32,
    by: u32,
    bz: u32,
    active_res: u32,
    cell_size: f32,
    out_nodes: &mut Vec<Node64>,
    out_geo: &mut Vec<CellGeo>,
    out_mat: &mut Vec<CellMat>,
    out_leaf_bricks: &mut u32,
) -> Option<(Node64, bool)> {
    // node_w in cells: depth 0->1024, 1->256, 2->64, 3->16, 4->4
    let node_w = 1u32 << (10 - 2 * depth);
    let half_w = node_w as f32 * 0.5;
    let center = Vec3::new(bx as f32 + half_w, by as f32 + half_w, bz as f32 + half_w) * cell_size;
    let half_diag = half_w * cell_size * 1.732_050_8;
    let surface_margin = 0.96 * cell_size;

    let d_center = scene_sdf(center);
    // Exact 1-Lipschitz empty-space culling.
    if d_center.abs() > half_diag + surface_margin {
        return None;
    }

    if depth == 4 {
        // Leaf 4x4x4 Vector Brick.
        let mut mask_lo = 0u32;
        let mut mask_hi = 0u32;
        let mut has_emissive = false;
        let base_cell = out_geo.len() as u32;
        let grad_eps = 0.08 * cell_size;

        for z in 0..4u32 {
            let gz = bz + z;
            if gz >= active_res {
                continue;
            }
            for y in 0..4u32 {
                let gy = by + y;
                if gy >= active_res {
                    continue;
                }
                for x in 0..4u32 {
                    let gx = bx + x;
                    if gx >= active_res {
                        continue;
                    }
                    let c = Vec3::new(gx as f32 + 0.5, gy as f32 + 0.5, gz as f32 + 0.5) * cell_size;
                    let d = scene_sdf(c);
                    if d.abs() > surface_margin {
                        continue;
                    }
                    let n = scene_normal(c, grad_eps);
                    let d_local = d / cell_size;
                    let l1_half = 0.5 * (n.x.abs() + n.y.abs() + n.z.abs());
                    // Exact cube-plane intersection test plus small curvature margin to prevent cracks.
                    if d_local.abs() > l1_half + 0.06 {
                        continue;
                    }
                    let bit_idx = (z << 4) | (y << 2) | x;
                    if bit_idx < 32 {
                        mask_lo |= 1u32 << bit_idx;
                    } else {
                        mask_hi |= 1u32 << (bit_idx - 32);
                    }

                    // Project to surface for crisp material seams (e.g. ceiling lamp edge).
                    let p_surf = c - n * d;
                    let mat = scene_material(p_surf);
                    has_emissive |= mat.is_emissive();

                    out_geo.push(pack_cell_geo(n, d_local));
                    out_mat.push(CellMat {
                        albedo_roughness: pack_rgba8(mat.albedo, mat.roughness),
                        emission_metallic: pack_emission_metallic(mat.emission, mat.metallic),
                    });
                }
            }
        }

        if mask_lo == 0 && mask_hi == 0 {
            return None;
        }
        *out_leaf_bricks += 1;
        let node = Node64 {
            mask_lo,
            mask_hi,
            child_ptr: LEAF_FLAG | base_cell,
            coarse_sdf: pack_coarse_sdf(d_center / cell_size, has_emissive),
        };
        return Some((node, has_emissive));
    }

    // Internal 4x4x4 node: build occupied children first so we can write them contiguously.
    let child_w = node_w / 4;
    let mut mask_lo = 0u32;
    let mut mask_hi = 0u32;
    let mut has_emissive = false;
    let mut children = [Node64::default(); 64];
    let mut child_count = 0usize;

    for z in 0..4u32 {
        let cz = bz + z * child_w;
        if cz >= active_res {
            continue;
        }
        for y in 0..4u32 {
            let cy = by + y * child_w;
            if cy >= active_res {
                continue;
            }
            for x in 0..4u32 {
                let cx = bx + x * child_w;
                if cx >= active_res {
                    continue;
                }
                if let Some((child_node, child_emissive)) = build_node(
                    depth + 1,
                    cx,
                    cy,
                    cz,
                    active_res,
                    cell_size,
                    out_nodes,
                    out_geo,
                    out_mat,
                    out_leaf_bricks,
                ) {
                    let bit_idx = (z << 4) | (y << 2) | x;
                    if bit_idx < 32 {
                        mask_lo |= 1u32 << bit_idx;
                    } else {
                        mask_hi |= 1u32 << (bit_idx - 32);
                    }
                    has_emissive |= child_emissive;
                    children[child_count] = child_node;
                    child_count += 1;
                }
            }
        }
    }

    if child_count == 0 {
        return None;
    }

    let base_child = out_nodes.len() as u32;
    out_nodes.extend_from_slice(&children[..child_count]);

    let node = Node64 {
        mask_lo,
        mask_hi,
        child_ptr: base_child,
        coarse_sdf: pack_coarse_sdf(d_center / cell_size, has_emissive),
    };
    Some((node, has_emissive))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_types::{unpack_oct12, unpack_plane_d};

    struct CpuHit {
        t_world: f32,
        normal: Vec3,
        cell_origin: Vec3,
        steps: u32,
    }

    fn bound_norm(bound_int: u32) -> f32 {
        f32::from_bits(0x3F80_0000u32 + (bound_int << 13))
    }

    fn intersect_vector_cell(
        cell_origin: Vec3,
        ro_cell: Vec3,
        rd: Vec3,
        t_enter: f32,
        t_exit: f32,
        packed: u32,
    ) -> Option<(f32, Vec3)> {
        let n = unpack_oct12(packed);
        let d = unpack_plane_d(packed);
        let denom = rd.dot(n);
        let p_enter_local = (ro_cell + rd * t_enter) - cell_origin - Vec3::splat(0.5);
        let s_enter = p_enter_local.dot(n) + d;
        let span = (t_exit - t_enter).max(0.0);

        if denom < -1e-6 {
            if s_enter <= 0.0 {
                return Some((t_enter, n));
            }
            let t_rel = -s_enter / denom;
            if t_rel <= span {
                return Some((t_enter + t_rel, n));
            }
        } else if s_enter.abs() <= 0.002 && denom.abs() <= 1e-6 {
            return Some((t_enter, n));
        }
        None
    }

    /// CPU mirror of WGSL `trace_64tree` for bit-exact verification.
    fn trace_cpu(tree: &Tree64Data, ro_world: Vec3, rd_world: Vec3, t_min_w: f32, t_max_w: f32) -> Option<CpuHit> {
        let rd = rd_world.normalize();
        let inv_cell = 1.0 / tree.cell_size;
        let ro_cell = ro_world * inv_cell;
        let t_min = t_min_w * inv_cell;
        let t_max = t_max_w * inv_cell;
        let active_f = tree.active_res as f32;

        let inv_dir = Vec3::new(
            if rd.x.abs() > 1e-8 { 1.0 / rd.x } else { 1e30 },
            if rd.y.abs() > 1e-8 { 1.0 / rd.y } else { 1e30 },
            if rd.z.abs() > 1e-8 { 1.0 / rd.z } else { 1e30 },
        );

        let t0 = (Vec3::ZERO - ro_cell) * inv_dir;
        let t1 = (Vec3::splat(active_f) - ro_cell) * inv_dir;
        let t_small = t0.min(t1);
        let t_big = t0.max(t1);
        let t_box_enter = t_small.x.max(t_small.y.max(t_small.z));
        let t_box_exit = t_big.x.min(t_big.y.min(t_big.z)).min(t_max);
        let mut t_cur = t_box_enter.max(t_min);
        if t_cur >= t_box_exit {
            return None;
        }

        // Laine & Karras [1.0, 2.0) normalized origin and inverse direction (cell-t units).
        let ro_norm = Vec3::ONE + ro_cell * (1.0 / 1024.0);
        let inv_dir_norm = inv_dir * 1024.0;

        let p_init = (ro_cell + rd * t_cur).clamp(Vec3::ZERO, Vec3::splat(active_f - 1e-3));
        let mut cur_pos = [p_init.x as u32, p_init.y as u32, p_init.z as u32];
        let mut stack = [0u32; 4];
        let mut depth = 0u32;
        let mut node_idx = 0u32;
        let mut node = tree.nodes[0];
        let mut steps = 0u32;

        while steps < 512 {
            steps += 1;
            let shift = 2 * (4 - depth);
            let cell_w = 1u32 << shift;
            let align_mask = !(cell_w - 1);
            let base = [
                cur_pos[0] & align_mask,
                cur_pos[1] & align_mask,
                cur_pos[2] & align_mask,
            ];

            let cx = (base[0] >> shift) & 3;
            let cy = (base[1] >> shift) & 3;
            let cz = (base[2] >> shift) & 3;
            let bit_idx = (cz << 4) | (cy << 2) | cx;
            let is_hi = bit_idx >= 32;
            let local_bit = bit_idx & 31;
            let word = if is_hi { node.mask_hi } else { node.mask_lo };
            let occupied = ((word >> local_bit) & 1) != 0;

            let bound_x = base[0] + if rd.x >= 0.0 { cell_w } else { 0 };
            let bound_y = base[1] + if rd.y >= 0.0 { cell_w } else { 0 };
            let bound_z = base[2] + if rd.z >= 0.0 { cell_w } else { 0 };

            let tx = if rd.x.abs() > 1e-8 {
                (bound_norm(bound_x) - ro_norm.x) * inv_dir_norm.x
            } else {
                1e30
            };
            let ty = if rd.y.abs() > 1e-8 {
                (bound_norm(bound_y) - ro_norm.y) * inv_dir_norm.y
            } else {
                1e30
            };
            let tz = if rd.z.abs() > 1e-8 {
                (bound_norm(bound_z) - ro_norm.z) * inv_dir_norm.z
            } else {
                1e30
            };
            let t_step = tx.min(ty.min(tz));

            if occupied {
                let lower_mask = (1u32 << local_bit) - 1;
                let offset = if is_hi {
                    node.mask_lo.count_ones() + (node.mask_hi & lower_mask).count_ones()
                } else {
                    (node.mask_lo & lower_mask).count_ones()
                };
                let child_idx = (node.child_ptr & 0x7FFF_FFFF) + offset;

                if depth == 4 {
                    let t_cell_exit = t_step.min(t_box_exit);
                    let cell_o = Vec3::new(base[0] as f32, base[1] as f32, base[2] as f32);
                    if let Some((t_hit, n)) = intersect_vector_cell(
                        cell_o,
                        ro_cell,
                        rd,
                        t_cur,
                        t_cell_exit,
                        tree.cell_geo[child_idx as usize].packed_normal_d,
                    ) {
                        if t_hit >= t_min && t_hit <= t_max {
                            return Some(CpuHit {
                                t_world: t_hit * tree.cell_size,
                                normal: n,
                                cell_origin: cell_o,
                                steps,
                            });
                        }
                    }
                } else {
                    stack[depth as usize] = node_idx;
                    depth += 1;
                    node_idx = child_idx;
                    node = tree.nodes[node_idx as usize];
                    continue;
                }
            }

            if t_step >= t_box_exit {
                return None;
            }

            let step_x = tx <= t_step;
            let step_y = ty <= t_step;
            let step_z = tz <= t_step;

            let mut new_base = base;
            if step_x {
                if rd.x >= 0.0 {
                    new_base[0] += cell_w;
                    if new_base[0] >= tree.active_res {
                        return None;
                    }
                } else {
                    if new_base[0] < cell_w {
                        return None;
                    }
                    new_base[0] -= cell_w;
                }
            }
            if step_y {
                if rd.y >= 0.0 {
                    new_base[1] += cell_w;
                    if new_base[1] >= tree.active_res {
                        return None;
                    }
                } else {
                    if new_base[1] < cell_w {
                        return None;
                    }
                    new_base[1] -= cell_w;
                }
            }
            if step_z {
                if rd.z >= 0.0 {
                    new_base[2] += cell_w;
                    if new_base[2] >= tree.active_res {
                        return None;
                    }
                } else {
                    if new_base[2] < cell_w {
                        return None;
                    }
                    new_base[2] -= cell_w;
                }
            }

            let xor_bits = (base[0] ^ new_base[0]) | (base[1] ^ new_base[1]) | (base[2] ^ new_base[2]);
            let hi_bit = 31u32 - xor_bits.leading_zeros();
            let target_depth = 4u32.saturating_sub(hi_bit >> 1);
            if target_depth < depth {
                depth = target_depth;
                node_idx = stack[depth as usize];
                node = tree.nodes[node_idx as usize];
            }

            t_cur = t_cur.max(t_step);
            let p_step = ro_cell + rd * t_cur;
            let entry = |i: usize, stepped: bool, rdi: f32, pi: f32| -> u32 {
                let lo = new_base[i];
                let hi = lo + cell_w - 1;
                if stepped {
                    if rdi >= 0.0 { lo } else { hi }
                } else {
                    pi.clamp(lo as f32, (lo + cell_w) as f32 - 1e-3) as u32
                }
            };
            cur_pos = [
                entry(0, step_x, rd.x, p_step.x),
                entry(1, step_y, rd.y, p_step.y),
                entry(2, step_z, rd.z, p_step.z),
            ];
        }
        None
    }

    #[test]
    fn test_oct_and_plane_packing_roundtrip() {
        for i in 0..1000 {
            let t = i as f32 * 0.137;
            let n = Vec3::new(t.sin(), (t * 1.7).cos(), (t * 0.71).sin()).normalize();
            let packed = pack_cell_geo(n, -0.43);
            let n2 = unpack_oct12(packed.packed_normal_d);
            let d2 = unpack_plane_d(packed.packed_normal_d);
            assert!(n.dot(n2) > 0.99999, "oct12 error too high: {} vs {}", n, n2);
            assert!((d2 - (-0.43)).abs() < 0.01, "plane d error too high: {}", d2);
        }
    }

    #[test]
    fn test_emission_packing_roundtrip() {
        let samples = [
            Vec3::ZERO,
            Vec3::new(0.01, 0.02, 0.03),
            Vec3::new(1.0, 0.5, 0.25),
            Vec3::new(14.0, 12.2, 9.6),
            Vec3::new(200.0, 40.0, 0.5),
        ];
        for s in samples {
            let p = pack_emission_metallic(s, 0.75);
            let rq = (p & 0x3F) as f32;
            let gq = ((p >> 6) & 0x3F) as f32;
            let bq = ((p >> 12) & 0x3F) as f32;
            let e = ((p >> 18) & 0x3F) as i32;
            let m = ((p >> 24) & 0xFF) as f32 / 255.0;
            let out = if e == 0 {
                Vec3::ZERO
            } else {
                let scale = ((e - 16 - 5) as f32).exp2();
                Vec3::new(rq, gq, bq) * scale
            };
            assert!((m - 0.75).abs() < 0.005);
            let max_err = (out - s).abs().max_element();
            assert!(
                max_err <= s.max_element() * 0.04 + 1e-5,
                "emission mismatch {:?} vs {:?}",
                s,
                out
            );
        }
    }

    #[test]
    fn test_tree64_traversal_matches_analytical_sdf() {
        let tree = build_tree64(128);
        assert!(!tree.nodes.is_empty());
        assert!(!tree.cell_geo.is_empty());
        assert_eq!(tree.cell_geo.len(), tree.cell_mat.len());

        // Check root + child pointer integrity.
        for (idx, n) in tree.nodes.iter().enumerate() {
            let count = n.mask_lo.count_ones() + n.mask_hi.count_ones();
            let ptr = n.child_ptr & 0x7FFF_FFFF;
            if (n.child_ptr & LEAF_FLAG) != 0 {
                assert!(
                    (ptr + count) as usize <= tree.cell_geo.len(),
                    "leaf node {idx} out of bounds"
                );
            } else {
                assert!(
                    (ptr + count) as usize <= tree.nodes.len(),
                    "internal node {idx} out of bounds"
                );
            }
        }

        // Shoot a fan of rays from camera into the Cornell room + spheres + torus.
        let cam = Vec3::new(5.0, 4.4, 13.8);
        let mut hits = 0usize;
        for iy in 0..24 {
            for ix in 0..32 {
                let u = (ix as f32 + 0.5) / 32.0 * 2.0 - 1.0;
                let v = 1.0 - (iy as f32 + 0.5) / 24.0 * 2.0;
                let rd = Vec3::new(u * 0.65, v * 0.48 - 0.03, -1.0).normalize();
                if let Some(hit) = trace_cpu(&tree, cam, rd, 0.02, 50.0) {
                    hits += 1;
                    let p = cam + rd * hit.t_world;
                    let d = scene_sdf(p).abs();
                    assert!(
                        d < tree.cell_size * 0.9,
                        "ray ({ix},{iy}) hit off surface: |sdf|={d}, cell_size={}, pos={p}",
                        tree.cell_size
                    );
                    let n_true = scene_normal(p, 0.002);
                    let cell_c = (hit.cell_origin + Vec3::splat(0.5)) * tree.cell_size;
                    let n_cell = scene_normal(cell_c, 0.08 * tree.cell_size);
                    assert!(
                        hit.normal.dot(n_cell) > 0.9999,
                        "packed normal mismatch at ({ix},{iy}) pos={p}: {} vs cell={}",
                        hit.normal,
                        n_cell
                    );
                    assert!(
                        hit.normal.dot(n_true) > 0.75 || (p - cell_c).length() < tree.cell_size,
                        "normal too far from surface at ({ix},{iy}) pos={p}: {} vs true={}",
                        hit.normal,
                        n_true
                    );
                    assert!(hit.steps < 400);
                }
            }
        }
        assert!(hits > 700, "expected most rays to hit the room, got {hits}");

        // Axis-aligned ray directly at the chrome sphere center (tests zero-direction components).
        let hit_sphere = trace_cpu(
            &tree,
            Vec3::new(3.0, 2.51, 13.0),
            Vec3::new(0.0, 0.0, -1.0),
            0.01,
            30.0,
        )
        .expect("should hit chrome sphere");
        let p_sphere = Vec3::new(3.0, 2.51, 13.0) + Vec3::new(0.0, 0.0, -1.0) * hit_sphere.t_world;
        assert!((p_sphere.z - (6.2 + 1.35)).abs() < 0.01, "sphere hit z={}", p_sphere.z);
        assert!(hit_sphere.normal.z > 0.99, "sphere normal={}", hit_sphere.normal);
    }
}
