// Intersection kernel (SoA: skips CellMat and RayState bindings).
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> b: BounceUniforms;
@group(0) @binding(2) var<storage, read> nodes: array<Node64>;
@group(0) @binding(3) var<storage, read> cell_geo: array<CellGeo>;
@group(0) @binding(4) var<storage, read> rays_in: array<RayGeo>;
@group(0) @binding(5) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(6) var<storage, read_write> hit_queue: array<HitRecord>;
@group(0) @binding(7) var<storage, read_write> miss_queue: array<u32>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;

fn run_kernel(gid: vec3<u32>, lane_id: u32) {
    let live_count = atomicLoad(&counters[COUNTER_LIVE_BASE + b.bounce]);
    let idx = gid.x;
    let valid = idx < live_count;

    var ray_idx = 0u;
    var hit = TraceHit(-1.0, 0u, 0u, 0u);
    if (valid) {
        ray_idx = select(idx, sorted_indices[idx], b.use_sorted != 0u);
        let ray = rays_in[ray_idx];
        hit = trace_64tree(
            ray.orig_tmin.xyz,
            ray.dir_tmax.xyz,
            ray.orig_tmin.w,
            ray.dir_tmax.w,
            u.params0.z,
            u.params2.y,
        );
    }

    let did_hit = valid && (hit.t >= 0.0);
    let did_miss = valid && (hit.t < 0.0);

    // Subgroup compaction: one atomic add per wave for hits and misses.
    let hit_slot = compact_alloc(did_hit, lane_id, COUNTER_HIT_BASE + b.bounce);
    if (did_hit) {
        hit_queue[hit_slot] = HitRecord(hit.t, hit.cell_index, hit.normal_oct, ray_idx);
    }

    let miss_slot = compact_alloc(did_miss, lane_id, COUNTER_MISS_BASE + b.bounce);
    if (did_miss) {
        miss_queue[miss_slot] = ray_idx;
    }
}
