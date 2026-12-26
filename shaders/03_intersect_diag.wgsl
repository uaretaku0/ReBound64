// Dense primary intersection for diagnostic modes 2-6 (stores traversal step count in ray_id).
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> nodes: array<Node64>;
@group(0) @binding(2) var<storage, read> cell_geo: array<CellGeo>;
@group(0) @binding(3) var<storage, read> rays_in: array<RayGeo>;
@group(0) @binding(4) var<storage, read_write> diag_hits: array<HitRecord>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.params0.x * u.params0.y;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let ray = rays_in[idx];
    let hit = trace_64tree(
        ray.orig_tmin.xyz,
        ray.dir_tmax.xyz,
        ray.orig_tmin.w,
        ray.dir_tmax.w,
        u.params0.z,
        u.params2.y,
    );
    diag_hits[idx] = HitRecord(hit.t, hit.cell_index, hit.normal_oct, hit.steps);
}
