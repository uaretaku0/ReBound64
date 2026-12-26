// Spatial-Directional Ray Binning in LDS (256 bins: 4-bit Octahedral dir + 4-bit Morton spatial sector).
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> b: BounceUniforms;
@group(0) @binding(2) var<storage, read> rays_in: array<RayGeo>;
@group(0) @binding(3) var<storage, read> counters: array<u32>;
@group(0) @binding(4) var<storage, read_write> ray_bin_keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> bin_counts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> bin_offsets: array<u32>;
@group(0) @binding(7) var<storage, read_write> bin_cursors: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> sorted_indices: array<u32>;

var<workgroup> local_hist: array<atomic<u32>, 256>;
var<workgroup> wg_base: array<u32, 256>;
var<workgroup> scan_buf: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn bin_histogram(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    atomicStore(&local_hist[lid.x], 0u);
    workgroupBarrier();

    let count = counters[COUNTER_LIVE_BASE + b.bounce];
    let idx = gid.x;
    if (idx < count) {
        let ray = rays_in[idx];
        let bin_id = compute_bin_id(ray.orig_tmin.xyz, ray.dir_tmax.xyz, u.params2.x);
        ray_bin_keys[idx] = bin_id;
        atomicAdd(&local_hist[bin_id], 1u);
    }
    workgroupBarrier();

    let c = atomicLoad(&local_hist[lid.x]);
    if (c > 0u) {
        atomicAdd(&bin_counts[lid.x], c);
    }
}

@compute @workgroup_size(256, 1, 1)
fn bin_prefix_sum(@builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lid.x;
    let val = atomicLoad(&bin_counts[i]);
    scan_buf[i] = val;
    workgroupBarrier();

    // Inclusive Hillis-Steele prefix sum over 256 bins in LDS (8 steps).
    var offset = 1u;
    loop {
        if (offset >= 256u) {
            break;
        }
        var add_val = 0u;
        if (i >= offset) {
            add_val = scan_buf[i - offset];
        }
        workgroupBarrier();
        scan_buf[i] += add_val;
        workgroupBarrier();
        offset <<= 1u;
    }

    let excl = scan_buf[i] - val;
    bin_offsets[i] = excl;
    atomicStore(&bin_cursors[i], excl);
}

@compute @workgroup_size(256, 1, 1)
fn bin_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    atomicStore(&local_hist[lid.x], 0u);
    workgroupBarrier();

    let count = counters[COUNTER_LIVE_BASE + b.bounce];
    let idx = gid.x;
    let valid = idx < count;
    var bin_id = 0u;
    var local_off = 0u;
    if (valid) {
        bin_id = ray_bin_keys[idx];
        local_off = atomicAdd(&local_hist[bin_id], 1u);
    }
    workgroupBarrier();

    let local_cnt = atomicLoad(&local_hist[lid.x]);
    var base = 0u;
    if (local_cnt > 0u) {
        base = atomicAdd(&bin_cursors[lid.x], local_cnt);
    }
    wg_base[lid.x] = base;
    workgroupBarrier();

    if (valid) {
        sorted_indices[wg_base[bin_id] + local_off] = idx;
    }
}
