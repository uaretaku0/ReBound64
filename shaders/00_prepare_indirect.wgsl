@group(0) @binding(0) var<uniform> b: BounceUniforms;
@group(0) @binding(1) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> indirect_args: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> bin_counts: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn prepare_bin_isect(@builtin(local_invocation_id) lid: vec3<u32>) {
    bin_counts[lid.x] = 0u;
    if (lid.x == 0u) {
        let live = atomicLoad(&counters[COUNTER_LIVE_BASE + b.bounce]);
        let bin_groups = (live + 255u) / 256u;
        let isect_groups = (live + 63u) / 64u;
        let base_slot = b.bounce * 4u;
        indirect_args[base_slot + 0u] = vec4<u32>(bin_groups, 1u, 1u, 0u);
        indirect_args[base_slot + 1u] = vec4<u32>(isect_groups, 1u, 1u, 0u);
    }
}

@compute @workgroup_size(1, 1, 1)
fn prepare_shade_miss() {
    let hits = atomicLoad(&counters[COUNTER_HIT_BASE + b.bounce]);
    let misses = atomicLoad(&counters[COUNTER_MISS_BASE + b.bounce]);
    let shade_groups = (hits + 63u) / 64u;
    let miss_groups = (misses + 63u) / 64u;
    indirect_args[b.bounce * 4u + 2u] = vec4<u32>(shade_groups, 1u, 1u, 0u);
    indirect_args[24u + b.bounce] = vec4<u32>(miss_groups, 1u, 1u, 0u);
}

@compute @workgroup_size(1, 1, 1)
fn prepare_shadow() {
    let shadows = atomicLoad(&counters[COUNTER_SHADOW_BASE + b.bounce]);
    let shadow_groups = (shadows + 63u) / 64u;
    indirect_args[b.bounce * 4u + 3u] = vec4<u32>(shadow_groups, 1u, 1u, 0u);
}
