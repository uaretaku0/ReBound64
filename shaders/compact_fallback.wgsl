// Fallback compaction for GPUs without hardware subgroup support.
fn compact_alloc(pred: bool, _lane_id: u32, counter_idx: u32) -> u32 {
    if (!pred) {
        return 0u;
    }
    return atomicAdd(&counters[counter_idx], 1u);
}

fn counter_add_wave(pred: bool, _lane_id: u32, counter_idx: u32) {
    if (pred) {
        atomicAdd(&counters[counter_idx], 1u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    run_kernel(gid, 0u);
}
