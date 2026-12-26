// Wavefront compaction using hardware subgroup ballot + broadcast (1 atomic per wave).
// Naga 31 exposes subgroupBallot / subgroupBroadcastFirst / @builtin(subgroup_invocation_id).
fn compact_alloc(pred: bool, lane_id: u32, counter_idx: u32) -> u32 {
    let ballot = subgroupBallot(pred);
    let wave_total = countOneBits(ballot.x) + countOneBits(ballot.y)
        + countOneBits(ballot.z) + countOneBits(ballot.w);
    let first_lane = subgroupBroadcastFirst(lane_id);
    var wave_base = 0u;
    if (lane_id == first_lane && wave_total > 0u) {
        wave_base = atomicAdd(&counters[counter_idx], wave_total);
    }
    let base = subgroupBroadcastFirst(wave_base);
    if (!pred) {
        return 0u;
    }
    let word_idx = lane_id >> 5u;
    let bit_in_word = lane_id & 31u;
    let lower_mask = (1u << bit_in_word) - 1u;
    var lane_offset = 0u;
    if (word_idx == 0u) {
        lane_offset = countOneBits(ballot.x & lower_mask);
    } else if (word_idx == 1u) {
        lane_offset = countOneBits(ballot.x) + countOneBits(ballot.y & lower_mask);
    } else if (word_idx == 2u) {
        lane_offset = countOneBits(ballot.x) + countOneBits(ballot.y) + countOneBits(ballot.z & lower_mask);
    } else {
        lane_offset = countOneBits(ballot.x) + countOneBits(ballot.y)
            + countOneBits(ballot.z) + countOneBits(ballot.w & lower_mask);
    }
    return base + lane_offset;
}

fn counter_add_wave(pred: bool, lane_id: u32, counter_idx: u32) {
    let ballot = subgroupBallot(pred);
    let wave_total = countOneBits(ballot.x) + countOneBits(ballot.y)
        + countOneBits(ballot.z) + countOneBits(ballot.w);
    let first_lane = subgroupBroadcastFirst(lane_id);
    if (lane_id == first_lane && wave_total > 0u) {
        atomicAdd(&counters[counter_idx], wave_total);
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(subgroup_invocation_id) lane_id: u32,
) {
    run_kernel(gid, lane_id);
}
