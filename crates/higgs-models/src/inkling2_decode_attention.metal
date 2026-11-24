// Each 128-thread group handles one query head and up to 32 visible keys.
// A simdgroup computes one dot at a time, with four adjacent features per lane.
constexpr int D = 128;
constexpr int TILE = 32;
const int tile = threadgroup_position_in_grid.x;
const int head = threadgroup_position_in_grid.y;
const int tid = thread_position_in_threadgroup.x;
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;
const int keys = k_shape[2];
const int first = WINDOW > 0 ? max(0, keys - WINDOW) : 0;
const int base = first + tile * TILE;
const int count = min(TILE, keys - base);
const int extent = bias_shape[3];
const int kv_head = head / GROUP_SIZE;
const size_t k_base = size_t(kv_head) * k_strides[1] + size_t(base) * k_strides[2];
const size_t v_base = size_t(kv_head) * v_strides[1] + size_t(base) * v_strides[2];
const device float4* query = reinterpret_cast<const device float4*>(q + head * q_strides[1]);
const float4 query_lane = query[lane];
threadgroup float scores[TILE];
threadgroup float denominator;

for (int row = sg; row < TILE; row += 4) {
    float score = -INFINITY;
    if (row < count) {
        const device float4* key = reinterpret_cast<const device float4*>(k + k_base + row * k_strides[2]);
        score = simd_sum(dot(query_lane, key[lane])) * scale;
        const int distance = keys - 1 - base - row;
        if (distance < extent) {
            score += bias[head * bias_strides[1] + distance * bias_strides[3]];
        }
    }
    if (lane == 0) {
        scores[row] = score;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Each tile always contains a visible key. The direct path includes the
// zero-valued sink here. A multi-tile launch includes it only at the merge.
const int tiles = (keys - first + TILE - 1) / TILE;
const size_t tile_out = (size_t(head) * tiles + tile) * (D + 2);
if (sg == 0) {
    float score = scores[lane];
    float maximum = simd_max(score);
    if (DIRECT) {
        maximum = max(maximum, sinks[head * sinks_strides[1]]);
    }
    const float weight = exp(score - maximum);
    scores[lane] = weight;
    float sum = simd_sum(weight);
    if (lane == 0) {
        if (DIRECT) {
            denominator = sum + exp(sinks[head * sinks_strides[1]] - maximum);
        } else {
            out[tile_out + D] = maximum;
            out[tile_out + D + 1] = sum;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float weighted = 0.0f;
for (int row = 0; row < count; ++row) {
    weighted = fma(scores[row], float(v[v_base + row * v_strides[2] + tid * v_strides[3]]), weighted);
}
if (DIRECT) {
    out[head * D + tid] = weighted / denominator;
} else {
    out[tile_out + tid] = weighted;
}
