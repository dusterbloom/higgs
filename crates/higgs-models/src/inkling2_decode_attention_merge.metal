// Rescale every tile's numerator and denominator to the same maximum. The
// sink has value zero and contributes to the denominator exactly once.
constexpr int D = 128;
const int head = threadgroup_position_in_grid.y;
const int tid = thread_position_in_threadgroup.x;
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;
const int tiles = partial_shape[2];
const device float* rows = partial + size_t(head) * tiles * (D + 2);
threadgroup float shared_max;
threadgroup float weights[32];
threadgroup float shared_denominator;

if (sg == 0) {
    float maximum = sinks[head];
    for (int t = lane; t < tiles; t += 32) {
        maximum = max(maximum, rows[t * (D + 2) + D]);
    }
    maximum = simd_max(maximum);
    if (lane == 0) {
        shared_max = maximum;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float numerator = 0.0f;
float sum = 0.0f;
for (int base = 0; base < tiles; base += 32) {
    if (sg == 0) {
        const int t = base + lane;
        if (t < tiles) {
            const device float* tile = rows + t * (D + 2);
            const float weight = exp(tile[D] - shared_max);
            weights[lane] = weight;
            sum = fma(weight, tile[D + 1], sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < min(32, tiles - base); ++j) {
        numerator = fma(weights[j], rows[(base + j) * (D + 2) + tid], numerator);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (sg == 0) {
    sum = simd_sum(sum);
    if (lane == 0) {
        shared_denominator = sum + exp(sinks[head] - shared_max);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
out[head * D + tid] = numerator / shared_denominator;
