// One SIMD group computes eight columns for a run of one expert, within
// an eight-route block. Only the first route of each run launches an MMA.
const uint base = thread_position_in_grid.y;
const uint expert = ids[base];
if (base % 8 != 0 && ids[base - 1] == expert) return;

const uint routes = ids_shape[0];
const uint end = min((base & ~7u) + 8, routes);
const uint lane = thread_index_in_simdgroup;
// Coordinates of this lane's two adjacent elements in a Metal 8x8 fragment.
const uint frag_row = ((lane / 4) & 4) + ((lane / 2) % 4);
const uint frag_col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
const uint col = (thread_position_in_grid.x / 32) * 8 + frag_col;
const uint row = min(base + frag_row, routes - 1);
const uint weight_row = expert * N + col;

// MLX leaves the high nibble in bits 4..7 and divides its BF16 scale
// by 16 first. Preserve that rounding even for scales near underflow.
const bool high_nibble = (frag_row & 1u) != 0;
const uint shift = (frag_row & ~1u) * 4;
const uint mask = high_nibble ? 0xf0 : 0x0f;
simdgroup_float8x8 acc(0.0f);
for (uint group = 0; group < K / 64; ++group) {
    const uint param = weight_row * (K / 64) + group;
    const bfloat16_t s0 = scales[param];
    const bfloat16_t s1 = scales[param + K / 64];
    const float scale0 = float(high_nibble ? s0 / bfloat16_t(16) : s0);
    const float scale1 = float(high_nibble ? s1 / bfloat16_t(16) : s1);
    const float bias0 = float(biases[param]);
    const float bias1 = float(biases[param + K / 64]);
    for (uint tile = 0; tile < 8; ++tile) {
        const uint packed = weight_row * (K / 8) + group * 8 + tile;
        const uint q0 = (w[packed] >> shift) & mask;
        const uint q1 = (w[packed + K / 8] >> shift) & mask;
        const uint input = row * K + group * 64 + tile * 8 + frag_col;
        simdgroup_float8x8 a, b;
        a.thread_elements()[0] = float(x[input]);
        a.thread_elements()[1] = float(x[input + 1]);
        // Match the BF16 weight rounding and ascending-K FP32 accumulation
        // of the sorted MLX affine MMA used when appending to a cached prefix.
        b.thread_elements()[0] = float(bfloat16_t(fma(float(q0), scale0, bias0)));
        b.thread_elements()[1] = float(bfloat16_t(fma(float(q1), scale1, bias1)));
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
}
if (base + frag_row < end && ids[row] == expert) {
    y[row * N + col] = bfloat16_t(acc.thread_elements()[0]);
    y[row * N + col + 1] = bfloat16_t(acc.thread_elements()[1]);
}
