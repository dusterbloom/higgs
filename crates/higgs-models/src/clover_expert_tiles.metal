// Input is a permutation of route slots sorted by expert. Plan a fixed-size
// buffer so the downstream gather dimensions never require a CPU readback.
const uint e = thread_index_in_threadgroup;
threadgroup uint starts[257];
threadgroup uint group_pads[8];
uint lo = 0, hi = ROUTES;
while (lo < hi) {
    const uint mid = (lo + hi) / 2;
    if (ids[order[mid]] < e) lo = mid + 1;
    else hi = mid;
}
starts[e] = lo;
if (e == 255) starts[256] = ROUTES;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint n = starts[e + 1] - lo;
const uint pad = (16u - (n % 16u)) % 16u;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
uint prefix = simd_prefix_exclusive_sum(pad);
if (lane == 31) group_pads[simd] = prefix + pad;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint total = 0;
for (uint g = 0; g < 8; ++g) {
    if (g < simd) prefix += group_pads[g];
    total += group_pads[g];
}
const uint start = lo + min(uint(BUDGET), prefix);
const uint end = lo + n + min(uint(BUDGET), prefix + pad);
for (uint j = start; j < end; ++j) {
    const uint local = j - start;
    uint token = 0;
    if (local < n) {
        const uint slot = order[lo + local];
        token = slot / 8;
        inverse[slot] = j;
    }
    source[j] = token;
    experts[j] = e;
}
for (uint j = uint(ROUTES) + min(uint(BUDGET), total) + e; j < uint(ROUTES+BUDGET); j += 256) {
    source[j] = 0;
    experts[j] = 255;
}
