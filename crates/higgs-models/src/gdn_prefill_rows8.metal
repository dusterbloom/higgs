// One SIMD group owns eight independent value rows of one value head.
// Each lane retains the reference kernel's contiguous slice of the key dimension.
constexpr int rows = 8;
constexpr int keys_per_lane = Dk / 32;
const uint head = thread_position_in_grid.z;
const uint batch = head / Hv;
const uint value_head = head % Hv;
const uint key_head = value_head / (Hv / Hk);
const uint value_row = thread_position_in_grid.y * rows;
const uint key_col = thread_index_in_simdgroup * keys_per_lane;
const uint state_base = (head * Dv + value_row) * Dk + key_col;
const device StateT* initial = reinterpret_cast<const device StateT*>(state_in) + state_base;
device StateT* final_state = reinterpret_cast<device StateT*>(state_out) + state_base;
float state[rows][keys_per_lane];
for (int r = 0; r < rows; ++r) {
    for (int i = 0; i < keys_per_lane; ++i) {
        state[r][i] = float(initial[r * Dk + i]);
    }
}
const float bias = float(dt_bias[value_head]);
const float log_decay = float(a_log[value_head]);
for (int t = 0; t < T; ++t) {
    const uint token = batch * T + t;
    const uint gate_index = token * Hv + value_head;
    const uint key_base = (token * Hk + key_head) * Dk + key_col;
    const uint value_base = gate_index * Dv + value_row;
    HIGGS_GDN_GATE(gate, a[gate_index], bias, log_decay);
    HIGGS_GDN_BETA(beta, b[gate_index]);
    float memory[rows] = {};
    for (int i = 0; i < keys_per_lane; ++i) {
        const float key = float(k[key_base + i]);
        for (int r = 0; r < rows; ++r) {
            HIGGS_GDN_DECAY(state[r][i], gate);
            memory[r] += state[r][i] * key;
        }
    }
    float delta[rows];
    for (int r = 0; r < rows; ++r) {
        delta[r] = (float(v[value_base + r]) - simd_sum(memory[r])) * beta;
    }
    float output[rows] = {};
    for (int i = 0; i < keys_per_lane; ++i) {
        const float key = float(k[key_base + i]);
        const float query = float(q[key_base + i]);
        for (int r = 0; r < rows; ++r) {
            HIGGS_GDN_UPDATE(state[r][i], key, delta[r]);
            output[r] += state[r][i] * query;
        }
    }
    for (int r = 0; r < rows; ++r) {
        const float total = simd_sum(output[r]);
        if (thread_index_in_simdgroup == 0) {
            y[value_base + r] = static_cast<InT>(total);
        }
    }
}
for (int r = 0; r < rows; ++r) {
    for (int i = 0; i < keys_per_lane; ++i) {
        final_state[r * Dk + i] = state[r][i];
    }
}
