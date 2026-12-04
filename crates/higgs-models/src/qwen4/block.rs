//! Qwen4 recurrent attention and shared/routed expert projections.
use super::{Linear, TextConfig, Weights};
use crate::{
    metal_kernel::{FastKernel, TemplateArg},
    qwen3_next::swiglu,
};
use mlx_rs::{Array, Dtype, error::Exception, fast, nn, ops, ops::indexing::IndexOp};
use std::sync::OnceLock;

const GATED_DELTA_PRECOMPUTED_SOURCE: &std::ffi::CStr = cr"
auto n = thread_position_in_grid.z;
auto b_idx = n / Hv;
auto hv_idx = n % Hv;
auto hk_idx = hv_idx / (Hv / Hk);
constexpr int n_per_t = Dk / 32;

auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
y += b_idx * T * Hv * Dv + hv_idx * Dv;

auto dk_idx = thread_position_in_threadgroup.x;
auto dv_idx = thread_position_in_grid.y;
auto i_state = state_in + (n * Dv + dv_idx) * Dk;
auto o_state = state_out + (n * Dv + dv_idx) * Dk;

float state[n_per_t];
for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  state[i] = static_cast<float>(i_state[s_idx]);
}

auto g_ = g + b_idx * T * Hv;
auto beta_ = beta + b_idx * T * Hv;
for (int t = 0; t < T; ++t) {
  float kv_mem = 0.0f;
  for (int i = 0; i < n_per_t; ++i) {
    auto s_idx = n_per_t * dk_idx + i;
    state[i] = state[i] * g_[hv_idx];
    kv_mem += state[i] * k_[s_idx];
  }
  kv_mem = simd_sum(kv_mem);

  auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
  float out = 0.0f;
  for (int i = 0; i < n_per_t; ++i) {
    auto s_idx = n_per_t * dk_idx + i;
    state[i] = state[i] + k_[s_idx] * delta;
    out += state[i] * q_[s_idx];
  }
  out = simd_sum(out);
  if (thread_index_in_simdgroup == 0) {
    y[dv_idx] = static_cast<InT>(out);
  }
  q_ += Hk * Dk;
  k_ += Hk * Dk;
  v_ += Hv * Dv;
  y += Hv * Dv;
  g_ += Hv;
  beta_ += Hv;
}
for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  o_state[s_idx] = static_cast<StateT>(state[i]);
}
";

fn gated_delta_precomputed_kernel() -> &'static FastKernel {
    static KERNEL: OnceLock<FastKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        FastKernel::new(
            c"qwen4_gated_delta_precomputed",
            &[c"q", c"k", c"v", c"g", c"beta", c"state_in", c"T"],
            &[c"y", c"state_out"],
            GATED_DELTA_PRECOMPUTED_SOURCE,
            c"",
        )
    })
}

/// Match the pinned MLX-LM control-value boundaries before the recurrence.
/// The projected controls and bias are BF16, so addition, softplus and sigmoid
/// each materialize in BF16; the decay gate then promotes to FP32.
fn gated_delta_forward(
    inputs: [&Array; 8],
    geometry: [i32; 6],
    state_dtype: Dtype,
) -> Result<(Array, Array), Exception> {
    let [q, k, v, a_log, a, dt_bias, b, state] = inputs;
    let [batch, seq_len, hk, dk, hv, dv] = geometry;
    if batch <= 0
        || seq_len <= 0
        || hk <= 0
        || hv <= 0
        || dk <= 0
        || dv <= 0
        || dk % 32 != 0
        || hv % hk != 0
        || state.dtype() != state_dtype
        || state.shape() != [batch, hv, dv, dk]
    {
        return Err(Exception::custom(format!(
            "invalid Qwen4 recurrent geometry B={batch} T={seq_len} Hk={hk} Dk={dk} Hv={hv} Dv={dv} state={:?}/{:?}",
            state.shape(),
            state.dtype()
        )));
    }

    let softplus = nn::softplus(&a.add(dt_bias)?)?;
    let g = a_log.exp()?.negative()?.multiply(softplus)?.exp()?;
    let beta = nn::sigmoid(b)?;
    let length = Array::from_slice(&[seq_len], &[]);
    let y_shape = [batch, seq_len, hv, dv];
    let state_shape = [batch, hv, dv, dk];
    let outputs = gated_delta_precomputed_kernel().apply(
        &[q, k, v, &g, &beta, state, &length],
        &[
            TemplateArg::Dtype(c"InT", q.dtype()),
            TemplateArg::Dtype(c"StateT", state_dtype),
            TemplateArg::Int(c"Dk", dk),
            TemplateArg::Int(c"Dv", dv),
            TemplateArg::Int(c"Hk", hk),
            TemplateArg::Int(c"Hv", hv),
        ],
        [32, dv, batch * hv],
        [32, 4, 1],
        &[(&y_shape, q.dtype()), (&state_shape, state_dtype)],
    )?;
    let [y, next] = outputs
        .try_into()
        .map_err(|_| Exception::custom("Qwen4 recurrent kernel must return output and state"))?;
    Ok((y, next))
}

pub(super) struct Gdn {
    conv: Array,
    a_log: Array,
    dt: Array,
    norm: Array,
    qkv: Linear,
    a: Linear,
    b: Linear,
    z: Linear,
    out: Linear,
    hk: i32,
    hv: i32,
    dk: i32,
    dv: i32,
    eps: f32,
}
#[derive(Clone, Debug, Default)]
pub(super) struct GdnCache {
    pub(super) conv: Option<Array>,
    pub(super) state: Option<Array>,
}
impl Gdn {
    pub(super) fn load(w: &Weights, prefix: &str, cfg: &TextConfig) -> Result<Self, Exception> {
        let t = |name| w.tensor(&format!("{prefix}.{name}"));
        let p = |name| w.linear(&format!("{prefix}.{name}"));
        let (hk, hv, dk, dv) = (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        );
        let conv = t("conv1d.weight")?;
        let (a_log, dt, norm) = (t("A_log")?, t("dt_bias")?, t("norm.weight")?);
        let channels = hk * dk * 2 + hv * dv;
        let (qkv, a, b, z, out) = (
            p("in_proj_qkv")?,
            p("in_proj_a")?,
            p("in_proj_b")?,
            p("in_proj_z")?,
            p("out_proj")?,
        );
        if conv.shape() != [channels, cfg.linear_conv_kernel_dim, 1]
            || a_log.shape() != [hv]
            || dt.shape() != [hv]
            || norm.shape() != [dv]
            || dk % 32 != 0
            || [
                (&qkv, channels, cfg.hidden_size),
                (&a, hv, cfg.hidden_size),
                (&b, hv, cfg.hidden_size),
                (&z, hv * dv, cfg.hidden_size),
                (&out, cfg.hidden_size, hv * dv),
            ]
            .iter()
            .any(|(proj, n, k)| {
                proj.shape().len() != 2 || proj.shape()[0] != *n || proj.input_width() != *k
            })
        {
            return Err(Exception::custom(format!(
                "invalid Qwen4 GDN geometry at {prefix}"
            )));
        }
        Ok(Self {
            conv,
            a_log: a_log.as_dtype(Dtype::Float32)?,
            dt,
            norm,
            qkv,
            a,
            b,
            z,
            out,
            hk,
            hv,
            dk,
            dv,
            eps: cfg.rms_norm_eps,
        })
    }
    pub(super) fn forward(&self, x: &Array, c: &mut GdnCache) -> Result<Array, Exception> {
        let (batch, len) = (x.dim(0), x.dim(1));
        let channels = self.conv.dim(0);
        let keep = self.conv.dim(1) - 1;
        let current = self.qkv.forward(x)?;
        let history = match &c.conv {
            Some(a) => a.clone(),
            None => ops::zeros_dtype(&[batch, keep, channels], x.dtype())?,
        };
        let window = ops::concatenate_axis(&[&history, &current], 1)?;
        let filtered = nn::silu(&ops::conv1d(&window, &self.conv, 1, 0, 1, channels)?)?;
        let width = self.hk * self.dk;
        let parts = filtered.split_axis(&[width, 2 * width], Some(-1))?;
        let [q, k, v]: [Array; 3] = parts
            .try_into()
            .map_err(|_| Exception::custom("invalid QKV split"))?;
        let dim = self.dk as f32;
        let norm = |a: Array, factor: f32| {
            // The reference adds epsilon to the sum of squares. RMSNorm
            // adds it to the mean and rounds before the readout scaling.
            let weight = ops::ones_dtype(&[self.dk], x.dtype())?;
            fast::rms_norm(
                &a.reshape(&[batch, len, self.hk, self.dk])?,
                weight,
                1e-6 / dim,
            )?
            .multiply(Array::from_f32(factor).as_dtype(x.dtype())?)
        };
        let q = norm(q, 1.0 / dim)?;
        let k = norm(k, 1.0 / dim.sqrt())?;
        let v = v.reshape(&[batch, len, self.hv, self.dv])?;
        let state = match &c.state {
            Some(a) => a.clone(),
            None => ops::zeros_dtype(&[batch, self.hv, self.dv, self.dk], Dtype::Float32)?,
        };
        let a = self.a.forward(x)?;
        let b = self.b.forward(x)?;
        let (out, next) = gated_delta_forward(
            [&q, &k, &v, &self.a_log, &a, &self.dt, &b, &state],
            [batch, len, self.hk, self.dk, self.hv, self.dv],
            Dtype::Float32,
        )?;
        let z = self
            .z
            .forward(x)?
            .reshape(&[batch, len, self.hv, self.dv])?;
        let gated = fast::rms_norm(&out, &self.norm, self.eps)?
            .multiply(nn::sigmoid(&z.as_dtype(Dtype::Float32)?)?)?
            .as_dtype(x.dtype())?;
        let y = self
            .out
            .forward(&gated.reshape(&[batch, len, self.hv * self.dv])?)?;
        c.conv = Some(super::ple::keep_last(&window, keep)?);
        c.state = Some(next);
        Ok(y)
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Mlp {
    fn load(w: &Weights, prefix: &str) -> Result<Self, Exception> {
        let proj = |key| w.linear(&format!("{prefix}.{key}_proj"));
        Ok(Self {
            gate: proj("gate")?,
            up: proj("up")?,
            down: proj("down")?,
        })
    }

    /// Run the existing three affine expert projections without changing their
    /// gather kernel selection or arithmetic.
    fn routed_rows(&self, x: &Array, ids: &Array, sorted: bool) -> Result<Array, Exception> {
        let up = self.up.experts_sorted(x, ids, sorted)?;
        let gate = self.gate.experts_sorted(x, ids, sorted)?;
        self.down.experts_sorted(&swiglu(&gate, &up)?, ids, sorted)
    }
}

/// Global expert ordering for a routed prefill. The caller uses the returned
/// inverse after the unchanged `Linear::experts` calls, so routing weights and
/// the visible `[B, T, K]` arrangement stay exactly as before.
fn routed_prefill_sort_layout(ids: &Array) -> Result<(Array, Array, Array), Exception> {
    if ids.ndim() != 3 || ids.dim(0) != 1 || ids.dim(1) <= 0 || ids.dim(2) <= 0 {
        return Err(Exception::custom(
            "Qwen4 routed-prefill IDs must be [1, T, K]",
        ));
    }
    let flat = ids.reshape(&[-1])?;
    let order = ops::argsort_axis(&flat, 0)?;
    let top_k = Array::from_slice(
        &[u32::try_from(ids.dim(2))
            .map_err(|_| Exception::custom("Qwen4 routed-prefill top-k overflows u32"))?],
        &[1],
    );
    let token_rows = order.floor_divide(&top_k)?;
    let inverse = ops::argsort_axis(&order, 0)?;
    Ok((order, token_rows, inverse))
}

fn affine_q3_group64(linear: &Linear) -> bool {
    matches!(linear.params.as_ref(), Some((_, _, 64, 3)))
}

fn grouped_prefill_supported(x: &Array, ids: &Array, routed: &Mlp) -> bool {
    x.ndim() == 3
        && x.dim(0) == 1
        && ids.size() >= 64
        && affine_q3_group64(&routed.gate)
        && affine_q3_group64(&routed.up)
        && affine_q3_group64(&routed.down)
}

pub(super) fn pinned_mlx_backend() -> bool {
    static PINNED: OnceLock<bool> = OnceLock::new();
    *PINNED.get_or_init(|| {
        // The 0.32.5 grouped affine kernels reproduce the pinned MLX-LM
        // checkpoint. The older backend uses different reduction kernels.
        // SAFETY: MLX owns the NUL-terminated data until we free its string.
        #[allow(unsafe_code)]
        unsafe {
            let mut version = mlx_sys::mlx_string_new();
            let matched = mlx_sys::mlx_version(&mut version) == 0 && {
                let data = mlx_sys::mlx_string_data(version);
                !data.is_null() && std::ffi::CStr::from_ptr(data).to_bytes() == b"0.32.5"
            };
            mlx_sys::mlx_string_free(version);
            matched
        }
    })
}

pub(super) fn grouped_prefill_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if let Some(value) = std::env::var_os("HIGGS_QWEN4_GROUPED_PREFILL") {
            return value == "1";
        }
        pinned_mlx_backend()
    })
}

fn restore_routed_rows(
    sorted_down: &Array,
    inverse: &Array,
    tokens: i32,
    top_k: i32,
    hidden: i32,
) -> Result<Array, Exception> {
    sorted_down
        .take_axis(inverse, 0)?
        .squeeze_axes(&[1])?
        .reshape(&[1, tokens, top_k, hidden])
}

pub(super) struct Moe {
    shared: Mlp,
    routed: Mlp,
    router: Linear,
    shared_gate: Linear,
    k: i32,
}
impl Moe {
    pub(super) fn load(w: &Weights, p: &str, c: &TextConfig) -> Result<Self, Exception> {
        let model = Self {
            shared: Mlp::load(w, &format!("{p}.shared_expert"))?,
            routed: Mlp::load(w, &format!("{p}.switch_mlp"))?,
            router: w.linear(&format!("{p}.gate"))?,
            shared_gate: w.linear(&format!("{p}.shared_expert_gate"))?,
            k: c.num_experts_per_tok,
        };
        let hidden = c.hidden_size;
        let experts = c.num_experts;
        let dim = c.moe_intermediate_size;
        let shared = c.shared_expert_intermediate_size;
        for (proj, rows, width) in [
            (&model.router, vec![experts], hidden),
            (&model.shared_gate, vec![1], hidden),
            (&model.shared.gate, vec![shared], hidden),
            (&model.shared.up, vec![shared], hidden),
            (&model.shared.down, vec![hidden], shared),
            (&model.routed.gate, vec![experts, dim], hidden),
            (&model.routed.up, vec![experts, dim], hidden),
            (&model.routed.down, vec![experts, hidden], dim),
        ] {
            let shape = proj.shape();
            if shape[..shape.len() - 1] != rows || proj.input_width() != width {
                return Err(Exception::custom(format!(
                    "invalid Qwen4 expert geometry at {p}"
                )));
            }
        }
        Ok(model)
    }

    /// MLX's dense matmul rounds a small batch differently from independent
    /// rows. Lookahead verifies two to four tokens against decode, so preserve
    /// decode arithmetic for only that narrow window without affecting AR or
    /// ordinary prefill.
    fn router_logits(&self, x: &Array) -> Result<Array, Exception> {
        if !pinned_mlx_backend()
            && self.router.params.is_none()
            && x.ndim() == 3
            && x.dim(0) == 1
            && (2..=4).contains(&x.dim(1))
        {
            let rows: Result<Vec<Array>, Exception> = (0..x.dim(1))
                .map(|row| {
                    self.router
                        .forward(&x.index((.., row..row + 1, ..)).as_dtype(Dtype::Float32)?)
                })
                .collect();
            let rows = rows?;
            let refs: Vec<&Array> = rows.iter().collect();
            ops::concatenate_axis(&refs, 1)
        } else {
            self.router.forward(&x.as_dtype(Dtype::Float32)?)
        }
    }

    pub(super) fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let logits = self.router_logits(x)?;
        let order = ops::argpartition_axis(logits.negative()?, self.k - 1, -1)?;
        let ids = order.index((.., .., ..self.k));
        let scores = ops::softmax_axis(&logits.take_along_axis(&ids, -1)?, -1, None)?;
        let grouped = grouped_prefill_enabled()
            && grouped_prefill_supported(x, &ids, &self.routed);
        let locality = x.ndim() == 3
            && x.dim(0) == 1
            && x.dim(1) >= 1024
            && affine_q3_group64(&self.routed.gate)
            && affine_q3_group64(&self.routed.up)
            && affine_q3_group64(&self.routed.down);
        let down = if grouped || locality {
            // Both paths share the pinned global permutation. The opt-in path
            // additionally selects MLX's grouped gather kernel at 64 routed
            // slots; locality-only prefill preserves the original arithmetic.
            let (sort_order, token_rows, inverse) = routed_prefill_sort_layout(&ids)?;
            let tokens = x.dim(1);
            let top_k = ids.dim(2);
            let x_flat = x.reshape(&[tokens, 1, x.dim(2)])?;
            let x_sorted = x_flat.take_axis(&token_rows, 0)?;
            let ids_sorted = ids.reshape(&[-1])?.take_axis(&sort_order, 0)?;
            let sorted_down = self.routed.routed_rows(&x_sorted, &ids_sorted, grouped)?;
            restore_routed_rows(&sorted_down, &inverse, tokens, top_k, x.dim(2))?
        } else {
            let routed_x = x.expand_dims(-2)?.expand_dims(-2)?;
            self.routed
                .routed_rows(&routed_x, &ids, false)?
                .squeeze_axes(&[-2])?
        };
        let routed = down
            .multiply(scores.expand_dims(-1)?)?
            .sum_axis(-2, false)?
            .as_dtype(x.dtype())?;
        let shared = self.shared.down.forward(&swiglu(
            &self.shared.gate.forward(x)?,
            &self.shared.up.forward(x)?,
        )?)?;
        routed.add(&shared.multiply(nn::sigmoid(&self.shared_gate.forward(x)?)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_router_window_matches_independent_decode_rows() {
        let weight: Vec<f32> = (0..256 * 2048)
            .map(|index| ((index * 37 % 521) as f32 - 260.0) / 257.0)
            .collect();
        let router = Linear {
            weight: Array::from_slice(&weight, &[256, 2048])
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
            params: None,
        };
        let moe = Moe {
            shared: Mlp {
                gate: router.clone(),
                up: router.clone(),
                down: router.clone(),
            },
            routed: Mlp {
                gate: router.clone(),
                up: router.clone(),
                down: router.clone(),
            },
            router: router.clone(),
            shared_gate: router.clone(),
            k: 1,
        };
        let values: Vec<f32> = (0..4 * 2048)
            .map(|index| ((index * 19 % 263) as f32 - 131.0) / 127.0)
            .collect();
        let x = Array::from_slice(&values, &[1, 4, 2048])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let actual = moe.router_logits(&x).unwrap();
        let expected = if pinned_mlx_backend() {
            // Pinned MLX 0.32.5 uses its ordinary batched dense matmul.
            router.forward(&x.as_dtype(Dtype::Float32).unwrap()).unwrap()
        } else {
            // Older MLX versions need the decode-row fallback.
            let rows: Vec<Array> = (0..4)
                .map(|row| {
                    router
                        .forward(
                            &x.index((.., row..row + 1, ..))
                                .as_dtype(Dtype::Float32)
                                .unwrap(),
                        )
                        .unwrap()
                })
                .collect();
            let refs: Vec<&Array> = rows.iter().collect();
            ops::concatenate_axis(&refs, 1).unwrap()
        };
        actual.eval().unwrap();
        expected.eval().unwrap();
        assert_eq!(actual.as_slice::<f32>(), expected.as_slice::<f32>());
    }

    #[test]
    fn recurrent_update_matches_pinned_mlx_bf16_controls() {
        let q = Array::from_slice(
            &[
                (0..32)
                    .map(|i| (i as f32 - 16.0) / 64.0)
                    .collect::<Vec<_>>(),
                (0..32)
                    .map(|i| ((i % 7) as f32 - 3.0) / 16.0)
                    .collect::<Vec<_>>(),
            ]
            .concat(),
            &[1, 2, 1, 32],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let k = Array::from_slice(
            &[
                (0..32)
                    .map(|i| (16.0 - i as f32) / 64.0)
                    .collect::<Vec<_>>(),
                (0..32)
                    .map(|i| ((i % 5) as f32 - 2.0) / 16.0)
                    .collect::<Vec<_>>(),
            ]
            .concat(),
            &[1, 2, 1, 32],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let v = Array::from_slice(&[0.75_f32, -0.5], &[1, 2, 1, 1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a = Array::from_slice(&[-0.503_906_25_f32, 0.101_562_5], &[1, 2, 1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let b = Array::from_slice(&[-0.203_125_f32, 0.601_562_5], &[1, 2, 1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_log = Array::from_slice(&[0.199_218_75_f32], &[1])
            .as_dtype(Dtype::Float32)
            .unwrap();
        let dt = Array::from_slice(&[0.304_687_5_f32], &[1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let state = ops::zeros_dtype(&[1, 1, 1, 32], Dtype::Float32).unwrap();

        let (y, next) = gated_delta_forward(
            [&q, &k, &v, &a_log, &a, &dt, &b, &state],
            [1, 2, 1, 32, 1, 1],
            Dtype::Float32,
        )
        .unwrap();
        y.eval().unwrap();
        next.eval().unwrap();

        let y = y.as_dtype(Dtype::Float32).unwrap();
        assert_eq!(y.index((0, 0, 0, 0)).item::<f32>(), -0.225_585_94);
        assert_eq!(y.index((0, 1, 0, 0)).item::<f32>(), 0.006_225_586);
        for (index, expected) in [
            (0, 0.067_971_16_f32),
            (7, 0.015_520_688),
            (15, 0.042_103_35),
            (31, -0.005_678_400_4),
        ] {
            let actual = next.index((0, 0, 0, index)).item::<f32>();
            assert!(
                (actual - expected).abs() <= 1e-7,
                "state[{index}] = {} (pinned MLX {expected})",
                actual
            );
        }
    }

    #[test]
    fn grouped_prefill_requires_pinned_slot_and_affine_geometry() {
        let projection = || Linear {
            weight: Array::from_slice(&[0_u32], &[1, 1]),
            params: Some((
                Array::from_slice(&[1_f32], &[1, 1])
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap(),
                Array::from_slice(&[0_f32], &[1, 1])
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap(),
                64,
                3,
            )),
        };
        let routed = Mlp {
            gate: projection(),
            up: projection(),
            down: projection(),
        };
        let x = ops::zeros::<f32>(&[1, 8, 4]).unwrap();
        let exactly_64 = ops::zeros::<u32>(&[1, 8, 8]).unwrap();
        assert!(grouped_prefill_supported(&x, &exactly_64, &routed));

        let only_56 = ops::zeros::<u32>(&[1, 7, 8]).unwrap();
        assert!(!grouped_prefill_supported(&x, &only_56, &routed));
        assert!(!grouped_prefill_supported(
            &ops::zeros::<f32>(&[2, 8, 4]).unwrap(),
            &exactly_64,
            &routed,
        ));

        let mut wrong_quantization = routed;
        wrong_quantization.down.params.as_mut().unwrap().3 = 4;
        assert!(!grouped_prefill_supported(
            &x,
            &exactly_64,
            &wrong_quantization,
        ));
    }

    #[test]
    fn routed_prefill_sort_restores_repeated_expert_slots_before_weighting() {
        // Flattened expert IDs are [2, 0, 3, 1, 0, 3]. Sorting them gives
        // source slots [1, 4, 3, 0, 2, 5], hence token rows [0, 2, 1, 0, 1, 2].
        // These are intentionally repeated and non-monotonic so a per-token
        // sort, a missing `order / k`, or a wrong inverse is observable.
        let ids = Array::from_slice(&[2_u32, 0, 3, 1, 0, 3], &[1, 3, 2]);
        let (order, token_rows, inverse) = routed_prefill_sort_layout(&ids).unwrap();
        order.eval().unwrap();
        token_rows.eval().unwrap();
        inverse.eval().unwrap();
        assert_eq!(order.as_slice::<u32>(), [1, 4, 3, 0, 2, 5]);
        assert_eq!(token_rows.as_slice::<u32>(), [0, 2, 1, 0, 1, 2]);
        assert_eq!(inverse.as_slice::<u32>(), [3, 0, 4, 2, 1, 5]);

        // Simulate two output features from each original routed slot. The
        // restored result must be byte-identical before original softmax
        // weights reduce its expert axis.
        let original = Array::from_slice(
            &[
                10_f32, 11., 20., 21., 30., 31., 40., 41., 50., 51., 60., 61.,
            ],
            &[6, 2],
        );
        let sorted = original.take_axis(&order, 0).unwrap();
        let restored = restore_routed_rows(&sorted.reshape(&[6, 1, 2]).unwrap(), &inverse, 3, 2, 2)
            .unwrap();
        original.eval().unwrap();
        restored.eval().unwrap();
        assert_eq!(restored.as_slice::<f32>(), original.as_slice::<f32>());

        let scores = Array::from_slice(&[0.25_f32, 0.75, 0.5, 0.5, 0.8, 0.2], &[1, 3, 2]);
        let weighted = restored
            .multiply(scores.expand_dims(-1).unwrap())
            .unwrap()
            .sum_axis(-2, false)
            .unwrap();
        weighted.eval().unwrap();
        assert_eq!(weighted.as_slice::<f32>(), [17.5, 18.5, 35., 36., 52., 53.]);
    }
}
