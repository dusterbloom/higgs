//! Inkling 2 DSpark drafter: the 3-layer block drafter shipped as
//! `mtp.safetensors` next to Inkling 2 checkpoints (`mtp_config` in
//! `config.json`).
//!
//! The block starts with the pending target token and fills the remaining
//! positions with learned masks. The drafter attends bidirectionally within
//! that block and reads context projected from committed target taps. A
//! recurrent Markov head corrects the target head's draft logits. The target
//! verifies the proposals before any token is committed.

use std::path::Path;

use mlx_rs::builder::Builder;
use mlx_rs::module::ModuleParameters as _;
use mlx_rs::{
    Array, Dtype,
    error::Exception,
    macros::ModuleParameters,
    module::{Module, Param},
    nn,
    ops::{self, indexing::IndexOp},
};
use serde::Deserialize;

use crate::inkling2::VisLinear;
use crate::quant_mode::{self, QuantMode};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// `mtp_config` block of the checkpoint's config.json.
#[derive(Debug, Clone, Deserialize)]
pub struct InklingDSparkConfig {
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    #[serde(default = "d_head_dim")]
    pub head_dim: i32,
    pub intermediate_size: i32,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default = "d_window")]
    pub sliding_window_size: i32,
    #[serde(default = "d_block")]
    pub block_size: i32,
    #[serde(default = "d_rank")]
    pub markov_rank: i32,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
}

fn d_head_dim() -> i32 {
    128
}
fn d_eps() -> f32 {
    1e-6
}
fn d_theta() -> f32 {
    1e6
}
fn d_window() -> i32 {
    1024
}
fn d_block() -> i32 {
    8
}
fn d_rank() -> i32 {
    256
}

impl InklingDSparkConfig {
    pub fn is_local(&self, layer: usize) -> bool {
        // local_layer_ids defaults to [0, 2] in released checkpoints.
        self.local_layer_ids.is_empty() || self.local_layer_ids.contains(&layer)
    }
}

// ---------------------------------------------------------------------------
// Modules
// ---------------------------------------------------------------------------

/// One draft layer: pre-LN residual attention + SwiGLU, with the layer's own
/// tap-mix norm (`dflare_norm`) for its context projection.
#[derive(Debug, Clone, ModuleParameters)]
struct DraftLayer {
    #[param]
    input_layernorm: nn::RmsNorm,
    #[param]
    post_attention_layernorm: nn::RmsNorm,
    #[param]
    dflare_norm: nn::RmsNorm,
    #[param]
    q_proj: VisLinear,
    #[param]
    k_proj: VisLinear,
    #[param]
    v_proj: VisLinear,
    #[param]
    o_proj: VisLinear,
    #[param]
    kv_proj_ctx: VisLinear, // [2 * kv, hidden], checkpoint k_proj_ctx|v_proj_ctx
    #[param]
    q_norm: nn::RmsNorm,
    #[param]
    k_norm: nn::RmsNorm,
    #[param]
    k_norm_ctx: nn::RmsNorm,
    #[param]
    gate_proj: VisLinear,
    #[param]
    up_proj: VisLinear,
    #[param]
    down_proj: VisLinear,
    is_local: bool,
    scale: f32,
}

/// Recurrent (`rnn_hidden`) Markov correction head.
#[derive(Debug, Clone, ModuleParameters)]
struct MarkovHead {
    /// [vocab, rank]: previous-token embedding.
    #[param]
    markov_w1: Param<Array>,
    /// [3*rank, 2*rank + 2*hidden] (+bias): [state|w1(prev)] and
    /// [hidden|f_rnn] column blocks of one projection.
    #[param]
    rnn_proj: VisLinear,
    /// [hidden, rank] (+bias): latent -> hidden, folded with the target LM head.
    #[param]
    hidden_out: VisLinear,
    #[param]
    dflare_norm: nn::RmsNorm,
}

/// The drafter. `fuse_alpha` is derived once from `fuse_weight` (softmax).
#[derive(Debug, Clone, ModuleParameters)]
pub struct InklingDSparkDrafter {
    #[param]
    layers: Vec<DraftLayer>,
    #[param]
    norm: nn::RmsNorm,
    #[param]
    markov: MarkovHead,
    #[param]
    fuse_weight: Param<Array>, // [num_layers + 1, taps]
    #[param]
    mask_embed: Param<Array>, // [hidden]
    pub config: InklingDSparkConfig,
    /// Target-side constants copied at load.
    pub final_logit_softcapping: f32,
    fuse_alpha: std::sync::OnceLock<Array>,
    folded_head: Option<FoldedHead>,
}

#[derive(Debug, Clone)]
struct FoldedHead {
    weight: Array,
    scales: Array,
    offsets: Array,
    bias: Array,
}

/// Projected KV and Markov features for committed target context. The
/// proposal block is temporary and never enters this cache.
#[derive(Debug, Clone, Default)]
pub struct InklingDSparkCache {
    /// Per layer `(keys, values)` `[1, kv_heads, T, head_dim]`, temporal.
    layers: Vec<Option<(Array, Array)>>,
    /// Rows ingested into the context (target positions seen).
    position: i32,
    /// Markov context from the most recent committed target row.
    markov_context: Option<Array>,
}

impl InklingDSparkCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
            position: 0,
            markov_context: None,
        }
    }
}

impl InklingDSparkDrafter {
    fn mix(&self, taps: &[Array], row: usize, norm: &nn::RmsNorm) -> Result<Array, Exception> {
        // Each tap contains every committed row in this update.
        let alpha = self
            .fuse_alpha
            .get()
            .ok_or_else(|| Exception::custom("dspark fuse_alpha not derived"))?;
        let mut acc: Option<Array> = None;
        for (j, tap) in taps.iter().enumerate() {
            let a = alpha.index((row as i32, j as i32)).clone();
            let term = tap
                .as_dtype(Dtype::Float32)?
                .multiply(&a.as_dtype(Dtype::Float32)?)?;
            acc = Some(match acc {
                None => term,
                Some(a) => a.add(&term)?,
            });
        }
        let mixed = acc.ok_or_else(|| Exception::custom("dspark needs taps"))?;
        let params = norm.parameters().flatten();
        let weight = params.get("weight").copied();
        rms_norm_weighted(&mixed, weight, self.config.rms_norm_eps)?
            .as_dtype(self.mask_embed.dtype())
    }
}

/// RMSNorm with an optional weight (the `nn::RmsNorm::forward` here needs
/// `&mut self`; the drafter mixes under shared borrows, so do it manually).
fn rms_norm_weighted(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array, Exception> {
    use mlx_rs::module::ModuleParameters as _;
    let x32 = x.as_dtype(Dtype::Float32)?;
    let count = x32.dim(-1) as f32;
    let mean = x32
        .square()?
        .sum_axes(&[-1], true)?
        .divide(Array::from_f32(count))?;
    let inv = mean.add(Array::from_f32(eps))?.rsqrt()?;
    let out = x32.multiply(&inv)?;
    match weight {
        Some(w) => Ok(out
            .multiply(&w.as_dtype(Dtype::Float32)?)?
            .as_dtype(x.dtype())?),
        None => Ok(out.as_dtype(x.dtype())?),
    }
}

/// Half-split rope tables `[T, head_dim]` (f32), theta from config.
fn rope_tables(theta: f32, head_dim: i32, positions: &Array) -> Result<(Array, Array), Exception> {
    let d = head_dim;
    let inv: Vec<f32> = (0..d / 2)
        .map(|i| theta.powf(-2.0 * (i as f32) / (d as f32)))
        .collect();
    let inv = Array::from_slice(&inv, &[d / 2]);
    let freqs = positions
        .as_dtype(Dtype::Float32)?
        .reshape(&[-1, 1])?
        .multiply(&inv)?;
    let full = ops::concatenate_axis(&[&freqs, &freqs], -1)?;
    Ok((ops::cos(&full)?, ops::sin(&full)?))
}

/// Half-split rope apply on `[1, heads, T, D]` with `[T, D]` tables.
fn rope_apply(x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
    let d = x.dim(-1);
    let half = d / 2;
    let x1 = x.index((.., .., .., 0..half));
    let x2 = x.index((.., .., .., half..d));
    let rotated = ops::concatenate_axis(&[&x2.negative()?, &x1], -1)?;
    let cos = ops::broadcast_to(
        &cos.reshape(&[1, 1, -1, d])?.as_dtype(x.dtype())?,
        &[1, 1, x.dim(2), d],
    )?;
    let sin = ops::broadcast_to(
        &sin.reshape(&[1, 1, -1, d])?.as_dtype(x.dtype())?,
        &[1, 1, x.dim(2), d],
    )?;
    x.multiply(&cos)?.add(&rotated.multiply(&sin)?)
}

// ---------------------------------------------------------------------------
// Construction + forward
// ---------------------------------------------------------------------------

fn empty_param() -> Param<Array> {
    Param::new(Array::from_slice::<f32>(&[0.0], &[1]))
}

impl InklingDSparkDrafter {
    /// Build from the checkpoint's `mtp_config` (placeholders; weights land
    /// via `load_inkling_dspark_weights`).
    pub fn new(
        config: InklingDSparkConfig,
        final_logit_softcapping: f32,
    ) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let heads = config.num_attention_heads;
        let kv = config.num_key_value_heads;
        let d = config.head_dim;
        let inter = config.intermediate_size;
        let eps = config.rms_norm_eps;
        let ln = || {
            nn::RmsNormBuilder::new(h)
                .eps(eps)
                .build()
                .expect("static rms norm")
        };
        let per_head = || {
            nn::RmsNormBuilder::new(d)
                .eps(eps)
                .build()
                .expect("static rms norm")
        };
        let layers = (0..config.num_hidden_layers)
            .map(|i| DraftLayer {
                input_layernorm: ln(),
                post_attention_layernorm: ln(),
                dflare_norm: ln(),
                q_proj: VisLinear::new(heads * d, h, false),
                k_proj: VisLinear::new(kv * d, h, false),
                v_proj: VisLinear::new(kv * d, h, false),
                o_proj: VisLinear::new(h, heads * d, false),
                kv_proj_ctx: VisLinear::new(2 * kv * d, h, false),
                q_norm: per_head(),
                k_norm: per_head(),
                k_norm_ctx: per_head(),
                gate_proj: VisLinear::new(inter, h, false),
                up_proj: VisLinear::new(inter, h, false),
                down_proj: VisLinear::new(h, inter, false),
                is_local: config.is_local(usize::try_from(i).unwrap_or(0)),
                scale: 1.0 / (d as f32).sqrt(),
            })
            .collect::<Vec<_>>();
        Ok(Self {
            layers,
            norm: ln(),
            markov: MarkovHead {
                markov_w1: empty_param(),
                rnn_proj: VisLinear::new(
                    3 * config.markov_rank,
                    2 * config.markov_rank + 2 * h,
                    true,
                ),
                hidden_out: VisLinear::new(h, config.markov_rank, true),
                dflare_norm: ln(),
            },
            fuse_weight: empty_param(),
            mask_embed: empty_param(),
            config,
            final_logit_softcapping,
            fuse_alpha: std::sync::OnceLock::new(),
            folded_head: None,
        })
    }

    /// Derived once: softmax rows of `fuse_weight` (f32).
    fn derive_fuse_alpha(&self) -> Result<Array, Exception> {
        if self.fuse_alpha.get().is_none() {
            let alpha = ops::softmax_axis(&self.fuse_weight.as_dtype(Dtype::Float32)?, -1, None)?;
            let _ = self.fuse_alpha.set(alpha);
        }
        Ok(self.fuse_alpha.get().unwrap().clone())
    }

    /// Append target features for committed tokens, including prompt rows.
    pub fn append_context(
        &mut self,
        taps: &[Array],
        cache: &mut InklingDSparkCache,
    ) -> Result<(), Exception> {
        let [first, ..] = taps else {
            return Err(Exception::custom("Inkling DSpark context has no taps"));
        };
        let rows = first.dim(1);
        let shape = [1, rows, self.config.hidden_size];
        if rows <= 0
            || taps.len() != self.config.target_layer_ids.len()
            || taps.iter().any(|tap| tap.shape() != shape)
        {
            return Err(Exception::custom(
                "Inkling DSpark context has invalid tap shapes",
            ));
        }
        self.derive_fuse_alpha()?;
        let end = cache.position + rows;
        let positions = ops::arange::<_, i32>(cache.position, end, 1)?;
        let (cos, sin) = rope_tables(self.config.rope_theta, self.config.head_dim, &positions)?;
        let (heads, dim) = (self.config.num_key_value_heads, self.config.head_dim);
        let kv_size = heads * dim;
        for i in 0..self.layers.len() {
            let mixed = self.mix(taps, i, &self.layers[i].dflare_norm)?;
            let layer = &mut self.layers[i];
            let context = layer.kv_proj_ctx.forward(&mixed)?;
            let key = context
                .index((.., .., ..kv_size))
                .reshape(&[1, rows, heads, dim])?;
            let key = layer
                .k_norm_ctx
                .forward(&key)?
                .transpose_axes(&[0, 2, 1, 3])?;
            let key = rope_apply(&key, &cos, &sin)?;
            let value = context
                .index((.., .., kv_size..))
                .reshape(&[1, rows, heads, dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let (key, value) = match &cache.layers[i] {
                Some((old_k, old_v)) => (
                    ops::concatenate_axis(&[old_k, &key], 2)?,
                    ops::concatenate_axis(&[old_v, &value], 2)?,
                ),
                None => (key, value),
            };
            let drop = if layer.is_local {
                (key.dim(2) - self.config.sliding_window_size).max(0)
            } else {
                0
            };
            cache.layers[i] = Some((
                key.index((.., .., drop.., ..)),
                value.index((.., .., drop.., ..)),
            ));
        }
        let last: Vec<_> = taps.iter().map(|tap| tap.index((.., -1.., ..))).collect();
        cache.markov_context =
            Some(self.mix(&last, self.layers.len(), &self.markov.dflare_norm)?);
        cache.position = end;
        Ok(())
    }

    pub fn make_cache(&self) -> InklingDSparkCache {
        InklingDSparkCache::new(self.layers.len())
    }

    /// Block position zero is the pending token, immediately after the
    /// committed context. The remaining positions are learned masks.
    pub fn stage_forward(
        &mut self,
        anchor_embed: &Array,
        cache: &InklingDSparkCache,
    ) -> Result<Array, Exception> {
        let block = self.config.block_size;
        let hidden = self.config.hidden_size;
        let (heads, kv_heads, head_dim) = (
            self.config.num_attention_heads,
            self.config.num_key_value_heads,
            self.config.head_dim,
        );
        let masks = ops::broadcast_to(
            &self
                .mask_embed
                .reshape(&[1, 1, hidden])?
                .as_dtype(anchor_embed.dtype())?,
            &[1, block - 1, hidden],
        )?;
        let mut x = ops::concatenate_axis(&[anchor_embed, &masks], 1)?;
        let positions = ops::arange::<_, i32>(cache.position, cache.position + block, 1)?;
        let (cos_b, sin_b) = rope_tables(self.config.rope_theta, head_dim, &positions)?;
        for (layer, ctx) in self.layers.iter_mut().zip(&cache.layers) {
            let (keys, values) = ctx
                .as_ref()
                .ok_or_else(|| Exception::custom("missing Inkling DSpark context"))?;
            // Block QKV: rope + per-head q/k norms.
            let normed = layer.input_layernorm.forward(&x)?;
            let q = layer
                .q_proj
                .forward(&normed)?
                .reshape(&[1, block, heads, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k = layer
                .k_proj
                .forward(&normed)?
                .reshape(&[1, block, kv_heads, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let v = layer
                .v_proj
                .forward(&normed)?
                .reshape(&[1, block, kv_heads, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let q = rope_apply(&layer.q_norm.forward(&q)?, &cos_b, &sin_b)?;
            let k = rope_apply(&layer.k_norm.forward(&k)?, &cos_b, &sin_b)?;

            // Attention over context + the whole block (bidirectional).
            let keys_t = ops::concatenate_axis(&[keys, &k], 2)?;
            let values_t = ops::concatenate_axis(&[values, &v], 2)?;
            let attn = mlx_rs::fast::scaled_dot_product_attention(
                &q,
                &keys_t,
                &values_t,
                layer.scale,
                None,
                None,
            )?;
            let attn =
                attn.transpose_axes(&[0, 2, 1, 3])?
                    .reshape(&[1, block, heads * head_dim])?;
            let attn = layer.o_proj.forward(&attn)?;

            let h = x.add(&attn)?;
            let mlp_in = layer.post_attention_layernorm.forward(&h)?;
            let g = layer.gate_proj.forward(&mlp_in)?;
            let u = layer.up_proj.forward(&mlp_in)?;
            let activated = g.multiply(&mlx_rs::nn::sigmoid(&g)?)?.multiply(&u)?;
            x = h.add(&layer.down_proj.forward(&activated)?)?;
        }
        self.norm.forward(&x)
    }

    /// Fold the recurrent hidden correction into the target vocabulary head.
    pub fn fold_head(
        &mut self,
        mut head: impl FnMut(&Array) -> Result<Array, Exception>,
    ) -> Result<(), Exception> {
        let w = self.markov.hidden_out.weight.transpose_axes(&[1, 0])?;
        let matrix = head(&w)?.transpose_axes(&[1, 0])?;
        let bias = head(&self.markov.hidden_out.bias.expand_dims(0)?)?;
        let (weight, scales, offsets) = quant_mode::quantize(&matrix, 64, 4, QuantMode::Affine)?;
        crate::mlx_exec::eval([&weight, &scales, &offsets, &bias])?;
        self.folded_head = Some(FoldedHead {
            weight,
            scales,
            offsets,
            bias,
        });
        Ok(())
    }

    /// Greedy proposals from rows after the anchor. Keep the recurrence in
    /// a single lazy graph so the host synchronizes only once per round.
    pub fn propose_tokens(
        &self,
        hidden: &Array,
        base_logits: &Array,
        anchor_token: u32,
        cache: &InklingDSparkCache,
    ) -> Result<Array, Exception> {
        let rank = self.config.markov_rank;
        let count = hidden.dim(1);
        let vocab = base_logits.dim(-1);
        let context = cache
            .markov_context
            .as_ref()
            .ok_or_else(|| Exception::custom("missing Inkling DSpark Markov context"))?;
        let fold = self
            .folded_head
            .as_ref()
            .ok_or_else(|| Exception::custom("missing Inkling DSpark folded head"))?;
        let dtype = hidden.dtype();
        let mut state = ops::zeros_dtype(&[1, rank], dtype)?;
        let w = &self.markov.rnn_proj.weight;
        let ctx_weights = w
            .index((.., 2 * rank..))
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[1, 0])?;
        let inputs =
            ops::concatenate_axis(&[hidden, &ops::broadcast_to(context, hidden.shape())?], -1)?;
        let ctx = inputs
            .as_dtype(Dtype::Float32)?
            .matmul(&ctx_weights)?
            .add(&self.markov.rnn_proj.bias.as_dtype(Dtype::Float32)?)?;
        let recur = w
            .index((.., ..2 * rank))
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[1, 0])?;
        let mut tokens = Vec::new();
        let mut previous = Array::from_slice(&[anchor_token], &[1]);
        for i in 0..count {
            let embed = self.markov.markov_w1.take_axis(&previous, 0)?;
            let step = ops::concatenate_axis(&[&state, &embed], -1)?.as_dtype(Dtype::Float32)?;
            let raw = step
                .matmul(&recur)?
                .add(&ctx.index((.., i, ..)))?
                .as_dtype(dtype)?;
            let gate =
                nn::sigmoid(&raw.index((.., ..rank)).as_dtype(Dtype::Float32)?)?.as_dtype(dtype)?;
            let candidate = ops::tanh(&raw.index((.., rank..2 * rank)).as_dtype(Dtype::Float32)?)?
                .as_dtype(dtype)?;
            let latent = ops::tanh(&raw.index((.., 2 * rank..)).as_dtype(Dtype::Float32)?)?
                .as_dtype(dtype)?;
            state = gate.multiply(&state)?.add(
                &Array::from_f32(1.0)
                    .as_dtype(dtype)?
                    .subtract(&gate)?
                    .multiply(&candidate)?,
            )?;
            let correction = quant_mode::quantized_matmul(
                &latent,
                &fold.weight,
                &fold.scales,
                Some(&fold.offsets),
                true,
                64,
                4,
                QuantMode::Affine,
            )?
            .add(&fold.bias)?
            .index((.., ..vocab));
            // Positive softcap is monotone, so argmax can use raw logits.
            previous = mlx_rs::argmax_axis!(&base_logits.index((.., i, ..)).add(&correction)?, -1)?;
            tokens.push(previous.clone());
        }
        ops::concatenate_axis(&tokens.iter().collect::<Vec<_>>(), 0)
    }
}

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------

/// Load an Inkling 2 DSpark drafter: `mtp.safetensors` next to a
/// `config.json` carrying `mtp_config`. `final_logit_softcapping` comes from
/// the target's text config.
pub fn load_inkling2_dspark_drafter(
    mtp_dir: &Path,
    final_logit_softcapping: f32,
) -> Result<InklingDSparkDrafter, crate::error::ModelError> {
    use crate::error::ModelError;
    let config_str = std::fs::read_to_string(mtp_dir.join("config.json"))
        .map_err(|e| ModelError::Io(std::io::Error::other(format!("reading config.json: {e}"))))?;
    let parsed: serde_json::Value = serde_json::from_str(&config_str)?;
    let cfg_value = parsed
        .get("mtp_config")
        .cloned()
        .ok_or_else(|| ModelError::UnsupportedModel("no mtp_config in drafter config".into()))?;
    let config: InklingDSparkConfig = serde_json::from_value(cfg_value)?;
    if config.hidden_size <= 0
        || config.intermediate_size <= 0
        || config.num_hidden_layers <= 0
        || config.num_key_value_heads <= 0
        || config.num_attention_heads <= 0
        || config.num_attention_heads % config.num_key_value_heads != 0
        || config.head_dim <= 0
        || config.head_dim % 2 != 0
        || config.markov_rank <= 0
        || config.markov_rank % 64 != 0
        || config.block_size < 2
        || config.sliding_window_size <= 0
        || config.target_layer_ids.is_empty()
    {
        return Err(ModelError::UnsupportedModel(
            "invalid Inkling DSpark dimensions".into(),
        ));
    }
    let n_layers = config.num_hidden_layers as usize;

    let mut drafter = InklingDSparkDrafter::new(config, final_logit_softcapping)?;
    let loaded = Array::load_safetensors(&mtp_dir.join("mtp.safetensors"))
        .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;

    // Map checkpoint names onto our parameter paths; k/v ctx concat first.
    let mut renamed: Vec<(String, Array)> = Vec::with_capacity(loaded.len());
    let mut k_ctx: std::collections::HashMap<String, Array> = Default::default();
    let mut v_ctx: std::collections::HashMap<String, Array> = Default::default();
    for (key, value) in loaded {
        let path = if let Some(r) = key.strip_prefix("markov_head.") {
            match r {
                "markov_w1.weight" => Some("markov.markov_w1".to_owned()),
                "rnn_proj.weight" => Some("markov.rnn_proj.weight".to_owned()),
                "rnn_proj.bias" => Some("markov.rnn_proj.bias".to_owned()),
                "hidden_out.weight" => Some("markov.hidden_out.weight".to_owned()),
                "hidden_out.bias" => Some("markov.hidden_out.bias".to_owned()),
                "dflare_norm.weight" => Some("markov.dflare_norm.weight".to_owned()),
                _ => None,
            }
        } else if let Some(r) = key.strip_prefix("layers.") {
            let mapped = match r.split_once('.') {
                None => None,
                Some((n, tail)) => match tail {
                    "input_layernorm.weight" => Some(format!("layers.{n}.input_layernorm.weight")),
                    "post_attention_layernorm.weight" => {
                        Some(format!("layers.{n}.post_attention_layernorm.weight"))
                    }
                    "dflare_norm.weight" => Some(format!("layers.{n}.dflare_norm.weight")),
                    "self_attn.q_proj.weight" => Some(format!("layers.{n}.q_proj.weight")),
                    "self_attn.k_proj.weight" => Some(format!("layers.{n}.k_proj.weight")),
                    "self_attn.v_proj.weight" => Some(format!("layers.{n}.v_proj.weight")),
                    "self_attn.o_proj.weight" => Some(format!("layers.{n}.o_proj.weight")),
                    "self_attn.q_norm.weight" => Some(format!("layers.{n}.q_norm.weight")),
                    "self_attn.k_norm.weight" => Some(format!("layers.{n}.k_norm.weight")),
                    "self_attn.k_norm_ctx.weight" => Some(format!("layers.{n}.k_norm_ctx.weight")),
                    "self_attn.k_proj_ctx.weight" => {
                        k_ctx.insert(format!("layers.{n}"), value);
                        continue;
                    }
                    "self_attn.v_proj_ctx.weight" => {
                        v_ctx.insert(format!("layers.{n}"), value);
                        continue;
                    }
                    "mlp.gate_proj.weight" => Some(format!("layers.{n}.gate_proj.weight")),
                    "mlp.up_proj.weight" => Some(format!("layers.{n}.up_proj.weight")),
                    "mlp.down_proj.weight" => Some(format!("layers.{n}.down_proj.weight")),
                    _ => None,
                },
            };
            mapped
        } else {
            match key.as_str() {
                "fuse_weight" => Some("fuse_weight".to_owned()),
                "mask_embed" => Some("mask_embed".to_owned()),
                "norm.weight" => Some("norm.weight".to_owned()),
                _ => None,
            }
        };
        match path {
            Some(p) => renamed.push((p, value)),
            None => continue,
        }
    }
    for n in 0..n_layers {
        let k = format!("layers.{n}");
        if let (Some(kc), Some(vc)) = (k_ctx.remove(&k), v_ctx.remove(&k)) {
            let kv_w = ops::concatenate_axis(&[&kc, &vc], 0)?;
            renamed.push((format!("{k}.kv_proj_ctx.weight"), kv_w));
        }
    }

    // Assign through the flattened parameter map; every weight must land.
    use mlx_rs::module::ModuleParameters as _;
    let mut params = drafter.parameters_mut().flatten();
    let mut missing = Vec::new();
    for (path, value) in renamed {
        match params.get_mut(path.as_str()) {
            Some(slot) => **slot = value,
            None => missing.push(path),
        }
    }
    if !missing.is_empty() {
        return Err(ModelError::UnsupportedModel(format!(
            "inkling2 dspark: unmatched tensors: {}",
            missing.join(", ")
        )));
    }
    let unfilled: Vec<_> = params
        .iter()
        .filter_map(|(name, value)| {
            if value.size() <= 1 && !name.ends_with(".bias") {
                Some(name.to_string())
            } else {
                None
            }
        })
        .collect();
    if !unfilled.is_empty() {
        return Err(ModelError::UnsupportedModel(format!(
            "inkling2 dspark: missing weights: {}",
            unfilled.join(", ")
        )));
    }
    drafter.derive_fuse_alpha()?;
    Ok(drafter)
}

/// Committed target and draft context for one stateless greedy request.
pub struct InklingSpecDecode {
    target: Vec<Option<crate::inkling2::InklingLayerCache>>,
    context: InklingDSparkCache,
}

/// The accepted proposals followed by the target's next token.
pub struct InklingSpecRound {
    pub tokens: Vec<u32>,
    pub proposed: usize,
    pub accepted: usize,
}

impl InklingSpecDecode {
    pub fn prefill(
        model: &mut crate::inkling2::Inkling2CausalLM,
        draft: &mut InklingDSparkDrafter,
        prompt: &[u32],
        chunk_size: usize,
    ) -> Result<(Self, u32), Exception> {
        if prompt.is_empty() || chunk_size == 0 {
            return Err(Exception::custom(
                "Inkling DSpark requires a nonempty prompt and chunk size",
            ));
        }
        let mut state = Self {
            target: model.make_cache(),
            context: draft.make_cache(),
        };
        let mut logits = None;
        for chunk in prompt.chunks(chunk_size) {
            let (next, taps) = model.forward_draft_taps(
                &inkling_ids(chunk)?,
                &mut state.target,
                &draft.config.target_layer_ids,
                false,
            )?;
            draft.append_context(&taps, &mut state.context)?;
            state.eval(&next)?;
            logits = Some(next);
        }
        let result =
            logits.ok_or_else(|| Exception::custom("Inkling DSpark prefill produced no logits"))?;
        let next = greedy_rows(&result)?
            .into_iter()
            .next()
            .ok_or_else(|| Exception::custom("missing Inkling DSpark first token"))?;
        Ok((state, next))
    }

    /// Verify the pending token and up to `cap` proposals in one target call.
    pub fn step(
        &mut self,
        model: &mut crate::inkling2::Inkling2CausalLM,
        draft: &mut InklingDSparkDrafter,
        pending: u32,
        cap: usize,
    ) -> Result<InklingSpecRound, Exception> {
        let cap = cap.min((draft.config.block_size - 1) as usize);
        let anchor = inkling_ids(&[pending])?;
        let rows = if cap == 0 {
            anchor
        } else {
            let hidden = draft.stage_forward(&model.embed_anchor(pending)?, &self.context)?;
            let hidden = hidden.index((.., 1..1 + cap as i32, ..));
            let base = model.lm_head_raw(&hidden)?.index((
                ..,
                ..,
                ..model.args.text_config.unpadded_vocab_size,
            ));
            let proposals = draft.propose_tokens(&hidden, &base, pending, &self.context)?;
            for slot in self.target.iter_mut().flatten() {
                slot.begin_verify();
            }
            ops::concatenate_axis(&[&anchor, &proposals.reshape(&[1, -1])?], 1)?
        };
        let (verified, taps) = model.forward_draft_taps(
            &rows,
            &mut self.target,
            &draft.config.target_layer_ids,
            cap > 0,
        )?;
        let greedy = greedy_rows(&verified)?;
        let input = rows
            .try_as_slice::<u32>()
            .map_err(|e| Exception::custom(e.to_string()))?;
        let accepted = input[1..]
            .iter()
            .zip(&greedy)
            .take_while(|(proposed, target)| proposed == target)
            .count();
        let committed = accepted + 1;
        for slot in self.target.iter_mut().flatten() {
            slot.commit_verified(cap - accepted);
        }
        let taps: Vec<_> = taps
            .iter()
            .map(|tap| tap.index((.., ..committed as i32, ..)))
            .collect();
        draft.append_context(&taps, &mut self.context)?;
        self.eval(&verified)?;
        Ok(InklingSpecRound {
            tokens: greedy[..committed].to_vec(),
            proposed: cap,
            accepted,
        })
    }

    fn eval(&self, logits: &Array) -> Result<(), Exception> {
        let mut arrays = vec![logits];
        for layer in self.target.iter().flatten() {
            arrays.extend(layer.eval_targets());
        }
        for (k, v) in self.context.layers.iter().flatten() {
            arrays.extend([k, v]);
        }
        arrays.extend(self.context.markov_context.as_ref());
        crate::mlx_exec::eval(arrays)
    }
}

fn inkling_ids(ids: &[u32]) -> Result<Array, Exception> {
    let len =
        i32::try_from(ids.len()).map_err(|_| Exception::custom("Inkling token count overflow"))?;
    Ok(Array::from_slice(ids, &[1, len]))
}

fn greedy_rows(logits: &Array) -> Result<Vec<u32>, Exception> {
    let ids = mlx_rs::argmax_axis!(logits, -1)?.reshape(&[-1])?;
    Ok(ids
        .try_as_slice::<u32>()
        .map_err(|e| Exception::custom(e.to_string()))?
        .to_vec())
}
