//! Qwen4 MoE text backbone, including its quantized MLX checkpoint layout.
mod attention;
mod block;
mod sparse_prefill;
#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod packed_tests;
mod ple;
mod ple_file;
pub use ple_file::is_file_backed_ple_tensor;
mod residual;

use std::collections::HashMap;

use mlx_rs::{Array, Dtype, error::Exception, ops};
use serde::Deserialize;

use crate::quant_config::QuantizationSettings;

#[derive(Debug, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub rope_type: String,
}

#[derive(Debug, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub hidden_act: String,
    #[serde(default)]
    pub attention_bias: bool,
    pub norm_topk_prob: Option<bool>,
    pub hidden_size: i32,
    pub vocab_size: i32,
    pub eos_token_id: i32,
    pub num_hidden_layers: i32,
    pub layer_types: Vec<String>,
    pub hc_count: i32,
    pub hc_lowrank: i32,
    pub rms_norm_eps: f32,
    pub head_dim: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub num_experts: i32,
    pub num_experts_per_tok: i32,
    pub moe_intermediate_size: i32,
    pub shared_expert_intermediate_size: i32,
    pub linear_num_key_heads: i32,
    pub linear_num_value_heads: i32,
    pub linear_key_head_dim: i32,
    pub linear_value_head_dim: i32,
    pub linear_conv_kernel_dim: i32,
    pub output_gate_type: String,
    pub indexer_n_heads: i32,
    pub indexer_kv_heads: i32,
    pub indexer_head_dim: i32,
    pub indexer_compress_ratio: i32,
    pub indexer_budget: i32,
    pub rope_parameters: RopeParameters,
    pub ngram_size: i32,
    pub heads_per_ngram: i32,
    pub ngram_vocab_size_base: i32,
    pub make_ngram_vocab_size_divisible_by: i32,
    pub ple_conv_kernel_size: i32,
    pub ple_embed_dim: i32,
    pub ple_layer_ids: Vec<i32>,
    #[serde(default = "default_seed")]
    pub seed: i32,
}

fn default_seed() -> i32 {
    1234
}

#[derive(Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub text_config: TextConfig,
    #[serde(default, deserialize_with = "affine_settings")]
    pub quantization: Option<QuantizationSettings>,
}

fn affine_settings<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<QuantizationSettings>, D::Error> {
    use serde::de::Error;
    let value = Option::<serde_json::Value>::deserialize(d)?;
    let Some(value) = value else { return Ok(None) };
    if let Some(obj) = value.as_object() {
        let modes = obj
            .get("mode")
            .into_iter()
            .chain(obj.values().filter_map(|v| v.get("mode")));
        if modes
            .into_iter()
            .any(|mode| mode.as_str() != Some("affine"))
        {
            return Err(D::Error::custom(
                "Qwen4 MLX text loader requires affine quantization",
            ));
        }
    }
    serde_json::from_value(value)
        .map(Some)
        .map_err(D::Error::custom)
}

impl Config {
    pub fn validate(&self) -> Result<(), Exception> {
        let c = &self.text_config;
        if self.model_type != "qwen4_moe" || c.model_type != "qwen4_moe_text" {
            return Err(Exception::custom("expected qwen4_moe and qwen4_moe_text"));
        }
        if c.hidden_act != "silu"
            || c.attention_bias
            || c.norm_topk_prob == Some(false)
            || c.rope_parameters.rope_type != "default"
        {
            return Err(Exception::custom(
                "unsupported Qwen4 activation, attention, expert normalization or RoPE variant",
            ));
        }
        let dimensions = [
            c.hidden_size,
            c.vocab_size,
            c.num_hidden_layers,
            c.hc_count,
            c.hc_lowrank,
            c.head_dim,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.num_experts,
            c.num_experts_per_tok,
            c.moe_intermediate_size,
            c.shared_expert_intermediate_size,
            c.linear_num_key_heads,
            c.linear_num_value_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
            c.linear_conv_kernel_dim,
            c.indexer_n_heads,
            c.indexer_head_dim,
            c.indexer_compress_ratio,
            c.indexer_budget,
            c.ple_conv_kernel_size,
            c.ple_embed_dim,
            c.heads_per_ngram,
            c.ngram_vocab_size_base,
            c.make_ngram_vocab_size_divisible_by,
        ];
        if dimensions.iter().any(|&v| v <= 0)
            || c.num_experts_per_tok > c.num_experts
            || c.num_attention_heads % c.num_key_value_heads != 0
            || c.linear_num_value_heads % c.linear_num_key_heads != 0
            || c.indexer_budget % c.indexer_compress_ratio != 0
            || c.indexer_kv_heads != 1
            || c.layer_types.len() != c.num_hidden_layers as usize
            || c.layer_types.iter().any(|t| {
                !matches!(
                    t.as_str(),
                    "linear_attention" | "full_attention" | "indexed_attention"
                )
            })
            || c.ple_layer_ids
                .iter()
                .any(|i| !(1..=c.num_hidden_layers).contains(i))
            || c.ngram_size != 3
            || c.output_gate_type != "sigmoid"
            || c.rms_norm_eps <= 0.0
            || c.eos_token_id < 0
            || c.eos_token_id >= c.vocab_size
        {
            return Err(Exception::custom(
                "unsupported Qwen4 dimensions, layer schedule or gate",
            ));
        }
        let wide = i64::from;
        // All MLX shape axes below are signed 32-bit integers.
        let axes = [
            wide(c.hc_count) * wide(c.hidden_size),
            wide(c.hc_lowrank) + wide(c.hc_count),
            2 * wide(c.num_attention_heads) * wide(c.head_dim),
            (wide(c.indexer_n_heads) + 1) * wide(c.indexer_head_dim),
            wide(c.linear_num_value_heads) * wide(c.linear_value_head_dim),
            2 * wide(c.heads_per_ngram),
            (wide(c.ple_conv_kernel_size) - 1) * wide(c.ngram_size),
        ];
        let conv_width = (2 * wide(c.linear_num_key_heads) * wide(c.linear_key_head_dim))
            .checked_add(wide(c.linear_num_value_heads) * wide(c.linear_value_head_dim));
        if axes.into_iter().any(|axis| axis > wide(i32::MAX))
            || conv_width.is_none_or(|axis| axis > wide(i32::MAX))
            || 2 * wide(c.heads_per_ngram) > wide(c.ple_embed_dim)
        {
            return Err(Exception::custom(
                "Qwen4 shape exceeds supported dimensions",
            ));
        }
        Ok(())
    }
}

pub(super) struct Weights<'a> {
    tensors: &'a HashMap<String, Array>,
    quant: Option<&'a QuantizationSettings>,
}

impl Weights<'_> {
    fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }
    fn tensor(&self, key: &str) -> Result<Array, Exception> {
        self.tensors
            .get(key)
            .cloned()
            .ok_or_else(|| Exception::custom(format!("missing Qwen4 tensor {key}")))
    }
    fn linear(&self, prefix: &str) -> Result<Linear, Exception> {
        let weight = self.tensor(&format!("{prefix}.weight"))?;
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");
        let params = if weight.dtype() == Dtype::Uint32 {
            let spec = self
                .quant
                .ok_or_else(|| {
                    Exception::custom("packed Qwen4 weight missing quantization config")
                })?
                .resolve(prefix);
            let (group, bits) = (spec.group_size(), spec.bits());
            let (scales, biases) = (self.tensor(&scales_key)?, self.tensor(&biases_key)?);
            if !matches!(bits, 2 | 3 | 4 | 6 | 8)
                || !matches!(group, 32 | 64 | 128)
                || weight.ndim() < 2
                || scales.ndim() != weight.ndim()
                || scales.shape() != biases.shape()
                || scales.shape()[..scales.ndim() - 1] != weight.shape()[..weight.ndim() - 1]
                || i64::from(weight.dim(-1)) * 32
                    != i64::from(scales.dim(-1)) * i64::from(group) * i64::from(bits)
                || !matches!(
                    scales.dtype(),
                    Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32
                )
                || scales.dtype() != biases.dtype()
            {
                return Err(Exception::custom(format!(
                    "inconsistent Qwen4 affine tensor {prefix}"
                )));
            }
            Some((scales, biases, group, bits))
        } else {
            if !matches!(
                weight.dtype(),
                Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32
            ) || weight.ndim() < 2
                || self.contains(&scales_key)
                || self.contains(&biases_key)
            {
                return Err(Exception::custom(format!(
                    "invalid dense Qwen4 tensor {prefix}"
                )));
            }
            None
        };
        Ok(Linear { weight, params })
    }
}

#[derive(Clone, Debug)]
pub(super) struct Linear {
    weight: Array,
    params: Option<(Array, Array, i32, i32)>,
}
impl Linear {
    fn input_width(&self) -> i32 {
        self.params.as_ref().map_or_else(
            || self.weight.dim(-1),
            |(scales, _, group, _)| scales.dim(-1) * group,
        )
    }
    fn shape(&self) -> &[i32] {
        self.weight.shape()
    }
    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        if let Some((s, b, g, bits)) = &self.params {
            ops::quantized_matmul(x, &self.weight, s, b, true, *g, *bits)
        } else {
            x.matmul(&self.weight.t())
        }
    }
    fn gather_rows(&self, ids: &Array) -> Result<Array, Exception> {
        let flat = ids.reshape(&[-1])?;
        let w = self.weight.take_axis(&flat, 0)?;
        let rows = if let Some((s, b, g, bits)) = &self.params {
            ops::dequantize(
                &w,
                &s.take_axis(&flat, 0)?,
                &b.take_axis(&flat, 0)?,
                *g,
                *bits,
            )?
        } else {
            w
        };
        let mut shape = ids.shape().to_vec();
        shape.push(rows.dim(-1));
        rows.reshape(&shape)
    }
    fn experts(&self, x: &Array, ids: &Array) -> Result<Array, Exception> {
        self.experts_sorted(x, ids, false)
    }
    fn experts_sorted(&self, x: &Array, ids: &Array, sorted: bool) -> Result<Array, Exception> {
        if let Some((s, b, g, bits)) = &self.params {
            crate::qwen3_next::gather_qmm(x, &self.weight, s, b, ids, true, *g, *bits, sorted)
        } else {
            ops::gather_mm(x, self.weight.swap_axes(-1, -2)?, None, ids, sorted)
        }
    }
}

use crate::error::ModelError;
use attention::{Attention, AttentionCache};
use block::{Gdn, GdnCache, Moe};
use mlx_rs::ops::indexing::IndexOp;
use ple::{Ple, PleCache};
use residual::Mixer;
use std::{
    collections::BTreeSet,
    fs::File,
    path::{Component, Path},
};

enum AttentionLayer {
    Linear(Gdn),
    Full(Attention),
}
struct DecoderLayer {
    attention: AttentionLayer,
    moe: Moe,
    ple: Option<Ple>,
    pre_attn: Mixer,
    pre_mlp: Mixer,
}

#[derive(Clone, Debug)]
enum AttentionState {
    Linear(GdnCache),
    Full(AttentionCache),
}
#[derive(Clone, Debug)]
struct LayerState {
    attention: AttentionState,
    ple: PleCache,
}

/// All arrays are immutable snapshots. Forward constructs replacements and
/// publishes the new state only after the graph for the whole call is built.
#[derive(Clone, Debug)]
pub struct Qwen4Cache {
    layers: Vec<LayerState>,
    offset: i32,
}
impl Qwen4Cache {
    pub fn offset(&self) -> i32 {
        self.offset
    }
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }
    pub fn eval_targets(&self) -> Vec<&Array> {
        let mut arrays = Vec::new();
        for layer in &self.layers {
            arrays.extend(layer.ple.previous_ids.iter());
            arrays.extend(layer.ple.convolution.iter());
            match &layer.attention {
                AttentionState::Linear(c) => {
                    arrays.extend(c.conv.iter());
                    arrays.extend(c.state.iter());
                }
                AttentionState::Full(c) => arrays.extend(c.eval_targets()),
            }
        }
        arrays
    }
}

pub struct Qwen4Model {
    pub config: TextConfig,
    embed: Linear,
    layers: Vec<DecoderLayer>,
    mixer: Mixer,
    head: Linear,
}

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: HashMap<String, String>,
}

/// Load the converted MLX text graph. Inspect names before opening large shards;
/// the official FP8 layout needs conversion before it can enter this loader.
pub fn load(model_dir: impl AsRef<Path>) -> Result<Qwen4Model, ModelError> {
    let dir = model_dir.as_ref();
    let cfg: Config = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
    load_with_config(dir, cfg)
}

/// Arrays materialized during shard admission in the converted text loader.
pub fn is_resident_text_tensor(key: &str) -> bool {
    (key.starts_with("model.layers.")
        || key.starts_with("model.embed_tokens.")
        || key.starts_with("model.hyper_connection_mixer.")
        || key.starts_with("lm_head."))
        && !is_file_backed_ple_tensor(key)
}

pub(crate) fn load_with_config(dir: &Path, cfg: Config) -> Result<Qwen4Model, ModelError> {
    cfg.validate()?;
    let index_path = dir.join("model.safetensors.index.json");
    let index: Option<ShardIndex> = if index_path.is_file() {
        let manifest: ShardIndex = serde_json::from_reader(File::open(index_path)?)?;
        for name in [
            "model.embed_tokens.weight",
            "model.hyper_connection_mixer.hc_norm.weight",
            "lm_head.weight",
        ] {
            if !manifest.weight_map.contains_key(name) {
                return Err(ModelError::MissingWeight(format!(
                    "{name} (Qwen4 MLX text export required)"
                )));
            }
        }
        Some(manifest)
    } else {
        None
    };
    let files: BTreeSet<&str> = match &index {
        Some(manifest) => manifest.weight_map.values().map(String::as_str).collect(),
        None => BTreeSet::from(["model.safetensors"]),
    };
    let mut tensors = HashMap::new();
    let mut shards = Vec::with_capacity(files.len());
    let mut ple_extents = HashMap::new();
    for file in files {
        let name = Path::new(file);
        if name.components().count() != 1
            || !matches!(name.components().next(), Some(Component::Normal(_)))
            || name.extension().and_then(|e| e.to_str()) != Some("safetensors")
        {
            return Err(ModelError::ShapeMismatch("invalid Qwen4 shard name".into()));
        }
        let path = dir.join(file);
        // Validate dtype/shape/offsets and the full physical payload bounds. MLX
        // creates lazy Load primitives here, so all geometry is checked before
        // the first tensor payload is read or its weight buffer is allocated.
        ple_extents.extend(ple_file::table_extents(&path)?);
        let loaded = Array::load_safetensors(&path)?;
        let mut shard_arrays = Vec::with_capacity(loaded.len());
        for (key, tensor) in loaded {
            if index.as_ref().is_some_and(|manifest| {
                manifest.weight_map.get(&key).map(String::as_str) != Some(file)
            }) || tensors.insert(key.clone(), tensor.clone()).is_some()
            {
                return Err(ModelError::ShapeMismatch(format!(
                    "Qwen4 tensor index disagrees with shard for {key}"
                )));
            }
            // Text exports can retain unrelated tower or MTP tensors. Only the
            // causal text backbone and the vocabulary head enter device memory.
            if is_resident_text_tensor(&key) {
                shard_arrays.push(tensor);
            }
        }
        shards.push((path, shard_arrays));
    }
    if index
        .as_ref()
        .is_some_and(|manifest| tensors.len() != manifest.weight_map.len())
    {
        return Err(ModelError::MissingWeight(
            "incomplete Qwen4 indexed checkpoint".into(),
        ));
    }
    let w = Weights {
        tensors: &tensors,
        quant: cfg.quantization.as_ref(),
    };
    let c = &cfg.text_config;
    let embed = w.linear("model.embed_tokens")?;
    let head = w.linear("lm_head")?;
    if [&embed, &head].iter().any(|p| {
        p.shape().len() != 2 || p.shape()[0] != c.vocab_size || p.input_width() != c.hidden_size
    }) {
        return Err(ModelError::ShapeMismatch(
            "Qwen4 token embedding or LM head".into(),
        ));
    }
    let mut layers = Vec::new();
    for (i, kind) in c.layer_types.iter().enumerate() {
        let p = format!("model.layers.{i}");
        let attention = if kind == "linear_attention" {
            AttentionLayer::Linear(Gdn::load(&w, &format!("{p}.linear_attn"), c)?)
        } else {
            AttentionLayer::Full(Attention::load(&w, &format!("{p}.self_attn"), c)?)
        };
        let ple = c
            .ple_layer_ids
            .iter()
            .position(|&id| id as usize == i + 1)
            .map(|ordinal| Ple::load(&w, &format!("{p}.ple"), c, ordinal, &ple_extents))
            .transpose()?;
        layers.push(DecoderLayer {
            attention,
            ple,
            moe: Moe::load(&w, &format!("{p}.mlp"), c)?,
            pre_attn: Mixer::load(&w, &format!("{p}.attn_hyper_connection"), c, false)?,
            pre_mlp: Mixer::load(&w, &format!("{p}.mlp_hyper_connection"), c, false)?,
        });
    }
    let mixer = Mixer::load(&w, "model.hyper_connection_mixer", c, true)?;
    // Materialize each admitted shard synchronously. A rejected boundary drops
    // the partial model, and every later shard still consists of lazy handles.
    for (i, (path, arrays)) in shards.into_iter().enumerate() {
        let bytes = arrays
            .iter()
            .try_fold(0_u64, |sum, array| sum.checked_add(array.nbytes() as u64))
            .ok_or_else(|| {
                ModelError::ShapeMismatch(format!("Qwen4 shard size overflow: {}", path.display()))
            })?;
        crate::progress::report_load_boundary(crate::progress::LoadBoundary::BeforeShard {
            index: i,
            bytes,
        })?;
        if !arrays.is_empty() {
            let _gate = (!crate::mlx_exec::held()).then(crate::mlx_exec::acquire);
            crate::mlx_exec::eval(&arrays)?;
        }
        crate::progress::report_after_shard(i)?;
    }

    Ok(Qwen4Model {
        config: cfg.text_config,
        embed,
        layers,
        mixer,
        head,
    })
}

impl Qwen4Model {
    pub fn make_cache(&self) -> Qwen4Cache {
        Qwen4Cache {
            offset: 0,
            layers: self
                .layers
                .iter()
                .map(|layer| LayerState {
                    ple: PleCache::default(),
                    attention: match layer.attention {
                        AttentionLayer::Linear(_) => AttentionState::Linear(GdnCache::default()),
                        AttentionLayer::Full(_) => AttentionState::Full(AttentionCache::default()),
                    },
                })
                .collect(),
        }
    }
    pub fn forward_hidden(&self, ids: &Array, cache: &mut Qwen4Cache) -> Result<Array, Exception> {
        if ids.ndim() != 2
            || ids.dim(0) <= 0
            || ids.dim(1) <= 0
            || cache.layers.len() != self.layers.len()
        {
            return Err(Exception::custom(
                "expected Qwen4 tokens [B,T] and matching layer cache",
            ));
        }
        let mut next = cache.clone();
        let mut streams = residual::expand(&self.embed.gather_rows(ids)?, self.config.hc_count)?;
        for (layer, state) in self.layers.iter().zip(&mut next.layers) {
            if let Some(ple) = &layer.ple {
                streams = streams.add(ple.forward(&streams, ids, &mut state.ple)?)?;
            }
            let (mixed, gates) = layer.pre_attn.mix(&streams)?;
            let out = match (&layer.attention, &mut state.attention) {
                (AttentionLayer::Linear(g), AttentionState::Linear(c)) => g.forward(&mixed, c)?,
                (AttentionLayer::Full(a), AttentionState::Full(c)) => a.forward(&mixed, c)?,
                _ => return Err(Exception::custom("Qwen4 cache layer kind mismatch")),
            };
            let gates =
                gates.ok_or_else(|| Exception::custom("missing Qwen4 attention injection"))?;
            streams = residual::inject(&streams, &out, &gates)?;
            let (mixed, gates) = layer.pre_mlp.mix(&streams)?;
            let gates = gates.ok_or_else(|| Exception::custom("missing Qwen4 MLP injection"))?;
            streams = residual::inject(&streams, &layer.moe.forward(&mixed)?, &gates)?;
        }
        let (hidden, _) = self.mixer.mix(&streams)?;
        next.offset = next
            .offset
            .checked_add(ids.dim(1))
            .ok_or_else(|| Exception::custom("Qwen4 position overflow"))?;
        *cache = next;
        Ok(hidden)
    }
    pub fn forward(&self, ids: &Array, cache: &mut Qwen4Cache) -> Result<Array, Exception> {
        let mut next = cache.clone();
        let hidden = self.forward_hidden(ids, &mut next)?;
        // For this 3-bit vocabulary head, one row selects a different
        // reduction from the prompt-wide projection in MLX-LM. Its final
        // matrix tile reproduces the last logits without scoring the prompt
        // against the whole vocabulary. Short prompts keep their true width.
        let rows = if ids.dim(0) == 1
            && ids.dim(1) > 1
            && self.config.hidden_size == 2048
            && self.config.vocab_size == 248_320
            && matches!(self.head.params, Some((_, _, 64, 3)))
            && block::grouped_prefill_enabled()
        {
            ids.dim(1).min(32)
        } else {
            1
        };
        let logits = self.head.forward(&hidden.index((.., -rows.., ..)))?;
        let logits = if rows == 1 {
            logits
        } else {
            logits.take_axis(&Array::from_slice(&[rows - 1], &[1]), 1)?
        };
        *cache = next;
        Ok(logits)
    }

    /// Full vocabulary logits at every supplied token position.
    ///
    /// This is deliberately separate from [`Self::forward`], whose one-row
    /// result is the serving/decode API. It is useful for an opt-in verifier
    /// that must score several proposed continuation positions from the loaded
    /// model head in one forward.
    pub fn forward_all_logits(
        &self,
        ids: &Array,
        cache: &mut Qwen4Cache,
    ) -> Result<Array, Exception> {
        // On the pinned backend, a verifier window of two to four rows is not
        // bit-identical to successive decode rows. Preserve serving's normal
        // batched forward path, but make this opt-in all-logits API exact.
        if block::pinned_mlx_backend()
            && ids.ndim() == 2
            && ids.dim(0) == 1
            && (2..=4).contains(&ids.dim(1))
        {
            let mut next = cache.clone();
            let rows: Result<Vec<Array>, Exception> = (0..ids.dim(1))
                .map(|row| self.forward(&ids.index((.., row..row + 1)), &mut next))
                .collect();
            let rows = rows?;
            let refs: Vec<&Array> = rows.iter().collect();
            let logits = ops::concatenate_axis(&refs, 1)?;
            *cache = next;
            return Ok(logits);
        }
        let mut next = cache.clone();
        let hidden = self.forward_hidden(ids, &mut next)?;
        let logits = self.head.forward(&hidden)?;
        *cache = next;
        Ok(logits)
    }
}
