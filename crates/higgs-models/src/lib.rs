pub mod adapter;
pub mod bonsai_q1;
pub mod bonsai_q2;
pub mod cache;
pub mod clover;
/// Internal: runtime JIT Metal kernels (Bonsai-Q1 bits=1 matvec/dequant).
mod crossrow_qmv;
pub mod deepseek_v2;
pub mod dflash;
pub mod dflash_rows;
pub mod error;
pub mod eschamoe;
pub mod gemma2;
pub mod gemma3;
pub mod gemma4;
pub mod gdn_rows;
pub mod gemma_vision;
pub mod llava_qwen2;
mod metal_kernel;
#[doc(hidden)]
pub mod q2_row2_bench {
    use mlx_rs::{Array, error::Exception};

    /// Opaque handle for release-build microbenchmarks that need the internal
    /// Bonsai Q2 row2 layout without exposing `metal_kernel` as public API.
    pub struct BonsaiQ2Row2Bench(crate::metal_kernel::BonsaiQ2Row2);

    impl BonsaiQ2Row2Bench {
        pub fn from_row_major(weight: &Array, scales: &Array) -> Result<Self, Exception> {
            crate::metal_kernel::BonsaiQ2Row2::from_row_major(weight, scales).map(Self)
        }

        pub fn m5_contract(&self, x: &Array, bias: &Array) -> Result<Array, Exception> {
            crate::metal_kernel::bonsai_q2_row2_m5_contract(x, self.0.as_ref(), bias)
        }
    }
}
#[doc(hidden)]
pub mod q2_tiled_qmm_bench {
    //! Opaque release-probe seam for the tiled and scalar QMM operators; not model dispatch.
    use mlx_rs::{Array, error::Exception};

    pub fn tiled(
        x: &Array,
        weight: &Array,
        scales: &Array,
        group_size: i32,
    ) -> Result<Array, Exception> {
        crate::metal_kernel::bonsai_q2_qmm_tiled_ternary(x, weight, scales, group_size)
    }

    pub fn scalar(
        x: &Array,
        weight: &Array,
        scales: &Array,
        group_size: i32,
    ) -> Result<Array, Exception> {
        crate::metal_kernel::bonsai_q2_qmm_ternary(x, weight, scales, group_size)
    }
}
#[doc(hidden)]
pub mod ternary_linear_probe {
    //! Test seam: one Bonsai-2 (Hadamard ternary) packed projection through the
    //! real `QLinear` dispatch, input rotation included; not model API.
    use mlx_rs::{Array, error::Exception, module::Param};

    pub fn forward(
        x: &Array,
        weight: &Array,
        scales: &Array,
        biases: &Array,
        signs: &Array,
        hadamard_block: i32,
    ) -> Result<Array, Exception> {
        let mut linear = crate::qwen3_next::QLinear::new_spec(crate::qwen3_next::QuantSpec {
            group_size: 128,
            bits: 2,
            mode: crate::quant_mode::QuantMode::Affine,
            hadamard_block,
        })?;
        linear.weight = Param::new(weight.clone());
        linear.scales = Param::new(scales.clone());
        linear.biases = Param::new(biases.clone());
        linear.signs = Param::new(signs.clone());
        linear.forward(x)
    }
}
#[doc(hidden)]
pub mod verify_rope_probe {
    //! Test seam: the full-attention RoPE of Qwen3.5/3.8-style layers (64
    //! rotary dims, theta 1e7) for verify rows and for one decode row.
    use mlx_rs::{Array, builder::Builder, error::Exception, nn};

    fn rope() -> Result<nn::Rope, Exception> {
        nn::RopeBuilder::new(64)
            .traditional(false)
            .base(10_000_000.0)
            .scale(1.0)
            .build()
            .map_err(|e| Exception::custom(format!("{e}")))
    }

    /// `x` is `[B, H, rows, D]` starting at absolute position `offset`.
    pub fn verify(x: &Array, offset: i32) -> Result<Array, Exception> {
        crate::qwen3_next::apply_qwen3_next_rope_verify(x, &rope()?, offset, None)
    }

    /// `x` is one decode row `[B, H, 1, D]` at absolute position `offset`.
    pub fn decode(x: &Array, offset: i32) -> Result<Array, Exception> {
        crate::qwen3_next::apply_qwen3_next_rope(x.clone(), &rope()?, offset, None)
    }
}
pub mod inkling2;
pub mod inkling2_2dsd;
pub mod inkling2_2dsd_decode;
pub mod inkling2_dspark;
pub mod lfm2_moe;
pub mod lfm3;
pub mod mlx_exec;
#[doc(hidden)]
pub mod moe8;
pub mod phi3;
pub mod progress;
pub mod quant_config;
pub mod quant_mode;
pub mod qwen3_moe;
#[doc(hidden)]
pub mod qmm8;
pub mod qwen3_next;
pub mod qwen4;
pub mod qwen_vl;
pub mod qwen_vl_mlx;
pub mod registry;
pub mod siglip;
pub mod spec_prefill;
pub mod starcoder2;
pub mod transformer;
pub mod turboquant;
pub mod utils;
pub mod vision;
pub mod yarn;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::mlx_exec::eval;
use mlx_rs::module::ModuleParametersExt;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, array, error::Exception, ops, random};
use serde::Deserialize;
use serde_json::Value;

use crate::error::ModelError;
pub use crate::cache::set_turboquant_activation_threshold;
use crate::turboquant::KvCacheConfig;
use crate::vision::{ImageBatch, VisionCapabilities, VisionModel};

static BONSAI_IGNORED_MASK_WARNED: AtomicBool = AtomicBool::new(false);

// ---------------------------------------------------------------------------
// SamplingParams -- configurable sampling parameters
// ---------------------------------------------------------------------------

/// Per-request speculative-decoding method selector.
///
/// The chosen method is otherwise fixed at model load (`DFlash` if a drafter is
/// loaded, MTP otherwise); this lets a single loaded engine alternate per request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Speculation {
    /// Use `DFlash` when a drafter is loaded, else the built-in MTP head (default).
    #[default]
    Auto,
    /// Force the `DFlash` drafter; falls through to the non-DFlash path if none is loaded.
    DFlash,
    /// Force the built-in MTP head (reachable even when a `DFlash` drafter is loaded).
    Mtp,
    /// Disable speculation entirely; plain autoregressive decode.
    None,
    /// Clover block diffusion (`LowConfidence` block preview); plain
    /// autoregressive decode on models without block preview.
    Diffusion,
    /// Clover self-speculation: a block preview drafts, a causal pass verifies
    /// (greedy, exact acceptance); plain autoregressive decode otherwise.
    SelfSpec,
}

impl Speculation {
    /// Parse a request value; absent (`None`) → [`Speculation::Auto`].
    ///
    /// # Errors
    /// Returns the offending value when it is not one of `auto|dflash|mtp|none|diffusion|self_spec`.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        let Some(raw) = value else {
            return Ok(Self::Auto);
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "dflash" => Ok(Self::DFlash),
            "mtp" => Ok(Self::Mtp),
            "none" | "off" => Ok(Self::None),
            "diffusion" => Ok(Self::Diffusion),
            "self_spec" | "selfspec" => Ok(Self::SelfSpec),
            other => Err(other.to_owned()),
        }
    }

    /// Whether the `DFlash` drafter may be used (when one is loaded).
    #[must_use]
    pub const fn allows_dflash(self) -> bool {
        matches!(self, Self::Auto | Self::DFlash)
    }

    /// Whether the MTP / prompt-lookup speculative paths may be used.
    #[must_use]
    pub const fn allows_mtp(self) -> bool {
        matches!(self, Self::Auto | Self::Mtp)
    }
}

/// Parameters controlling token sampling behavior.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    /// Per-request speculative-decoding method (defaults to [`Speculation::Auto`]).
    pub speculation: Speculation,
    /// Max tokens of `<think>` reasoning before `</think>` is force-closed.
    /// `None` falls back to the engine's default budget.
    pub thinking_budget: Option<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            speculation: Speculation::Auto,
            thinking_budget: None,
        }
    }
}

impl SamplingParams {
    /// Whether any penalty parameters are active.
    #[allow(clippy::float_cmp)]
    pub fn has_penalties(&self) -> bool {
        self.repetition_penalty.is_some_and(|p| p != 1.0)
            || self.frequency_penalty.is_some_and(|p| p != 0.0)
            || self.presence_penalty.is_some_and(|p| p != 0.0)
    }

    /// Whether any `top_k`/`min_p`/`top_p` filtering is needed beyond basic categorical.
    fn needs_filtering(&self) -> bool {
        self.top_k.is_some() || self.min_p.is_some() || self.top_p < 1.0
    }
}

pub use qwen3_next::{
    DiagGdnCapture, DiagLayer, LayerCache, MtpHead, Qwen3NextCausalLM, diag_report_attn_diff,
    diag_report_gdn_diff, diag_report_hidden_diff, diag_request_attn_capture,
    diag_request_gdn_capture, diag_request_hidden_capture, diag_take_attn_capture,
    diag_take_gdn_capture, diag_take_hidden_capture,
};
pub use transformer::{Model, ModelArgs};

/// MTP (Multi-Token Prediction) KV cache — one `SteppingKeyValueCache` per MTP layer.
pub type MtpCache = Vec<cache::SteppingKeyValueCache>;

// ---------------------------------------------------------------------------
// AnyModel / AnyCache -- unified dispatch across model architectures
// ---------------------------------------------------------------------------

/// Cache type that works for all supported model architectures.
#[derive(Debug, Clone)]
pub enum AnyCache {
    /// Standard KV cache for transformer models (Qwen2/Llama/Mistral).
    KV(Vec<Option<cache::SteppingKeyValueCache>>),
    /// Hybrid KV+SSM cache for `qwen3_next`.
    Hybrid(Vec<Option<LayerCache>>),
    /// Functional GDN, PLE and indexed-attention states.
    Qwen4(qwen4::Qwen4Cache),
    /// Per-visit caches for `inkling2` (sliding ring + conv windows, or
    /// stepping KV + conv windows, one slot per executed layer visit).
    Inkling(Vec<Option<inkling2::InklingLayerCache>>),
}

impl AnyCache {
    /// Trim every layer cache by `count` tokens, discarding the most recent
    /// entries. Used after speculative-decode verify to roll back rejected
    /// draft tokens. Hybrid SSM (recurrent) layers are intentionally left
    /// untouched — their state cannot be trimmed by offset alone.
    pub fn trim_by(&mut self, count: usize) {
        match self {
            Self::KV(layers) => {
                for layer in layers.iter_mut().flatten() {
                    layer.trim_by(count);
                }
            }
            Self::Hybrid(layers) => {
                for layer in layers.iter_mut().flatten() {
                    if let LayerCache::KV(kv) = layer {
                        kv.trim_by(count);
                    }
                }
            }
            // GDN and PLE history cannot be offset-trimmed. All Qwen4 rollback
            // callers restore a checkpoint captured before the rejected suffix.
            Self::Qwen4(_) => {}
            Self::Inkling(layers) => {
                for layer in layers.iter_mut().flatten() {
                    layer.trim_by(count);
                }
            }
        }
    }

    /// Capture a rollback point before an operation that advances this cache.
    ///
    /// KV caches are rolled back by trimming their offset, so they deliberately
    /// return `None` and are never cloned. Restoring a cloned KV cache would
    /// make the checkpoint share the live cache's underlying MLX buffers; an
    /// in-place `slice_update` can then donate a buffer still referenced by the
    /// checkpoint, corrupting it and causing a double-free on drop. Hybrid SSM/
    /// recurrent state cannot be offset-trimmed, so it requires a full clone.
    #[must_use]
    pub fn checkpoint_for_rollback(&self) -> Option<Self> {
        match self {
            Self::KV(_) => None,
            Self::Hybrid(_) => Some(self.deep_clone()),
            Self::Qwen4(_) => Some(self.clone()),
            Self::Inkling(_) => Some(self.deep_clone()),
        }
    }

    /// Undo an operation that advanced this cache by `advanced_by` tokens.
    ///
    /// A hybrid checkpoint restores recurrent state exactly. KV-only caches use
    /// `trim_by`, avoiding MLX buffer aliasing while rewinding their offsets.
    pub fn rollback(&mut self, checkpoint: Option<Self>, advanced_by: usize) {
        if let Some(base) = checkpoint {
            *self = base;
        } else {
            self.trim_by(advanced_by);
        }
    }

    /// References to every array retained by this cache.
    #[must_use]
    pub fn eval_targets(&self) -> Vec<&Array> {
        let mut targets = Vec::new();
        match self {
            Self::KV(layers) => {
                for layer in layers.iter().flatten() {
                    targets.extend(layer.eval_targets());
                }
            }
            Self::Hybrid(layers) => {
                for layer in layers.iter().flatten() {
                    match layer {
                        LayerCache::KV(kv) => targets.extend(kv.eval_targets()),
                        LayerCache::Arrays(arrays) => {
                            if let Some(conv_state) = &arrays.conv_state {
                                targets.push(conv_state);
                            }
                            if let Some(ssm_state) = &arrays.ssm_state {
                                targets.push(ssm_state);
                            }
                        }
                    }
                }
            }
            Self::Qwen4(cache) => targets.extend(cache.eval_targets()),
            Self::Inkling(layers) => {
                for layer in layers.iter().flatten() {
                    targets.extend(layer.eval_targets());
                }
            }
        }
        targets
    }

    /// Approximate resident byte size of the KV state (keys + values + any
    /// TurboQuant storage). Conservative: counts every layer's full K/V
    /// buffers, so shared/overlapping prefixes are over-counted across
    /// entries — a safe upper bound for a size budget that must never
    /// under-evict.
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        let mut total = 0usize;
        match self {
            Self::KV(layers) => {
                for layer in layers.iter().flatten() {
                    total = total.saturating_add(layer.keys().map(|a| a.nbytes()).unwrap_or(0));
                    total = total.saturating_add(layer.values().map(|a| a.nbytes()).unwrap_or(0));
                    if let Some((_, kc, kn, kg, vc, vn)) = layer.turbo_arrays() {
                        total = total.saturating_add(kc.nbytes());
                        total = total.saturating_add(kn.nbytes());
                        total = total.saturating_add(kg.nbytes());
                        total = total.saturating_add(vc.nbytes());
                        total = total.saturating_add(vn.nbytes());
                    }
                }
            }
            Self::Hybrid(layers) => {
                for layer in layers.iter().flatten() {
                    if let LayerCache::KV(kv) = layer {
                        total = total.saturating_add(kv.keys().map(|a| a.nbytes()).unwrap_or(0));
                        total = total.saturating_add(kv.values().map(|a| a.nbytes()).unwrap_or(0));
                    }
                }
            }
            Self::Qwen4(_) => return self.estimated_bytes(),
            Self::Inkling(layers) => {
                for layer in layers.iter().flatten() {
                    total = total.saturating_add(layer.approx_bytes());
                }
            }
        }
        total
    }

    /// Resident token count (the dense KV offset) of the first KV layer, or 0.
    /// All KV layers advance in lockstep, so layer 0 is representative.
    #[must_use]
    pub fn resident_len(&self) -> i32 {
        match self {
            Self::KV(layers) => layers
                .iter()
                .flatten()
                .next()
                .map_or(0, cache::KeyValueCache::offset),
            Self::Hybrid(layers) => layers
                .iter()
                .flatten()
                .find_map(|l| match l {
                    LayerCache::KV(kv) => Some(cache::KeyValueCache::offset(kv)),
                    LayerCache::Arrays(_) => None,
                })
                .unwrap_or(0),
            Self::Qwen4(cache) => cache.offset(),
            Self::Inkling(layers) => layers
                .iter()
                .flatten()
                .next()
                .map_or(0, inkling2::InklingLayerCache::offset),
        }
    }

    /// Validate that every target-cache layer represents one exact absolute
    /// token boundary.
    ///
    /// Unlike [`Self::resident_len`], this checks every KV layer and every
    /// recurrent `ArraysCache` offset. Missing layers are rejected because a
    /// paired target/drafter snapshot must never publish partially-advanced
    /// target state.
    pub fn validate_absolute_boundary(&self, expected: i32) -> Result<(), Exception> {
        if expected < 0 {
            return Err(Exception::custom(format!(
                "cache absolute boundary must be non-negative, got {expected}"
            )));
        }
        match self {
            Self::KV(layers) => {
                if layers.is_empty() {
                    return Err(Exception::custom(
                        "cache has no KV layers to validate at an absolute boundary",
                    ));
                }
                for (index, layer) in layers.iter().enumerate() {
                    let Some(layer) = layer else {
                        return Err(Exception::custom(format!(
                            "cache missing layer {index} at absolute boundary {expected}"
                        )));
                    };
                    let actual = cache::KeyValueCache::offset(layer);
                    if actual != expected {
                        return Err(Exception::custom(format!(
                            "cache layer {index} KV offset {actual} does not match absolute boundary {expected}"
                        )));
                    }
                }
            }
            Self::Hybrid(layers) => {
                if layers.is_empty() {
                    return Err(Exception::custom(
                        "cache has no hybrid layers to validate at an absolute boundary",
                    ));
                }
                for (index, layer) in layers.iter().enumerate() {
                    let Some(layer) = layer else {
                        return Err(Exception::custom(format!(
                            "cache missing layer {index} at absolute boundary {expected}"
                        )));
                    };
                    let (kind, actual) = match layer {
                        LayerCache::KV(kv) => ("KV", cache::KeyValueCache::offset(kv)),
                        LayerCache::Arrays(arrays) => ("GDN", arrays.offset),
                    };
                    if actual != expected {
                        return Err(Exception::custom(format!(
                            "cache layer {index} {kind} offset {actual} does not match absolute boundary {expected}"
                        )));
                    }
                }
            }
            Self::Qwen4(cache) => {
                if cache.layer_count() == 0 || cache.offset() != expected {
                    return Err(Exception::custom(format!(
                        "Qwen4 cache offset {} does not match boundary {expected} for {} layers",
                        cache.offset(), cache.layer_count()
                    )));
                }
            }
            Self::Inkling(layers) => {
                for (index, layer) in layers.iter().enumerate() {
                    let Some(layer) = layer else {
                        return Err(Exception::custom(format!(
                            "cache missing layer {index} at absolute boundary {expected}"
                        )));
                    };
                    let actual = layer.offset();
                    if actual != expected {
                        return Err(Exception::custom(format!(
                            "cache layer {index} inkling offset {actual} does not match absolute boundary {expected}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Force-evaluate every array this cache holds. Required before the cache is
    /// shared across threads — e.g. stashed for a later turn that resumes on a
    /// different blocking-pool thread, or after a lazy `quantize_for_retention`.
    /// Sharing a pending lazy MLX graph across threads is a data race; evaluating
    /// first makes the handoff a read-only transfer of concrete buffers. No-op
    /// for an empty cache.
    pub fn eval(&self) -> Result<(), Exception> {
        let mut targets: Vec<&Array> = Vec::new();
        match self {
            Self::KV(layers) => {
                for layer in layers.iter().flatten() {
                    targets.extend(layer.eval_targets());
                }
            }
            Self::Hybrid(layers) => {
                for layer in layers.iter().flatten() {
                    match layer {
                        LayerCache::KV(kv) => targets.extend(kv.eval_targets()),
                        LayerCache::Arrays(a) => {
                            if let Some(ref cs) = a.conv_state {
                                targets.push(cs);
                            }
                            if let Some(ref ss) = a.ssm_state {
                                targets.push(ss);
                            }
                        }
                    }
                }
            }
            Self::Qwen4(cache) => targets.extend(cache.eval_targets()),
            Self::Inkling(layers) => {
                for layer in layers.iter().flatten() {
                    targets.extend(layer.eval_targets());
                }
            }
        }
        if targets.is_empty() {
            return Ok(());
        }
        crate::mlx_exec::eval(targets)
    }

    /// Prune the token span `[a, b)` from every dense KV layer, compacting
    /// survivors and renumbering positions (see
    /// [`cache::SteppingKeyValueCache::prune_span`]). Recurrent (SSM) layers are
    /// left untouched — like [`Self::trim_by`], their state can't be sliced by
    /// offset. Returns the first layer error, if any.
    pub fn prune_span(&mut self, a: i32, b: i32, rope: cache::RopeShift) -> Result<(), Exception> {
        match self {
            Self::KV(layers) => {
                for layer in layers.iter_mut().flatten() {
                    layer.prune_span(a, b, rope)?;
                }
            }
            Self::Hybrid(layers) => {
                for layer in layers.iter_mut().flatten() {
                    if let LayerCache::KV(kv) = layer {
                        kv.prune_span(a, b, rope)?;
                    }
                }
            }
            // The block/relative attention positions are derived from cache
            // offsets, so prefix pruning + renumbering needs dedicated
            // handling (stage 2 of inkling2 support).
            Self::Qwen4(_) => {
                return Err(Exception::custom(
                    "Qwen4 caches require an exact checkpoint",
                ));
            }
            Self::Inkling(_) => {
                return Err(Exception::custom(
                    "prune_span not yet supported for inkling2 caches",
                ));
            }
        }
        Ok(())
    }

    /// Compress every dense KV layer into `TurboQuant` storage for cheap
    /// between-turn retention (see
    /// [`cache::SteppingKeyValueCache::quantize_for_retention`]). Recurrent
    /// (SSM/`Arrays`) layers are left untouched — they have no dense KV to pack.
    ///
    /// `config` supplies the TurboQuant bit-widths/seed for layers that were
    /// created dense; layers already on a TurboQuant config reuse their own.
    /// Returns the number of layers actually compressed (0 when every layer was
    /// already TQ-active, empty, or otherwise left dense). Best-effort: a layer
    /// that cannot be packed (e.g. non-power-of-2 `head_dim`) stays dense and is
    /// simply not counted, so a continuation still works — just uncompressed.
    #[allow(clippy::doc_markdown)]
    pub fn quantize_for_retention(&mut self, config: KvCacheConfig) -> Result<usize, Exception> {
        let mut compressed = 0usize;
        match self {
            Self::KV(layers) => {
                for layer in layers.iter_mut().flatten() {
                    if layer.quantize_for_retention(config)? {
                        compressed += 1;
                    }
                }
            }
            Self::Hybrid(layers) => {
                for layer in layers.iter_mut().flatten() {
                    if let LayerCache::KV(kv) = layer {
                        if kv.quantize_for_retention(config)? {
                            compressed += 1;
                        }
                    }
                }
            }
            Self::Qwen4(_) => {
                return Err(Exception::custom(
                    "TurboQuant retention is unsupported for Qwen4",
                ));
            }
            Self::Inkling(_) => {
                return Err(Exception::custom(
                    "TurboQuant retention is not supported for inkling2 caches",
                ));
            }
        }
        Ok(compressed)
    }

    /// An **independent** deep copy for use as a speculative-decode checkpoint
    /// or cross-turn prefix snapshot. KV layers are deep-cloned because their
    /// in-place `slice_update` buffers must not be shared (see
    /// [`cache::SteppingKeyValueCache::deep_clone`]). Hybrid GDN/SSM (`Arrays`)
    /// state is deep-cloned too: MLX `Array::clone()` is a shared handle, and a
    /// boundary snapshot must remain independent of the suffix/decode forwards
    /// that continue mutating the live cache.
    #[must_use]
    #[allow(clippy::expect_used)]
    pub fn deep_clone(&self) -> Self {
        self.try_deep_clone()
            .expect("device copy failed for cache checkpoint")
    }

    /// Fallible independent device-side copy for retained/prefix snapshots.
    pub fn try_deep_clone(&self) -> Result<Self, Exception> {
        match self {
            Self::KV(layers) => Ok(Self::KV(
                layers
                    .iter()
                    .map(|layer| {
                        layer
                            .as_ref()
                            .map(cache::SteppingKeyValueCache::try_deep_clone)
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, Exception>>()?,
            )),
            Self::Hybrid(layers) => Ok(Self::Hybrid(
                layers
                    .iter()
                    .map(|layer| {
                        layer
                            .as_ref()
                            .map(|cache| match cache {
                                LayerCache::KV(kv) => kv.try_deep_clone().map(LayerCache::KV),
                                LayerCache::Arrays(arrays) => {
                                    arrays.try_deep_clone().map(LayerCache::Arrays)
                                }
                            })
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, Exception>>()?,
            )),
            // All Qwen4 state updates replace immutable arrays; snapshot handles stay independent.
            Self::Qwen4(cache) => Ok(Self::Qwen4(cache.clone())),
            Self::Inkling(layers) => Ok(Self::Inkling(
                layers
                    .iter()
                    .map(|layer| {
                        layer
                            .as_ref()
                            .map(inkling2::InklingLayerCache::try_deep_clone)
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, Exception>>()?,
            )),
        }
    }

    /// Estimated device bytes retained by all cache arrays.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::KV(layers) => layers.iter().flatten().fold(0usize, |total, cache| {
                total.saturating_add(cache.estimated_bytes())
            }),
            Self::Hybrid(layers) => layers.iter().flatten().fold(0usize, |total, cache| {
                total.saturating_add(match cache {
                    LayerCache::KV(kv) => kv.estimated_bytes(),
                    LayerCache::Arrays(arrays) => arrays.estimated_bytes(),
                })
            }),
            Self::Qwen4(cache) => cache
                .eval_targets()
                .iter()
                .fold(0usize, |n, a| n.saturating_add(a.nbytes())),
            Self::Inkling(layers) => layers.iter().flatten().fold(0usize, |total, cache| {
                total.saturating_add(cache.approx_bytes())
            }),
        }
    }

    /// Borrow the inner hybrid (KV+SSM) cache slice; errors on a KV-only cache.
    pub fn as_hybrid(&self) -> Result<&[Option<LayerCache>], Exception> {
        match self {
            Self::Hybrid(c) => Ok(c),
            Self::KV(_) => Err(Exception::custom("expected Hybrid cache, got KV")),
            Self::Qwen4(_) => Err(Exception::custom("expected Hybrid cache, got Qwen4")),
            Self::Inkling(_) => Err(Exception::custom("expected Hybrid cache, got Inkling")),
        }
    }

    /// Mutably borrow the inner hybrid cache vec; errors on a KV-only cache.
    pub fn as_hybrid_mut(&mut self) -> Result<&mut Vec<Option<LayerCache>>, Exception> {
        match self {
            Self::Hybrid(c) => Ok(c),
            Self::KV(_) => Err(Exception::custom("expected Hybrid cache, got KV")),
            Self::Qwen4(_) => Err(Exception::custom("expected Hybrid cache, got Qwen4")),
            Self::Inkling(_) => Err(Exception::custom("expected Hybrid cache, got Inkling")),
        }
    }
}

impl qwen3_next::ArraysCache {
    /// Independent copy of recurrent Hybrid state for cross-turn cache storage.
    /// Device-side copy — see [`cache::try_eval_deep_clone`].
    #[must_use]
    #[allow(clippy::expect_used)]
    pub fn deep_clone(&self) -> Self {
        self.try_deep_clone()
            .expect("device copy failed for recurrent cache checkpoint")
    }

    pub fn try_deep_clone(&self) -> Result<Self, Exception> {
        Ok(Self {
            conv_state: self
                .conv_state
                .as_ref()
                .map(cache::try_eval_deep_clone)
                .transpose()?,
            ssm_state: self
                .ssm_state
                .as_ref()
                .map(cache::try_eval_deep_clone)
                .transpose()?,
            conv_pos: self.conv_pos,
            offset: self.offset,
        })
    }

    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        self.conv_state
            .as_ref()
            .map_or(0, mlx_rs::Array::nbytes)
            .saturating_add(self.ssm_state.as_ref().map_or(0, mlx_rs::Array::nbytes))
    }
}

/// Independent deep copy of an MTP head cache (`Vec<SteppingKeyValueCache>`).
///
/// For use as a speculative-decode checkpoint. See
/// [`cache::SteppingKeyValueCache::deep_clone`] for why a shallow clone is
/// unsafe (buffer donation double-free).
#[must_use]
pub fn deep_clone_mtp_cache(c: &MtpCache) -> MtpCache {
    c.iter()
        .map(cache::SteppingKeyValueCache::deep_clone)
        .collect()
}

/// Unified model wrapper dispatching to the correct architecture.
// One `AnyModel` exists per loaded model (held by the engine for the process
// lifetime), never stored in bulk, so the size spread between variants costs a
// few hundred bytes once. Boxing a dispatch variant would add an indirection on
// the forward path for no practical benefit.
#[allow(clippy::large_enum_variant)]
pub enum AnyModel {
    /// Standard transformer architectures: Llama, Mistral, Qwen2/2.5, Qwen3.
    Transformer(Model),
    /// Qwen3-Next hybrid SSM/attention architecture with mixture-of-experts.
    Qwen3Next(Qwen3NextCausalLM),
    /// Qwen3-MoE sparse Mixture-of-Experts architecture.
    Qwen3Moe(qwen3_moe::Qwen3MoeCausalLM),
    /// Gemma 2 architecture with soft-capping and alternating sliding window.
    Gemma2(gemma2::Gemma2CausalLM),
    /// Gemma 3 (text) architecture with QK-norm, dual `RoPE`, and sliding window masking.
    Gemma3(gemma3::Gemma3CausalLM),
    /// Gemma 4 (text) architecture with cross-layer KV sharing, partial rotary, optional `MoE`.
    Gemma4(gemma4::Gemma4CausalLM),
    /// Phi-3 architecture with combined QKV and gate-up projections.
    Phi3(phi3::Phi3CausalLM),
    /// Starcoder2 architecture with `LayerNorm` and sliding window.
    Starcoder2(starcoder2::Starcoder2CausalLM),
    /// LLaVA-Qwen2 vision-language model (nanoLLaVA architecture).
    LlavaQwen2(llava_qwen2::LlavaQwen2Model),
    /// Qwen-VL vision-language model (Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL) on a
    /// `Qwen3Next` text backbone with dynamic-resolution vision.
    QwenVl(qwen_vl::QwenVlModel),
    /// DeepSeek-V2 with Multi-head Latent Attention and sparse `MoE`.
    DeepSeekV2(deepseek_v2::DeepSeekV2CausalLM),
    /// Bonsai-Q1: packed 1.25-bpw Qwen3-shaped target (1.7B / 8B).
    BonsaiQ1(bonsai_q1::BonsaiQ1Gpu),
    /// `LiquidAI` LFM2-MoE: short-conv/attention hybrid with sparse experts.
    Lfm2Moe(lfm2_moe::Lfm2MoeCausalLM),
    /// `LiquidAI` LFM3: dense short-conv/local/global-attention hybrid.
    Lfm3(lfm3::Lfm3CausalLM),
    /// Qwen4 four-stream MoE text backbone.
    Qwen4(qwen4::Qwen4Model),
    /// Thinking Machines Inkling 2: looped block-attention-residual MoE
    /// decoder with relative (no-RoPE) attention and short convolutions.
    Inkling2(inkling2::Inkling2CausalLM),
}

fn checked_head_dim(hidden_size: i32, num_attention_heads: i32) -> Result<i32, Exception> {
    if num_attention_heads <= 0 {
        return Err(Exception::custom("num_attention_heads must be positive"));
    }
    if hidden_size % num_attention_heads != 0 {
        return Err(Exception::custom(format!(
            "hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})",
        )));
    }
    Ok(hidden_size / num_attention_heads)
}

fn make_kv_cache(num_hidden_layers: i32) -> AnyCache {
    let Ok(n_layers) = usize::try_from(num_hidden_layers) else {
        tracing::warn!(
            num_hidden_layers,
            "negative num_hidden_layers; returning empty KV cache"
        );
        return AnyCache::KV(vec![]);
    };
    AnyCache::KV(
        (0..n_layers)
            .map(|_| Some(cache::SteppingKeyValueCache::new()))
            .collect(),
    )
}

fn make_turboquant_kv_cache(
    num_hidden_layers: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    kv_cache_config: KvCacheConfig,
) -> Result<AnyCache, Exception> {
    let Ok(n_layers) = usize::try_from(num_hidden_layers) else {
        tracing::warn!(
            num_hidden_layers,
            "negative num_hidden_layers; returning empty KV cache"
        );
        return Ok(AnyCache::KV(vec![]));
    };
    let dense_tail = usize::from(kv_cache_config.adaptive_dense_layers);
    if dense_tail > 0 {
        tracing::info!(
            n_layers,
            dense_tail,
            "Layer-adaptive TQ: last {dense_tail} layers will use dense KV cache"
        );
    }
    let mut caches = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        if dense_tail > 0 && i >= n_layers.saturating_sub(dense_tail) {
            caches.push(Some(cache::SteppingKeyValueCache::new()));
        } else {
            caches.push(Some(cache::SteppingKeyValueCache::new_turbo(
                kv_cache_config,
                num_key_value_heads,
                head_dim,
            )?));
        }
    }
    Ok(AnyCache::KV(caches))
}

/// Output of [`AnyModel::forward_with_taps_tape`]: logits, tap hiddens, per-layer GDN tape.
pub type TapsTapeOutput = (Array, Vec<Array>, Vec<Option<qwen3_next::GdnLayerTape>>);

impl AnyModel {
    pub fn forward(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
    ) -> Result<Array, Exception> {
        match (self, cache) {
            (Self::Transformer(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::Qwen3Moe(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::Gemma2(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::Gemma3(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::Gemma4(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::Phi3(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::Starcoder2(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::LlavaQwen2(m), AnyCache::KV(c)) => m.forward_text(inputs, mask, c),
            (Self::QwenVl(m), AnyCache::Hybrid(c)) => m.forward_text(inputs, mask, c),
            (Self::DeepSeekV2(m), AnyCache::KV(c)) => m.forward(inputs, mask, c),
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => m.forward(inputs, mask, c),
            (Self::Lfm2Moe(m), AnyCache::Hybrid(c)) => m.forward(inputs, mask, c),
            (Self::Lfm3(m), AnyCache::Hybrid(c)) => m.forward(inputs, mask, c),
            (Self::Qwen4(m), AnyCache::Qwen4(c)) => {
                if mask.is_some() {
                    return Err(Exception::custom(
                        "Qwen4 supports unpadded causal input only",
                    ));
                }
                m.forward(inputs, c)
            }
            (Self::Inkling2(m), AnyCache::Inkling(c)) => m.forward(inputs, mask, c),
            // BonsaiQ1 builds its causal mask internally; any externally-provided
            // mask is ignored (causal-only semantics).
            (Self::BonsaiQ1(m), AnyCache::KV(c)) => {
                if mask.is_some() && !BONSAI_IGNORED_MASK_WARNED.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        "BonsaiQ1 ignores externally provided masks and builds its own causal mask"
                    );
                }
                m.forward(inputs, c)
            }
            _ => Err(Exception::custom("Model/cache type mismatch")),
        }
    }

    /// Forward pass returning hidden states before the LM head.
    pub fn forward_hidden(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
    ) -> Result<Array, Exception> {
        match (self, cache) {
            (Self::Transformer(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Qwen3Moe(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Gemma2(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Gemma3(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Gemma4(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Phi3(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Starcoder2(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::LlavaQwen2(m), AnyCache::KV(c)) => m.forward_text_hidden(inputs, mask, c),
            (Self::QwenVl(m), AnyCache::Hybrid(c)) => m.forward_text_hidden(inputs, mask, c),
            (Self::DeepSeekV2(m), AnyCache::KV(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Lfm2Moe(m), AnyCache::Hybrid(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Lfm3(m), AnyCache::Hybrid(c)) => m.forward_hidden(inputs, mask, c),
            (Self::Qwen4(m), AnyCache::Qwen4(c)) => {
                if mask.is_some() {
                    return Err(Exception::custom(
                        "Qwen4 supports unpadded causal input only",
                    ));
                }
                m.forward_hidden(inputs, c)
            }
            (Self::Inkling2(m), AnyCache::Inkling(c)) => m.forward_hidden(inputs, mask, c),
            (Self::BonsaiQ1(m), AnyCache::KV(c)) => bonsai_q1::forward_trunk_free(m, c, inputs),
            _ => Err(Exception::custom("Model/cache type mismatch")),
        }
    }

    /// Forward pass producing logits for **only the last token**.
    ///
    /// During prefill we only need the last token's logits for sampling.
    /// Computing the full `[B, L, vocab]` LM head is wasteful for large vocab.
    /// This method computes hidden states for all tokens (needed for KV cache),
    /// then applies the LM head only to the last token.
    pub fn forward_last_token(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
    ) -> Result<Array, Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => m.forward_last_token(inputs, mask, c),
            // Fallback: compute full forward then slice for other architectures
            (m, c) => {
                let logits = m.forward(inputs, mask, c)?;
                if logits.ndim() == 3 {
                    Ok(logits.index((.., -1.., ..)))
                } else {
                    Ok(logits)
                }
            }
        }
    }

    /// Forward pass producing logits for every input position.
    ///
    /// Speculative verifiers use this for a candidate window where each
    /// position's logits predict the following token.
    pub fn forward_all_logits(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
    ) -> Result<Array, Exception> {
        match (self, cache) {
            (Self::Transformer(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Qwen3Moe(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Gemma2(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Gemma3(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Gemma4(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Phi3(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Starcoder2(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::LlavaQwen2(m), AnyCache::KV(c)) => m.forward_text_all_logits(inputs, mask, c),
            (Self::QwenVl(m), AnyCache::Hybrid(c)) => m.forward_text_all_logits(inputs, mask, c),
            (Self::DeepSeekV2(m), AnyCache::KV(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Lfm2Moe(m), AnyCache::Hybrid(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Lfm3(m), AnyCache::Hybrid(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Qwen4(_), AnyCache::Qwen4(_)) => Err(Exception::custom(
                "Qwen4 speculative verification is unsupported",
            )),
            (Self::Inkling2(m), AnyCache::Inkling(c)) => m.forward_all_logits(inputs, mask, c),
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => {
                let (_, logits) = m.forward_with_hidden(inputs, mask, c)?;
                Ok(logits)
            }
            (Self::BonsaiQ1(_), AnyCache::KV(_)) => Err(Exception::custom(
                "forward_all_logits not supported for BonsaiQ1",
            )),
            _ => Err(Exception::custom("Model/cache type mismatch")),
        }
    }

    /// Chunked prefill: process the prompt in `chunk_size`-token segments.
    ///
    /// Produces identical logits to `forward()` but evaluates the compute graph
    /// between chunks, bounding peak memory for long sequences. Only the last
    /// position's logits are returned (same shape as `forward` during generation).
    #[allow(non_snake_case)]
    pub fn forward_chunked(
        &mut self,
        inputs: &Array,
        cache: &mut AnyCache,
        chunk_size: i32,
    ) -> Result<Array, Exception> {
        let T = *inputs
            .shape()
            .get(1)
            .ok_or_else(|| Exception::custom("Input must have >= 2 dims"))?;

        if chunk_size <= 0 {
            return Err(Exception::custom(format!(
                "forward_chunked: chunk_size must be > 0, got {chunk_size}"
            )));
        }

        if chunk_size >= T {
            return self.forward_last_token(inputs, None, cache);
        }

        // For Qwen3Next, delegate to the model's own chunked prefill which
        // also handles SSM/conv state eval.
        if let (Self::Qwen3Next(m), AnyCache::Hybrid(c)) = (&mut *self, &mut *cache) {
            return m.forward_chunked(inputs, None, c, chunk_size);
        }

        // Generic path for all KV-only models.
        let mut offset = 0i32;
        while offset + chunk_size < T {
            let chunk = inputs.index((.., offset..offset + chunk_size));
            let h = self.forward_hidden(&chunk, None, cache)?;
            // Eval hidden output + all cache states between chunks.
            // Without eval, MLX's lazy graph accumulates and OOMs on long sequences.
            let mut targets: Vec<&Array> = vec![&h];
            targets.extend(cache.eval_targets());
            eval(targets)?;
            offset += chunk_size;
            progress::report_prefill_progress(offset, T)
                .map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
        }

        // Last chunk: forward + LM head projection on last position only.
        let last_chunk = inputs.index((.., offset..));
        let logits = self.forward_last_token(&last_chunk, None, cache)?;
        // The loop only reports up to the final chunk boundary; emit the
        // terminal 100% mark once the last chunk is processed so clients don't
        // stall just short of `total`.
        progress::report_prefill_progress(T, T)
            .map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
        Ok(logits)
    }

    /// Batched decode forward pass for N requests each with 1 token.
    ///
    /// Supported for the `Transformer` variant (Llama/Qwen/Mistral), `LLaVA`
    /// (delegates to its inner Qwen2 transformer), and `Qwen3Next`/`QwenVl`
    /// (hybrid SSM/attention batched decode over `AnyCache::Hybrid`).
    pub fn forward_batched(
        &mut self,
        inputs: &Array,
        caches: &mut [&mut AnyCache],
    ) -> Result<Array, Exception> {
        match self {
            Self::Transformer(m) => {
                let mut kv_refs: Vec<&mut Vec<Option<cache::SteppingKeyValueCache>>> =
                    Vec::with_capacity(caches.len());
                for cache in caches.iter_mut() {
                    let AnyCache::KV(kv) = cache else {
                        return Err(Exception::custom(
                            "Batched forward requires KV cache for Transformer models",
                        ));
                    };
                    kv_refs.push(kv);
                }
                m.forward_batched(inputs, &mut kv_refs)
            }
            Self::LlavaQwen2(m) => {
                let mut kv_refs: Vec<&mut Vec<Option<cache::SteppingKeyValueCache>>> =
                    Vec::with_capacity(caches.len());
                for cache in caches.iter_mut() {
                    let AnyCache::KV(kv) = cache else {
                        return Err(Exception::custom(
                            "Batched forward requires KV cache for LlavaQwen2 models",
                        ));
                    };
                    kv_refs.push(kv);
                }
                m.forward_text_batched(inputs, &mut kv_refs)
            }
            Self::Qwen3Next(m) => {
                let mut hybrid_refs: Vec<&mut Vec<Option<LayerCache>>> =
                    Vec::with_capacity(caches.len());
                for cache in caches.iter_mut() {
                    let AnyCache::Hybrid(hybrid) = cache else {
                        return Err(Exception::custom(
                            "Batched forward requires Hybrid cache for Qwen3Next models",
                        ));
                    };
                    hybrid_refs.push(hybrid);
                }
                m.forward_batched(inputs, &mut hybrid_refs)
            }
            Self::QwenVl(m) => {
                let mut hybrid_refs: Vec<&mut Vec<Option<LayerCache>>> =
                    Vec::with_capacity(caches.len());
                for cache in caches.iter_mut() {
                    let AnyCache::Hybrid(hybrid) = cache else {
                        return Err(Exception::custom(
                            "Batched forward requires Hybrid cache for QwenVl models",
                        ));
                    };
                    hybrid_refs.push(hybrid);
                }
                m.forward_text_batched(inputs, &mut hybrid_refs)
            }
            Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => Err(Exception::custom(
                "Batched forward only supported for Transformer, LlavaQwen2, and Qwen3Next models",
            )),
        }
    }

    /// Whether this model supports batched decode.
    pub fn supports_batched_decode(&self) -> bool {
        matches!(self, Self::Transformer(m) if m.supports_batched_decode())
            || matches!(self, Self::LlavaQwen2(_) | Self::QwenVl(_))
    }

    /// Clover block-diffusion settings when the checkpoint supports block
    /// preview ([`Self::forward_preview_block`]); `None` otherwise.
    pub const fn clover_args(&self) -> Option<&qwen3_next::CloverArgs> {
        if let Self::Qwen3Next(m) = self {
            m.args.clover.as_ref()
        } else {
            None
        }
    }

    /// Whether [`Self::forward_preview_block`] is available (Clover checkpoints).
    pub const fn supports_block_preview(&self) -> bool {
        self.clover_args().is_some()
    }

    /// Clover block preview: logits `[1, S, V]` for every position of
    /// `inputs` `[1, S]` against the committed `cache`, which is only read.
    pub fn forward_preview_block(
        &mut self,
        inputs: &Array,
        cache: &AnyCache,
    ) -> Result<Array, Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => m.forward_preview_block(inputs, c),
            _ => Err(Exception::custom(
                "block preview requires a Clover checkpoint (Qwen3Next + Hybrid cache)",
            )),
        }
    }

    /// Whether this model has a loaded MTP head for speculative decode.
    pub const fn has_mtp(&self) -> bool {
        matches!(self, Self::Qwen3Next(m) if m.has_mtp())
    }

    /// Create a fresh MTP KV cache, or `None` if no MTP head.
    pub fn make_mtp_cache(&self) -> Option<MtpCache> {
        match self {
            Self::Qwen3Next(m) => m.make_mtp_cache(),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => None,
        }
    }

    /// Whether the target is the 1-bit Bonsai variant (affine quantization at
    /// 1 bit). This enables the validated Bonsai row4/dSpark defaults while
    /// leaving unrelated models on their generic policy.
    pub fn is_target_1bit(&self) -> bool {
        match self {
            Self::Qwen3Next(m) => m.args.default_quant_spec().bits == 1,
            _ => false,
        }
    }

    /// Whether the target is the 2-bit Bonsai variant (affine quantization at
    /// 2 bits). The 2-bit target defaults to the validated exact dSpark block
    /// verifier plus row2/head verifier kernels; AR decode still uses MLX stock.
    pub fn is_target_2bit(&self) -> bool {
        match self {
            Self::Qwen3Next(m) => m.args.default_quant_spec().bits == 2,
            _ => false,
        }
    }

    /// Run the MTP head to produce draft logits for position t+2.
    ///
    /// Returns draft logits `[B, 1, vocab]`, or an error if no MTP head.
    pub fn mtp_draft(
        &mut self,
        hidden: &Array,
        next_token_id: u32,
        mtp_cache: &mut MtpCache,
    ) -> Result<Array, Exception> {
        match self {
            Self::Qwen3Next(m) => m.mtp_draft(hidden, next_token_id, mtp_cache),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => Err(Exception::custom("MTP not supported for this model")),
        }
    }

    /// Run the MTP head and return both speculative hidden state and logits.
    pub fn mtp_draft_with_hidden(
        &mut self,
        hidden: &Array,
        next_token_id: u32,
        mtp_cache: &mut MtpCache,
    ) -> Result<(Array, Array), Exception> {
        match self {
            Self::Qwen3Next(m) => m.mtp_draft_with_hidden(hidden, next_token_id, mtp_cache),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => Err(Exception::custom("MTP not supported for this model")),
        }
    }

    /// Advance the MTP head/cache for an accepted token without projecting logits.
    pub fn mtp_advance(
        &mut self,
        hidden: &Array,
        next_token_id: u32,
        mtp_cache: &mut MtpCache,
    ) -> Result<(), Exception> {
        match self {
            Self::Qwen3Next(m) => m.mtp_advance(hidden, next_token_id, mtp_cache),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => Err(Exception::custom("MTP not supported for this model")),
        }
    }

    /// Advance the MTP head/cache for accepted tokens without projecting logits.
    pub fn mtp_advance_many(
        &mut self,
        hidden: &Array,
        next_token_ids: &[u32],
        mtp_cache: &mut MtpCache,
    ) -> Result<(), Exception> {
        match self {
            Self::Qwen3Next(m) => m.mtp_advance_many(hidden, next_token_ids, mtp_cache),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => Err(Exception::custom("MTP not supported for this model")),
        }
    }

    /// Forward pass returning both hidden states and logits for all positions.
    ///
    /// Used by MTP speculative decode for the verify pass.
    pub fn forward_with_hidden(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
    ) -> Result<(Array, Array), Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => m.forward_with_hidden(inputs, mask, c),
            _ => Err(Exception::custom(
                "forward_with_hidden only supported for Qwen3Next",
            )),
        }
    }

    /// Prefill-only hidden capture with last-token vocabulary projection.
    /// MTP verification still uses [`Self::forward_with_hidden`] because it
    /// requires logits for every candidate position.
    pub fn forward_with_hidden_last_token_logits(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
    ) -> Result<(Array, Array), Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => {
                m.forward_with_hidden_last_token_logits(inputs, mask, c)
            }
            _ => Err(Exception::custom(
                "forward_with_hidden_last_token_logits only supported for Qwen3Next",
            )),
        }
    }

    /// The model's hidden dimension.
    pub fn hidden_size(&self) -> i32 {
        match self {
            Self::Transformer(m) => m.args.hidden_size,
            Self::Qwen3Moe(m) => m.args.hidden_size,
            Self::Qwen3Next(m) => m.args.hidden_size,
            Self::Gemma2(m) => m.args.hidden_size,
            Self::Gemma3(m) => m.args.hidden_size,
            Self::Gemma4(m) => m.args.hidden_size,
            Self::Phi3(m) => m.args.hidden_size,
            Self::Starcoder2(m) => m.args.hidden_size,
            Self::LlavaQwen2(m) => m.hidden_size(),
            Self::QwenVl(m) => m.hidden_size(),
            Self::DeepSeekV2(m) => m.args.hidden_size,
            Self::BonsaiQ1(m) => i32::try_from(m.config.hidden).unwrap_or(i32::MAX),
            Self::Lfm2Moe(m) => m.args.hidden_size,
            Self::Inkling2(m) => m.args.text_config.hidden_size,
            Self::Qwen4(m) => m.config.hidden_size,
            Self::Lfm3(m) => m.args.hidden_size,
        }
    }

    pub fn kv_cache_geometry(&self) -> Result<(i32, i32), Exception> {
        match self {
            Self::Transformer(m) => Ok((
                m.args.num_key_value_heads,
                m.args
                    .checked_head_dim()
                    .map_err(|err| Exception::custom(err.to_string()))?,
            )),
            Self::Qwen3Moe(m) => Ok((
                m.args.num_key_value_heads,
                m.args
                    .head_dim
                    .unwrap_or_else(|| m.args.hidden_size / m.args.num_attention_heads),
            )),
            Self::Qwen3Next(m) => Ok((m.args.num_key_value_heads, m.args.head_dim)),
            Self::Gemma2(m) => Ok((m.args.num_key_value_heads, m.args.head_dim)),
            Self::Gemma3(m) => Ok((m.args.num_key_value_heads, m.args.head_dim)),
            // Gemma 4 has heterogeneous head_dim (global vs sliding layers).
            // We return the sliding/local geometry as the representative value.
            Self::Gemma4(m) => Ok((m.args.num_key_value_heads, m.args.head_dim)),
            Self::Phi3(m) => Ok((
                m.args.num_key_value_heads,
                checked_head_dim(m.args.hidden_size, m.args.num_attention_heads)?,
            )),
            Self::Starcoder2(m) => Ok((
                m.args.num_key_value_heads,
                checked_head_dim(m.args.hidden_size, m.args.num_attention_heads)?,
            )),
            Self::LlavaQwen2(m) => Ok((
                m.num_key_value_heads(),
                m.head_dim()
                    .map_err(|err| Exception::custom(err.to_string()))?,
            )),
            Self::QwenVl(m) => Ok((m.num_key_value_heads(), m.head_dim())),
            Self::DeepSeekV2(m) => Ok((
                m.args.num_key_value_heads,
                m.args.qk_nope_head_dim + m.args.qk_rope_head_dim,
            )),
            Self::Lfm2Moe(m) => Ok((m.args.num_key_value_heads, m.args.head_dim())),
            // Sliding and global layers share 8 KV heads × 128 here; the
            // full-attention dims are the canonical answer for cache sizing.
            Self::Inkling2(m) => Ok((
                m.args.text_config.num_key_value_heads,
                m.args.text_config.head_dim,
            )),
            Self::Qwen4(m) => Ok((m.config.num_key_value_heads, m.config.head_dim)),
            Self::Lfm3(m) => Ok((m.args.num_key_value_heads, m.args.head_dim())),
            Self::BonsaiQ1(m) => Ok((
                i32::try_from(m.config.kv_heads).map_err(|e| Exception::custom(e.to_string()))?,
                i32::try_from(m.config.head_dim).map_err(|e| Exception::custom(e.to_string()))?,
            )),
        }
    }

    pub fn make_cache(&self) -> Result<AnyCache, Exception> {
        // Default to dense KV storage when no explicit config is provided.
        self.make_cache_with_config(KvCacheConfig::default())
    }

    #[allow(clippy::too_many_lines)]
    pub fn make_cache_with_config(
        &self,
        kv_cache_config: KvCacheConfig,
    ) -> Result<AnyCache, Exception> {
        match self {
            Self::Transformer(m) => {
                let num_cache_layers = m
                    .num_cache_layers()
                    .map_err(|err| Exception::custom(err.to_string()))?;
                if kv_cache_config.is_turboquant() {
                    make_turboquant_kv_cache(
                        num_cache_layers,
                        m.args.num_key_value_heads,
                        m.args
                            .checked_head_dim()
                            .map_err(|err| Exception::custom(err.to_string()))?,
                        kv_cache_config,
                    )
                } else {
                    Ok(make_kv_cache(num_cache_layers))
                }
            }
            Self::Qwen3Moe(m) => {
                let head_dim = match m.args.head_dim {
                    Some(head_dim) => head_dim,
                    None => checked_head_dim(m.args.hidden_size, m.args.num_attention_heads)?,
                };
                if kv_cache_config.is_turboquant() {
                    make_turboquant_kv_cache(
                        m.args.num_hidden_layers,
                        m.args.num_key_value_heads,
                        head_dim,
                        kv_cache_config,
                    )
                } else {
                    Ok(make_kv_cache(m.args.num_hidden_layers))
                }
            }
            Self::Gemma2(m) => {
                if kv_cache_config.is_turboquant() {
                    make_turboquant_kv_cache(
                        m.args.num_hidden_layers,
                        m.args.num_key_value_heads,
                        m.args.head_dim,
                        kv_cache_config,
                    )
                } else {
                    Ok(make_kv_cache(m.args.num_hidden_layers))
                }
            }
            Self::Gemma3(m) => {
                if kv_cache_config.is_turboquant() {
                    make_turboquant_kv_cache(
                        m.args.num_hidden_layers,
                        m.args.num_key_value_heads,
                        m.args.head_dim,
                        kv_cache_config,
                    )
                } else {
                    Ok(make_kv_cache(m.args.num_hidden_layers))
                }
            }
            Self::Phi3(m) => {
                if kv_cache_config.is_turboquant() {
                    make_turboquant_kv_cache(
                        m.args.num_hidden_layers,
                        m.args.num_key_value_heads,
                        checked_head_dim(m.args.hidden_size, m.args.num_attention_heads)?,
                        kv_cache_config,
                    )
                } else {
                    Ok(make_kv_cache(m.args.num_hidden_layers))
                }
            }
            Self::Starcoder2(m) => {
                if kv_cache_config.is_turboquant() {
                    make_turboquant_kv_cache(
                        m.args.num_hidden_layers,
                        m.args.num_key_value_heads,
                        checked_head_dim(m.args.hidden_size, m.args.num_attention_heads)?,
                        kv_cache_config,
                    )
                } else {
                    Ok(make_kv_cache(m.args.num_hidden_layers))
                }
            }
            Self::Gemma4(m) => {
                if kv_cache_config.is_turboquant() {
                    return Err(Exception::custom(
                        "TurboQuant is not supported for Gemma4 models",
                    ));
                }
                Ok(make_kv_cache(m.args.num_hidden_layers))
            }
            Self::LlavaQwen2(m) => {
                if kv_cache_config.is_turboquant() {
                    return Err(Exception::custom(
                        "TurboQuant is not yet supported for LlavaQwen2 models",
                    ));
                }
                Ok(make_kv_cache(m.num_hidden_layers()))
            }
            Self::QwenVl(m) => {
                if kv_cache_config.is_turboquant() {
                    Ok(AnyCache::Hybrid(m.make_lm_cache_turbo(kv_cache_config)?))
                } else {
                    Ok(AnyCache::Hybrid(m.make_lm_cache()))
                }
            }
            Self::DeepSeekV2(m) => {
                if kv_cache_config.is_turboquant() {
                    return Err(Exception::custom(
                        "TurboQuant is only supported for standard KV transformer models",
                    ));
                }
                Ok(AnyCache::KV(m.make_cache_with_config(kv_cache_config)?))
            }
            Self::Qwen3Next(m) => {
                if kv_cache_config.is_turboquant() {
                    Ok(AnyCache::Hybrid(m.make_cache_turbo(kv_cache_config)?))
                } else {
                    Ok(AnyCache::Hybrid(m.make_cache()))
                }
            }
            Self::Qwen4(m) => {
                if kv_cache_config.is_turboquant() {
                    return Err(Exception::custom(
                        "TurboQuant KV storage is unsupported for Qwen4",
                    ));
                }
                Ok(AnyCache::Qwen4(m.make_cache()))
            }
            Self::Inkling2(m) => {
                Ok(AnyCache::Inkling(m.make_cache()))
            }
            Self::Lfm2Moe(m) => {
                if kv_cache_config.is_turboquant() {
                    return Err(Exception::custom(
                        "TurboQuant is not yet supported for lfm2_moe models",
                    ));
                }
                Ok(AnyCache::Hybrid(m.make_cache()))
            }
            Self::Lfm3(m) => {
                if kv_cache_config.is_turboquant() {
                    return Err(Exception::custom(
                        "TurboQuant is not supported for lfm3 models",
                    ));
                }
                Ok(AnyCache::Hybrid(m.make_cache()))
            }
            Self::BonsaiQ1(m) => {
                if kv_cache_config.is_turboquant() {
                    return Err(Exception::custom(
                        "TurboQuant is not supported for BonsaiQ1 (1-bit packed engine)",
                    ));
                }
                let layers =
                    i32::try_from(m.config.layers).map_err(|e| Exception::custom(e.to_string()))?;
                Ok(make_kv_cache(layers))
            }
        }
    }

    /// Whether this model is a vision-language model that supports image input.
    pub fn is_vlm(&self) -> bool {
        self.as_vision().is_some()
    }

    /// Capability metadata if this model supports vision.
    pub fn vision_capabilities(&self) -> Option<VisionCapabilities> {
        self.as_vision().map(VisionModel::vision_capabilities)
    }

    /// The vision implementation for this model, if it has one.
    pub fn as_vision(&self) -> Option<&dyn VisionModel> {
        match self {
            // LLaVA/Qwen-VL report vision only when their tower was actually
            // loaded (`disable_vision` leaves a text-only model).
            Self::LlavaQwen2(m) => m.has_vision().then_some(m),
            Self::QwenVl(m) => m.has_vision().then_some(m),
            Self::Inkling2(m) => m.has_vision_tower().then_some(m),
            // Gemma 3/4 are vision-capable only when a vision tower was loaded
            // (multimodal checkpoints); text-only variants report `None`.
            Self::Gemma3(m) => m.has_vision_tower().then_some(m),
            Self::Gemma4(m) => m.has_vision_tower().then_some(m),
            Self::Transformer(_)
            | Self::Qwen3Next(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => None,
        }
    }

    /// The mutable vision implementation for this model, if it has one.
    pub fn as_vision_mut(&mut self) -> Option<&mut dyn VisionModel> {
        match self {
            Self::LlavaQwen2(m) => m.has_vision().then_some(m),
            Self::QwenVl(m) => m.has_vision().then_some(m),
            Self::Inkling2(m) => m.has_vision_tower().then_some(m),
            // Gemma 3/4 are vision-capable only when a vision tower was loaded.
            Self::Gemma3(m) => m.has_vision_tower().then_some(m),
            Self::Gemma4(m) => m.has_vision_tower().then_some(m),
            Self::Transformer(_)
            | Self::Qwen3Next(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => None,
        }
    }

    /// Forward pass for multimodal input (text + image).
    ///
    /// `input_ids` should contain `IMAGE_TOKEN_INDEX` (-200 as i32) at positions
    /// where image features should be inserted.
    pub fn forward_multimodal(
        &mut self,
        input_ids: &Array,
        batch: &ImageBatch,
        cache: &mut AnyCache,
    ) -> Result<Array, Exception> {
        self.as_vision_mut().map_or_else(
            || {
                Err(Exception::custom(
                    "Model does not support multimodal forward",
                ))
            },
            |v| v.forward_multimodal(input_ids, batch, cache),
        )
    }

    /// `DFlash`: forward returning logits + hidden states at `tap_layers` (drafter input).
    pub fn forward_with_taps(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
        tap_layers: &[usize],
    ) -> Result<(Array, Vec<Array>), Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => {
                m.forward_with_taps(inputs, mask, c, tap_layers)
            }
            (Self::Inkling2(m), AnyCache::Inkling(c)) => {
                m.forward_with_taps(inputs, mask, c, tap_layers)
            }
            _ => Err(Exception::custom(
                "forward_with_taps requires Qwen3Next + Hybrid or Inkling2 + Inkling cache",
            )),
        }
    }

    /// Run a Qwen3Next backbone with tap capture but without the vocabulary
    /// projection, for chunked drafter-context prefill.
    pub fn forward_raw_with_taps(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
        tap_layers: &[usize],
    ) -> Result<(Array, Vec<Array>), Exception> {
        match (self, cache) {
            (Self::Qwen3Next(model), AnyCache::Hybrid(cache)) => {
                model.forward_raw_with_taps(inputs, mask, cache, tap_layers)
            }
            _ => Err(Exception::custom(
                "forward_raw_with_taps requires Qwen3Next + Hybrid cache",
            )),
        }
    }

    /// Apply the target's final norm and vocabulary head to one raw hidden row.
    pub fn project_raw_hidden_last(&mut self, hidden: &Array) -> Result<Array, Exception> {
        match self {
            Self::Qwen3Next(model) => model.project_raw_hidden_last(hidden),
            _ => Err(Exception::custom(
                "project_raw_hidden_last requires Qwen3Next",
            )),
        }
    }

    /// Forward returning raw hidden + logits + tap hiddens: one backbone pass
    /// feeding both hidden-consuming (MTP head) and tap-consuming (`DFlash`
    /// drafter context) speculation.
    pub fn forward_with_hidden_taps(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
        tap_layers: &[usize],
    ) -> Result<(Array, Array, Vec<Array>), Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => {
                m.forward_with_hidden_taps(inputs, mask, c, tap_layers)
            }
            _ => Err(Exception::custom(
                "forward_with_hidden_taps requires Qwen3Next + Hybrid cache",
            )),
        }
    }

    /// PFlash compressive-prefill scorer (SpecPrefill). Computes per-token
    /// prompt importance via lookahead attention. Only the dense `Transformer`
    /// variant is supported — the drafter must be a vanilla Qwen3-class model.
    /// See `transformer::Model::pflash_importance` and `.planning/DESIGN-pflash-higgs.md`.
    pub fn pflash_importance(
        &mut self,
        inputs: &Array,
        score_layers: &[usize],
        lookahead: usize,
        kv_cache: &mut Vec<Option<cache::SteppingKeyValueCache>>,
    ) -> Result<Array, Exception> {
        match self {
            Self::Transformer(m) => m.pflash_importance(inputs, score_layers, lookahead, kv_cache),
            _ => Err(Exception::custom(
                "pflash_importance requires a dense Transformer drafter (got non-Transformer model)",
            )),
        }
    }

    /// Whether this target can execute a PFlash survivor plan with restored
    /// source positions and a separate logical decode cursor.
    #[must_use]
    pub fn supports_pflash_sparse_prefill(&self) -> bool {
        matches!(self, Self::Qwen3Next(_))
    }

    /// Checked target sparse-prefill boundary for PFlash survivor plans.
    ///
    /// Currently only Qwen3Next/Bonsai hybrid checkpoints have a target-side
    /// sparse boundary. Packed `BonsaiQ1` is intentionally unsupported here.
    pub fn pflash_prefill_sparse(
        &mut self,
        plan: spec_prefill::TargetSparsePrefillPlan<'_>,
    ) -> Result<qwen3_next::Qwen3NextSparsePrefillOutput, Exception> {
        match self {
            Self::Qwen3Next(model) => model.prefill_sparse(plan),
            Self::BonsaiQ1(_) => Err(Exception::custom(
                "PFlash sparse prefill is unsupported for packed BonsaiQ1 models",
            )),
            _ => Err(Exception::custom(
                "PFlash sparse prefill requires a Qwen3Next/Bonsai hybrid target",
            )),
        }
    }

    /// Sparse-prefill boundary that also captures dSpark drafter taps at the
    /// requested layers. Tap rows are indexed by resident survivor position;
    /// RoPE and `logical_next_pos` still track the source prompt domain.
    ///
    /// Same dispatch surface as [`Self::pflash_prefill_sparse`]: only
    /// Qwen3Next/Bonsai hybrid targets implement it.
    pub fn pflash_prefill_sparse_with_taps(
        &mut self,
        plan: spec_prefill::TargetSparsePrefillPlan<'_>,
        tap_layers: &[usize],
    ) -> Result<qwen3_next::Qwen3NextSparsePrefillOutput, Exception> {
        match self {
            Self::Qwen3Next(model) => model.prefill_sparse_with_taps(plan, tap_layers),
            Self::BonsaiQ1(_) => Err(Exception::custom(
                "PFlash sparse prefill with taps is unsupported for packed BonsaiQ1 models",
            )),
            _ => Err(Exception::custom(
                "PFlash sparse prefill with taps requires a Qwen3Next/Bonsai hybrid target",
            )),
        }
    }

    /// Number of transformer layers (PFlash scorer uses the last few).
    pub fn num_layers(&self) -> usize {
        match self {
            Self::Transformer(m) => m.num_layers() as usize,
            _ => 0,
        }
    }

    /// `DFlash` verify: forward returning logits + tap hiddens + per-layer GDN tape (for cheap rollback).
    pub fn forward_with_taps_tape(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
        tap_layers: &[usize],
    ) -> Result<TapsTapeOutput, Exception> {
        self.forward_with_taps_tape_n(inputs, mask, cache, tap_layers, None)
    }

    /// Tape-recording verify with optional early exit after `max_layers`.
    pub fn forward_with_taps_tape_n(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
        tap_layers: &[usize],
        max_layers: Option<usize>,
    ) -> Result<TapsTapeOutput, Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => {
                m.forward_with_taps_tape_n(inputs, mask, c, tap_layers, max_layers)
            }
            _ => Err(Exception::custom(
                "forward_with_taps_tape requires Qwen3Next + Hybrid cache",
            )),
        }
    }

    /// Tape-recording verify with an explicit short-row numerical schedule.
    pub fn forward_with_taps_tape_scheduled(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut AnyCache,
        tap_layers: &[usize],
        max_layers: Option<usize>,
        row_schedule: qwen3_next::DFlashRowSchedule,
    ) -> Result<TapsTapeOutput, Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => m.forward_with_taps_tape_scheduled(
                inputs,
                mask,
                c,
                tap_layers,
                max_layers,
                row_schedule,
            ),
            _ => Err(Exception::custom(
                "forward_with_taps_tape_scheduled requires Qwen3Next + Hybrid cache",
            )),
        }
    }

    /// Replay GDN innovation tape for accepted prefix on partial accept.
    ///
    /// Used by `DFlash` verify path: after partial acceptance, restore each
    /// GDN layer's state from the tape's initial snapshot, replay only the
    /// SSM recurrence kernel for `n_accepted` accepted positions, and roll
    /// KV layers back by `kv_rollback`. Avoids the cost of a full rerun.
    pub fn replay_tape_rollback(
        &self,
        layer_tapes: &[Option<qwen3_next::GdnLayerTape>],
        cache: &mut AnyCache,
        n_accepted: i32,
        kv_rollback: i32,
    ) -> Result<(), Exception> {
        match (self, cache) {
            (Self::Qwen3Next(m), AnyCache::Hybrid(c)) => {
                m.replay_tape_rollback(layer_tapes, c, n_accepted, kv_rollback)
            }
            _ => Err(Exception::custom(
                "replay_tape_rollback requires Qwen3Next + Hybrid cache",
            )),
        }
    }

    /// Embed raw token IDs through the target model's embedding layer.
    pub fn embed_token_ids(&self, token_ids: &Array) -> Result<Array, Exception> {
        match self {
            Self::Qwen3Next(m) => m.embed_token_ids(token_ids),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => Err(Exception::custom(
                "embed_token_ids only implemented for Qwen3Next",
            )),
        }
    }

    /// The `lm_head` as `(weight, scales, biases)` when it is affine 4-bit
    /// group-64 (the fast-rows kernels' format; the `DFlash2` reduced draft
    /// head slices its leading rows), else `None`.
    #[must_use]
    pub fn lm_head_fast_rows_parts(&self) -> Option<(&Array, &Array, &Array)> {
        match self {
            Self::Qwen3Next(m) => m.lm_head_fast_rows_parts(),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => None,
        }
    }

    /// Apply only the `lm_head` to pre-computed hidden states.
    pub fn forward_all_logits_from_hidden(&self, hidden: &Array) -> Result<Array, Exception> {
        match self {
            Self::Qwen3Next(m) => m.forward_all_logits_from_hidden(hidden),
            Self::Transformer(_)
            | Self::Qwen3Moe(_)
            | Self::Gemma2(_)
            | Self::Gemma3(_)
            | Self::Gemma4(_)
            | Self::Phi3(_)
            | Self::Starcoder2(_)
            | Self::LlavaQwen2(_)
            | Self::QwenVl(_)
            | Self::DeepSeekV2(_)
            | Self::BonsaiQ1(_)
            | Self::Lfm2Moe(_)
            | Self::Qwen4(_)
            | Self::Lfm3(_)
            | Self::Inkling2(_) => Err(Exception::custom(
                "forward_all_logits_from_hidden only implemented for Qwen3Next",
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Penalty application
// ---------------------------------------------------------------------------

/// Apply repetition/frequency/presence penalties to logits based on token history.
///
/// Creates penalty adjustment arrays on CPU and applies them as MLX ops.
/// Safe to call even when no penalties are active (returns logits unchanged).
#[allow(clippy::float_cmp)]
pub fn apply_penalties(
    logits: &Array,
    generated_tokens: &[u32],
    params: &SamplingParams,
) -> Result<Array, Exception> {
    if !params.has_penalties() || generated_tokens.is_empty() {
        return Ok(logits.clone());
    }

    let vocab_size = usize::try_from(
        *logits
            .shape()
            .last()
            .ok_or_else(|| Exception::custom("logits must have at least 1 dimension"))?,
    )
    .map_err(|_| Exception::custom("negative vocab size"))?;

    let vocab_size_i32 =
        i32::try_from(vocab_size).map_err(|_| Exception::custom("vocab size overflow for i32"))?;

    // Count token occurrences
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &tid in generated_tokens {
        if usize::try_from(tid).is_ok_and(|t| t < vocab_size) {
            *counts.entry(tid).or_insert(0) += 1;
        }
    }

    let shape: Vec<i32> = logits.shape().to_vec();
    let mut result = logits.clone();

    // Repetition penalty: for seen tokens, divide positive logits by the penalty
    // and multiply negative logits by the penalty. This moves positive logits
    // down and negative logits further negative, making seen tokens less likely.
    if let Some(rep_penalty) = params.repetition_penalty {
        if rep_penalty != 1.0 {
            let inv = 1.0 / rep_penalty;
            let mut pos_factors = vec![1.0f32; vocab_size];
            let mut neg_factors = vec![1.0f32; vocab_size];
            for &tid in counts.keys() {
                let idx = usize::try_from(tid).unwrap_or(usize::MAX);
                if let Some(slot) = pos_factors.get_mut(idx) {
                    *slot = inv;
                }
                if let Some(slot) = neg_factors.get_mut(idx) {
                    *slot = rep_penalty;
                }
            }
            let pos_arr = Array::from_slice(&pos_factors, &[vocab_size_i32]).reshape(&shape)?;
            let neg_arr = Array::from_slice(&neg_factors, &[vocab_size_i32]).reshape(&shape)?;
            let is_positive = result.gt(Array::from_f32(0.0))?;
            let factor = mlx_rs::ops::r#where(&is_positive, &pos_arr, &neg_arr)?;
            result = result.multiply(factor)?;
        }
    }

    // Frequency penalty: logits[t] -= freq_penalty * count[t]
    if let Some(freq_penalty) = params.frequency_penalty {
        if freq_penalty != 0.0 {
            let mut freq = vec![0.0f32; vocab_size];
            for (&tid, &count) in &counts {
                if let Some(slot) = freq.get_mut(usize::try_from(tid).unwrap_or(usize::MAX)) {
                    *slot = freq_penalty * f32::from(u16::try_from(count).unwrap_or(u16::MAX));
                }
            }
            let freq_array = Array::from_slice(&freq, &[vocab_size_i32]).reshape(&shape)?;
            result = result.subtract(freq_array)?;
        }
    }

    // Presence penalty: logits[t] -= pres_penalty for all seen tokens
    if let Some(pres_penalty) = params.presence_penalty {
        if pres_penalty != 0.0 {
            let mut pres = vec![0.0f32; vocab_size];
            for &tid in counts.keys() {
                if let Some(slot) = pres.get_mut(usize::try_from(tid).unwrap_or(usize::MAX)) {
                    *slot = pres_penalty;
                }
            }
            let pres_array = Array::from_slice(&pres, &[vocab_size_i32]).reshape(&shape)?;
            result = result.subtract(pres_array)?;
        }
    }

    Ok(result)
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

/// Sample a token from logits using the given sampling parameters.
///
/// Shared across all model architectures. Penalties should be applied to
/// `logits` via [`apply_penalties`] before calling this function.
pub fn sample(logits: &Array, params: &SamplingParams) -> Result<Array, Exception> {
    if params.temperature == 0.0 {
        return ops::indexing::argmax_axis(logits, -1, None);
    }

    let scaled = logits.multiply(array!(1.0 / params.temperature))?;

    if params.needs_filtering() {
        sample_filtered(&scaled, params)
    } else {
        random::categorical(scaled, None, None, None)
    }
}

/// Combined top-k + min-p + top-p filtering followed by categorical sampling.
///
/// When `top_k` is set and small (<= [`TOPK_PARTIAL_SORT_THRESHOLD`]) the
/// partial-sort path is used: it picks the top-k vocab positions via
/// `argpartition` and sorts only that small slice, instead of sorting the full
/// vocab. Otherwise the full-sort path runs (necessary when top-p needs the
/// full distribution's cumulative sum, or when k is large enough that partition
/// + sort isn't a win).
fn sample_filtered(logits: &Array, params: &SamplingParams) -> Result<Array, Exception> {
    use mlx_rs::ops::softmax_axis;

    let probs = softmax_axis(logits, -1, None)?;
    let n_vocab_i32 = *probs
        .shape()
        .last()
        .ok_or_else(|| Exception::custom("logits must have at least 1 dimension"))?;
    let n_vocab =
        usize::try_from(n_vocab_i32).map_err(|_| Exception::custom("negative vocab size"))?;

    let effective_k = params.top_k.map_or(n_vocab, |k| {
        usize::try_from(k).unwrap_or(1).clamp(1, n_vocab)
    });

    if effective_k <= TOPK_PARTIAL_SORT_THRESHOLD && effective_k < n_vocab {
        sample_filtered_topk(&probs, effective_k, params)
    } else {
        sample_filtered_full(&probs, n_vocab_i32, n_vocab, effective_k, params)
    }
}

/// Threshold at which `sample_filtered` switches from full argsort to partial sort.
///
/// Values below this win on the partial path; values at or above this match (or
/// beat) the partition path in the full-sort path.
pub const TOPK_PARTIAL_SORT_THRESHOLD: usize = 1024;

/// Partial-sort path: argpartition for top-k, then small in-slice sort.
///
/// `k` must satisfy `0 < k < n_vocab`.
#[allow(clippy::shadow_reuse)]
fn sample_filtered_topk(
    probs: &Array,
    k: usize,
    params: &SamplingParams,
) -> Result<Array, Exception> {
    use mlx_rs::ops::{
        argpartition_axis, argsort_axis, concatenate_axis, indexing::IndexOp, maximum,
    };

    let k_i32 = i32::try_from(k).map_err(|_| Exception::custom("k overflow for i32"))?;

    // Argpartition over negated probs: first `k` entries are indices of the
    // top-k probabilities (in some order). The partition index is `k - 1` so
    // positions `0..=k-1` end up holding the smallest negated probs (= top-k).
    let neg_probs = probs.negative()?;
    let part_indices = argpartition_axis(&neg_probs, k_i32 - 1, -1)?;
    let topk_indices_unsorted = part_indices.index((.., 0..k_i32));
    let topk_probs_unsorted = probs.take_along_axis(&topk_indices_unsorted, -1)?;

    // Sort the small [..., k] slice in descending order.
    let neg_topk = topk_probs_unsorted.negative()?;
    let order = argsort_axis(&neg_topk, -1)?;
    let topk_indices = topk_indices_unsorted.take_along_axis(&order, -1)?;
    let topk_probs = topk_probs_unsorted.take_along_axis(&order, -1)?;

    // Top-p mask via cumsum on the small slice.
    let cumsum = topk_probs.cumsum(-1, None, None)?;
    let cumsum_mask = cumsum.le(array!(params.top_p))?;

    // Always keep at least the top token.
    let ones = Array::ones::<f32>(&[1])?;
    let zeros = Array::zeros::<f32>(&[k_i32 - 1])?;
    let first_token_mask = if probs.ndim() > 1 {
        concatenate_axis(&[&ones, &zeros], 0)?.reshape(&[1, -1])?
    } else {
        concatenate_axis(&[&ones, &zeros], 0)?
    };
    let top_p_mask = maximum(&cumsum_mask, &first_token_mask)?;

    // Min-p mask: prob >= min_p * max_prob.
    let combined = if let Some(min_p) = params.min_p.map(|v| v.clamp(0.0, 1.0)) {
        let max_prob = topk_probs.max_axes(&[-1], true)?;
        let threshold = max_prob.multiply(array!(min_p))?;
        let min_p_mask = topk_probs.ge(threshold)?;
        top_p_mask.multiply(min_p_mask)?
    } else {
        top_p_mask
    };

    let filtered = topk_probs.multiply(combined)?;
    let sum = filtered.sum_axes(&[-1], true)?;
    let normalized = filtered.divide(sum)?;

    let log_probs = normalized.log()?;
    let sampled = random::categorical(log_probs, None, None, None)?;

    // Map sampled position in [0, k) back to the original vocab index.
    topk_indices
        .take_along_axis(&sampled.reshape(&[-1, 1])?, -1)?
        .squeeze_axes(&[-1])
}

/// Full-sort path used when the top-k cap is large or unset. Sorts the entire
/// vocab via `argsort` and applies all three filters as masks.
#[allow(clippy::shadow_reuse)]
fn sample_filtered_full(
    probs: &Array,
    n_vocab_i32: i32,
    n_vocab: usize,
    effective_k: usize,
    params: &SamplingParams,
) -> Result<Array, Exception> {
    use mlx_rs::ops::{argsort_axis, concatenate_axis, maximum};

    // Sort descending: negate, ascending argsort
    let neg_probs = probs.negative()?;
    let sorted_indices = argsort_axis(&neg_probs, -1)?;
    let sorted_probs = probs.take_along_axis(&sorted_indices, -1)?;

    // Top-k mask: zero out positions beyond rank k.
    let mut rank_mask_vec = vec![1.0f32; n_vocab];
    for slot in rank_mask_vec.get_mut(effective_k..).into_iter().flatten() {
        *slot = 0.0;
    }
    let rank_mask = if probs.ndim() > 1 {
        Array::from_slice(&rank_mask_vec, &[n_vocab_i32]).reshape(&[1, -1])?
    } else {
        Array::from_slice(&rank_mask_vec, &[n_vocab_i32])
    };

    let cumsum = sorted_probs.cumsum(-1, None, None)?;
    let cumsum_mask = cumsum.le(array!(params.top_p))?;

    let ones = Array::ones::<f32>(&[1])?;
    let zeros = Array::zeros::<f32>(&[n_vocab_i32 - 1])?;
    let first_token_mask = if probs.ndim() > 1 {
        concatenate_axis(&[&ones, &zeros], 0)?.reshape(&[1, -1])?
    } else {
        concatenate_axis(&[&ones, &zeros], 0)?
    };
    let top_p_mask = maximum(&cumsum_mask, &first_token_mask)?;

    let combined = if let Some(min_p) = params.min_p.map(|v| v.clamp(0.0, 1.0)) {
        let max_prob = sorted_probs.max_axes(&[-1], true)?;
        let threshold = max_prob.multiply(array!(min_p))?;
        let min_p_mask = sorted_probs.ge(threshold)?;
        rank_mask.multiply(top_p_mask)?.multiply(min_p_mask)?
    } else {
        rank_mask.multiply(top_p_mask)?
    };

    let filtered = sorted_probs.multiply(combined)?;
    let sum = filtered.sum_axes(&[-1], true)?;
    let normalized = filtered.divide(sum)?;

    let log_probs = normalized.log()?;
    let sampled = random::categorical(log_probs, None, None, None)?;
    sorted_indices
        .take_along_axis(&sampled.reshape(&[-1, 1])?, -1)?
        .squeeze_axes(&[-1])
}

// ---------------------------------------------------------------------------
// Logprob computation
// ---------------------------------------------------------------------------

/// Logprob data for a single decoded token (no string info -- that lives in
/// the server layer which has access to the tokenizer).
#[derive(Debug, Clone)]
pub struct TokenLogprobInfo {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobEntry>,
}

#[derive(Debug, Clone)]
pub struct TopLogprobEntry {
    pub token_id: u32,
    pub logprob: f32,
}

/// Lazy logprob arrays produced during decode, before eval.
///
/// After `async_eval`, call [`LogprobArrays::materialize`] to extract values.
pub struct LogprobArrays {
    pub token_logprob: Array,
    pub top_indices: Option<Array>,
    pub top_values: Option<Array>,
}

impl LogprobArrays {
    /// Build lazy logprob arrays from post-temperature logits and the sampled token.
    ///
    /// `scaled_logits` should already have temperature applied (i.e. the same
    /// distribution that was sampled from).
    pub fn compute(
        scaled_logits: &Array,
        sampled_token: &Array,
        top_n: Option<u32>,
    ) -> Result<Self, Exception> {
        use mlx_rs::ops::argsort_axis;

        let log_probs = mlx_rs::nn::log_softmax(scaled_logits, -1)?;

        // Logprob of the chosen token — cast to f32 so materialize can use as_slice::<f32>
        // regardless of the model's compute dtype.
        let chosen_lp = log_probs
            .take_along_axis(&sampled_token.reshape(&[-1, 1])?, -1)?
            .squeeze_axes(&[-1])?
            .as_dtype(mlx_rs::Dtype::Float32)?;

        // Top-N logprobs
        let (top_indices, top_values) = if let Some(n) = top_n {
            let vocab_size = *log_probs.shape().last().unwrap_or(&0);
            let clamped = i32::try_from(n)
                .map_err(|_| Exception::custom("top_n overflow for i32"))?
                .min(vocab_size);
            let neg = log_probs.negative()?;
            let sorted_idx = argsort_axis(&neg, -1)?;
            let top_idx = sorted_idx.index((.., ..clamped));
            let top_vals = log_probs
                .take_along_axis(&top_idx, -1)?
                .as_dtype(mlx_rs::Dtype::Float32)?;
            (Some(top_idx), Some(top_vals))
        } else {
            (None, None)
        };

        Ok(Self {
            token_logprob: chosen_lp,
            top_indices,
            top_values,
        })
    }

    /// Collect all arrays that need to be included in `async_eval`.
    pub fn eval_targets(&self) -> Vec<&Array> {
        let mut targets = vec![&self.token_logprob];
        if let Some(ref idx) = self.top_indices {
            targets.push(idx);
        }
        if let Some(ref vals) = self.top_values {
            targets.push(vals);
        }
        targets
    }

    /// Extract concrete values after eval.
    pub fn materialize(&self, token_id: u32) -> TokenLogprobInfo {
        let logprob: f32 = self.token_logprob.item();

        let top_logprobs = match (&self.top_indices, &self.top_values) {
            (Some(indices), Some(values)) => {
                let ids = indices.as_slice::<u32>();
                let vals = values.as_slice::<f32>();
                ids.iter()
                    .zip(vals.iter())
                    .map(|(&id, &lp)| TopLogprobEntry {
                        token_id: id,
                        logprob: lp,
                    })
                    .collect()
            }
            _ => vec![],
        };

        TokenLogprobInfo {
            token_id,
            logprob,
            top_logprobs,
        }
    }
}

/// Weight map index from model.safetensors.index.json.
#[derive(Debug, Clone, Deserialize)]
pub struct WeightMapIndex {
    /// Model metadata (e.g. total parameter count, dtype).
    pub metadata: HashMap<String, Value>,
    /// Maps weight tensor name to the shard filename that contains it.
    pub weight_map: HashMap<String, String>,
}

pub(crate) const AUXILIARY_SAFETENSORS_FILES: &[&str] =
    &["mtp.safetensors", "model-mtp.safetensors"];

/// Load a tokenizer from a model directory.
pub fn load_tokenizer<P: AsRef<Path>>(model_dir: P) -> Result<tokenizers::Tokenizer, ModelError> {
    let file = model_dir.as_ref().join("tokenizer.json");
    tokenizers::Tokenizer::from_file(file)
        .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))
}

/// Load safetensors weights into any model that implements `ModuleParametersExt`.
pub fn load_safetensors_weights<M: ModuleParametersExt>(
    model: &mut M,
    model_path: &Path,
) -> Result<(), ModelError> {
    load_quantized_safetensors_weights(model, model_path, false)
}

/// Load safetensors weights with optional name remapping for quantized models.
///
/// Pre-quantized MLX models store weights with flat names (e.g., `q_proj.weight`)
/// but the Rust quantized types use a nested structure (`q_proj.inner.weight`).
/// When `quantized` is true, keys ending in `.weight` or `.bias` (but not
/// `.biases`) that don't match directly are retried with `.inner.` inserted.
pub fn load_quantized_safetensors_weights<M: ModuleParametersExt>(
    model: &mut M,
    model_path: &Path,
    quantized: bool,
) -> Result<(), ModelError> {
    let quantization = load_checkpoint_quantization_settings(model_path)?;
    load_quantized_safetensors_weights_with_settings(
        model,
        model_path,
        quantized,
        quantization.as_ref(),
    )
}

pub(crate) fn load_quantized_safetensors_weights_with_settings<M: ModuleParametersExt>(
    model: &mut M,
    model_path: &Path,
    quantized: bool,
    quantization: Option<&quant_config::QuantizationSettings>,
) -> Result<(), ModelError> {
    let safetensors_files = collect_safetensors_files(model_path)?;

    let mut params = model.parameters_mut().flatten();

    for (index, file_path) in safetensors_files.iter().enumerate() {
        progress::report_before_shard(index, file_path)?;
        tracing::debug!(file = %file_path.display(), "Loading weights");
        let loaded = Array::load_safetensors(file_path)
            .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
        validate_quantized_tensor_widths(&loaded, quantization)?;

        for (key, value) in loaded {
            if let Some(param) = params.get_mut(&*key) {
                **param = value;
            } else if quantized {
                if let Some(remapped) = remap_quantized_key(&key) {
                    if let Some(param) = params.get_mut(&*remapped) {
                        **param = value;
                    } else {
                        tracing::warn!(key = %key, remapped = %remapped, "Weight key remapped but target parameter not found");
                    }
                } else {
                    tracing::warn!(key = %key, "Weight key not found in model parameters (quantized remap failed)");
                }
            } else {
                tracing::warn!(key = %key, "Weight key not found in model parameters");
            }
        }
        progress::report_after_shard(index)?;
    }

    progress::report_load_boundary(progress::LoadBoundary::BeforeConversion {
        index: 0,
        bytes: 0,
        kind: progress::ConversionKind::FinalModelEval,
    })?;
    model
        .eval()
        .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
    progress::report_load_boundary(progress::LoadBoundary::AfterConversion {
        index: 0,
        kind: progress::ConversionKind::FinalModelEval,
    })?;

    Ok(())
}

/// Load safetensors weights with prefix stripping.
///
/// Only processes weights whose key starts with `prefix`. The prefix is
/// stripped before matching against model parameters. Used for VLMs where
/// the language model weights are prefixed with `language_model.`.
pub fn load_quantized_safetensors_weights_with_prefix<M: ModuleParametersExt>(
    model: &mut M,
    model_path: &Path,
    quantized: bool,
    prefix: &str,
) -> Result<(), ModelError> {
    let quantization = load_checkpoint_quantization_settings(model_path)?;
    load_quantized_safetensors_weights_with_prefix_and_settings(
        model,
        model_path,
        quantized,
        prefix,
        quantization.as_ref(),
    )
}

pub(crate) fn load_quantized_safetensors_weights_with_prefix_and_settings<
    M: ModuleParametersExt,
>(
    model: &mut M,
    model_path: &Path,
    quantized: bool,
    prefix: &str,
    quantization: Option<&quant_config::QuantizationSettings>,
) -> Result<(), ModelError> {
    const MAX_UNMATCHED_WARNS: usize = 5;
    let safetensors_files = collect_safetensors_files(model_path)?;

    let mut params = model.parameters_mut().flatten();

    // Loader-wide warning budget so throttling doesn't reset per shard.
    let mut total_unmatched_warns = 0usize;

    for (index, file_path) in safetensors_files.iter().enumerate() {
        progress::report_before_shard(index, file_path)?;
        tracing::debug!(file = %file_path.display(), prefix, "Loading weights with prefix");
        let loaded = Array::load_safetensors(file_path)
            .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
        validate_quantized_tensor_widths(&loaded, quantization)?;

        let mut matched = 0usize;
        let mut unmatched = 0usize;
        for (key, value) in loaded {
            let Some(stripped) = key.strip_prefix(prefix) else {
                continue;
            };
            if let Some(param) = params.get_mut(stripped) {
                **param = value;
                matched += 1;
            } else if quantized {
                if let Some(remapped) = remap_quantized_key(stripped) {
                    if let Some(param) = params.get_mut(&*remapped) {
                        **param = value;
                        matched += 1;
                    } else {
                        unmatched += 1;
                        total_unmatched_warns += 1;
                        if total_unmatched_warns <= MAX_UNMATCHED_WARNS {
                            tracing::debug!(
                                stripped,
                                remapped = &*remapped,
                                "weight key unmatched after remap"
                            );
                        }
                    }
                } else {
                    unmatched += 1;
                    total_unmatched_warns += 1;
                    if total_unmatched_warns <= MAX_UNMATCHED_WARNS {
                        tracing::debug!(stripped, "weight key unmatched (no remap)");
                    }
                }
            } else {
                unmatched += 1;
                total_unmatched_warns += 1;
                if total_unmatched_warns <= MAX_UNMATCHED_WARNS {
                    tracing::debug!(stripped, "weight key unmatched");
                }
            }
        }
        tracing::info!(matched, unmatched, "Weight loading stats for shard");
        progress::report_after_shard(index)?;
    }

    progress::report_load_boundary(progress::LoadBoundary::BeforeConversion {
        index: 0,
        bytes: 0,
        kind: progress::ConversionKind::FinalModelEval,
    })?;
    model
        .eval()
        .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
    progress::report_load_boundary(progress::LoadBoundary::AfterConversion {
        index: 0,
        kind: progress::ConversionKind::FinalModelEval,
    })?;

    Ok(())
}

/// Load weights, stripping `optional_prefix` from any key that carries it.
///
/// Unlike [`load_quantized_safetensors_weights_with_prefix`] (which skips keys
/// lacking the prefix), keys without the prefix are matched as-is. This handles
/// multimodal wrapper checkpoints that nest the text model under
/// `language_model.` (e.g. Gemma 4 `model_type = "gemma4"`) as well as text-only
/// checkpoints whose keys start directly at `model.`. Keys that match neither the
/// language model nor its quantized remap (e.g. `vision_tower.*`, `audio_tower.*`)
/// are counted as unmatched and skipped.
pub fn load_quantized_safetensors_weights_optional_prefix<M: ModuleParametersExt>(
    model: &mut M,
    model_path: &Path,
    quantized: bool,
    optional_prefix: &str,
) -> Result<(), ModelError> {
    let quantization = load_checkpoint_quantization_settings(model_path)?;
    load_quantized_safetensors_weights_optional_prefix_with_settings(
        model,
        model_path,
        quantized,
        optional_prefix,
        quantization.as_ref(),
    )
}

pub(crate) fn load_quantized_safetensors_weights_optional_prefix_with_settings<
    M: ModuleParametersExt,
>(
    model: &mut M,
    model_path: &Path,
    quantized: bool,
    optional_prefix: &str,
    quantization: Option<&quant_config::QuantizationSettings>,
) -> Result<(), ModelError> {
    const MAX_UNMATCHED_WARNS: usize = 5;
    let safetensors_files = collect_safetensors_files(model_path)?;

    let mut params = model.parameters_mut().flatten();
    let mut total_matched = 0usize;
    let mut total_unmatched = 0usize;
    let mut total_unmatched_warns = 0usize;

    for (index, file_path) in safetensors_files.iter().enumerate() {
        progress::report_before_shard(index, file_path)?;
        let loaded = Array::load_safetensors(file_path)
            .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
        validate_quantized_tensor_widths(&loaded, quantization)?;

        for (key, value) in loaded {
            let stripped = key.strip_prefix(optional_prefix).unwrap_or(&key);
            if let Some(param) = params.get_mut(stripped) {
                **param = value;
                total_matched += 1;
            } else if quantized
                && let Some(remapped) = remap_quantized_key(stripped)
                && let Some(param) = params.get_mut(&*remapped)
            {
                **param = value;
                total_matched += 1;
            } else {
                total_unmatched += 1;
                total_unmatched_warns += 1;
                if total_unmatched_warns <= MAX_UNMATCHED_WARNS {
                    tracing::debug!(stripped, "weight key unmatched");
                }
            }
        }
        progress::report_after_shard(index)?;
    }

    tracing::info!(
        matched = total_matched,
        unmatched = total_unmatched,
        "Weight loading stats (optional prefix)"
    );

    progress::report_load_boundary(progress::LoadBoundary::BeforeConversion {
        index: 0,
        bytes: 0,
        kind: progress::ConversionKind::FinalModelEval,
    })?;
    model
        .eval()
        .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
    progress::report_load_boundary(progress::LoadBoundary::AfterConversion {
        index: 0,
        kind: progress::ConversionKind::FinalModelEval,
    })?;

    Ok(())
}

pub(crate) fn load_checkpoint_quantization_settings(
    model_path: &Path,
) -> Result<Option<quant_config::QuantizationSettings>, ModelError> {
    let config_path = model_path.join("config.json");
    if !config_path.exists() {
        return Ok(None);
    }
    let config: Value = serde_json::from_reader(std::fs::File::open(config_path)?)?;
    let quantization = config.get("quantization").or_else(|| {
        config
            .get("text_config")
            .and_then(|text| text.get("quantization"))
    });
    quantization
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(ModelError::from)
}

/// Reject per-tensor overrides that a model architecture cannot honor.
///
/// Scalar-only model implementations use MLX's global quantization transform,
/// which cannot represent a dense or differently packed individual tensor.
/// Failing here keeps an incompatible checkpoint from reaching a Metal kernel
/// with an opaque dtype error during its first forward pass.
pub(crate) fn validate_per_tensor_quantization_support(
    settings: &quant_config::QuantizationSettings,
    supported_paths: &[&str],
) -> Result<(), ModelError> {
    for path in settings.overridden_paths() {
        if !supported_paths.contains(&path) {
            return Err(ModelError::ShapeMismatch(format!(
                "per-tensor quantization for {path} is not supported by this architecture"
            )));
        }
    }
    Ok(())
}

/// Validate the packed inner dimension of a quantized tensor pair.
///
/// MLX stores `weight[..., in_features * bits / 32]` alongside
/// `scales[..., in_features / group_size]`. Checking the two checkpoint
/// tensors before assigning them prevents a malformed shard from reaching a
/// later, less actionable Metal kernel error.
pub(crate) fn validate_quantized_tensor_widths(
    loaded: &HashMap<String, Array>,
    quantization: Option<&quant_config::QuantizationSettings>,
) -> Result<(), ModelError> {
    let Some(settings) = quantization else {
        return Ok(());
    };

    for (weight_key, weight) in loaded {
        let Some(base) = weight_key.strip_suffix(".weight") else {
            continue;
        };
        let scales_key = format!("{base}.scales");
        let Some(scales) = loaded.get(&scales_key) else {
            continue;
        };
        let quant = settings.resolve(base);
        let bits = quant.bits();
        let group_size = quant.group_size();
        if bits <= 0 || group_size <= 0 {
            continue;
        }
        let Some(&weight_width) = weight.shape().last() else {
            continue;
        };
        let Some(&scales_width) = scales.shape().last() else {
            continue;
        };
        let expected_scales_width = weight_width
            .checked_mul(32)
            .and_then(|width| width.checked_div(bits))
            .and_then(|width| width.checked_div(group_size))
            .ok_or_else(|| {
                ModelError::ShapeMismatch(format!(
                    "{scales_key}: invalid quantization group_size={group_size}, bits={bits}"
                ))
            })?;
        if scales_width != expected_scales_width {
            return Err(ModelError::ShapeMismatch(format!(
                "{scales_key}: scales width expected {expected_scales_width}, actual {scales_width}"
            )));
        }
        let expected_weight_width = scales_width
            .checked_mul(group_size)
            .and_then(|width| width.checked_mul(bits))
            .and_then(|width| width.checked_div(32))
            .ok_or_else(|| {
                ModelError::ShapeMismatch(format!(
                    "{weight_key}: invalid quantization group_size={group_size}, bits={bits}"
                ))
            })?;
        if weight_width != expected_weight_width {
            return Err(ModelError::ShapeMismatch(format!(
                "{weight_key}: packed width expected {expected_weight_width}, actual {weight_width}"
            )));
        }
    }
    Ok(())
}

/// Whether the checkpoint contains a weight whose key ends with `suffix`.
///
/// Checks `model.safetensors.index.json`'s weight map when present (cheap),
/// otherwise scans the safetensors file headers. Used to detect optional weights
/// such as a separate `lm_head` that determines tied vs untied embeddings.
pub(crate) fn checkpoint_has_key_suffix(
    model_path: &Path,
    suffix: &str,
) -> Result<bool, ModelError> {
    Ok(checkpoint_weight_names(model_path)?
        .iter()
        .any(|key| key.ends_with(suffix)))
}

fn checkpoint_weight_names(model_path: &Path) -> Result<Vec<String>, ModelError> {
    let index_path = model_path.join("model.safetensors.index.json");
    if index_path.exists() {
        let index: WeightMapIndex = serde_json::from_str(&std::fs::read_to_string(index_path)?)?;
        return Ok(index.weight_map.into_keys().collect());
    }

    let mut names = Vec::new();
    for (index, file) in collect_safetensors_files(model_path)?.iter().enumerate() {
        progress::report_before_shard(index, file)?;
        names.extend(safetensor_weight_names(file)?);
        progress::report_after_shard(index)?;
    }
    Ok(names)
}

pub(crate) fn safetensor_weight_names(path: &Path) -> Result<Vec<String>, ModelError> {
    use std::io::Read;

    const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

    let file_bytes = std::fs::metadata(path)?.len();
    let mut file = std::fs::File::open(path)?;
    let mut length = [0_u8; 8];
    file.read_exact(&mut length)?;
    let header_bytes = u64::from_le_bytes(length);
    if header_bytes == 0
        || header_bytes > MAX_SAFETENSORS_HEADER_BYTES
        || header_bytes > file_bytes.saturating_sub(8)
    {
        return Err(ModelError::Io(std::io::Error::other(
            "invalid safetensors header length",
        )));
    }
    let mut header = vec![
        0_u8;
        usize::try_from(header_bytes).map_err(|_| {
            ModelError::Io(std::io::Error::other("safetensors header length overflow"))
        })?
    ];
    file.read_exact(&mut header)?;
    let entries: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)?;
    let payload_bytes = file_bytes - 8 - header_bytes;
    let mut names = Vec::with_capacity(entries.len());
    let mut ranges = Vec::with_capacity(entries.len());
    for (name, value) in entries {
        if name == "__metadata__" {
            let metadata = value.as_object().ok_or_else(|| {
                ModelError::Io(std::io::Error::other(
                    "safetensors __metadata__ must be an object",
                ))
            })?;
            if !metadata.values().all(serde_json::Value::is_string) {
                return Err(ModelError::Io(std::io::Error::other(
                    "safetensors __metadata__ values must be strings",
                )));
            }
            continue;
        }
        let info: safetensors::tensor::TensorInfo = serde_json::from_value(value)?;
        let elements = info
            .shape
            .iter()
            .try_fold(1_usize, |total, dimension| total.checked_mul(*dimension))
            .ok_or_else(|| ModelError::Io(std::io::Error::other("tensor shape overflow")))?;
        let bits = elements
            .checked_mul(info.dtype.bitsize())
            .ok_or_else(|| ModelError::Io(std::io::Error::other("tensor size overflow")))?;
        let tensor_bytes = info.data_offsets.1.checked_sub(info.data_offsets.0);
        if bits % 8 != 0 || tensor_bytes != Some(bits / 8) {
            return Err(ModelError::Io(std::io::Error::other(
                "safetensors tensor shape does not match data_offsets",
            )));
        }
        let start = u64::try_from(info.data_offsets.0)
            .map_err(|_| ModelError::Io(std::io::Error::other("tensor offset overflow")))?;
        let end = u64::try_from(info.data_offsets.1)
            .map_err(|_| ModelError::Io(std::io::Error::other("tensor offset overflow")))?;
        if end > payload_bytes {
            return Err(ModelError::Io(std::io::Error::other(
                "safetensors data_offsets exceed file",
            )));
        }
        ranges.push((start, end));
        names.push(name);
    }
    if names.is_empty() {
        return Err(ModelError::Io(std::io::Error::other(
            "safetensors tensor map is empty",
        )));
    }
    ranges.sort_unstable();
    let mut expected_start = 0_u64;
    for (start, end) in ranges {
        if start != expected_start {
            return Err(ModelError::Io(std::io::Error::other(
                "safetensors data offsets are not contiguous",
            )));
        }
        expected_start = end;
    }
    if expected_start != payload_bytes {
        return Err(ModelError::Io(std::io::Error::other(
            "safetensors payload contains unindexed bytes",
        )));
    }
    Ok(names)
}

/// Whether any weight key in the checkpoint contains `needle` (e.g. a
/// `vision_tower.` prefix on multimodal Gemma checkpoints). Like
/// [`checkpoint_has_key_suffix`], prefers the shard index when present.
pub(crate) fn checkpoint_has_key_containing(
    model_path: &Path,
    needle: &str,
) -> Result<bool, ModelError> {
    Ok(checkpoint_weight_names(model_path)?
        .iter()
        .any(|key| key.contains(needle)))
}

/// Collect only the base checkpoint safetensors selected by the loader.
/// Auxiliary MTP sidecars are deliberately excluded so artifact bindings can
/// attest the target model independently of optional speculation heads.
pub(crate) fn collect_base_safetensors_files(
    model_path: &Path,
) -> Result<Vec<std::path::PathBuf>, ModelError> {
    let index_path = model_path.join("model.safetensors.index.json");
    let single_path = model_path.join("model.safetensors");
    if index_path.exists() {
        let json = std::fs::read_to_string(&index_path)?;
        let index: WeightMapIndex = serde_json::from_str(&json)?;
        let weight_files: HashSet<&String> = index.weight_map.values().collect();
        if weight_files.is_empty() {
            return Err(ModelError::MissingWeight(
                "Safetensors index contains no weight files".to_owned(),
            ));
        }
        let mut files: Vec<_> = weight_files
            .into_iter()
            .map(|f| model_path.join(f))
            .collect();
        // mlx-community sometimes ships a single consolidated `model.safetensors`
        // but leaves a stale sharded index referencing files that don't exist.
        // Fall back to the single file when any indexed shard is missing.
        if !files.iter().all(|f| f.exists()) && single_path.exists() {
            files = vec![single_path];
        }
        files.sort();
        Ok(files)
    } else if single_path.exists() {
        Ok(vec![single_path])
    } else {
        Err(ModelError::MissingWeight(
            "No safetensors files found".to_owned(),
        ))
    }
}

/// Collect base checkpoint files plus at most one optional MTP sidecar.
/// List a model directory's safetensors shard/sidecar files (base shards
/// plus any recognized auxiliary sidecar, e.g. an MTP head), sorted.
pub fn collect_safetensors_files(model_path: &Path) -> Result<Vec<std::path::PathBuf>, ModelError> {
    let mut files = collect_base_safetensors_files(model_path)?;
    let auxiliary_files = AUXILIARY_SAFETENSORS_FILES
        .iter()
        .map(|file_name| model_path.join(file_name))
        .filter(|file_path| file_path.exists())
        .collect::<Vec<_>>();
    if auxiliary_files.len() > 1 {
        return Err(ModelError::UnsupportedModel(
            "ambiguous MTP sidecars: both mtp.safetensors and model-mtp.safetensors are present; remove one".to_owned(),
        ));
    }
    if let Some(file_path) = auxiliary_files.into_iter().next()
        && !files.iter().any(|path| path == &file_path)
    {
        files.push(file_path);
    }
    files.sort();
    Ok(files)
}

/// Remap a safetensors key for quantized model parameter names.
///
/// MLX Python saves quantized weights as `layer.weight` but Rust mlx-rs
/// QuantizedLinear/QuantizedEmbedding nest them as `layer.inner.weight`.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
fn remap_quantized_key(key: &str) -> Option<String> {
    // MaybeQuantized<nn::Linear> (used in gemma2, etc.) nests quantized params under `.inner.*`.
    if let Some(prefix) = key.strip_suffix(".weight") {
        Some(format!("{prefix}.inner.weight"))
    } else if let Some(prefix) = key.strip_suffix(".scales") {
        Some(format!("{prefix}.inner.scales"))
    } else if let Some(prefix) = key.strip_suffix(".biases") {
        Some(format!("{prefix}.inner.biases"))
    } else if key.ends_with(".bias") {
        let prefix = key.strip_suffix(".bias")?;
        Some(format!("{prefix}.inner.bias"))
    } else {
        None
    }
}

#[cfg(test)]
#[allow(
    clippy::panic,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::disallowed_methods
)]
mod tests {
    use super::*;
    use crate::cache::KeyValueCache;
    use crate::qwen3_next::QLinear;
    use mlx_rs::macros::ModuleParameters;

    #[derive(ModuleParameters)]
    struct TestQuantizedModel {
        #[param]
        proj: QLinear,
    }

    #[derive(ModuleParameters)]
    struct TestMixedQuantizedModel {
        #[param]
        dense: QLinear,
        #[param]
        quantized: QLinear,
    }

    #[derive(ModuleParameters)]
    struct TestTwoShardModel {
        #[param]
        first: QLinear,
        #[param]
        second: QLinear,
    }

    /// Removing a pre-shard checkpoint, reporting it after allocation, or
    /// swallowing its error would let shard two allocate under critical pressure.
    #[test]
    fn standard_loader_stops_before_rejected_second_shard() {
        use crate::progress::{LoadBoundary, install_load_boundary_sink};
        use std::cell::RefCell;
        use std::rc::Rc;

        let dir = tempfile::tempdir().unwrap();
        let values = [1.0_f32; 4];
        let bytes = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>();
        for (file, key) in [
            ("a.safetensors", "first.weight"),
            ("b.safetensors", "second.weight"),
        ] {
            let tensor = safetensors::tensor::TensorView::new(
                safetensors::tensor::Dtype::F32,
                vec![2, 2],
                &bytes,
            )
            .unwrap();
            safetensors::serialize_to_file([(key, tensor)], None, &dir.path().join(file)).unwrap();
        }
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"metadata":{},"weight_map":{"first.weight":"a.safetensors","second.weight":"b.safetensors"}}"#,
        )
        .unwrap();

        let events = Rc::new(RefCell::new(Vec::new()));
        let sink_events = Rc::clone(&events);
        let _guard = install_load_boundary_sink(Box::new(move |event| {
            sink_events.borrow_mut().push(event);
            if matches!(event, LoadBoundary::BeforeShard { index: 1, .. }) {
                Err(ModelError::LoadCapacity("critical".to_owned()))
            } else {
                Ok(())
            }
        }));
        let mut model = TestTwoShardModel {
            first: QLinear::new(2, 2).unwrap(),
            second: QLinear::new(2, 2).unwrap(),
        };
        let error = load_quantized_safetensors_weights(&mut model, dir.path(), false).unwrap_err();
        assert!(matches!(error, ModelError::LoadCapacity(message) if message == "critical"));
        assert!(matches!(
            events.borrow().as_slice(),
            [
                LoadBoundary::BeforeShard { index: 0, .. },
                LoadBoundary::AfterShard { index: 0 },
                LoadBoundary::BeforeShard { index: 1, .. },
            ]
        ));
    }

    #[test]
    fn indexless_key_scan_stops_before_rejected_second_shard() {
        use crate::progress::{LoadBoundary, install_load_boundary_sink};
        use std::cell::RefCell;
        use std::rc::Rc;

        let dir = tempfile::tempdir().unwrap();
        let payload = [0_u8; 1];
        for (file, key) in [
            ("model.safetensors", "first"),
            ("mtp.safetensors", "lm_head.weight"),
        ] {
            let tensor = safetensors::tensor::TensorView::new(
                safetensors::tensor::Dtype::U8,
                vec![1],
                &payload,
            )
            .unwrap();
            safetensors::serialize_to_file([(key, tensor)], None, &dir.path().join(file)).unwrap();
        }

        let events = Rc::new(RefCell::new(Vec::new()));
        let sink_events = Rc::clone(&events);
        let _guard = install_load_boundary_sink(Box::new(move |event| {
            sink_events.borrow_mut().push(event);
            if matches!(event, LoadBoundary::BeforeShard { index: 1, .. }) {
                Err(ModelError::LoadCapacity("critical".to_owned()))
            } else {
                Ok(())
            }
        }));
        let error = checkpoint_has_key_suffix(dir.path(), "lm_head.weight").unwrap_err();
        assert!(matches!(error, ModelError::LoadCapacity(message) if message == "critical"));
        assert!(matches!(
            events.borrow().as_slice(),
            [
                LoadBoundary::BeforeShard { index: 0, .. },
                LoadBoundary::AfterShard { index: 0 },
                LoadBoundary::BeforeShard { index: 1, .. },
            ]
        ));
    }

    #[test]
    fn quantized_loader_rejects_wrong_scales_width() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"group_size":64,"bits":4}}"#,
        )
        .unwrap();

        let packed_weight = [0_u8; 64 * 8 * 4];
        let scales_bytes = [0_u8; 64 * 2 * 4];
        let weight = safetensors::tensor::TensorView::new(
            safetensors::tensor::Dtype::U32,
            vec![64, 8],
            &packed_weight,
        )
        .unwrap();
        let scales_view = safetensors::tensor::TensorView::new(
            safetensors::tensor::Dtype::F32,
            vec![64, 2],
            &scales_bytes,
        )
        .unwrap();
        safetensors::serialize_to_file(
            [("proj.weight", weight), ("proj.scales", scales_view)],
            None,
            &dir.path().join("model.safetensors"),
        )
        .unwrap();

        let mut model = TestQuantizedModel {
            proj: QLinear::new(64, 4).unwrap(),
        };
        let err = load_quantized_safetensors_weights(&mut model, dir.path(), true).unwrap_err();
        assert!(
            err.to_string().contains("proj.scales"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("expected 1"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("actual 2"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn quantized_loader_supports_mixed_dense_and_quantized_projections() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
                "quantization": {
                    "group_size": 64,
                    "bits": 4,
                    "dense": false
                }
            }"#,
        )
        .unwrap();

        let mut dense = vec![0.0_f32; 2 * 64];
        dense[0] = 1.0;
        dense[65] = 1.0;
        let packed_weight = [0_u8; 2 * 8 * 4];
        let scales = [1.0_f32; 2];
        let biases = [0.0_f32; 2];
        let f32_bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        let dense_bytes = f32_bytes(&dense);
        let scales_bytes = f32_bytes(&scales);
        let biases_bytes = f32_bytes(&biases);
        let dense_view = safetensors::tensor::TensorView::new(
            safetensors::tensor::Dtype::F32,
            vec![2, 64],
            &dense_bytes,
        )
        .unwrap();
        let weight = safetensors::tensor::TensorView::new(
            safetensors::tensor::Dtype::U32,
            vec![2, 8],
            &packed_weight,
        )
        .unwrap();
        let scales_view = safetensors::tensor::TensorView::new(
            safetensors::tensor::Dtype::F32,
            vec![2, 1],
            &scales_bytes,
        )
        .unwrap();
        let biases_view = safetensors::tensor::TensorView::new(
            safetensors::tensor::Dtype::F32,
            vec![2, 1],
            &biases_bytes,
        )
        .unwrap();
        safetensors::serialize_to_file(
            [
                ("dense.weight", dense_view),
                ("quantized.weight", weight),
                ("quantized.scales", scales_view),
                ("quantized.biases", biases_view),
            ],
            None,
            &dir.path().join("model.safetensors"),
        )
        .unwrap();

        let mut model = TestMixedQuantizedModel {
            dense: QLinear::new(0, 0).unwrap(),
            quantized: QLinear::new(64, 4).unwrap(),
        };
        load_quantized_safetensors_weights(&mut model, dir.path(), true).unwrap();

        let mut input_values = vec![0.0_f32; 64];
        input_values[0] = 2.0;
        input_values[1] = 3.0;
        let input = Array::from_slice(&input_values, &[1, 1, 64]);
        let dense_out = model.dense.forward(&input).unwrap();
        let quantized_out = model.quantized.forward(&input).unwrap();
        assert_eq!(dense_out.shape(), &[1, 1, 2]);
        assert_eq!(quantized_out.shape(), &[1, 1, 2]);
        assert_eq!(dense_out.as_slice::<f32>(), &[2.0, 3.0]);
    }

    fn params(temp: f32, top_p: f32) -> SamplingParams {
        SamplingParams {
            temperature: temp,
            top_p,
            ..SamplingParams::default()
        }
    }

    #[test]
    fn speculation_parse_known_absent_and_invalid() {
        assert_eq!(Speculation::parse(None), Ok(Speculation::Auto));
        assert_eq!(Speculation::parse(Some("")), Ok(Speculation::Auto));
        assert_eq!(Speculation::parse(Some("AUTO")), Ok(Speculation::Auto));
        assert_eq!(
            Speculation::parse(Some(" DFlash ")),
            Ok(Speculation::DFlash)
        );
        assert_eq!(Speculation::parse(Some("mtp")), Ok(Speculation::Mtp));
        assert_eq!(Speculation::parse(Some("none")), Ok(Speculation::None));
        assert_eq!(Speculation::parse(Some("off")), Ok(Speculation::None));
        assert_eq!(
            Speculation::parse(Some("self_spec")),
            Ok(Speculation::SelfSpec)
        );
        assert_eq!(Speculation::parse(Some("bogus")), Err("bogus".to_owned()));
        // Default carrier value rides on SamplingParams.
        assert_eq!(SamplingParams::default().speculation, Speculation::Auto);
        assert!(Speculation::Auto.allows_dflash() && Speculation::Auto.allows_mtp());
        assert!(Speculation::DFlash.allows_dflash() && !Speculation::DFlash.allows_mtp());
        assert!(!Speculation::Mtp.allows_dflash() && Speculation::Mtp.allows_mtp());
        assert!(!Speculation::None.allows_dflash() && !Speculation::None.allows_mtp());
    }

    fn assert_sample_shape(
        logit_data: &[f32],
        logit_shape: &[i32],
        temp: f32,
        top_p: f32,
        expected_shape: &[i32],
    ) -> Array {
        let logits = Array::from_slice(logit_data, logit_shape);
        let token = sample(&logits, &params(temp, top_p)).unwrap();
        assert_eq!(token.shape(), expected_shape);
        token
    }

    #[test]
    fn test_sample_greedy() {
        let token = assert_sample_shape(&[0.1_f32, 0.9, 0.0], &[1, 3], 0.0, 1.0, &[1]);
        let val: u32 = token.item();
        assert_eq!(val, 1);
    }

    #[test]
    fn sample_2d_input_returns_1d_shape() {
        assert_sample_shape(&[0.1_f32, 0.9, 0.0], &[1, 3], 0.0, 1.0, &[1]);
    }

    #[test]
    fn sample_3d_input_returns_2d_shape() {
        // argmax on axis -1 of [1, 1, V] produces [1, 1], not [1].
        // Callers must slice to 2D before calling sample.
        assert_sample_shape(&[0.1_f32, 0.9, 0.0], &[1, 1, 3], 0.0, 1.0, &[1, 1]);
    }

    #[test]
    fn remap_quantized_key_weight() {
        assert_eq!(
            remap_quantized_key("model.layers.0.self_attn.q_proj.weight"),
            Some("model.layers.0.self_attn.q_proj.inner.weight".to_owned())
        );
    }

    #[test]
    fn remap_quantized_key_bias() {
        assert_eq!(
            remap_quantized_key("model.layers.0.self_attn.q_proj.bias"),
            Some("model.layers.0.self_attn.q_proj.inner.bias".to_owned())
        );
    }

    #[test]
    fn remap_quantized_key_biases() {
        // ".biases" (quantization bias) remaps to ".inner.biases" for MaybeQuantized layers
        assert_eq!(
            remap_quantized_key("model.layers.0.self_attn.q_proj.biases"),
            Some("model.layers.0.self_attn.q_proj.inner.biases".to_owned())
        );
    }

    #[test]
    fn remap_quantized_key_scales() {
        assert_eq!(
            remap_quantized_key("model.layers.0.self_attn.q_proj.scales"),
            Some("model.layers.0.self_attn.q_proj.inner.scales".to_owned())
        );
    }

    #[test]
    fn remap_quantized_key_embed_tokens_weight() {
        assert_eq!(
            remap_quantized_key("model.embed_tokens.weight"),
            Some("model.embed_tokens.inner.weight".to_owned())
        );
    }

    #[test]
    fn rejects_unsupported_per_tensor_quantization_override() {
        let settings: quant_config::QuantizationSettings =
            serde_json::from_str(r#"{"group_size":64,"bits":4,"model.embed_tokens":false}"#)
                .unwrap();

        let error = validate_per_tensor_quantization_support(&settings, &[]).unwrap_err();
        assert!(error.to_string().contains("model.embed_tokens"));
        assert!(error.to_string().contains("not supported"));
    }

    #[test]
    fn remap_quantized_key_norm_weight() {
        // RmsNorm weight should still remap -- it will just not match any param
        // and be silently skipped by the loader
        assert_eq!(
            remap_quantized_key("model.norm.weight"),
            Some("model.norm.inner.weight".to_owned())
        );
    }

    #[test]
    fn sample_with_temperature() {
        assert_sample_shape(&[0.1_f32, 100.0, 0.0], &[1, 3], 0.5, 1.0, &[1]);
    }

    #[test]
    fn sample_with_top_p() {
        assert_sample_shape(&[0.0_f32, 100.0, 0.0], &[1, 3], 1.0, 0.5, &[1]);
    }

    #[test]
    fn sample_single_element_logits() {
        let token = assert_sample_shape(&[5.0_f32], &[1, 1], 0.0, 1.0, &[1]);
        let val: u32 = token.item();
        assert_eq!(val, 0, "Single-element logits must return index 0");
    }

    #[test]
    fn sample_uniform_logits_greedy() {
        let token = assert_sample_shape(&[1.0_f32, 1.0, 1.0, 1.0], &[1, 4], 0.0, 1.0, &[1]);
        let val: u32 = token.item();
        assert_eq!(val, 0, "Tied logits should return first index via argmax");
    }

    #[test]
    fn sample_uniform_logits_with_temperature() {
        assert_sample_shape(&[1.0_f32, 1.0, 1.0, 1.0], &[1, 4], 1.0, 1.0, &[1]);
    }

    #[test]
    fn sample_top_p_with_uniform_logits() {
        assert_sample_shape(&[1.0_f32, 1.0, 1.0, 1.0], &[1, 4], 1.0, 0.3, &[1]);
    }

    #[test]
    fn load_tokenizer_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let result = load_tokenizer(dir.path());
        assert!(result.is_err());
    }

    #[test]
    fn collect_safetensors_missing_both_files() {
        let dir = tempfile::tempdir().unwrap();
        let result = collect_safetensors_files(dir.path());
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            matches!(err, ModelError::MissingWeight(_)),
            "Expected MissingWeight, got: {err:?}"
        );
    }

    #[test]
    fn collect_safetensors_single_file() {
        let dir = tempfile::tempdir().unwrap();
        // Create a dummy model.safetensors file (content doesn't matter for path collection)
        std::fs::write(dir.path().join("model.safetensors"), b"dummy").unwrap();
        let result = collect_safetensors_files(dir.path()).unwrap();
        assert_eq!(result.len(), 1);
        assert!(
            result
                .first()
                .unwrap()
                .to_string_lossy()
                .contains("model.safetensors")
        );
    }

    #[test]
    fn collect_safetensors_falls_back_to_single_when_index_shards_missing() {
        // mlx-community quirk: a consolidated `model.safetensors` plus a stale
        // sharded index referencing files that don't exist. Must use the single file.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.safetensors"), b"dummy").unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"metadata":{},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let result = collect_safetensors_files(dir.path()).unwrap();
        assert_eq!(result, vec![dir.path().join("model.safetensors")]);
    }

    #[test]
    fn collect_safetensors_index_json() {
        let dir = tempfile::tempdir().unwrap();
        let index_json = r#"{
            "metadata": {"total_size": 12345},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.weight": "model-00002-of-00002.safetensors"
            }
        }"#;
        std::fs::write(dir.path().join("model.safetensors.index.json"), index_json).unwrap();
        let result = collect_safetensors_files(dir.path()).unwrap();
        // Two unique shard files
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn collect_safetensors_rejects_empty_index() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"metadata":{},"weight_map":{}}"#,
        )
        .unwrap();

        let error = collect_base_safetensors_files(dir.path()).unwrap_err();
        assert!(matches!(error, ModelError::MissingWeight(_)));
        assert!(error.to_string().contains("contains no weight files"));
    }

    #[test]
    fn collect_safetensors_index_json_includes_auxiliary_mtp_file() {
        let dir = tempfile::tempdir().unwrap();
        let index_json = r#"{
            "metadata": {"total_size": 12345},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
            }
        }"#;
        std::fs::write(dir.path().join("model.safetensors.index.json"), index_json).unwrap();
        std::fs::write(dir.path().join("model-mtp.safetensors"), b"dummy").unwrap();

        let result = collect_safetensors_files(dir.path()).unwrap();

        assert_eq!(result.len(), 2);
        assert!(
            result
                .iter()
                .any(|path| path.file_name().unwrap() == "model-00001-of-00001.safetensors")
        );
        assert!(
            result
                .iter()
                .any(|path| path.file_name().unwrap() == "model-mtp.safetensors")
        );
    }

    #[test]
    fn collect_safetensors_rejects_ambiguous_mtp_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.safetensors"), b"dummy").unwrap();
        std::fs::write(dir.path().join("mtp.safetensors"), b"dummy").unwrap();
        std::fs::write(dir.path().join("model-mtp.safetensors"), b"dummy").unwrap();

        let err = collect_safetensors_files(dir.path()).unwrap_err();

        assert!(
            matches!(err, ModelError::UnsupportedModel(_)),
            "expected ambiguous sidecar error, got: {err:?}"
        );
        assert!(err.to_string().contains("ambiguous MTP sidecars"));
    }

    #[test]
    fn weight_map_index_deserialization() {
        let json = r#"{
            "metadata": {"format": "pt", "total_size": 999},
            "weight_map": {
                "layer.0.weight": "shard-0.safetensors",
                "layer.1.weight": "shard-1.safetensors"
            }
        }"#;
        let index: WeightMapIndex = serde_json::from_str(json).unwrap();
        assert_eq!(index.weight_map.len(), 2);
        assert_eq!(
            index.metadata.get("format").and_then(|v| v.as_str()),
            Some("pt")
        );
    }

    #[test]
    fn weight_map_index_empty_maps() {
        let json = r#"{"metadata": {}, "weight_map": {}}"#;
        let index: WeightMapIndex = serde_json::from_str(json).unwrap();
        assert!(index.weight_map.is_empty());
        assert!(index.metadata.is_empty());
    }

    #[test]
    fn any_cache_kv_variant() {
        let cache = AnyCache::KV(vec![None, Some(cache::SteppingKeyValueCache::new())]);
        match &cache {
            AnyCache::KV(layers) => assert_eq!(layers.len(), 2),
            _ => panic!("Expected KV variant"),
        }
    }

    #[test]
    fn any_cache_hybrid_variant() {
        let cache = AnyCache::Hybrid(Vec::new());
        assert!(matches!(cache, AnyCache::Hybrid(_)));
    }

    #[test]
    fn arrays_cache_deep_clone_materializes_both_recurrent_states() {
        let _exec = crate::mlx_exec::acquire();
        let conv_source = Array::from_slice(
            &[
                0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
            ],
            &[1, 3, 4],
        )
        .as_dtype(mlx_rs::Dtype::Float16)
        .unwrap();
        let live = qwen3_next::ArraysCache {
            // Production retains a trailing slice of the convolution input.
            // Keep this view non-contiguous so the copy regression exercises
            // the real recurrent-cache shape rather than a packed fixture.
            conv_state: Some(conv_source.index((.., 1..3, ..))),
            ssm_state: Some(Array::from_slice(&[5.0_f32, 6.0, 7.0, 8.0], &[1, 2, 2])),
            conv_pos: 3,
            offset: 11,
        };
        let checkpoint = live.try_deep_clone().unwrap();

        assert_eq!(checkpoint.conv_pos, live.conv_pos);
        assert_eq!(checkpoint.offset, live.offset);
        let live_conv = live.conv_state.as_ref().unwrap();
        let copied_conv = checkpoint.conv_state.as_ref().unwrap();
        assert_eq!(copied_conv.dtype(), live_conv.dtype());
        assert_eq!(copied_conv.shape(), live_conv.shape());
        assert_eq!(
            copied_conv.as_slice::<half::f16>(),
            live_conv.as_slice::<half::f16>(),
            "deep-cloned convolution history must preserve every source value"
        );
        assert_ne!(
            copied_conv.as_slice::<half::f16>().as_ptr(),
            live_conv.as_slice::<half::f16>().as_ptr()
        );

        let live_ssm = live.ssm_state.as_ref().unwrap();
        let copied_ssm = checkpoint.ssm_state.as_ref().unwrap();
        assert_eq!(copied_ssm.as_slice::<f32>(), live_ssm.as_slice::<f32>());
        assert_ne!(
            copied_ssm.as_slice::<f32>().as_ptr(),
            live_ssm.as_slice::<f32>().as_ptr()
        );
    }

    fn kv_cache_at(offset: i32) -> cache::SteppingKeyValueCache {
        let mut kv = cache::SteppingKeyValueCache::new();
        if offset > 0 {
            let keys = Array::zeros::<f32>(&[1, 1, offset, 4]).unwrap();
            let values = Array::zeros::<f32>(&[1, 1, offset, 4]).unwrap();
            kv.update_and_fetch(keys, values).unwrap();
        }
        kv
    }

    #[test]
    fn any_cache_absolute_boundary_checks_every_hybrid_layer() {
        let mut aligned_arrays = qwen3_next::ArraysCache::new();
        aligned_arrays.offset = 3;
        let aligned = AnyCache::Hybrid(vec![
            Some(LayerCache::KV(kv_cache_at(3))),
            Some(LayerCache::Arrays(aligned_arrays)),
        ]);
        aligned.validate_absolute_boundary(3).unwrap();

        let mut stale_arrays = qwen3_next::ArraysCache::new();
        stale_arrays.offset = 2;
        let stale_gdn = AnyCache::Hybrid(vec![
            Some(LayerCache::KV(kv_cache_at(3))),
            Some(LayerCache::Arrays(stale_arrays)),
        ]);
        let error = stale_gdn.validate_absolute_boundary(3).unwrap_err();
        assert!(error.to_string().contains("layer 1"));

        let mut aligned_arrays = qwen3_next::ArraysCache::new();
        aligned_arrays.offset = 3;
        let stale_kv = AnyCache::Hybrid(vec![
            Some(LayerCache::KV(kv_cache_at(2))),
            Some(LayerCache::Arrays(aligned_arrays)),
        ]);
        let error = stale_kv.validate_absolute_boundary(3).unwrap_err();
        assert!(error.to_string().contains("layer 0"));
    }

    #[test]
    fn any_cache_absolute_boundary_rejects_missing_or_negative_state() {
        let missing = AnyCache::Hybrid(vec![Some(LayerCache::KV(kv_cache_at(0))), None]);
        let error = missing.validate_absolute_boundary(0).unwrap_err();
        assert!(error.to_string().contains("missing layer 1"));

        let populated = AnyCache::KV(vec![Some(kv_cache_at(0))]);
        let error = populated.validate_absolute_boundary(-1).unwrap_err();
        assert!(error.to_string().contains("non-negative"));
    }

    #[test]
    fn make_kv_cache_positive_layers() {
        let cache = super::make_kv_cache(4);
        match &cache {
            AnyCache::KV(layers) => {
                assert_eq!(layers.len(), 4);
                for c in layers {
                    assert!(c.is_some());
                }
            }
            _ => panic!("Expected KV variant"),
        }
    }

    #[test]
    fn make_kv_cache_zero_layers() {
        let cache = super::make_kv_cache(0);
        match &cache {
            AnyCache::KV(layers) => assert!(layers.is_empty()),
            _ => panic!("Expected KV variant"),
        }
    }

    #[test]
    fn make_kv_cache_negative_layers() {
        let cache = super::make_kv_cache(-1);
        match &cache {
            AnyCache::KV(layers) => assert!(layers.is_empty()),
            _ => panic!("Expected KV variant"),
        }
    }

    fn small_transformer_args(model_type: &str) -> transformer::ModelArgs {
        transformer::ModelArgs {
            model_type: model_type.to_owned(),
            hidden_size: 32,
            num_hidden_layers: 2,
            num_loops: 1,
            skip_loop_final_norm: false,
            intermediate_size: 64,
            num_attention_heads: 4,
            rms_norm_eps: 1e-6,
            vocab_size: 64,
            num_key_value_heads: 2,
            max_position_embeddings: 128,
            rope_theta: 10000.0,
            tie_word_embeddings: true,
            attention_bias: None,
            use_sliding_window: false,
            sliding_window: None,
            rope_scaling: None,
            head_dim_override: None,
            quantization: None,
        }
    }

    #[test]
    fn any_model_nanbeige_make_cache_uses_logical_loop_layers() {
        let mut args = small_transformer_args("nanbeige");
        args.num_loops = 2;
        let model = transformer::Model::new(args).unwrap();
        let any = AnyModel::Transformer(model);
        let cache = any.make_cache().unwrap();
        match &cache {
            AnyCache::KV(layers) => assert_eq!(layers.len(), 4),
            _ => panic!("Expected KV cache for Nanbeige"),
        }
        assert!(!any.supports_batched_decode());
    }

    fn small_qwen3_moe_args() -> qwen3_moe::Qwen3MoeModelArgs {
        qwen3_moe::Qwen3MoeModelArgs {
            model_type: "qwen3_moe".to_owned(),
            hidden_size: 32,
            num_hidden_layers: 2,
            intermediate_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            rms_norm_eps: 1e-6,
            vocab_size: 64,
            max_position_embeddings: 128,
            rope_theta: 10000.0,
            tie_word_embeddings: true,
            attention_bias: false,
            rope_scaling: None,
            head_dim: None,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 16,
            decoder_sparse_step: 1,
            mlp_only_layers: vec![],
            norm_topk_prob: true,
            quantization: None,
        }
    }

    #[test]
    fn any_model_qwen3_moe_make_cache_returns_kv() {
        let model = qwen3_moe::Qwen3MoeCausalLM::new(small_qwen3_moe_args()).unwrap();
        let any = AnyModel::Qwen3Moe(model);
        let cache = any.make_cache().unwrap();
        match &cache {
            AnyCache::KV(layers) => assert_eq!(layers.len(), 2),
            _ => panic!("Expected KV cache for Qwen3Moe"),
        }
    }

    #[test]
    fn text_models_report_no_vision() {
        let model = qwen3_moe::Qwen3MoeCausalLM::new(small_qwen3_moe_args()).unwrap();
        let any = AnyModel::Qwen3Moe(model);
        assert!(any.as_vision().is_none());
        assert!(any.vision_capabilities().is_none());
        assert!(!any.is_vlm());
    }

    #[test]
    fn any_model_qwen3_moe_make_cache_with_turboquant_returns_quantized_kv() {
        let model = qwen3_moe::Qwen3MoeCausalLM::new(small_qwen3_moe_args()).unwrap();
        let any = AnyModel::Qwen3Moe(model);
        let any_cache = any
            .make_cache_with_config(turboquant::KvCacheConfig {
                mode: turboquant::KvCacheMode::Turboquant,
                bits: 3,
                seed: 5,
                ..Default::default()
            })
            .unwrap();
        match &any_cache {
            AnyCache::KV(layers) => {
                assert_eq!(layers.len(), 2);
                assert!(
                    layers
                        .iter()
                        .flatten()
                        .all(super::cache::KeyValueCache::is_quantized)
                );
            }
            _ => panic!("Expected KV cache for Qwen3Moe"),
        }
    }

    #[test]
    fn any_model_qwen3_moe_forward_with_hybrid_cache_errors() {
        let model = qwen3_moe::Qwen3MoeCausalLM::new(small_qwen3_moe_args()).unwrap();
        let mut any = AnyModel::Qwen3Moe(model);
        let mut cache = AnyCache::Hybrid(vec![]);
        let input = Array::from_slice(&[1_i32], &[1, 1]);
        let result = any.forward(&input, None, &mut cache);
        assert!(result.is_err(), "Qwen3Moe with Hybrid cache should error");
    }

    #[test]
    fn any_model_qwen3_moe_forward_dispatches_to_kv_cache() {
        let model = qwen3_moe::Qwen3MoeCausalLM::new(small_qwen3_moe_args()).unwrap();
        let mut any = AnyModel::Qwen3Moe(model);
        let mut cache = any.make_cache().unwrap();
        let input = Array::from_slice(&[1_i32, 2, 3], &[1, 3]);
        // Forward dispatches correctly (Qwen3Moe + KV cache), but returns
        // Err because unloaded QLinear weights are float32 placeholders.
        // The important assertion: it does NOT return "Model/cache type mismatch".
        let result = any.forward(&input, None, &mut cache);
        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(
            !err_msg.contains("mismatch"),
            "Should dispatch correctly, not hit mismatch arm"
        );
    }

    // --- SamplingParams tests ---

    #[test]
    fn sampling_params_default() {
        let p = SamplingParams::default();
        assert!((p.temperature - 1.0).abs() < f32::EPSILON);
        assert!((p.top_p - 1.0).abs() < f32::EPSILON);
        assert!(p.top_k.is_none());
        assert!(p.min_p.is_none());
        assert!(!p.has_penalties());
    }

    #[test]
    fn sampling_params_has_penalties() {
        let mut p = SamplingParams::default();
        assert!(!p.has_penalties());

        p.repetition_penalty = Some(1.0);
        assert!(!p.has_penalties(), "rep_penalty=1.0 should not count");

        p.repetition_penalty = Some(1.2);
        assert!(p.has_penalties());
    }

    // --- Top-k tests ---

    #[test]
    fn sample_top_k_limits_to_k_tokens() {
        // logits: [0, 0, 0, 100] -- greedy picks index 3
        // With top_k=2, temp=1.0: only the top 2 logit positions should be sampled.
        // index 3 (logit=100) dominates, so we should still get 3.
        let logits = Array::from_slice(&[0.0_f32, 0.0, 0.0, 100.0], &[1, 4]);
        let p = SamplingParams {
            temperature: 1.0,
            top_k: Some(2),
            ..SamplingParams::default()
        };
        let token = sample(&logits, &p).unwrap();
        let val: u32 = token.item();
        assert_eq!(val, 3);
    }

    #[test]
    fn sample_top_k_larger_than_vocab_is_no_op() {
        let logits = Array::from_slice(&[0.1_f32, 100.0, 0.0], &[1, 3]);
        let p = SamplingParams {
            temperature: 1.0,
            top_k: Some(100),
            ..SamplingParams::default()
        };
        let token = sample(&logits, &p).unwrap();
        assert_eq!(token.shape(), &[1]);
    }

    // --- Min-p tests ---

    #[test]
    fn sample_min_p_filters_low_probability() {
        // logits: [100, 0, 0, 0] -- token 0 has ~100% probability
        // min_p=0.5 should filter everything except token 0
        let logits = Array::from_slice(&[100.0_f32, 0.0, 0.0, 0.0], &[1, 4]);
        let p = SamplingParams {
            temperature: 1.0,
            min_p: Some(0.5),
            ..SamplingParams::default()
        };
        let token = sample(&logits, &p).unwrap();
        let val: u32 = token.item();
        assert_eq!(val, 0);
    }

    // --- Penalty tests ---

    #[test]
    fn apply_penalties_no_penalties_returns_clone() {
        let logits = Array::from_slice(&[1.0_f32, 2.0, 3.0], &[1, 3]);
        let result = apply_penalties(&logits, &[0, 1], &SamplingParams::default()).unwrap();
        mlx_rs::transforms::eval([&result]).unwrap();
        assert_eq!(result.as_slice::<f32>(), logits.as_slice::<f32>());
    }

    #[test]
    fn apply_penalties_empty_tokens_returns_clone() {
        let logits = Array::from_slice(&[1.0_f32, 2.0, 3.0], &[1, 3]);
        let p = SamplingParams {
            repetition_penalty: Some(2.0),
            ..SamplingParams::default()
        };
        let result = apply_penalties(&logits, &[], &p).unwrap();
        mlx_rs::transforms::eval([&result]).unwrap();
        assert_eq!(result.as_slice::<f32>(), logits.as_slice::<f32>());
    }

    #[test]
    fn apply_repetition_penalty() {
        let logits = Array::from_slice(&[4.0_f32, 2.0, 6.0], &[1, 3]);
        let p = SamplingParams {
            repetition_penalty: Some(2.0),
            ..SamplingParams::default()
        };
        let result = apply_penalties(&logits, &[0, 2], &p).unwrap();
        mlx_rs::transforms::eval([&result]).unwrap();
        let vals = result.as_slice::<f32>();
        // token 0 (positive, seen): 4.0 / 2.0 = 2.0
        // token 1 (positive, unseen): stays 2.0
        // token 2 (positive, seen): 6.0 / 2.0 = 3.0
        assert!((vals[0] - 2.0).abs() < 1e-5);
        assert!((vals[1] - 2.0).abs() < 1e-5);
        assert!((vals[2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn apply_repetition_penalty_negative_logits() {
        let logits = Array::from_slice(&[-4.0_f32, 2.0, -6.0], &[1, 3]);
        let p = SamplingParams {
            repetition_penalty: Some(2.0),
            ..SamplingParams::default()
        };
        let result = apply_penalties(&logits, &[0, 2], &p).unwrap();
        mlx_rs::transforms::eval([&result]).unwrap();
        let vals = result.as_slice::<f32>();
        // token 0 (negative, seen): -4.0 * 2.0 = -8.0 (more negative = less likely)
        // token 1 (positive, unseen): stays 2.0
        // token 2 (negative, seen): -6.0 * 2.0 = -12.0 (more negative = less likely)
        assert!((vals[0] - (-8.0)).abs() < 1e-5);
        assert!((vals[1] - 2.0).abs() < 1e-5);
        assert!((vals[2] - (-12.0)).abs() < 1e-5);
    }

    #[test]
    fn apply_frequency_penalty() {
        let logits = Array::from_slice(&[4.0_f32, 2.0, 6.0], &[1, 3]);
        let p = SamplingParams {
            frequency_penalty: Some(1.0),
            ..SamplingParams::default()
        };
        // token 1 appears twice
        let result = apply_penalties(&logits, &[1, 1, 2], &p).unwrap();
        mlx_rs::transforms::eval([&result]).unwrap();
        let vals = result.as_slice::<f32>();
        // token 0: stays 4.0
        // token 1: 2.0 - 1.0*2 = 0.0
        // token 2: 6.0 - 1.0*1 = 5.0
        assert!((vals[0] - 4.0).abs() < 1e-5);
        assert!((vals[1]).abs() < 1e-5);
        assert!((vals[2] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn apply_presence_penalty() {
        let logits = Array::from_slice(&[4.0_f32, 2.0, 6.0], &[1, 3]);
        let p = SamplingParams {
            presence_penalty: Some(1.5),
            ..SamplingParams::default()
        };
        let result = apply_penalties(&logits, &[0, 0, 2], &p).unwrap();
        mlx_rs::transforms::eval([&result]).unwrap();
        let vals = result.as_slice::<f32>();
        // token 0: 4.0 - 1.5 = 2.5
        // token 1: stays 2.0
        // token 2: 6.0 - 1.5 = 4.5
        assert!((vals[0] - 2.5).abs() < 1e-5);
        assert!((vals[1] - 2.0).abs() < 1e-5);
        assert!((vals[2] - 4.5).abs() < 1e-5);
    }

    // --- AnyCache::trim_by tests ---

    #[test]
    fn any_cache_trim_by_kv_dispatches_to_each_layer() {
        // Two KV layers, both at offset 0; trim_by saturates to 0.
        // Verifies the dispatcher iterates None and Some(_) layers without panic.
        let mut cache = AnyCache::KV(vec![
            Some(cache::SteppingKeyValueCache::new()),
            None,
            Some(cache::SteppingKeyValueCache::new()),
        ]);
        cache.trim_by(5);
        if let AnyCache::KV(layers) = &cache {
            assert_eq!(layers.len(), 3);
            for layer in layers.iter().flatten() {
                assert_eq!(layer.offset(), 0);
            }
        } else {
            panic!("expected KV variant");
        }
    }

    #[test]
    fn any_cache_trim_by_hybrid_skips_arrays_layers() {
        // Hybrid mixes LayerCache::KV (trimmable) and LayerCache::Arrays (recurrent,
        // intentionally untouched). Verifies the dispatcher reaches into KV layers
        // and leaves Arrays alone.
        let mut arrays = qwen3_next::ArraysCache::new();
        arrays.offset = 7;
        let mut cache = AnyCache::Hybrid(vec![
            Some(LayerCache::KV(cache::SteppingKeyValueCache::new())),
            Some(LayerCache::Arrays(arrays)),
            None,
        ]);
        cache.trim_by(3);
        if let AnyCache::Hybrid(layers) = &cache {
            assert_eq!(layers.len(), 3);
            // KV layer trimmed (saturated at 0 since starting offset was 0)
            if let Some(LayerCache::KV(kv)) = layers.first().and_then(|l| l.as_ref()) {
                assert_eq!(kv.offset(), 0);
            } else {
                panic!("expected first layer to be KV variant");
            }
            // Arrays layer offset unchanged (recurrent state, can't trim by offset)
            if let Some(LayerCache::Arrays(a)) = layers.get(1).and_then(|l| l.as_ref()) {
                assert_eq!(a.offset, 7, "Arrays layer offset must NOT be trimmed");
            } else {
                panic!("expected second layer to be Arrays variant");
            }
        } else {
            panic!("expected Hybrid variant");
        }
    }

    #[test]
    fn any_cache_checkpoint_uses_trim_for_kv_and_clone_for_hybrid() {
        let kv = AnyCache::KV(vec![Some(cache::SteppingKeyValueCache::new())]);
        assert!(kv.checkpoint_for_rollback().is_none());

        let hybrid = AnyCache::Hybrid(vec![Some(LayerCache::KV(
            cache::SteppingKeyValueCache::new(),
        ))]);
        assert!(hybrid.checkpoint_for_rollback().is_some());
    }
}
