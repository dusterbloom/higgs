//! Inkling 2 (Thinking Machines Lab) — attention-residual MoE decoder,
//! ported from the Apple mlx-lm implementation (PR ml-explore/mlx-lm#2061,
//! `mlx_lm/models/inkling2/`). Serves `inkling2_loop` checkpoints such as
//! Inkling 2 Mini via `registry::runtime_family`.
//!
//! Architecture notes that are not obvious from the code:
//!
//! * There is **no RoPE**. Positions enter only through (a) a per-head
//!   relative-position bias table `rel_logits_proj` of width `rel_extent`
//!   indexed by clipped query−key distance, and (b) for global (non-sliding)
//!   layers a log-scaled amplification `tau` that multiplies q and the
//!   relative states, growing with absolute position.
//! * The residual stream is **block-attention-residual**: a running stack
//!   `block_states` of `unweighted_rms_norm` snapshots is appended at every
//!   block boundary (layer % `n_layers_per_attn_res_block` == 0), and each
//!   layer mixes its MLP input from that stack with a learned query
//!   ([`BlockAttentionResidual`]). Non-boundary layers add the classic
//!   residual before the MLP; boundary layers do not add the block residual
//!   at all — the normed post-attention stream alone feeds the mixer. Local
//!   (sliding) layers load an `attention_input` query per the checkpoint but
//!   do not use it (reference behavior); only global layers consume the
//!   3-query block-mixed attention input.
//! * Every layer carries four **short convolutions** (k/v pre-attention plus
//!   post-attention and post-MLP), each `(conv(x) + x) / sqrt(K+1)`. Global
//!   layers use per-head *dynamic* conv weights for k/v
//!   (`static_weight + weight_proj(input)` per head).
//! * Each attention has a per-head **sink logit** (`sink_proj`): an extra
//!   softmax column that receives no value. We realize it exactly by
//!   appending one zero key/value column to the cache and setting its mask
//!   entry to the sink logit — softmax normalization sees the sink, the
//!   output does not (equivalent to the reference's extra-column softmax).
//! * The MoE router selects experts on `sigmoid(logits) +
//!   e_score_correction_bias` but weights them by the *unbiased* sigmoid
//!   scores, renormalized and scaled by `route_scale`. Expert `w13` rows
//!   alternate gate/up — the interleaving is kept in one `gate_up_proj`
//!   matmul and split at the activation, exactly like the reference.
//! * Layer storage is split `local_layers` / `global_layers` (mlx-rs modules
//!   don't derive over enums); `schedule` restores execution order and the
//!   loader maps absolute layer indices onto the split vectors.
//!
//! The released `loop_config` (core layers executed several times) is ignored
//! by the reference MLX implementation: checkpoints are served as
//! `num_hidden_layers` single-pass layers. We match that behavior.

use std::path::{Path, PathBuf};

use mlx_rs::{
    Array, Dtype,
    builder::Builder,
    error::Exception,
    fast,
    macros::ModuleParameters,
    module::{Module, ModuleParameters, ModuleParametersExt, Param},
    nn,
    ops::{
        self,
        indexing::{IndexOp, TryIndexMutOp},
    },
};
use serde::Deserialize;

use crate::{
    cache::{KeyValueCache, SteppingKeyValueCache},
    error::ModelError,
    quant_config::QuantizationSettings,
    quant_mode::{QuantMode, gather_qmm_mode},
    qwen3_next::{QEmbedding, QLinear},
};

#[path = "inkling2_decode_attention.rs"]
mod decode_attention;
#[path = "inkling2_moe_kernels.rs"]
mod moe_kernels;
#[path = "inkling2_verify_experts.rs"]
mod verify_experts;

// ---------------------------------------------------------------------------
// Args
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2TextArgs {
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub vocab_size: i32,
    #[serde(default)]
    pub unpadded_vocab_size: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub swa_num_attention_heads: i32,
    pub swa_num_key_value_heads: i32,
    pub swa_head_dim: i32,
    pub sliding_window_size: i32,
    pub local_layer_ids: Vec<i32>,
    pub d_rel: i32,
    pub rel_extent: i32,
    pub log_scaling_n_floor: i32,
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub sconv_kernel_size: i32,
    pub n_layers_per_attn_res_block: i32,
    pub n_routed_experts: i32,
    pub num_experts_per_tok: i32,
    pub intermediate_size: i32,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub final_logit_softcapping: f32,
    /// Loop schedule (original `loop_config`). `None` = single-pass (the
    /// 2061-style layout); when present the core span `[core_start, core_end)`
    /// executes `num_passes` times per token with cross-pass message gates.
    #[serde(default)]
    pub loop_config: Option<InklingLoopConfig>,
}

/// `loop_config` from the checkpoint: `core_start`, `core_end`, `num_passes`,
/// `gate_rank` and the variable-loop checkpoint marker.
#[derive(Debug, Clone, Deserialize)]
pub struct InklingLoopConfig {
    pub core_start: i32,
    pub core_end: i32,
    pub num_passes: i32,
    pub gate_rank: i32,
    #[serde(default)]
    pub is_varloop: bool,
}

impl Inkling2TextArgs {
    fn is_local(&self, layer: i32) -> bool {
        self.local_layer_ids.iter().any(|&i| i == layer)
    }

    /// Execution order: `true` = local (sliding) layer at this position.
    fn schedule(&self) -> Vec<bool> {
        (0..self.num_hidden_layers).map(|i| self.is_local(i)).collect()
    }

    fn is_core(&self, layer: i32) -> bool {
        self.loop_config
            .as_ref()
            .is_some_and(|l| (l.core_start..l.core_end).contains(&layer))
    }

    /// Layer indices in execution order: prelude + core × passes + postlude.
    /// Without `loop_config` this is just `0..num_hidden_layers`.
    fn visits(&self) -> Vec<i32> {
        let n = self.num_hidden_layers;
        let Some(loop_cfg) = &self.loop_config else {
            return (0..n).collect();
        };
        let mut visits = Vec::with_capacity(usize::try_from(n).unwrap_or(0));
        visits.extend(0..loop_cfg.core_start);
        for _ in 0..loop_cfg.num_passes {
            visits.extend(loop_cfg.core_start..loop_cfg.core_end);
        }
        visits.extend(loop_cfg.core_end..n);
        visits
    }

    /// Block-boundary indices strictly before the loop core: the slice of
    /// `block_states` that survives into each pass's message bank reference
    /// (`block_states[prelude_blocks + 1 ..]` in the reference).
    fn prelude_block_count(&self) -> usize {
        let core_start = self
            .loop_config
            .as_ref()
            .map_or(self.num_hidden_layers, |l| l.core_start);
        (0..core_start)
            .filter(|i| i % self.n_layers_per_attn_res_block == 0)
            .count()
    }
}

// ---------------------------------------------------------------------------
// Vision (stage 2): ported from mlx_lm/models/inkling2/vision.py (PR #2086).
// The tower is dense BF16 in released checkpoints; linears carry real biases
// (unlike the quantized text path), so a small dense linear is used.
// ---------------------------------------------------------------------------

/// `vision_config` defaults mirror the reference `VisionArgs` dataclass.
#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2VisionArgs {
    #[serde(default = "vis_hidden")]
    pub hidden_size: i32,
    #[serde(default = "vis_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "vis_heads")]
    pub num_attention_heads: i32,
    #[serde(default = "vis_channels")]
    pub num_channels: i32,
    #[serde(default = "vis_patch")]
    pub native_patch_size: i32,
    #[serde(default = "vis_merge")]
    pub adapter_merge_size: i32,
    #[serde(default = "vis_grid")]
    pub posemb_grid_size: i32,
    #[serde(default = "vis_proj_hidden")]
    pub projection_hidden_dim: i32,
    #[serde(default)]
    pub projector_bias: bool,
    #[serde(default = "vis_mlp_ratio")]
    pub mlp_ratio: f32,
    #[serde(default = "vis_ln_eps")]
    pub layer_norm_eps: f32,
    #[serde(default = "vis_theta")]
    pub rope_theta: f32,
}

fn vis_hidden() -> i32 { 1024 }
fn vis_layers() -> i32 { 23 }
fn vis_heads() -> i32 { 16 }
fn vis_channels() -> i32 { 3 }
fn vis_patch() -> i32 { 20 }
fn vis_merge() -> i32 { 2 }
fn vis_grid() -> i32 { 32 }
fn vis_proj_hidden() -> i32 { 4096 }
fn vis_mlp_ratio() -> f32 { 4.0 }
fn vis_ln_eps() -> f32 { 1e-5 }
fn vis_theta() -> f32 { 10_000.0 }

impl Inkling2VisionArgs {
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }
    pub fn intermediate_size(&self) -> i32 {
        (self.hidden_size as f32 * self.mlp_ratio) as i32
    }
}

/// Dense linear whose bias is an empty `[0]` placeholder when the checkpoint
/// carries none (the same convention as `QLinear`'s aux params).
#[derive(Debug, Clone, ModuleParameters)]
pub(crate) struct VisLinear {
    #[param]
    pub(crate) weight: Param<Array>,
    #[param]
    pub(crate) bias: Param<Array>,
}

impl VisLinear {
    pub(crate) fn new(out: i32, input: i32, bias: bool) -> Self {
        let _ = (out, input, bias); // shapes come from the checkpoint
        Self {
            weight: empty_param(),
            // [0] = the checkpoint carries no bias (projector, patch embed).
            bias: Param::new(Array::from_slice::<f32>(&[], &[0])),
        }
    }

    pub(crate) fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let dtype = x.dtype();
        let w = self.weight.as_dtype(dtype)?.transpose_axes(&[1, 0])?; // [in, out]
        let mut y = x.matmul(&w)?;
        if self.bias.size() > 0 {
            y = y.add(&self.bias.as_dtype(dtype)?)?;
        }
        Ok(y)
    }
}

/// `gelu` in f32, cast back (reference `_precise_gelu`).
fn precise_gelu(x: &Array) -> Result<Array, Exception> {
    Ok(nn::gelu(&x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
}

/// Bilinearly interpolated 2D position embedding for a (gh, gw) patch grid
/// (reference `VisionEmbeddings`): 2x2 taps into the posemb table with
/// bilinear weights, summed.
fn bilinear_posemb(
    table: &Array,
    row: &Array,
    col: &Array,
    grid_h: i32,
    grid_w: i32,
) -> Result<Array, Exception> {
    let side = (table.dim(0) as f32).sqrt() as i32; // table is [grid^2, hidden]
    let grid_h = grid_h.max(1);
    let grid_w = grid_w.max(1);
    let taps = |index: &Array, size: i32| -> Result<(Array, Array), Exception> {
        let src = index
            .as_dtype(Dtype::Float32)?
            .add(Array::from_f32(0.5))?
            .multiply(Array::from_f32(side as f32 / size as f32))?
            .subtract(Array::from_f32(0.5))?;
        let two = ops::broadcast_to(
            &Array::from_slice::<f32>(&[0.0, 1.0], &[2]),
            &[src.dim(0), 2],
        )?;
        let taps = src.floor()?.expand_dims(-1)?.add(&two)?;
        let weights = ops::maximum(
            &src.expand_dims(-1)?.subtract(&taps)?.abs()?.subtract(Array::from_f32(1.0))?.negative()?,
            &Array::from_f32(0.0),
        )?;
        let taps = ops::clip(&taps, (0.0, (side - 1) as f32))?.as_dtype(Dtype::Int32)?;
        Ok((taps, weights))
    };
    let (row_taps, row_w) = taps(row, grid_h)?;
    let (col_taps, col_w) = taps(col, grid_w)?;
    // interp_indices [N, 2, 2] = row_taps[:,:,None]*side + col_taps[:,None,:]
    let indices = row_taps
        .expand_dims(-1)?
        .multiply(Array::from_f32(side as f32))?
        .add(&col_taps.expand_dims(-2)?)?
        .reshape(&[-1, 4])?;
    let weights = row_w
        .expand_dims(-1)?
        .multiply(&col_w.expand_dims(-2)?)?
        .reshape(&[-1, 4, 1])?;
    let n = indices.dim(0);
    let flat = indices.reshape(&[-1])?.as_dtype(Dtype::Uint32)?;
    let hidden = table.dim(1);
    let rows = table
        .take_axis(&flat, 0)?
        .as_dtype(Dtype::Float32)?
        .reshape(&[n, 4, hidden])?;
    rows.multiply(&weights)?.sum_axes(&[1], false)
}

#[derive(Debug, Clone, ModuleParameters)]
struct VisionAttention {
    #[param]
    q_proj: VisLinear,
    #[param]
    k_proj: VisLinear,
    #[param]
    v_proj: VisLinear,
    #[param]
    out_proj: VisLinear,
    num_heads: i32,
    scale: f32,
}

impl VisionAttention {
    fn forward(&self, x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
        let n = x.dim(0);
        let heads = self.num_heads;
        let shape = [n, heads, -1];
        let q = self.q_proj.forward(x)?.reshape(&shape)?;
        let k = self.k_proj.forward(x)?.reshape(&shape)?;
        let v = self.v_proj.forward(x)?.reshape(&shape)?;
        // Interleaved-pair rotary (reference `_apply_rotary_pos_emb_vision`):
        // each adjacent (x0, x1) pair rotates by (cos, sin); cos/sin arrive
        // as [N, D] and broadcast over heads as [N, 1, D].
        let rotate = |t: &Array| -> Result<Array, Exception> {
            let states = t.as_dtype(Dtype::Float32)?;
            let pairs = states.reshape(&[n, heads, -1, 2])?;
            let x0 = pairs.index((.., .., .., 0));
            let x1 = pairs.index((.., .., .., 1));
            // Interleave (-x1, x0) per pair: concat on the last axis then
            // flatten (ops::stack would insert a leading axis instead).
            let rot_parts = [
                x1.negative()?.expand_dims(-1)?,
                x0.expand_dims(-1)?,
            ];
            let rotated =
                ops::concatenate_axis(&rot_parts.iter().collect::<Vec<_>>(), -1)?
                    .reshape(states.shape())?;
            states
                .multiply(&cos.expand_dims(1)?)?
                .add(&rotated.multiply(&sin.expand_dims(1)?)?)?
                .as_dtype(t.dtype())
        };
        let q = rotate(&q)?;
        let k = rotate(&k)?;
        let q = q.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let k = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let v = v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let out = fast::scaled_dot_product_attention(&q, &k, &v, self.scale, None, None)?;
        let out = out.index(0).transpose_axes(&[1, 0, 2])?.reshape(&[n, -1])?;
        self.out_proj.forward(&out)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct VisionEncoderLayer {
    #[param]
    self_attn: VisionAttention,
    #[param]
    mlp_fc1: VisLinear,
    #[param]
    mlp_fc2: VisLinear,
    #[param]
    layernorm_before: nn::LayerNorm,
    #[param]
    layernorm_after: nn::LayerNorm,
    #[param]
    lambda_1: Param<Array>,
    #[param]
    lambda_2: Param<Array>,
}

impl VisionEncoderLayer {
    fn forward(&mut self, x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
        let attn = self.self_attn.forward(&self.layernorm_before.forward(x)?, cos, sin)?;
        let x = x.add(&attn.multiply(&self.lambda_1)?)?;
        let mlp = self.mlp_fc2.forward(&precise_gelu(&self.mlp_fc1.forward(&self.layernorm_after.forward(&x)?)?)?)?;
        x.add(&mlp.multiply(&self.lambda_2)?)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
pub struct VisionTower {
    #[param]
    patch_embedding: VisLinear,
    #[param]
    position_embedding: Param<Array>, // [grid^2, hidden]
    #[param]
    class_embedding: Param<Array>,    // [hidden]
    #[param]
    cls_position_embedding: Param<Array>,
    #[param]
    pre_layernorm: nn::LayerNorm,
    #[param]
    layers: Vec<VisionEncoderLayer>,
    #[param]
    merger_linear_1: VisLinear,
    #[param]
    merger_linear_2: VisLinear,
    args: Inkling2VisionArgs,
    text_hidden_size: i32,
    inv_freq: Option<Array>, // [head_dim/2] f32, derived once
}

impl VisionTower {
    fn new(args: Inkling2VisionArgs, text_hidden_size: i32) -> Self {
        Self {
            patch_embedding: VisLinear::new(args.hidden_size, args.num_channels * args.native_patch_size * args.native_patch_size, false),
            position_embedding: empty_param(),
            class_embedding: empty_param(),
            cls_position_embedding: empty_param(),
            pre_layernorm: nn::LayerNormBuilder::new(args.hidden_size)
                .eps(args.layer_norm_eps)
                .build()
                .unwrap_or_else(|_| unreachable!("static layer norm params")),
            layers: (0..args.num_hidden_layers)
                .map(|_| VisionEncoderLayer {
                    self_attn: VisionAttention {
                        q_proj: VisLinear::new(args.hidden_size, args.hidden_size, true),
                        k_proj: VisLinear::new(args.hidden_size, args.hidden_size, true),
                        v_proj: VisLinear::new(args.hidden_size, args.hidden_size, true),
                        out_proj: VisLinear::new(args.hidden_size, args.hidden_size, true),
                        num_heads: args.num_attention_heads,
                        scale: (args.head_dim() as f32).powf(-0.5),
                    },
                    mlp_fc1: VisLinear::new(args.intermediate_size(), args.hidden_size, true),
                    mlp_fc2: VisLinear::new(args.hidden_size, args.intermediate_size(), true),
                    layernorm_before: nn::LayerNormBuilder::new(args.hidden_size)
                        .eps(args.layer_norm_eps)
                        .build()
                        .unwrap_or_else(|_| unreachable!("static layer norm params")),
                    layernorm_after: nn::LayerNormBuilder::new(args.hidden_size)
                        .eps(args.layer_norm_eps)
                        .build()
                        .unwrap_or_else(|_| unreachable!("static layer norm params")),
                    lambda_1: empty_param(),
                    lambda_2: empty_param(),
                })
                .collect(),
            merger_linear_1: VisLinear::new(
                args.projection_hidden_dim,
                args.adapter_merge_size * args.adapter_merge_size * args.hidden_size,
                args.projector_bias,
            ),
            merger_linear_2: VisLinear::new(
                text_hidden_size,
                args.projection_hidden_dim,
                args.projector_bias,
            ),
            args,
            text_hidden_size,
            inv_freq: None,
        }
    }

    fn freqs(&mut self) -> Result<Array, Exception> {
        if let Some(f) = &self.inv_freq {
            return Ok(f.clone());
        }
        let dims = self.args.head_dim() / 2;
        let mut vals = Vec::with_capacity(usize::try_from((dims / 2).max(1)).unwrap_or(1));
        let mut i = 0;
        while i < dims {
            vals.push(self.args.rope_theta.powf(-(i as f32) / (dims as f32)));
            i += 2;
        }
        let f = Array::from_slice(&vals, &[vals.len() as i32]);
        self.inv_freq = Some(f.clone());
        Ok(f)
    }

    /// cos/sin for (row, col) positions: `[N, head_dim]` f32, W then H,
    /// each frequency repeated twice (interleaved pairs).
    fn rope_tables(
        &mut self,
        row: &Array,
        col: &Array,
    ) -> Result<(Array, Array), Exception> {
        let inv = self.freqs()?;
        let mk = |pos: &Array| -> Result<Array, Exception> {
            Ok(pos
                .as_dtype(Dtype::Float32)?
                .expand_dims(-1)?
                .multiply(&inv)?)
        };
        let freqs_w = mk(col)?;
        let freqs_h = mk(row)?;
        let freqs = ops::concatenate_axis(&[&freqs_w, &freqs_h], -1)?;
        let freqs = ops::repeat_axis::<f32>(freqs, 2, -1)?;
        Ok((ops::cos(&freqs)?, ops::sin(&freqs)?))
    }

    /// Embeddings stage on a pre-projected patch tensor (test hook).
    fn embeddings_stage(
        &mut self,
        patch_emb: &Array,
        grid_h: i32,
        grid_w: i32,
        merge: i32,
    ) -> Result<Array, Exception> {
        let (row, col) = Self::grid_positions(grid_h, grid_w, merge)?;
        let pos = bilinear_posemb(&self.position_embedding, &row, &col, grid_h, grid_w)?;
        let patch_emb = patch_emb.add(&pos.as_dtype(patch_emb.dtype())?)?;
        let cls = self
            .class_embedding
            .add(&self.cls_position_embedding)?
            .as_dtype(patch_emb.dtype())?
            .expand_dims(0)?;
        ops::concatenate_axis(&[&cls, &patch_emb], 0)
    }

    /// Rope tables for a rows x cols merge grid (test hook).
    fn rope_for(
        &mut self,
        rows: i32,
        cols: i32,
        merge: i32,
    ) -> Result<(Array, Array), Exception> {
        let (row, col) = Self::grid_positions(rows * merge, cols * merge, merge)?;
        let one = Array::from_slice::<i32>(&[1], &[1]);
        let row_pos =
            ops::concatenate_axis(&[&Array::from_slice::<i32>(&[0], &[1]), &row.add(&one)?], 0)?;
        let col_pos =
            ops::concatenate_axis(&[&Array::from_slice::<i32>(&[0], &[1]), &col.add(&one)?], 0)?;
        self.rope_tables(&row_pos, &col_pos)
    }

    /// Grid coordinates for the merge-block-major patch order.
    fn grid_positions(grid_h: i32, grid_w: i32, merge: i32) -> Result<(Array, Array), Exception> {
        let n = grid_h * grid_w;
        let i = ops::arange::<_, i32>(0, n, 1)?;
        let blocks_w = grid_w / merge;
        let m = Array::from_f32(merge as f32);
        let f = |v: f32| Array::from_f32(v);
        let row = i
            .as_dtype(Dtype::Float32)?
            .divide(f((merge * merge * blocks_w) as f32))?
            .floor()?
            .multiply(m.clone())?
            .add(&i.as_dtype(Dtype::Float32)?.divide(m.clone())?.floor()?.remainder(&Array::from_f32(merge as f32))?)?;
        let col = i
            .as_dtype(Dtype::Float32)?
            .divide(f((merge * merge) as f32))?
            .floor()?
            .remainder(&f(blocks_w as f32))?
            .multiply(m)?
            .add(&i.as_dtype(Dtype::Float32)?.remainder(&f(merge as f32))?)?;
        Ok((row.as_dtype(Dtype::Int32)?, col.as_dtype(Dtype::Int32)?))
    }

    /// Encode one padded image canvas `[3, H, W]` (H, W multiples of the
    /// block size) into `[rows*cols, text_hidden]` merged feature rows.
    pub fn encode(&mut self, pixels: &Array) -> Result<Array, Exception> {
        let (p, m) = (self.args.native_patch_size, self.args.adapter_merge_size);
        let c = self.args.num_channels;
        let (h, w) = (pixels.dim(1), pixels.dim(2));
        let rows = h / (p * m);
        let cols = w / (p * m);
        // (C, H, W) -> merge blocks in raster order, then patches per block.
        let patches = pixels
            .transpose_axes(&[1, 2, 0])? // (H, W, C)
            .reshape(&[rows, m, p, cols, m, p, c])?
            .transpose_axes(&[0, 3, 1, 4, 2, 5, 6])?
            .reshape(&[-1, p * p * c])?;
        let dtype = self.patch_embedding.weight.dtype();

        // Patch projection + interpolated position embedding.
        let patch_emb = self.patch_embedding.forward(&patches.as_dtype(dtype)?)?;
        let (row, col) = Self::grid_positions(rows * m, cols * m, m)?;
        let pos = bilinear_posemb(
            &self.position_embedding,
            &row,
            &col,
            rows * m,
            cols * m,
        )?;
        let patch_emb = patch_emb.add(&pos.as_dtype(patch_emb.dtype())?)?;

        // CLS token (class + cls-position embeddings).
        let cls = self
            .class_embedding
            .add(&self.cls_position_embedding)?
            .as_dtype(patch_emb.dtype())?
            .expand_dims(0)?;
        let hidden_states = ops::concatenate_axis(&[&cls, &patch_emb], 0)?;
        let hidden_states = self.pre_layernorm.forward(&hidden_states)?;

        // 2D rope: CLS at (0, 0), patches at 1-based grid coordinates.
        let one = Array::from_slice::<i32>(&[1], &[1]);
        let row_pos = ops::concatenate_axis(
            &[&Array::from_slice::<i32>(&[0], &[1]), &row.add(&one)?],
            0,
        )?;
        let col_pos = ops::concatenate_axis(
            &[&Array::from_slice::<i32>(&[0], &[1]), &col.add(&one)?],
            0,
        )?;
        let (cos, sin) = self.rope_tables(&row_pos, &col_pos)?;
        let mut h = hidden_states;
        for layer in &mut self.layers {
            h = layer.forward(&h, &cos, &sin)?;
        }
        // Drop CLS; each merged token is m^2 consecutive patch states.
        let patch_states = h.index((1_i32.., ..)).reshape(&[rows * cols, -1])?;
        let merged = self.merger_linear_2.forward(&precise_gelu(
            &self.merger_linear_1.forward(&patch_states)?,
        )?)?;
        Ok(merged)
    }
}

/// Top-level checkpoint args. `vision_config` present => build the tower.
#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2Args {
    #[serde(default)]
    pub model_type: String,
    pub text_config: Inkling2TextArgs,
    /// Present in multimodal checkpoints; text-only serving for now. The
    /// vision tower weights are skipped at load (with a log line).
    #[serde(default)]
    pub vision_config: Option<serde_json::Value>,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: i32,
}

fn default_image_token_id() -> i32 {
    200_054
}

// ---------------------------------------------------------------------------
// Small shared math
// ---------------------------------------------------------------------------

/// RMS norm without an affine weight, in f32 (reference
/// `unweighted_rms_norm` / `mx.fast.rms_norm(x, None, eps)`).
fn rms_norm_no_weight(x: &Array, eps: f32) -> Result<Array, Exception> {
    let x32 = x.as_dtype(Dtype::Float32)?;
    let count = x32.dim(-1) as f32;
    let mean = x32
        .square()?
        .sum_axes(&[-1], true)?
        .divide(Array::from_f32(count))?;
    let inv = mean.add(Array::from_f32(eps))?.rsqrt()?;
    x32.multiply(&inv)
}

/// `x * scale`, then scale rows to L2 norm <= threshold (reference `_l2_clip`).
/// `scale` is a learnable per-(head,dim) matrix or the scalar 1.
fn l2_clip(x: &Array, scale: &Array, threshold: f32) -> Result<Array, Exception> {
    let states = x.as_dtype(Dtype::Float32)?.multiply(scale)?;
    let norm = states
        .square()?
        .sum_axes(&[-1], true)?
        .sqrt()?
        .add(Array::from_f32(1e-6))?;
    let factor = ops::minimum(
        &Array::from_f32(threshold).divide(&norm)?,
        &Array::from_f32(1.0),
    )?;
    states.multiply(&factor)
}

/// `tanh(g/c_g)*c_g * sigmoid(g) * tanh(u/c_u)*c_u` in f32. Note the gate is
/// *not* silu: sigmoid of the raw gate multiplies both softcapped factors.
fn softcapped_swiglu(
    gate: &Array,
    up: &Array,
    gate_cap: f32,
    up_cap: f32,
) -> Result<Array, Exception> {
    let g = gate.as_dtype(Dtype::Float32)?;
    let u = up.as_dtype(Dtype::Float32)?;
    let g_cap = Array::from_f32(gate_cap);
    let u_cap = Array::from_f32(up_cap);
    let g_capped = ops::tanh(&g.divide(&g_cap)?)?.multiply(&g_cap)?;
    let u_capped = ops::tanh(&u.divide(&u_cap)?)?.multiply(&u_cap)?;
    g_capped.multiply(&nn::sigmoid(&g)?)?.multiply(&u_capped)
}

fn linear(
    q: &QuantizationSettings,
    path: &str,
    in_features: i32,
    out_features: i32,
) -> Result<QLinear, Exception> {
    let t = q.resolve(path);
    if t.bits() == 0 {
        // Unquantized checkpoint (or test construction): real dense dims so
        // the module can forward before weight loading (transformer.rs
        // precedent). Quantized stays a placeholder until the loader fills it.
        QLinear::dense(in_features, out_features)
    } else {
        QLinear::new(t.group_size(), t.bits())
    }
}

fn rms_norm(dim: i32, eps: f32) -> Result<nn::RmsNorm, Exception> {
    nn::RmsNormBuilder::new(dim).eps(eps).build()
}

fn empty_param() -> Param<Array> {
    Param::new(Array::from_slice::<f32>(&[], &[0]))
}

fn f32_positions(start: i32, len: i32) -> Result<Array, Exception> {
    let data: Vec<f32> = (0..len).map(|i| (start + i) as f32).collect();
    Ok(Array::from_slice::<f32>(&data, &[len]))
}

// ---------------------------------------------------------------------------
// Convolutions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, ModuleParameters)]
struct ConvWeight {
    #[param]
    weight: Param<Array>,
}

/// Static depthwise causal short convolution:
/// `out = (conv1d_dw(padded(x)) + x) / sqrt(K+1)`.
///
/// Taps are precomputed f32 `[K, D]` from the stored MLX `Conv1d` weight
/// `[D, 1, K]`; accumulation is f32 shifted multiply-adds. (The reference
/// runs `nn.Conv1d` in the weight dtype; skipping the window's bf16 rounding
/// keeps us inside the reference's own tolerance — cf. the lfm2 parity note
/// on f32 tap accumulation.)
#[derive(Debug, Clone, ModuleParameters)]
struct ShortConvolution {
    #[param]
    conv1d: ConvWeight,
    kernel: i32,
    taps: Option<Array>,
}

impl ShortConvolution {
    fn new(kernel: i32) -> Self {
        Self {
            conv1d: ConvWeight {
                weight: empty_param(),
            },
            kernel,
            taps: None,
        }
    }

    fn taps(&mut self) -> Result<Array, Exception> {
        if let Some(t) = &self.taps {
            return Ok(t.clone());
        }
        // [D, 1, K] -> [D, K] -> [K, D], f32.
        let taps = self
            .conv1d
            .weight
            .reshape(&[-1, self.kernel])?
            .transpose_axes(&[1, 0])?
            .as_dtype(Dtype::Float32)?;
        self.taps = Some(taps.clone());
        Ok(taps)
    }

    /// `x: [B, L, D]`, `state: [B, K-1, D]` f32 or None. Returns
    /// `(out, window)` — the window is the f32 padded `[B, L+K-1, D]`;
    /// the caller keeps its last `K-1` rows as the next state.
    fn forward(&mut self, x: &Array, state: Option<&Array>) -> Result<(Array, Array), Exception> {
        let (k, len) = (self.kernel, x.dim(1));
        let taps = self.taps()?;
        let x32 = x.as_dtype(Dtype::Float32)?;
        let window = match state {
            Some(s) => ops::concatenate_axis(&[s, &x32], 1)?,
            None => {
                let zeros = ops::zeros_dtype(&[x.dim(0), k - 1, x.dim(2)], Dtype::Float32)?;
                ops::concatenate_axis(&[&zeros, &x32], 1)?
            }
        };
        let mut out = window.index((.., 0..len, ..)).multiply(taps.index(0))?;
        for i in 1..k {
            out = out.add(
                window
                    .index((.., i..i + len, ..))
                    .multiply(taps.index(i))?,
            )?;
        }
        let denom = Array::from_f32((f64::from(k) + 1.0).sqrt() as f32);
        let out = out.add(&x32)?.divide(&denom)?.as_dtype(x.dtype())?;
        Ok((out, window))
    }

    /// Keep the last `K-1` rows of a returned window as the next state.
    fn keep_state(&self, window: &Array) -> Result<Array, Exception> {
        Ok(window.index((.., (window.dim(1) - (self.kernel - 1)).., ..)))
    }
}

/// Per-head dynamic short convolution for the global layers:
/// weights = `static_weight + weight_proj(input)` per head,
/// `out = (Σ_k w·window + x) / sqrt(2K+1)`.
#[derive(Debug, Clone, ModuleParameters)]
struct DynamicShortConvolution {
    #[param]
    static_weight: Param<Array>, // [K, D]
    #[param]
    weight_proj: QLinear, // input_dims -> H*K
    kernel: i32,
    num_heads: i32,
}

impl DynamicShortConvolution {
    fn new(
        dims: i32,
        input_dims: i32,
        num_heads: i32,
        kernel: i32,
        q: &QuantizationSettings,
        path: &str,
    ) -> Result<Self, Exception> {
        Ok(Self {
            static_weight: empty_param(),
            weight_proj: linear(q, path, input_dims, num_heads * kernel)?,
            kernel,
            num_heads,
        })
    }

    /// `x: [B, L, D]` (projected k/v), `dynamic_input: [B, L, D_in]` (the
    /// layer input that produced it). Returns `(out, window)` as in
    /// [`ShortConvolution::forward`].
    fn forward(
        &mut self,
        x: &Array,
        dynamic_input: &Array,
        state: Option<&Array>,
    ) -> Result<(Array, Array), Exception> {
        let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2));
        let (k, h) = (self.kernel, self.num_heads);
        let per_head = d / h;

        let x32 = x.as_dtype(Dtype::Float32)?;
        let window = match state {
            Some(s) => ops::concatenate_axis(&[s, &x32], 1)?,
            None => {
                let zeros = ops::zeros_dtype(&[b, k - 1, d], Dtype::Float32)?;
                ops::concatenate_axis(&[&zeros, &x32], 1)?
            }
        };

        // Lagged views stacked on the last axis: [B, L, D, K] -> [B, L, H, D/H, K].
        let mut windows = Vec::with_capacity(k as usize);
        for lag in 0..k {
            let start = k - 1 - lag;
            windows.push(window.index((.., start..start + l, ..)));
        }
        // stack adds a leading axis: [K, B, L, D] -> [B, L, D, K].
        let windows = ops::stack(&windows.iter().collect::<Vec<_>>())?
            .transpose_axes(&[1, 2, 3, 0])?
            .reshape(&[b, l, h, per_head, k])?;

        // dynamic: [B, L, H, 1, K]; static: [K, D] -> [H, D/H, K].
        let dynamic = self
            .weight_proj
            .forward(dynamic_input)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[b, l, h, 1, k])?;
        let static_w = self
            .static_weight
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[1, 0])?
            .reshape(&[h, per_head, k])?;
        let weights = static_w.add(&dynamic)?;

        let out = windows.multiply(&weights)?.sum_axes(&[-1], false)?;
        let out = out.reshape(&[b, l, d])?;
        let denom = Array::from_f32((2.0 * f64::from(k) + 1.0).sqrt() as f32);
        let out = out.add(&x32)?.divide(&denom)?.as_dtype(x.dtype())?;
        Ok((out, window))
    }

    fn keep_state(&self, window: &Array) -> Result<Array, Exception> {
        Ok(window.index((.., (window.dim(1) - (self.kernel - 1)).., ..)))
    }
}

// ---------------------------------------------------------------------------
// Block attention residual
// ---------------------------------------------------------------------------

/// Depth attention of learned queries over the block stack plus the current
/// partial state (reference `_depth_attention`): softmax over the depth axis
/// in f32. `query`: `[Q, D]`; `block_states`: `[K, B, L, D]` f32 (optional);
/// returns `[B, L, Q, D]` f32.
fn depth_attention(
    block_states: Option<&Array>,
    partial: &Array,
    query: &Array,
) -> Result<Array, Exception> {
    let stacked = match block_states {
        Some(bs) => ops::concatenate_axis(&[bs, &partial.expand_dims(0)?], 0)?,
        None => partial.expand_dims(0)?,
    };
    // [N+1, B, L, D] -> [B, L, N+1, D]
    let d = stacked.dim(3);
    if std::env::var_os("HIGGS_INKLING_TRACE").is_some() {
        eprintln!("depth_attn stacked {:?} query {:?}", stacked.shape(), query.shape());
    }
    let stacked = stacked.transpose_axes(&[1, 2, 0, 3])?;
    let query = query.as_dtype(Dtype::Float32)?; // [Q, D]
    let logits = stacked.matmul(&query.transpose_axes(&[1, 0])?)?; // [B, L, N+1, Q]
    let logits = logits.multiply(Array::from_f32(1.0 / (f64::from(d) as f32).sqrt()))?;
    let weights = ops::softmax_axis(&logits, -2, true)?;
    // [B, L, Q, N+1] @ [B, L, N+1, D] -> [B, L, Q, D]
    weights.transpose_axes(&[0, 1, 3, 2])?.matmul(&stacked)
}

/// Learned queries `query: [Q, D]` (f32) attended over the depth stack
/// `[block_states (N, B, L, D); partial (B, L, D)]`: softmax over the depth
/// axis (keys double as values).
#[derive(Debug, Clone, ModuleParameters)]
struct BlockAttentionResidual {
    #[param]
    query: Param<Array>,
}

impl BlockAttentionResidual {
    fn new() -> Self {
        Self {
            query: empty_param(),
        }
    }

    /// Returns `[B, L, Q, D]` f32. The query is stored `[D]` for single
    /// (Q == 1) modules in released checkpoints and `[Q, D]` otherwise, so
    /// normalize to `[Q, D]` here.
    fn forward(
        &self,
        block_states: Option<&Array>,
        partial: &Array,
    ) -> Result<Array, Exception> {
        let dims = partial.dim(-1);
        let query = self.query.reshape(&[-1, dims])?;
        depth_attention(block_states, partial, &query)
    }

    /// `[B, L, D]` — the Q == 1 callers.
    fn single(&self, block_states: Option<&Array>, partial: &Array) -> Result<Array, Exception> {
        Ok(self.forward(block_states, partial)?.index((.., .., 0, ..)))
    }
}

/// One cross-pass message gate (reference `MessageGate`): a low-rank
/// forget/write controller over `[hidden, message]`.
///
/// `down_proj` runs in its checkpoint dtype (BF16); `forget`/`message`
/// projections run in f32 — the reference loader casts their weights — and
/// the combine `(1 - tanh(forget)) * h + tanh(write) * m` is f32.
#[derive(Debug, Clone, ModuleParameters)]
struct MessageGate {
    #[param]
    down_proj: QLinear,
    #[param]
    forget_gate_proj: QLinear,
    #[param]
    message_gate_proj: QLinear,
}

impl MessageGate {
    fn new(hidden: i32, rank: i32) -> Result<Self, Exception> {
        // Checkpoint keeps `down` in model dtype (bf16) and the rank-space
        // gates in f32; the loader preserves that split, so dense
        // construction mirrors it.
        let mut down = QLinear::dense(2 * hidden, rank)?;
        down.weight = Param::new(down.weight.as_dtype(Dtype::Bfloat16)?);
        let mut forget = QLinear::dense(rank, hidden)?;
        forget.weight = Param::new(forget.weight.as_dtype(Dtype::Float32)?);
        let mut message = QLinear::dense(rank, hidden)?;
        message.weight = Param::new(message.weight.as_dtype(Dtype::Float32)?);
        Ok(Self {
            down_proj: down,
            forget_gate_proj: forget,
            message_gate_proj: message,
        })
    }

    fn forward(&self, h: &Array, m: &Array) -> Result<Array, Exception> {
        let h_normed = rms_norm_no_weight(h, 1e-6)?;
        let m_normed = rms_norm_no_weight(m, 1e-6)?;
        let states = ops::concatenate_axis(&[&h_normed, &m_normed], -1)?; // [B, L, 2D]
        // `down` lives in the checkpoint's model dtype (bf16); forget/message
        // in f32 (reference MessageGate).
        let dtype = self.down_proj.weight.dtype();
        let states = self.down_proj.forward(&states.as_dtype(dtype)?)?;
        let states = states.as_dtype(Dtype::Float32)?;
        let forget = ops::tanh(&self.forget_gate_proj.forward(&states)?)?;
        let write = ops::tanh(&self.message_gate_proj.forward(&states)?)?;
        // (1 - forget) * h + write * m, in f32 (reference dtype promotion).
        let h32 = h.as_dtype(Dtype::Float32)?;
        let m32 = m.as_dtype(Dtype::Float32)?;
        forget
            .multiply(Array::from_f32(-1.0))?
            .add(Array::from_f32(1.0))?
            .multiply(&h32)?
            .add(&write.multiply(&m32)?)
    }
}

/// The four gates of one looped (core) layer: q, k, v attention inputs and
/// the mlp input. Present only for layers inside the loop core.
#[derive(Debug, Clone, ModuleParameters)]
struct MessageGates {
    #[param]
    q: MessageGate,
    #[param]
    k: MessageGate,
    #[param]
    v: MessageGate,
    #[param]
    mlp: MessageGate,
}

impl MessageGates {
    fn new(hidden: i32, rank: i32) -> Result<Self, Exception> {
        Ok(Self {
            q: MessageGate::new(hidden, rank)?,
            k: MessageGate::new(hidden, rank)?,
            v: MessageGate::new(hidden, rank)?,
            mlp: MessageGate::new(hidden, rank)?,
        })
    }
}

/// Cross-pass message queries, one `[4, D]` row set per looped layer
/// (q, k, v, mlp in that order). Assembled from the checkpoint's
/// `cross_pass_queries` (q, mlp) and `cross_pass_kv_queries` (k, v) at load.
#[derive(Debug, Clone, ModuleParameters)]
struct MessageInput {
    #[param]
    query: Param<Array>, // [n_core, 4, D] f32
}

impl MessageInput {
    fn new() -> Self {
        Self {
            query: empty_param(),
        }
    }

    /// `bank.0`: `[K, B, L, D]` f32 blocks; `bank.1`: `[B, L, D]` partial.
    /// Returns `[B, L, 4, D]` f32 messages for core layer `core_idx`.
    fn forward(&self, blocks: &Array, partial: &Array, core_idx: usize) -> Result<Array, Exception> {
        let i = i32::try_from(core_idx).unwrap_or(0);
        let query = self
            .query
            .index((i..i + 1, .., ..))
            .squeeze_axes(&[0])?; // [4, D]
        depth_attention(Some(blocks), partial, &query)
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, ModuleParameters)]
struct RelativeLogits {
    #[param]
    proj: Param<Array>, // [d_rel, R]
}

#[derive(Debug, Clone, ModuleParameters)]
struct ScaledL2Clip {
    #[param]
    scale: Param<Array>, // [H, D]
    threshold: f32,
}

/// Attention projections and per-head stateless math shared by the sliding
/// and global variants. All fields sit at `self_attn.*` weight paths.
#[derive(Debug, Clone, ModuleParameters)]
struct Attention {
    #[param]
    q_proj: QLinear,
    #[param]
    k_proj: QLinear,
    #[param]
    v_proj: QLinear,
    #[param]
    r_proj: QLinear,
    #[param]
    o_proj: QLinear,
    #[param]
    gate_proj: QLinear,
    #[param]
    sink_proj: QLinear,
    #[param]
    rel_logits_proj: RelativeLogits,
    #[param]
    q_l2_clip: ScaledL2Clip,
    #[param]
    rel_l2_clip: ScaledL2Clip,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    d_rel: i32,
    sliding_window: i32, // 0 for global layers
    scale: f32,
    k_clip_threshold: f32,
    eps: f32,
    fused_prefill: bool,
    fused_decode: bool,
}

/// Which KV store an attention writes through.
enum KvStore<'a> {
    Rotating(&'a mut InklingRotatingCache),
    Stepping(&'a mut SteppingKeyValueCache),
}

impl KvStore<'_> {
    /// Append `[B, Hkv, L, D]`; returns full keys/values in temporal order
    /// and the absolute offset *after* the append.
    fn update(&mut self, keys: Array, values: Array) -> Result<(Array, Array, i32), Exception> {
        match self {
            Self::Rotating(c) => {
                let (k, v) = c.update_and_fetch(keys, values)?;
                Ok((k, v, c.offset))
            }
            Self::Stepping(c) => {
                let (k, v) = KeyValueCache::update_and_fetch(c, keys, values)?;
                let offset = KeyValueCache::offset(c);
                Ok((k, v, offset))
            }
        }
    }
}

impl Attention {
    fn new(
        args: &Inkling2TextArgs,
        sliding: bool,
        q: &QuantizationSettings,
        path: &str,
    ) -> Result<Self, Exception> {
        let (num_heads, num_kv_heads, head_dim, window) = if sliding {
            (
                args.swa_num_attention_heads,
                args.swa_num_key_value_heads,
                args.swa_head_dim,
                args.sliding_window_size,
            )
        } else {
            (
                args.num_attention_heads,
                args.num_key_value_heads,
                args.head_dim,
                0,
            )
        };
        let (dim, q_dim, kv_dim) = (
            args.hidden_size,
            num_heads * head_dim,
            num_kv_heads * head_dim,
        );
        Ok(Self {
            q_proj: linear(q, &format!("{path}.q_proj"), dim, q_dim)?,
            k_proj: linear(q, &format!("{path}.k_proj"), dim, kv_dim)?,
            v_proj: linear(q, &format!("{path}.v_proj"), dim, kv_dim)?,
            r_proj: linear(q, &format!("{path}.r_proj"), dim, num_heads * args.d_rel)?,
            o_proj: linear(q, &format!("{path}.o_proj"), q_dim, dim)?,
            gate_proj: linear(q, &format!("{path}.gate_proj"), dim, q_dim)?,
            sink_proj: linear(q, &format!("{path}.sink_proj"), dim, num_heads)?,
            rel_logits_proj: RelativeLogits {
                proj: empty_param(),
            },
            q_l2_clip: ScaledL2Clip {
                scale: empty_param(),
                threshold: args.qk_l2_clip_threshold,
            },
            rel_l2_clip: ScaledL2Clip {
                scale: empty_param(),
                threshold: args.rel_l2_clip_threshold,
            },
            num_heads,
            num_kv_heads,
            head_dim,
            d_rel: args.d_rel,
            sliding_window: window,
            scale: 1.0 / (f64::from(head_dim) as f32).sqrt(),
            k_clip_threshold: args.qk_l2_clip_threshold,
            eps: args.rms_norm_eps,
            fused_prefill: std::env::var_os("HIGGS_INKLING_FUSED_PREFILL")
                .map_or_else(|| inkling_mini_prefill_default(args), |value| value == "1"),
            fused_decode: std::env::var_os("HIGGS_INKLING_FUSED_DECODE")
                .map_or_else(|| inkling_mini_prefill_default(args), |value| value == "1"),
        })
    }

    /// Shared attention body. `x` produced the gate/sink projections (for
    /// global layers this is the normed q input). `q`/`k`/`v`/`r` are raw
    /// projected rows `[B, L, ·]` (k/v post-conv). `tau` (global layers)
    /// is `[B, L]` f32 or None. `pre_offset` is the absolute token count
    /// before this chunk (tau positions).
    #[allow(clippy::too_many_arguments)]
    /// Fresh-cache attention (prefill from position 0) — used by the
    /// isolation test; equivalent to `attend` with an empty rotating cache.
    fn attend_nocache(
        &mut self,
        x: &Array,
        q: &Array,
        k: &Array,
        v: &Array,
        r: &Array,
    ) -> Result<Array, Exception> {
        let mut kv = InklingRotatingCache::new(self.sliding_window.max(1));
        self.attend(x, q, k, v, r, None, KvStore::Rotating(&mut kv))
    }

    fn attend(
        &mut self,
        x: &Array,
        q: &Array,
        k: &Array,
        v: &Array,
        r: &Array,
        tau: Option<&Array>,
        mut kv: KvStore<'_>,
    ) -> Result<Array, Exception> {
        let (b, l) = (x.dim(0), x.dim(1));
        let (hq, hkv, d) = (self.num_heads, self.num_kv_heads, self.head_dim);

        let gate = self.gate_proj.forward(x)?;
        let sinks = self.sink_proj.forward(x)?.as_dtype(Dtype::Float32)?; // [B, L, Hq]

        // Reshape to heads, then clip/norm (reference order).
        let mut q = q.reshape(&[b, l, hq, d])?;
        let mut k = k.reshape(&[b, l, hkv, d])?;
        let mut v = v.reshape(&[b, l, hkv, d])?;
        let mut rel = r.reshape(&[b, l, hq, self.d_rel])?;
        q = l2_clip(&q, &self.q_l2_clip.scale, self.q_l2_clip.threshold)?;
        k = l2_clip(&k, &Array::from_f32(1.0), self.k_clip_threshold)?;
        v = rms_norm_no_weight(&v, self.eps)?.as_dtype(v.dtype())?;
        rel = l2_clip(&rel, &self.rel_l2_clip.scale, self.rel_l2_clip.threshold)?;
        if let Some(tau) = tau {
            let tau = tau.reshape(&[b, l, 1, 1])?;
            q = q
                .as_dtype(Dtype::Float32)?
                .multiply(&tau)?
                .as_dtype(q.dtype())?;
            rel = rel
                .as_dtype(Dtype::Float32)?
                .multiply(&tau)?
                .as_dtype(rel.dtype())?;
        }
        // position_bias: [B, L, H, R] — proj cast to rel's dtype like the reference.
        let proj = self.rel_logits_proj.proj.as_dtype(rel.dtype())?;
        let pos_bias = rel.matmul(&proj)?.as_dtype(Dtype::Float32)?; // [B, L, H, R]

        // Transpose to [B, H, L, .]; clip/norm already applied, so the cache
        // stores post-clip keys and post-norm values like the reference.
        if std::env::var_os("HIGGS_INKLING_TRACE").is_some() {
            eprintln!(
                "attend q {:?} k {:?} v {:?} sinks {:?} pb {:?}",
                q.shape(), k.shape(), v.shape(), sinks.shape(), pos_bias.shape()
            );
        }
        let q = q.transpose_axes(&[0, 2, 1, 3])?; // [B, Hq, L, D]
        let sinks = sinks.transpose_axes(&[0, 2, 1])?; // [B, Hq, L]
        let pos_bias = pos_bias.transpose_axes(&[0, 2, 1, 3])?; // [B, Hq, L, R]
        let k = k.transpose_axes(&[0, 2, 1, 3])?; // [B, Hkv, L, D]
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let (k_all, v_all, post_offset) = kv.update(k, v)?;

        let attn = self.attention_core(&q, &k_all, &v_all, &pos_bias, &sinks, post_offset)?;

        // Output gate and projection.
        let attn = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, hq * d])?
            .as_dtype(Dtype::Float32)?;
        let gated = attn.multiply(&nn::sigmoid(&gate.as_dtype(Dtype::Float32)?)?)?;
        self.o_proj.forward(&gated.as_dtype(x.dtype())?)
    }

    /// Causal (+window) attention with distance-indexed relative bias and a
    /// per-head sink column, chunked over query rows: the (H, L, S) bias mask
    /// is the memory bottleneck at prefill sizes (see [`PREFILL_CHUNK`]).
    fn attention_core(
        &self,
        q: &Array,        // [B, Hq, L, D]
        k: &Array,        // [B, Hkv, S, D] (temporal order)
        v: &Array,        // [B, Hkv, S, D]
        pos_bias: &Array, // [B, Hq, L, R] f32
        sinks: &Array,    // [B, Hq, L] f32
        kv_offset: i32,
    ) -> Result<Array, Exception> {
        let (b, hq, l, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3));
        let s = k.dim(2);
        let hkv = k.dim(1);
        let r_ext = pos_bias.dim(3);

        if self.fused_decode
            && b == 1
            && l == 1
            && d == 128
            && (1..=kv_offset).contains(&s)
            && hkv > 0
            && hq % hkv == 0
            && k.shape() == v.shape()
            && q.dtype() == Dtype::Float32
            && k.dtype() == Dtype::Float32
            && v.dtype() == Dtype::Bfloat16
            && matches!(
                mlx_rs::Device::try_default().and_then(|device| device.get_type()),
                Ok(mlx_rs::DeviceType::Gpu)
            )
        {
            return decode_attention::forward(q, k, v, pos_bias, sinks, self.scale, self.sliding_window);
        }

        // The Metal kernel assumes the query rows are the final L keys and
        // that the cache is presented in chronological order without padding.
        if l > 1
            && l <= s
            && s <= kv_offset
            && d == 128
            // Q and K are promoted by l2_clip even on a BF16 checkpoint.
            // V retains the model dtype, so it selects the BF16 path.
            && v.dtype() == Dtype::Bfloat16
            && q.dtype() == Dtype::Float32
            && k.dtype() == q.dtype()
            && self.fused_prefill
            && matches!(
                mlx_rs::Device::try_default().and_then(|device| device.get_type()),
                Ok(mlx_rs::DeviceType::Gpu)
            )
        {
            return fused_relative_attention(q, k, v, pos_bias, sinks, self.scale, self.sliding_window);
        }

        // Zero key/value column carrying the sink logit through the mask
        // Absolute positions. Keys are temporal: [offset-S, offset).
        let q_pos = f32_positions(kv_offset - l, l)?; // [L]
        let k_pos = f32_positions(kv_offset - s, s)?; // [S]

        // Attention as literal reference math (`_attention_reference`), all
        // f32: logits = q·kᵀ·scale + bias-mask, the per-query sink appended as
        // an extra softmax column, then @v. An SDPA-with-mask path validated
        // 0.56/1.15 off against this math on the real checkpoint (the fused
        // kernel's mask/sink composition is not equivalent here), so the
        // explicit math is the one path for prefill and decode alike; chunks
        // bound the [Hq, lc, S] intermediates.
        let q32 = q.as_dtype(Dtype::Float32)?;
        let k32 = k.as_dtype(Dtype::Float32)?;
        let v32 = v.as_dtype(Dtype::Float32)?;
        let gq = hq / hkv;

        let mut outputs = Vec::new();
        let mut c0 = 0;
        while c0 < l {
            let lc = PREFILL_CHUNK.min(l - c0);
            let c1 = c0 + lc;
            // dist: [lc, S] f32
            let dist = q_pos
                .index((c0..c1,))
                .reshape(&[lc, 1])?
                .subtract(&k_pos.reshape(&[1, s])?)?;
            let bias_idx = ops::clip(&dist, (0.0, (r_ext - 1) as f32))?
                .as_dtype(Dtype::Uint32)?;
            let bias_idx = ops::broadcast_to(&bias_idx, &[b, hq, lc, s])?;
            let bias = pos_bias
                .index((.., .., c0..c1, ..))
                .take_along_axis(&bias_idx, -1)?; // [B, Hq, lc, S]
            let within = dist.lt(Array::from_f32((r_ext as f32)))?;
            let bias = ops::r#where(
                &ops::broadcast_to(&within, &[b, hq, lc, s])?,
                &bias,
                Array::from_f32(0.0),
            )?;
            let mut visible = dist.ge(Array::from_f32(0.0))?;
            if self.sliding_window > 0 {
                let in_window = dist.lt(Array::from_f32((self.sliding_window as f32)))?;
                visible = visible.logical_and(&in_window)?;
            }
            let body = ops::r#where(
                &ops::broadcast_to(&visible, &[b, hq, lc, s])?,
                &bias,
                Array::from_f32(f32::NEG_INFINITY),
            )?;
            let sink_col = sinks.index((.., .., c0..c1)).expand_dims(-1)?; // [B,Hq,lc,1]
            let combined = ops::concatenate_axis(&[&body, &sink_col], -1)?; // [B,Hq,lc,S+1]
            // GQA: fold query heads per kv head for one batched matmul.
            let q_c = q32
                .index((.., .., c0..c1, ..))
                .reshape(&[b, hkv, gq, lc, d])?;
            let kt = k32
                .transpose_axes(&[0, 1, 3, 2])?
                .reshape(&[b, hkv, 1, d, s])?;
            let logits = q_c
                .matmul(&kt)?
                .reshape(&[b, hq, lc, s])?
                .multiply(Array::from_f32(self.scale))?
                .add(&combined.index((.., .., .., 0..s)))?;
            let logits = ops::concatenate_axis(
                &[&logits, &combined.index((.., .., .., s..s + 1))],
                -1,
            )?;
            let probs = ops::softmax_axis(&logits, -1, true)?; // [B,Hq,lc,S+1]
            let probs = probs.index((.., .., .., 0..s)).reshape(&[b, hkv, gq, lc, s])?;
            let chunk = probs
                .matmul(&v32.reshape(&[b, hkv, 1, s, d])?)?
                .reshape(&[b, hq, lc, d])?;
            outputs.push(chunk);
            c0 = c1;
        }
        ops::concatenate_axis(&outputs.iter().collect::<Vec<_>>(), 2)
    }
}

/// Tiled attention for BF16 models with clipped FP32 queries and keys. The
/// sink initializes the online softmax denominator and adds no value.
fn fused_relative_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    bias: &Array,
    sinks: &Array,
    scale: f32,
    window: i32,
) -> Result<Array, Exception> {
    use crate::metal_kernel::{FastKernel, TemplateArg};
    use std::{ffi::CString, sync::OnceLock};

    static KERNEL: OnceLock<FastKernel> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        let source = CString::new(include_str!("inkling2_relative_attention.metal"))
            .expect("Metal source has no interior NUL");
        FastKernel::new(
            c"inkling2_relative_attention",
            &[c"q", c"k", c"v", c"rel", c"sinks", c"sizes", c"scale"],
            &[c"out"],
            &source,
            c"#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n",
        )
    });
    const ROWS: i32 = 32;
    const THREADS: i32 = 128;
    let (batch, heads, queries, dim) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3));
    let sizes = Array::from_slice(&[queries, k.dim(2)], &[2]);
    let scale = Array::from_f32(scale);
    let bias = bias.as_dtype(q.dtype())?;
    let outputs = kernel.apply(
        &[q, k, v, &bias, sinks, &sizes, &scale],
        &[
            TemplateArg::Dtype(c"T", q.dtype()),
            TemplateArg::Dtype(c"V", v.dtype()),
            TemplateArg::Int(c"D", dim),
            TemplateArg::Int(c"HQ", heads),
            TemplateArg::Int(c"HKV", k.dim(1)),
            TemplateArg::Int(c"R", bias.dim(3)),
            TemplateArg::Int(c"WINDOW", window),
            TemplateArg::Int(c"BQ", ROWS),
            TemplateArg::Int(c"TG", THREADS),
        ],
        [((queries - 1) / ROWS + 1) * THREADS, heads, batch],
        [THREADS, 1, 1],
        &[(&[batch, heads, queries, dim], q.dtype())],
    )?;
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| Exception::custom("Inkling fused attention returned no output"))
}

fn inkling_mini_prefill_default(args: &Inkling2TextArgs) -> bool {
    args.hidden_size == 2304 && args.num_hidden_layers == 24 && args.loop_config.is_some()
}

// ---------------------------------------------------------------------------
// Sparse MoE
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, ModuleParameters)]
struct RouterGate {
    #[param]
    weight: Param<Array>, // [E, D] f32
    #[param]
    e_score_correction_bias: Param<Array>, // [E] f32
}

/// One projection set shared by all experts. Param paths mirror the
/// checkpoint (`experts.gate_up_proj.weight` …) so the mixed-format release
/// loads without renames. The 4-bit release quantizes experts per layer band:
/// NVFP4 g16 + per-expert `global_scale` (layers 0–19) and MXFP8 g32 without
/// one (layers 20–23) — the config `quantization` block only describes the
/// dense affine tensors, so `mode`/`bits`/`group` are inferred from the
/// loaded shapes by [`ExpertProj::infer_format`].
#[derive(Debug, Clone, ModuleParameters)]
struct ExpertProj {
    #[param]
    weight: Param<Array>, // [E, out, packed_in]
    #[param]
    scales: Param<Array>, // [E, out, in/group] (U8 for block-float modes)
    #[param]
    biases: Param<Array>, // empty for block-float modes (no zero point)
    #[param]
    global_scale: Param<Array>, // [E] f32; empty when the band has none
    mode: QuantMode,
    group_size: i32,
    bits: i32,
}

impl ExpertProj {
    /// Placeholder from the checkpoint's declared (affine) settings; a real
    /// mixed-format checkpoint overwrites `mode`/`bits`/`group` after load.
    fn affine(q: &QuantizationSettings, path: &str) -> Result<Self, Exception> {
        let t = q.resolve(path);
        Ok(Self {
            weight: empty_param(),
            scales: empty_param(),
            biases: empty_param(),
            global_scale: empty_param(),
            mode: QuantMode::Affine,
            group_size: t.group_size(),
            bits: t.bits(),
        })
    }

    /// Recover the packed format from loaded shapes: `bits = packed*32/in`,
    /// `group = in/groups` (mlx-lm's checkpoint sanitizer uses the same
    /// inference). `(4,16)`+global_scale is NVFP4, `(4,32)` MXFP4,
    /// `(8,32)` MXFP8; anything else falls back to affine.
    fn infer_format(&mut self, in_features: i32) {
        let (Ok(packed), Ok(groups)) =
            (i32::try_from(self.weight.dim(2)), i32::try_from(self.scales.dim(2)))
        else {
            return;
        };
        if packed <= 0 || groups <= 0 || in_features <= 0 {
            return;
        }
        let bits = packed * 32 / in_features;
        let group = in_features / groups;
        self.bits = bits;
        self.group_size = group;
        self.mode = match (bits, group) {
            (4, 16) => QuantMode::NvFp4,
            (4, 32) => QuantMode::MxFp4,
            (8, 32) => QuantMode::MxFp8,
            _ => QuantMode::Affine,
        };
    }

    /// Multiply a gather result `[B, L, k, …]` by `global_scale[inds]` in
    /// f32. Exact: the per-expert scale is a scalar on the dequantized
    /// product, so applying it after the packed kernel equals baking it in.
    /// Apply the per-expert global scale the way `mx.gather_qmm(...,
    /// global_scale=)` does for nvfp4: `y * gs[e] / (E2M1_MAX * E4M3_MAX)`
    /// (validated to 0.0 max error against mlx 0.32.4 on the released
    /// checkpoint). MXFP8 bands carry no global scale.
    fn scale_by_global(&self, y: &Array, inds: &Array) -> Result<Array, Exception> {
        if self.global_scale.size() == 0 {
            return y.as_dtype(Dtype::Float32);
        }
        debug_assert_eq!(self.mode, crate::quant_mode::QuantMode::NvFp4);
        let e = self.global_scale.dim(0);
        let per_tok = self
            .global_scale
            .reshape(&[1, 1, e])?
            .take_along_axis(inds, -1)? // [B, L, k] f32
            .expand_dims(-1)?
            .multiply(Array::from_f32(1.0 / (6.0 * 448.0)))?;
        y.as_dtype(Dtype::Float32)?.multiply(&per_tok)
    }
}

/// Routed experts with the checkpoint's interleaved `w13` layout kept intact:
/// one `gate_up_proj` matmul; even rows = gate, odd rows = up.
#[derive(Debug, Clone, ModuleParameters)]
struct Experts {
    #[param]
    gate_up_proj: ExpertProj, // out = 2 * intermediate
    #[param]
    down_proj: ExpertProj,
}

#[derive(Debug, Clone, ModuleParameters)]
struct SparseMoeBlock {
    #[param]
    gate: RouterGate,
    #[param]
    experts: Experts,
    top_k: i32,
    route_scale: f32,
    gate_softcap: f32,
    up_softcap: f32,
    sorted_experts: bool,
    fused_epilogues: bool,
}

impl SparseMoeBlock {
    fn new(
        args: &Inkling2TextArgs,
        q: &QuantizationSettings,
        path: &str,
    ) -> Result<Self, Exception> {
        Ok(Self {
            gate: RouterGate {
                weight: empty_param(),
                e_score_correction_bias: empty_param(),
            },
            experts: Experts {
                gate_up_proj: ExpertProj::affine(q, &format!("{path}.experts.gate_up_proj"))?,
                down_proj: ExpertProj::affine(q, &format!("{path}.experts.down_proj"))?,
            },
            top_k: args.num_experts_per_tok,
            route_scale: args.route_scale,
            gate_softcap: args.mlp_gate_softcap,
            up_softcap: args.mlp_up_softcap,
            sorted_experts: std::env::var_os("HIGGS_INKLING_SORTED_EXPERTS")
                .map_or_else(|| inkling_mini_prefill_default(args), |value| value == "1"),
            fused_epilogues: std::env::var_os("HIGGS_INKLING_FUSED_MOE")
                .map_or_else(|| inkling_mini_prefill_default(args), |value| value == "1"),
        })
    }

    /// Select on `sigmoid(logits) + bias`, weight by the unbiased sigmoid
    /// scores (renormalized), scale by `route_scale`.
    fn route(&self, x: &Array, fuse_weights: bool) -> Result<(Array, Array), Exception> {
        let x32 = x.as_dtype(Dtype::Float32)?;
        let logits = x32.matmul(&self.gate.weight.transpose_axes(&[1, 0])?)?;
        let scores = nn::sigmoid(&logits)?;
        let biased = scores.add(&self.gate.e_score_correction_bias)?;
        let k = self.top_k;
        let inds = ops::argpartition_axis(&biased, -k, -1)?.index((.., .., -k..));
        if fuse_weights && scores.dtype() == Dtype::Float32 && inds.dtype() == Dtype::Uint32 {
            let weights = moe_kernels::route_weights(&scores, &inds, self.route_scale)?;
            return Ok((inds, weights));
        }
        let mut weights = scores.take_along_axis(&inds, -1)?;
        let denom = weights
            .sum_axes(&[-1], true)?
            .add(Array::from_f32(1e-20))?
            .reciprocal()?;
        weights = weights
            .multiply(&denom)?
            .multiply(Array::from_f32(self.route_scale))?;
        Ok((inds, weights))
    }

    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2));
        let k = self.top_k;
        let rows = b * l * k;
        let sorted = rows >= 64 && self.sorted_experts;
        static FUSED_DECODE_MOE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let decode_epilogue = b == 1 && l == 1 && *FUSED_DECODE_MOE.get_or_init(|| {
            std::env::var_os("HIGGS_INKLING_FUSED_DECODE_MOE").is_none_or(|value| value == "1")
        });
        let fuse_epilogue = self.fused_epilogues
            && (sorted || decode_epilogue)
            && k == 8
            && x.dtype() == Dtype::Bfloat16
            && matches!(
                mlx_rs::Device::try_default().and_then(|device| device.get_type()),
                Ok(mlx_rs::DeviceType::Gpu)
            );
        let (inds, weights) = self.route(x, fuse_epilogue && !sorted)?;
        let (x_exp, inds, restore, [gb, gl, gk]) = if sorted {
            // Keep rows for the same expert together through both projections
            // so the packed matmul can reuse weight tiles.
            let flat = inds.reshape(&[rows])?;
            let order = ops::argsort_axis(&flat, 0)?;
            let inverse = ops::argsort_axis(&order, 0)?;
            let top_k = u32::try_from(k).map_err(|_| Exception::custom("invalid Inkling top-k"))?;
            let token_rows = order.floor_divide(&Array::from_slice(&[top_k], &[1]))?;
            let x_sorted = x.reshape(&[b * l, d])?.take_axis(&token_rows, 0)?;
            (
                x_sorted.reshape(&[1, rows, 1, 1, d])?,
                flat.take_axis(&order, 0)?.reshape(&[1, rows, 1])?,
                Some(inverse),
                [1, rows, 1],
            )
        } else {
            (x.reshape(&[b, l, 1, 1, d])?, inds, None, [b, l, k])
        };
        let gu = &self.experts.gate_up_proj;
        let dp = &self.experts.down_proj;
        static VERIFY_REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let verify_reuse = !sorted && b == 1 && l == 4 && k == 8 && d == 2304
            && x.dtype() == Dtype::Bfloat16
            && inds.dtype() == Dtype::Uint32
            && gu.mode == QuantMode::NvFp4
            && dp.mode == QuantMode::NvFp4
            && gu.weight.shape() == [128, 2304, 288]
            && gu.scales.shape() == [128, 2304, 144]
            && dp.weight.shape() == [128, 2304, 144]
            && dp.scales.shape() == [128, 2304, 72]
            && *VERIFY_REUSE.get_or_init(|| {
                std::env::var_os("HIGGS_INKLING_VERIFY_EXPERT_REUSE")
                    .is_none_or(|value| value == "1")
            })
            && matches!(
                mlx_rs::Device::try_default().and_then(|device| device.get_type()),
                Ok(mlx_rs::DeviceType::Gpu)
            );
        let reuse_plan = verify_reuse
            .then(|| verify_experts::RoutePlan::prepare(&inds))
            .transpose()?;
        let gate_up_raw = if let Some(plan) = &reuse_plan {
            plan.project(&x_exp, &gu.weight, &gu.scales, false)?
        } else {
            gather_qmm_mode(
                &x_exp,
                &gu.weight,
                &gu.scales,
                &gu.biases,
                &inds,
                true,
                gu.group_size,
                gu.bits,
                gu.mode,
                sorted,
            )?
            .squeeze_axes(&[-2])?
        }; // [B, L, k, 2*I]
        let fused_moe = fuse_epilogue
            && gate_up_raw.dtype() == Dtype::Bfloat16
            && inds.dtype() == Dtype::Uint32
            && weights.dtype() == Dtype::Float32
            && restore.as_ref().is_none_or(|indices| indices.dtype() == Dtype::Uint32);
        let activated = if fused_moe {
            moe_kernels::activate(
                &gate_up_raw, &inds, &gu.global_scale, self.gate_softcap, self.up_softcap,
            )?
        } else {
            let gate_up = gu.scale_by_global(&gate_up_raw, &inds)?; // f32
            // Rows alternate gate/up within each expert (reference `0::2`/`1::2`):
            // reshape to [.., k, I, 2] and take even/odd — NOT [k, 2, I] blocks.
            let gate_up = gate_up.reshape(&[gb, gl, gk, -1, 2])?;
            let gate = gate_up.index((.., .., .., .., 0));
            let up = gate_up.index((.., .., .., .., 1));
            softcapped_swiglu(&gate, &up, self.gate_softcap, self.up_softcap)?
        }
        .as_dtype(x.dtype())?
        .reshape(&[gb, gl, gk, 1, -1])?;
        let down_raw = if let Some(plan) = &reuse_plan {
            plan.project(&activated, &dp.weight, &dp.scales, true)?
        } else {
            gather_qmm_mode(
                &activated,
                &dp.weight,
                &dp.scales,
                &dp.biases,
                &inds,
                true,
                dp.group_size,
                dp.bits,
                dp.mode,
                sorted,
            )?
            .squeeze_axes(&[-2])?
        }; // [B, L, k, D]
        if fused_moe {
            return moe_kernels::combine(
                &down_raw, &inds, &dp.global_scale, restore.as_ref(), &weights,
            );
        }
        let down = dp.scale_by_global(&down_raw, &inds)?; // f32
        let down = if let Some(inverse) = restore {
            down.reshape(&[rows, d])?
                .take_axis(&inverse, 0)?
                .reshape(&[b, l, k, d])?
        } else {
            down
        };
        // Weighted expert sum in f32, cast once at the end (reference order).
        down.multiply(&weights.expand_dims(-1)?)?
            .sum_axes(&[-2], false)?
            .as_dtype(x.dtype())
    }
}

// ---------------------------------------------------------------------------
// Decoder layers
// ---------------------------------------------------------------------------

/// Sliding (local) attention: static short convolutions on k/v, single input
/// norm, no log scaling.
#[derive(Debug, Clone, ModuleParameters)]
struct SlidingAttention {
    #[param]
    inner: Attention,
    #[param]
    k_sconv: ShortConvolution,
    #[param]
    v_sconv: ShortConvolution,
    #[param]
    input_layernorm: nn::RmsNorm,
}

/// Global attention: per-head dynamic short convolutions on k/v, three input
/// norms (q/k/v each get their own block-mixed input), log-scaled tau.
#[derive(Debug, Clone, ModuleParameters)]
struct FullAttention {
    #[param]
    inner: Attention,
    #[param]
    k_sconv: DynamicShortConvolution,
    #[param]
    v_sconv: DynamicShortConvolution,
    #[param]
    q_input_layernorm: nn::RmsNorm,
    #[param]
    k_input_layernorm: nn::RmsNorm,
    #[param]
    v_input_layernorm: nn::RmsNorm,
    log_scaling_n_floor: i32,
    log_scaling_alpha: f32,
}

/// Per-layer fields shared by both variants. Field names are the weight
/// paths: `mlp_input.query`, `post_attention_convolution.*`, …
#[derive(Debug, Clone, ModuleParameters)]
struct LayerCommon {
    #[param]
    attention_input: Option<BlockAttentionResidual>,
    #[param]
    mlp_input: BlockAttentionResidual,
    #[param]
    mlp: SparseMoeBlock,
    #[param]
    post_attention_layernorm: nn::RmsNorm,
    #[param]
    post_attention_convolution: ShortConvolution,
    #[param]
    post_mlp_convolution: ShortConvolution,
    /// Cross-pass message gates (loop-core layers only).
    #[param]
    message_gates: Option<MessageGates>,
}

#[derive(Debug, Clone, ModuleParameters)]
struct LocalLayer {
    #[param]
    common: LayerCommon,
    #[param]
    self_attn: SlidingAttention,
}

#[derive(Debug, Clone, ModuleParameters)]
struct GlobalLayer {
    #[param]
    common: LayerCommon,
    #[param]
    self_attn: FullAttention,
}

// ---------------------------------------------------------------------------
// Caches
// ---------------------------------------------------------------------------

/// The four convolution windows of one layer (k-sconv, v-sconv,
/// post-attention, post-MLP), each `[B, K-1, D]` f32, oldest first.
#[derive(Debug, Clone, Default)]
pub struct InklingConvState {
    windows: [Option<Array>; 4],
    verify_windows: Option<[Option<Array>; 4]>,
}

/// Bounded sliding KV. The chronological view can start inside an
/// append buffer so steady decode avoids copying the retained window.
#[derive(Debug, Clone, Default)]
pub struct InklingRotatingCache {
    keys: Option<Array>,
    values: Option<Array>,
    start: i32,
    end: i32,
    offset: i32,
    max_size: i32,
    use_slab: bool,
}

impl InklingRotatingCache {
    fn new(max_size: i32) -> Self {
        Self {
            max_size,
            ..Self::default()
        }
    }

    /// Retain the last max_size - 1 old rows before adding a chunk.
    /// Each query in the chunk then applies its own sliding-window mask.
    fn update_and_fetch(
        &mut self,
        keys: Array,
        values: Array,
    ) -> Result<(Array, Array), Exception> {
        const SPARE_ROWS: i32 = 256;
        let added = keys.dim(2);
        let first = self.start.max(self.end - self.max_size + 1);
        let append_end = self.end + added;

        let (k, v, start, end) = match (&self.keys, &self.values) {
            (Some(k), Some(v)) if self.use_slab && append_end <= k.dim(2) => {
                let mut k = k.clone();
                let mut v = v.clone();
                k.try_index_mut((.., .., self.end..append_end, ..), &keys)?;
                v.try_index_mut((.., .., self.end..append_end, ..), &values)?;
                (k, v, first, append_end)
            }
            (old_k, old_v) => {
                let rebuild = |old: Option<&Array>, new: &Array| {
                    let mut parts = Vec::with_capacity(3);
                    parts.extend(
                        old.filter(|_| first < self.end)
                            .map(|a| a.index((.., .., first..self.end, ..))),
                    );
                    parts.push(new.clone());
                    if self.use_slab {
                        parts.push(ops::zeros_dtype(
                            &[new.dim(0), new.dim(1), SPARE_ROWS, new.dim(3)],
                            new.dtype(),
                        )?);
                    }
                    if parts.len() == 1 {
                        return Ok(parts.remove(0));
                    }
                    ops::concatenate_axis(&parts.iter().collect::<Vec<_>>(), 2)
                };
                (
                    rebuild(old_k.as_ref(), &keys)?,
                    rebuild(old_v.as_ref(), &values)?,
                    0,
                    append_end - first,
                )
            }
        };
        self.offset += added;
        self.start = start;
        self.end = end;
        let views = if start == 0 && end == k.dim(2) {
            (k.clone(), v.clone())
        } else {
            (
                k.index((.., .., start..end, ..)),
                v.index((.., .., start..end, ..)),
            )
        };
        self.keys = Some(k);
        self.values = Some(v);
        Ok(views)
    }
}

/// Per-layer cache slot: a KV store (full or rotating) plus the conv windows.
#[derive(Debug, Clone)]
pub enum InklingLayerCache {
    Sliding {
        kv: InklingRotatingCache,
        conv: InklingConvState,
    },
    Full {
        kv: SteppingKeyValueCache,
        conv: InklingConvState,
    },
    /// Earlier passes keep their convolution state and read the final pass's KV.
    Shared {
        owner: usize,
        offset: i32,
        conv: InklingConvState,
    },
}

impl InklingRotatingCache {
    fn trim_by(&mut self, count: usize) {
        let count = i32::try_from(count).unwrap_or(i32::MAX);
        self.end = (self.end - count).max(self.start);
        self.offset = (self.offset - count).max(0);
    }

    fn try_deep_clone(&self) -> Result<Self, Exception> {
        let copy = |array: &Array| {
            crate::cache::try_eval_deep_clone(&array.index((.., .., self.start..self.end, ..)))
        };
        Ok(Self {
            keys: self.keys.as_ref().map(copy).transpose()?,
            values: self.values.as_ref().map(copy).transpose()?,
            start: 0,
            end: self.end - self.start,
            offset: self.offset,
            max_size: self.max_size,
            use_slab: self.use_slab,
        })
    }
}

impl InklingConvState {
    fn store(&mut self, slot: usize, window: Array, tail: Array) {
        self.windows[slot] = Some(tail);
        if let Some(windows) = &mut self.verify_windows {
            windows[slot] = Some(window);
        }
    }

    fn eval_targets(&self) -> Vec<&Array> {
        self.windows.iter().flatten().collect()
    }

    fn approx_bytes(&self) -> usize {
        self.windows
            .iter()
            .flatten()
            .map(mlx_rs::Array::nbytes)
            .fold(0usize, usize::saturating_add)
    }

    fn try_deep_clone(&self) -> Result<Self, Exception> {
        let mut windows = [const { None }; 4];
        for (dst, src) in windows.iter_mut().zip(self.windows.iter()) {
            *dst = src
                .as_ref()
                .map(crate::cache::try_eval_deep_clone)
                .transpose()?;
        }
        Ok(Self { windows, verify_windows: None })
    }
}

impl InklingLayerCache {
    fn conv_mut(&mut self) -> &mut InklingConvState {
        match self {
            Self::Sliding { conv, .. } | Self::Full { conv, .. } | Self::Shared { conv, .. } => conv,
        }
    }

    pub(crate) fn begin_verify(&mut self) {
        self.conv_mut().verify_windows = Some([const { None }; 4]);
    }

    /// The rotating cache evicts old rows before appending, regardless of
    /// verification width. Only the rejected suffix needs to be removed.
    pub(crate) fn commit_verified(&mut self, rejected: usize) {
        let conv = self.conv_mut();
        if let Some(windows) = conv.verify_windows.take() {
            if rejected == 0 {
                return;
            }
            for (state, window) in conv.windows.iter_mut().zip(windows) {
                if let (Some(tail), Some(window)) = (state.as_ref(), window) {
                    let end = window.dim(1) - rejected as i32;
                    *state = Some(window.index((.., end - tail.dim(1)..end, ..)));
                }
            }
            self.trim_by(rejected);
        }
    }

    /// References to every array this slot retains (KV buffers + the four
    /// convolution windows).
    pub(crate) fn eval_targets(&self) -> Vec<&Array> {
        let mut targets = match self {
            Self::Sliding { kv, .. } => {
                let mut t = Vec::with_capacity(6);
                if let Some(k) = &kv.keys {
                    t.push(k);
                }
                if let Some(v) = &kv.values {
                    t.push(v);
                }
                t
            }
            Self::Full { kv, .. } => kv.eval_targets(),
            Self::Shared { .. } => Vec::with_capacity(4),
        };
        targets.extend(match self {
            Self::Sliding { conv, .. } | Self::Full { conv, .. } | Self::Shared { conv, .. } => {
                conv.eval_targets()
            }
        });
        targets
    }

    /// Conservative resident bytes (full K/V buffers + conv windows).
    pub(crate) fn approx_bytes(&self) -> usize {
        let kv = match self {
            Self::Sliding { kv, .. } => [kv.keys.as_ref(), kv.values.as_ref()]
                .into_iter()
                .flatten()
                .map(mlx_rs::Array::nbytes)
                .fold(0usize, usize::saturating_add),
            Self::Full { kv, .. } => kv.estimated_bytes(),
            Self::Shared { .. } => 0,
        };
        let conv = match self {
            Self::Sliding { conv, .. } | Self::Full { conv, .. } | Self::Shared { conv, .. } => {
                conv.approx_bytes()
            }
        };
        kv.saturating_add(conv)
    }

    /// Absolute token offset this slot has consumed.
    pub fn offset(&self) -> i32 {
        match self {
            Self::Sliding { kv, .. } => kv.offset,
            Self::Full { kv, .. } => KeyValueCache::offset(kv),
            Self::Shared { offset, .. } => *offset,
        }
    }

    /// Roll the KV buffers back by `count` tokens. The conv windows keep the
    /// last `K-1` raw rows. Speculative verification restores them from
    /// the recorded windows before trimming the KV suffix.
    pub(crate) fn trim_by(&mut self, count: usize) {
        match self {
            Self::Sliding { kv, .. } => kv.trim_by(count),
            Self::Full { kv, .. } => kv.trim_by(count),
            Self::Shared { offset, .. } => {
                *offset = offset.saturating_sub(i32::try_from(count).unwrap_or(i32::MAX)).max(0);
            }
        }
    }

    pub(crate) fn try_deep_clone(&self) -> Result<Self, Exception> {
        Ok(match self {
            Self::Sliding { kv, conv } => Self::Sliding {
                kv: kv.try_deep_clone()?,
                conv: conv.try_deep_clone()?,
            },
            Self::Full { kv, conv } => Self::Full {
                kv: cache_deep_clone(kv),
                conv: conv.try_deep_clone()?,
            },
            Self::Shared { owner, offset, conv } => Self::Shared {
                owner: *owner,
                offset: *offset,
                conv: conv.try_deep_clone()?,
            },
        })
    }
}

/// Deep-clone a stepping KV cache (the trait method is `deep_clone`).
fn cache_deep_clone(kv: &SteppingKeyValueCache) -> SteppingKeyValueCache {
    use crate::cache::KeyValueCache as _;
    kv.deep_clone()
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, ModuleParameters)]
struct Inkling2Inner {
    #[param]
    embed_tokens: QEmbedding,
    #[param]
    embed_norm: nn::RmsNorm,
    #[param]
    local_layers: Vec<LocalLayer>,
    #[param]
    global_layers: Vec<GlobalLayer>,
    /// Cross-pass message queries (looped checkpoints only).
    #[param]
    message_input: Option<MessageInput>,
    #[param]
    final_input: BlockAttentionResidual,
    #[param]
    norm: nn::RmsNorm,
    /// Present only for multimodal checkpoints (stage 2).
    #[param]
    vision_tower: Option<VisionTower>,
}

/// Inkling 2 causal LM (text tower).
#[derive(Debug, Clone, ModuleParameters)]
pub struct Inkling2CausalLM {
    pub args: Inkling2Args,
    /// Active tap capture for [`Self::forward_with_taps`]: (wanted visit
    /// indices, collected `(visit_idx, hidden)` pairs). Not a parameter.
    tap_capture: Option<(Vec<usize>, Vec<(usize, Array)>, bool)>,
    /// `true` = local (sliding) layer at this execution position. Rebuilt
    /// from `local_layer_ids`; indexes `local_layers`/`global_layers`
    /// sequentially.
    pub schedule: Vec<bool>,
    /// Layer indices in execution order (prelude + core × passes + postlude
    /// when looped). Cache slots and forward both walk this order.
    pub visits: Vec<i32>,
    #[param]
    model: Inkling2Inner,
    #[param]
    lm_head: QLinear,
}

/// Prefill query chunk for the bias-mask attention path. The full (H, L, S)
/// bias mask at production prefill sizes is `24 * 8192^2 * 4B ≈ 6 TB`; chunks
/// keep the transient at `24 * 512 * S * 4B` (~400 MB at S = 8192).
const PREFILL_CHUNK: i32 = 512;

impl Inkling2CausalLM {
    pub fn new(
        args: Inkling2Args,
        quant: Option<&QuantizationSettings>,
    ) -> Result<Self, Exception> {
        let text = &args.text_config;
        let n = usize::try_from(text.num_hidden_layers).unwrap_or(0);
        if n == 0 || text.num_attention_heads <= 0 || text.sconv_kernel_size <= 1 {
            return Err(Exception::custom(
                "inkling2 needs num_hidden_layers > 0, attention heads, and sconv_kernel_size > 1",
            ));
        }
        if text.n_layers_per_attn_res_block <= 0 || text.num_experts_per_tok <= 0 {
            return Err(Exception::custom(
                "inkling2 needs n_layers_per_attn_res_block > 0 and num_experts_per_tok > 0",
            ));
        }
        let dense = QuantizationSettings::new(0, 0);
        let q = quant.unwrap_or(&dense);
        let loop_rank = text
            .loop_config
            .as_ref()
            .map_or(0, |lc| lc.gate_rank);
        let embed = q.resolve("model.embed_tokens");
        let eps = text.rms_norm_eps;
        let schedule = text.schedule();
        if schedule.len() != n {
            return Err(Exception::custom("inkling2 schedule/layer count mismatch"));
        }

        let mut local_layers = Vec::new();
        let mut global_layers = Vec::new();
        for (i, &is_local) in schedule.iter().enumerate() {
            let layer_idx = i32::try_from(i).unwrap_or(0);
            let p = format!("model.layers.{layer_idx}");
            let num_kv_heads = if is_local {
                text.swa_num_key_value_heads
            } else {
                text.num_key_value_heads
            };
            let common = LayerCommon {
                // Layer 0 has no attention input query (reference: index i-1).
                attention_input: (layer_idx > 0)
                    .then(BlockAttentionResidual::new),
                mlp_input: BlockAttentionResidual::new(),
                mlp: SparseMoeBlock::new(text, q, &format!("{p}.mlp"))?,
                post_attention_layernorm: rms_norm(text.hidden_size, eps)?,
                post_attention_convolution: ShortConvolution::new(text.sconv_kernel_size),
                post_mlp_convolution: ShortConvolution::new(text.sconv_kernel_size),
                message_gates: text
                    .is_core(layer_idx)
                    .then(|| MessageGates::new(text.hidden_size, loop_rank))
                    .transpose()?,
            };
            if is_local {
                local_layers.push(LocalLayer {
                    common,
                    self_attn: SlidingAttention {
                        inner: Attention::new(text, true, q, &format!("{p}.self_attn"))?,
                        k_sconv: ShortConvolution::new(text.sconv_kernel_size),
                        v_sconv: ShortConvolution::new(text.sconv_kernel_size),
                        input_layernorm: rms_norm(text.hidden_size, eps)?,
                    },
                });
            } else {
                global_layers.push(GlobalLayer {
                    common,
                    self_attn: FullAttention {
                        inner: Attention::new(text, false, q, &format!("{p}.self_attn"))?,
                        k_sconv: DynamicShortConvolution::new(
                            num_kv_heads * text.head_dim,
                            text.hidden_size,
                            num_kv_heads,
                            text.sconv_kernel_size,
                            q,
                            &format!("{p}.self_attn.k_sconv.weight_proj"),
                        )?,
                        v_sconv: DynamicShortConvolution::new(
                            num_kv_heads * text.head_dim,
                            text.hidden_size,
                            num_kv_heads,
                            text.sconv_kernel_size,
                            q,
                            &format!("{p}.self_attn.v_sconv.weight_proj"),
                        )?,
                        q_input_layernorm: rms_norm(text.hidden_size, eps)?,
                        k_input_layernorm: rms_norm(text.hidden_size, eps)?,
                        v_input_layernorm: rms_norm(text.hidden_size, eps)?,
                        log_scaling_n_floor: text.log_scaling_n_floor,
                        log_scaling_alpha: text.log_scaling_alpha,
                    },
                });
            }
        }
        let vision_tower = args.vision_config.as_ref().and_then(|vc| {
            serde_json::from_value::<Inkling2VisionArgs>(vc.clone())
                .map(|va| VisionTower::new(va, text.hidden_size))
                .map_err(|e| {
                    tracing::warn!("inkling2: bad vision_config ({e}); serving text-only");
                    e
                })
                .ok()
        });
        Ok(Self {
            tap_capture: None,
            schedule,
            model: Inkling2Inner {
                embed_tokens: QEmbedding::new(embed.group_size(), embed.bits())?,
                embed_norm: rms_norm(text.hidden_size, eps)?,
                local_layers,
                global_layers,
                message_input: text.loop_config.is_some().then(MessageInput::new),
                final_input: BlockAttentionResidual::new(),
                norm: rms_norm(text.hidden_size, eps)?,
                vision_tower,
            },
            lm_head: linear(q, "lm_head", text.hidden_size, text.vocab_size)?,
            visits: text.visits(),
            args,
        })
    }

    /// Number of cache slots = execution visits (48 for the released loop
    /// schedule: 6 prelude + 12 × 3 core + 6 postlude).
    pub fn num_layers(&self) -> usize {
        self.visits.len()
    }

    pub fn make_cache(&self) -> Vec<Option<InklingLayerCache>> {
        let share_loop_kv = std::env::var_os("HIGGS_INKLING_LAST_LOOP_KV")
            .is_some_and(|value| value == "1");
        self.make_cache_with_last_loop_kv(share_loop_kv)
    }

    fn make_cache_with_last_loop_kv(&self, share_loop_kv: bool) -> Vec<Option<InklingLayerCache>> {
        let use_slab = std::env::var_os("HIGGS_INKLING_KV_SLAB").map_or_else(
            || {
                inkling_mini_prefill_default(&self.args.text_config)
                    && std::env::var_os("HIGGS_INKLING_FUSED_DECODE").is_none_or(|value| value == "1")
                    && matches!(
                        mlx_rs::Device::try_default().and_then(|device| device.get_type()),
                        Ok(mlx_rs::DeviceType::Gpu)
                    )
            },
            |value| value == "1",
        );
        let shared_core = self.args.text_config.loop_config.as_ref().and_then(|cfg| {
            let first = usize::try_from(cfg.core_start).ok()?;
            let width = usize::try_from(cfg.core_end.checked_sub(cfg.core_start)?).ok()?;
            let earlier_passes = usize::try_from(cfg.num_passes.checked_sub(1)?).ok()?;
            let final_pass = first.checked_add(width.checked_mul(earlier_passes)?)?;
            (share_loop_kv && width > 0).then_some((first..final_pass, final_pass, width))
        });
        self.visits
            .iter()
            .enumerate()
            .map(|(visit, &layer)| {
                if let Some((early, final_pass, width)) = &shared_core
                    && early.contains(&visit)
                {
                    return Some(InklingLayerCache::Shared {
                        owner: final_pass + (visit - early.start) % width,
                        offset: 0,
                        conv: InklingConvState::default(),
                    });
                }
                let is_local = self.schedule[usize::try_from(layer).unwrap_or(0)];
                Some(if is_local {
                    InklingLayerCache::Sliding {
                        kv: InklingRotatingCache {
                            use_slab,
                            ..InklingRotatingCache::new(self.args.text_config.sliding_window_size)
                        },
                        conv: InklingConvState::default(),
                    }
                } else {
                    InklingLayerCache::Full {
                        kv: SteppingKeyValueCache::new(),
                        conv: InklingConvState::default(),
                    }
                })
            })
            .collect()
    }

    /// Forward a `[B, L]` token batch, returning f32 logits softcapped and
    /// sliced to `unpadded_vocab_size`.
    /// Embeddings through all layer visits; returns the hidden stream and
    /// the final block-state stack (the head mixes both).
    fn forward_inner(
        &mut self,
        inputs: &Array,
        cache: &mut [Option<InklingLayerCache>],
    ) -> Result<(Array, Option<Array>), Exception> {
        let embedded = self.model.embed_tokens.forward(inputs)?;
        self.forward_states(&embedded, cache)
    }

    /// Loop + layers over pre-embedded inputs (multimodal splice feeds this).
    fn forward_states(
        &mut self,
        input_embeddings: &Array,
        cache: &mut [Option<InklingLayerCache>],
    ) -> Result<(Array, Option<Array>), Exception> {
        let mut hidden = self
            .model
            .embed_norm
            .forward(input_embeddings)?;
        if std::env::var_os("HIGGS_INKLING_TRACE").is_some() {
            let m = ops::abs(&hidden)
                .and_then(|a| a.max(None))
                .map(|v| v.item::<f32>())
                .unwrap_or(f32::NAN);
            eprintln!("hstats embed maxabs {m:10.5}");
        }
        let mut block_states: Option<Array> = None;
        let mut visit = 0usize;

        // Clone (not borrow): `run_visit` takes `&mut self` and the config is
        // a few hundred bytes.
        let text = self.args.text_config.clone();
        let n = text.num_hidden_layers;
        let (core_start, core_end, passes) = match &text.loop_config {
            Some(l) => (l.core_start.min(n), l.core_end.min(n), l.num_passes.max(1)),
            None => (n, n, 1),
        };

        // Prelude: layers [0, core_start) — the whole model unlooped.
        for layer in 0..core_start {
            let (h, blocks) =
                self.run_visit(layer, hidden, block_states, cache, visit, None)?;
            hidden = h;
            block_states = blocks;
            visit += 1;
        }
        let prelude_h = hidden.clone();
        let prelude_blocks = block_states.clone();
        let prelude_n = text.prelude_block_count();
        let bank_from = i32::try_from(prelude_n + 1).unwrap_or(0);

        // Loop core: `passes` executions of [core_start, core_end). Pass 0
        // runs plain; passes 1.. reset (hidden, blocks) to the prelude
        // snapshot and run with cross-pass messages computed from the END of
        // the previous pass (reference `_run_loop`).
        let mut pass_end = (hidden.clone(), block_states.clone());
        for pass in 0..passes {
            let mut bank: Option<(Array, Array)> = None;
            if pass > 0 {
                // `pass_end` is (hidden, block_states); the message bank wants
                // the block stack (minus the prelude boundary blocks) plus the
                // normalized end-of-pass hidden stream.
                let (ref pass_h, ref pass_blocks) = pass_end;
                let pass_blocks = pass_blocks.as_ref().ok_or_else(|| {
                    Exception::custom("inkling2 loop pass ended without block states")
                })?;
                let blocks = pass_blocks.index((bank_from.., .., .., ..)); // [K', B, L, D]
                let partial = rms_norm_no_weight(pass_h, text.rms_norm_eps)?;
                bank = Some((blocks, partial));
                hidden = prelude_h.clone();
                block_states = prelude_blocks.clone();
            }
            for core_i in 0..(core_end - core_start) {
                let messages = match &bank {
                    Some((blocks, partial)) => {
                        let mi = self
                            .model
                            .message_input
                            .as_ref()
                            .ok_or_else(|| {
                                Exception::custom(
                                    "inkling2 loop pass without message_input query",
                                )
                            })?;
                        Some(mi.forward(blocks, partial, core_i as usize)?)
                    }
                    None => None,
                };
                let (h, blocks) = self.run_visit(
                    core_start + core_i,
                    hidden,
                    block_states,
                    cache,
                    visit,
                    messages.as_ref(),
                )?;
                hidden = h;
                block_states = blocks;
                visit += 1;
            }
            pass_end = (hidden.clone(), block_states.clone());
        }

        // Postlude: [core_end, n) continues from the LAST pass state.
        for layer in core_end..n {
            let (h, blocks) =
                self.run_visit(layer, hidden, block_states, cache, visit, None)?;
            hidden = h;
            block_states = blocks;
            visit += 1;
        }
        if visit != self.visits.len() {
            return Err(Exception::custom(format!(
                "inkling2 visit/cache desync: forward executed {visit} of {} visits",
                self.visits.len(),
            )));
        }
        Ok((hidden, block_states))
    }

    /// Final norm → block-residual mix → LM head → logit softcap → unpadded
    /// vocab slice. Applied to the caller-chosen positions of one forward.
    fn head(&mut self, h: &Array, blocks: Option<&Array>) -> Result<Array, Exception> {
        Ok(self.head_pooled(h, blocks)?.1)
    }

    fn head_pooled(
        &mut self,
        h: &Array,
        blocks: Option<&Array>,
    ) -> Result<(Array, Array), Exception> {
        let pooled = self.pool_hidden(h, blocks)?;
        let logits = self.pooled_logits(&pooled)?;
        Ok((pooled, logits))
    }

    fn pool_hidden(&self, h: &Array, blocks: Option<&Array>) -> Result<Array, Exception> {
        let normed = rms_norm_no_weight(h, self.args.text_config.rms_norm_eps)?;
        self.model.final_input.single(blocks, &normed)
    }

    fn pooled_logits(&mut self, pooled: &Array) -> Result<Array, Exception> {
        let normed_out = self.model.norm.forward(pooled)?;
        let logits = self.lm_head.forward(&normed_out)?;
        let cap = Array::from_f32(self.args.text_config.final_logit_softcapping);
        let logits = ops::tanh(&logits.as_dtype(Dtype::Float32)?.divide(&cap)?)?.multiply(&cap)?;
        Ok(logits.index((.., .., ..self.args.text_config.unpadded_vocab_size)))
    }

    /// Hidden states for every input position. `mask` is accepted for
    /// interface parity and unused: inkling2 causality is distance-based and
    /// assembled inside each attention (relative bias + window + sinks), so
    /// a global additive mask has no meaning here.
    pub fn forward_hidden(
        &mut self,
        inputs: &Array,
        _mask: Option<&Array>,
        cache: &mut Vec<Option<InklingLayerCache>>,
    ) -> Result<Array, Exception> {
        if cache.is_empty() {
            *cache = self.make_cache();
        }
        let (h, _) = self.forward_inner(inputs, cache.as_mut_slice())?;
        Ok(h)
    }

    /// Logits for the last input position (generation step).
    pub fn forward(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut Vec<Option<InklingLayerCache>>,
    ) -> Result<Array, Exception> {
        if cache.is_empty() {
            *cache = self.make_cache();
        }
        let (h, blocks) = self.forward_inner(inputs, cache.as_mut_slice())?;
        // The head's depth attention pairs the last hidden row with the last
        // row of every block state (reference computes full-width then slices
        // logits; slicing inputs first is equivalent and skips the extra
        // lm_head rows).
        let blocks_last = blocks
            .as_ref()
            .map(|bs| bs.index((.., .., -1.., ..)));
        self.head(&h.index((.., -1.., ..)), blocks_last.as_ref())
    }

    /// Logits for every input position.
    pub fn forward_all_logits(
        &mut self,
        inputs: &Array,
        mask: Option<&Array>,
        cache: &mut Vec<Option<InklingLayerCache>>,
    ) -> Result<Array, Exception> {
        if cache.is_empty() {
            *cache = self.make_cache();
        }
        let (h, blocks) = self.forward_inner(inputs, cache.as_mut_slice())?;
        self.head(&h, blocks.as_ref())
    }

    /// Taps for the DSpark drafter: hidden states after specific visits
    /// (`tap_layers` indexes the 48-visit schedule; `num_visits` = the final
    /// pooled hidden that feeds the LM head, i.e. vLLM's fourth tap).
    /// Returns `(last-position logits, taps in tap_layers order)`.
    pub fn forward_with_taps(
        &mut self,
        inputs: &Array,
        _mask: Option<&Array>,
        cache: &mut Vec<Option<InklingLayerCache>>,
        tap_layers: &[usize],
    ) -> Result<(Array, Vec<Array>), Exception> {
        let (logits, taps) = self.capture_tap_rows(inputs, cache, tap_layers, false, false)?;
        Ok((logits, taps.into_iter().map(|h| h.index((.., -1.., ..))).collect()))
    }

    /// Return every tap row, with either final-row or full verification logits.
    pub fn forward_draft_taps(
        &mut self,
        inputs: &Array,
        cache: &mut Vec<Option<InklingLayerCache>>,
        tap_layers: &[usize],
        all_logits: bool,
    ) -> Result<(Array, Vec<Array>), Exception> {
        self.capture_tap_rows(inputs, cache, tap_layers, all_logits, true)
    }

    fn capture_tap_rows(
        &mut self,
        inputs: &Array,
        cache: &mut Vec<Option<InklingLayerCache>>,
        tap_layers: &[usize],
        all_logits: bool,
        dspark: bool,
    ) -> Result<(Array, Vec<Array>), Exception> {
        if cache.is_empty() {
            *cache = self.make_cache();
        }
        self.tap_capture = Some((tap_layers.to_vec(), Vec::new(), dspark));
        let walked = self.forward_inner(inputs, cache.as_mut_slice());
        let (_, collected, _) = self.tap_capture.take().unwrap_or_default();
        let n_visits = self.visits.len();
        let (h, blocks) = walked?;
        // A final-row-only projection uses the same shapes as greedy forward
        // unless a drafter explicitly needs the pooled rows as a feature.
        let (h, blocks) = if !all_logits && !tap_layers.contains(&n_visits) {
            (
                h.index((.., -1.., ..)),
                blocks.map(|bs| bs.index((.., .., -1.., ..))),
            )
        } else {
            (h, blocks)
        };
        let pooled = self.pool_hidden(&h, blocks.as_ref())?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        for &want in tap_layers {
            if want == n_visits {
                let tap = if dspark {
                    self.model.norm.forward(&pooled)?.as_dtype(h.dtype())?
                } else {
                    pooled.clone()
                };
                taps.push(tap);
            } else if let Some((_, h)) = collected.iter().find(|(v, _)| *v == want) {
                taps.push(h.clone());
            } else {
                return Err(Exception::custom(format!(
                    "inkling2 tap {want} outside the visit schedule (0..={n_visits})"
                )));
            }
        }
        let pooled = if all_logits { pooled } else { pooled.index((.., -1.., ..)) };
        Ok((self.pooled_logits(&pooled)?, taps))
    }

    /// Execute one layer visit: `layer` is the model layer index, `visit_idx`
    /// the cache slot (execution position). `messages`: cross-pass messages
    /// for loop-core visits, else `None`.
    fn run_visit(
        &mut self,
        layer: i32,
        x: Array,
        block_states: Option<Array>,
        cache: &mut [Option<InklingLayerCache>],
        visit_idx: usize,
        messages: Option<&Array>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let abs = usize::try_from(layer).unwrap_or(0);
        let Some(&is_local) = self.schedule.get(abs) else {
            return Err(Exception::custom("inkling2 visit outside layer range"));
        };
        let pos = self.schedule[..=abs]
            .iter()
            .filter(|&&l| l == is_local)
            .count()
            - 1;
        let Some((slot, later_slots)) = cache
            .get_mut(visit_idx..)
            .and_then(<[_]>::split_first_mut)
        else {
            return Err(Exception::custom("inkling2 cache slice shorter than the visit schedule"));
        };
        let Some(slot) = slot else {
            return Err(Exception::custom(
                "inkling2 forward requires a cache (pass make_cache() slots)",
            ));
        };
        if std::env::var_os("HIGGS_INKLING_TRACE").is_some() {
            eprintln!("visit {visit_idx} layer {layer} local={is_local}");
        }
        if let Some((wanted, collected, true)) = &mut self.tap_capture {
            if wanted.contains(&visit_idx) {
                collected.push((visit_idx, x.clone()));
            }
        }
        // The final pass has not visited this layer yet. An early pass sees
        // that committed history plus its own new rows in a temporary cache.
        let mut scratch = if let InklingLayerCache::Shared { owner, conv, .. } = slot {
            let history = owner
                .checked_sub(visit_idx + 1)
                .and_then(|index| later_slots.get(index))
                .and_then(Option::as_ref);
            Some(match history {
                Some(InklingLayerCache::Sliding { kv, .. }) => InklingLayerCache::Sliding {
                    kv: kv.clone(),
                    conv: std::mem::take(conv),
                },
                Some(InklingLayerCache::Full { kv, .. }) => InklingLayerCache::Full {
                    kv: kv.clone(),
                    conv: std::mem::take(conv),
                },
                _ => return Err(Exception::custom("inkling2 shared KV has no final-pass cache")),
            })
        } else {
            None
        };
        let attention_slot = scratch.as_mut().unwrap_or(&mut *slot);
        let out = if is_local {
            let l = &mut self.model.local_layers[pos];
            Self::forward_local(
                l, &self.args.text_config, x, block_states, attention_slot, layer, messages,
            )
        } else {
            let l = &mut self.model.global_layers[pos];
            Self::forward_global(
                l, &self.args.text_config, x, block_states, attention_slot, layer, messages,
            )
        };
        if let (InklingLayerCache::Shared { conv, offset, .. }, Some(mut scratch)) = (slot, scratch) {
            *conv = std::mem::take(scratch.conv_mut());
            *offset = scratch.offset();
        }
        if std::env::var_os("HIGGS_INKLING_TRACE").is_some() {
            if let Ok((h, _)) = &out {
                if let Ok(h32) = h.as_dtype(Dtype::Float32) {
                    let mabs = ops::abs(&h32)
                        .and_then(|a| a.max(None))
                        .map(|m| m.item::<f32>())
                        .unwrap_or(f32::NAN);
                    let mean = h32
                        .mean(None)
                        .map(|m| m.item::<f32>())
                        .unwrap_or(f32::NAN);
                    eprintln!("hstats visit {visit_idx} maxabs {mabs:10.5} mean {mean:12.7}");
                }
            }
        }
        if let Some((wanted, collected, false)) = &mut self.tap_capture {
            if wanted.contains(&visit_idx) {
                if let Ok((h, _)) = &out {
                    collected.push((visit_idx, h.clone()));
                }
            }
        }
        // Overlap host graph construction with earlier visits on the same MLX stream.
        static SUBMIT_EVERY: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let override_interval = SUBMIT_EVERY.get_or_init(|| {
            std::env::var("HIGGS_INKLING_SUBMIT_EVERY")
                .ok()
                .and_then(|value| value.parse().ok())
        });
        let finished = visit_idx + 1;
        if let Ok((hidden, _)) = &out
            && finished < self.visits.len()
            && crate::mlx_exec::held()
        {
            let interval = override_interval.unwrap_or_else(|| {
                if hidden.dim(1) == 1 && inkling_mini_prefill_default(&self.args.text_config) {
                    4
                } else {
                    0
                }
            });
            if interval > 0
                && finished % interval == 0
                && matches!(
                    mlx_rs::Device::try_default().and_then(|device| device.get_type()),
                    Ok(mlx_rs::DeviceType::Gpu)
                )
            {
                crate::mlx_exec::async_eval([hidden])?;
            }
        }
        out
    }

    /// Post-attention + MLP tail shared by both variants (reference
    /// `DecoderLayer.__call__` tail). Boundary layers skip the block-residual
    /// add and push `normed_residual` onto the block stack instead — the
    /// normed post-attention stream alone feeds the MLP mixer.
    fn layer_tail(
        common: &mut LayerCommon,
        conv: &mut InklingConvState,
        attn_out: Array,
        x32: &Array,
        normed_residual: &Array,
        block_states: Option<Array>,
        is_boundary: bool,
        eps: f32,
        messages: Option<&Array>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let dtype = attn_out.dtype();
        let (h, hw) =
            common
                .post_attention_convolution
                .forward(&attn_out, conv.windows[2].as_ref())?;
        let tail = common.post_attention_convolution.keep_state(&hw)?;
        conv.store(2, hw, tail);
        let h32 = h.as_dtype(Dtype::Float32)?;
        let (residual, block_states) = if is_boundary {
            let block = normed_residual.expand_dims(0)?;
            let bs = match block_states {
                Some(bs) => Some(ops::concatenate_axis(&[&bs, &block], 0)?),
                None => Some(block),
            };
            (h32, bs)
        } else {
            (x32.add(&h32)?, block_states)
        };
        let normed = rms_norm_no_weight(&residual, eps)?;
        let mut mlp_in = common.mlp_input.single(block_states.as_ref(), &normed)?;
        // Loop-core visits gate the mlp input with the 4th message slot
        // (reference `mlp_message_gate`, applied pre-`post_attention_layernorm`).
        if let (Some(gates), Some(m)) = (&common.message_gates, messages) {
            mlp_in = gates.mlp.forward(&mlp_in, &m.index((.., .., 3, ..)))?;
        }
        let mlp_out = common
            .mlp
            .forward(&common.post_attention_layernorm.forward(&mlp_in)?.as_dtype(dtype)?)?;
        let (m, mw) =
            common
                .post_mlp_convolution
                .forward(&mlp_out, conv.windows[3].as_ref())?;
        let tail = common.post_mlp_convolution.keep_state(&mw)?;
        conv.store(3, mw, tail);
        let out = residual.add(&m.as_dtype(Dtype::Float32)?)?;
        Ok((out.as_dtype(dtype)?, block_states))
    }

    fn forward_local(
        layer: &mut LocalLayer,
        args: &Inkling2TextArgs,
        x: Array,
        block_states: Option<Array>,
        slot: &mut InklingLayerCache,
        layer_idx: i32,
        messages: Option<&Array>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let InklingLayerCache::Sliding { kv, conv } = slot else {
            return Err(Exception::custom("inkling2 local layer needs a sliding cache"));
        };
        let x32 = x.as_dtype(Dtype::Float32)?;
        let normed_residual = rms_norm_no_weight(&x32, args.rms_norm_eps)?;
        let dtype = x.dtype();
        // 2086: local layers take their attention input from the single-query
        // block attention (layer 0: the residual itself); loop-core visits
        // then pass q/k/v through their message gates. All three states share
        // the single input norm.
        let base = match &layer.common.attention_input {
            Some(ai) => ai.single(block_states.as_ref(), &normed_residual)?,
            None => x.clone(),
        };
        let (q_in, k_in, v_in) = match (&layer.common.message_gates, messages) {
            (Some(gates), Some(m)) => (
                gates.q.forward(&base, &m.index((.., .., 0, ..)))?,
                gates.k.forward(&base, &m.index((.., .., 1, ..)))?,
                gates.v.forward(&base, &m.index((.., .., 2, ..)))?,
            ),
            _ => (base.clone(), base.clone(), base.clone()),
        };
        let q_normed = layer.self_attn.input_layernorm.forward(&q_in)?.as_dtype(dtype)?;
        let k_normed = layer.self_attn.input_layernorm.forward(&k_in)?.as_dtype(dtype)?;
        let v_normed = layer.self_attn.input_layernorm.forward(&v_in)?.as_dtype(dtype)?;
        let k_proj = layer.self_attn.inner.k_proj.forward(&k_normed)?;
        let v_proj = layer.self_attn.inner.v_proj.forward(&v_normed)?;
        let (k, kw) = layer
            .self_attn
            .k_sconv
            .forward(&k_proj, conv.windows[0].as_ref())?;
        let tail = layer.self_attn.k_sconv.keep_state(&kw)?;
        conv.store(0, kw, tail);
        let (v, vw) = layer
            .self_attn
            .v_sconv
            .forward(&v_proj, conv.windows[1].as_ref())?;
        let tail = layer.self_attn.v_sconv.keep_state(&vw)?;
        conv.store(1, vw, tail);
        let q = layer.self_attn.inner.q_proj.forward(&q_normed)?;
        let r = layer.self_attn.inner.r_proj.forward(&q_normed)?;
        let attn = layer.self_attn.inner.attend(
            &q_normed,
            &q,
            &k,
            &v,
            &r,
            None,
            KvStore::Rotating(kv),
        )?;
        Self::layer_tail(
            &mut layer.common,
            conv,
            attn,
            &x32,
            &normed_residual,
            block_states,
            layer_idx % args.n_layers_per_attn_res_block == 0,
            args.rms_norm_eps,
            messages,
        )
    }

    fn forward_global(
        layer: &mut GlobalLayer,
        args: &Inkling2TextArgs,
        x: Array,
        block_states: Option<Array>,
        slot: &mut InklingLayerCache,
        layer_idx: i32,
        messages: Option<&Array>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let InklingLayerCache::Full { kv, conv } = slot else {
            return Err(Exception::custom("inkling2 global layer needs a full KV cache"));
        };
        let x32 = x.as_dtype(Dtype::Float32)?;
        let normed_residual = rms_norm_no_weight(&x32, args.rms_norm_eps)?;
        let dtype = x.dtype();

        // 3-query block-mixed attention input (layer 0 fallback: x itself).
        let (q_in, k_in, v_in) = match &layer.common.attention_input {
            Some(ai) => {
                let ai = ai.forward(block_states.as_ref(), &normed_residual)?; // [B, L, 3, D]
                (
                    ai.index((.., .., 0, ..)),
                    ai.index((.., .., 1, ..)),
                    ai.index((.., .., 2, ..)),
                )
            }
            None => (x.clone(), x.clone(), x.clone()),
        };
        // Loop-core visits: gate each block-mixed input with its message
        // slot before the per-query input norms (reference `_mix_messages`).
        let (q_in, k_in, v_in) = match (&layer.common.message_gates, messages) {
            (Some(gates), Some(m)) => (
                gates.q.forward(&q_in, &m.index((.., .., 0, ..)))?,
                gates.k.forward(&k_in, &m.index((.., .., 1, ..)))?,
                gates.v.forward(&v_in, &m.index((.., .., 2, ..)))?,
            ),
            _ => (q_in, k_in, v_in),
        };
        let q_normed = layer
            .self_attn
            .q_input_layernorm
            .forward(&q_in)?
            .as_dtype(dtype)?;
        let k_normed = layer
            .self_attn
            .k_input_layernorm
            .forward(&k_in)?
            .as_dtype(dtype)?;
        let v_normed = layer
            .self_attn
            .v_input_layernorm
            .forward(&v_in)?
            .as_dtype(dtype)?;

        let k_proj = layer.self_attn.inner.k_proj.forward(&k_normed)?;
        let v_proj = layer.self_attn.inner.v_proj.forward(&v_normed)?;
        // Dynamic conv inputs are the NORMED key/value states (reference
        // `FullAttention.__call__` receives the normed inputs from
        // `_self_attention` and feeds them straight to the sconv).
        let (k, kw) = layer.self_attn.k_sconv.forward(
            &k_proj,
            &k_normed.as_dtype(Dtype::Float32)?,
            conv.windows[0].as_ref(),
        )?;
        let tail = layer.self_attn.k_sconv.keep_state(&kw)?;
        conv.store(0, kw, tail);
        let (v, vw) = layer.self_attn.v_sconv.forward(
            &v_proj,
            &v_normed.as_dtype(Dtype::Float32)?,
            conv.windows[1].as_ref(),
        )?;
        let tail = layer.self_attn.v_sconv.keep_state(&vw)?;
        conv.store(1, vw, tail);
        let q = layer.self_attn.inner.q_proj.forward(&q_normed)?;
        let r = layer.self_attn.inner.r_proj.forward(&q_normed)?;

        // tau = 1 + alpha * ln(max((pos+1)/n_floor, 1)), pos from pre-offset.
        let pre_offset = kv.offset();
        let l = x.dim(1);
        let pos = f32_positions(pre_offset, l)?
            .add(Array::from_f32(1.0))?
            .divide(Array::from_f32(layer.self_attn.log_scaling_n_floor as f32))?;
        let pos = ops::maximum(&pos, &Array::from_f32(1.0))?;
        let tau = ops::log(&pos)?
            .multiply(Array::from_f32(layer.self_attn.log_scaling_alpha))?
            .add(Array::from_f32(1.0))?
            .expand_dims(0)?; // [1, L]

        let attn = layer.self_attn.inner.attend(
            &q_normed,
            &q,
            &k,
            &v,
            &r,
            Some(&tau),
            KvStore::Stepping(kv),
        )?;
        Self::layer_tail(
            &mut layer.common,
            conv,
            attn,
            &x32,
            &normed_residual,
            block_states,
            layer_idx % args.n_layers_per_attn_res_block == 0,
            args.rms_norm_eps,
            messages,
        )
    }
}

// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------

/// Outcome of mapping one checkpoint key onto our parameter tree.
enum Renamed {
    Skip,
    Map { path: String, swap_conv_axes: bool },
    /// One of the two `cross_pass_*` query tensors; stashed by the loader
    /// and assembled into `model.message_input.query` after the sweep.
    CrossPassQueries { kv: bool },
}

/// Rename the tail of `layers.{n}.{tail}` from the original checkpoint
/// vocabulary to our module vocabulary. Order matters: member-level sconv
/// renames run before the generic `.attn.` catch-all.
fn rename_layer_tail(tail: &str) -> (String, bool) {
    let mut t = tail.to_string();
    let mut swap = false;
    // sconv members (dynamic + static convs share the vocabulary).
    if t.contains("sconv.static_w") {
        t = t.replace("sconv.static_w", "static_weight");
    }
    if t.contains("sconv.weight_proj") {
        t = t.replace("sconv.weight_proj", "weight_proj.weight");
    }
    if t.contains("sconv.weight") {
        t = t.replace("sconv.weight", "conv1d.weight");
        swap = true; // PyTorch [D, K, 1] -> MLX [D, 1, K]
    }
    for (old, new) in [
        ("wq_du", "q_proj"),
        ("wk_dv", "k_proj"),
        ("wv_dv", "v_proj"),
        ("wr_du", "r_proj"),
        ("wo_ud", "o_proj"),
        ("gate_attn", "gate_proj"),
        ("attn_sink_proj", "sink_proj"),
    ] {
        t = t.replace(old, new);
    }
    // Cross-pass message gates (original `controllers.*` vocabulary; MLX
    // releases already use the target names). Must run before the generic
    // `.attn.` catch-all below.
    t = t.replace("controllers.attn.", "q_message_gate.");
    t = t.replace("controllers.k.", "k_message_gate.");
    t = t.replace("controllers.v.", "v_message_gate.");
    t = t.replace("controllers.mlp.", "mlp_message_gate.");
    t = t.replace("_message_gate.down_weight", "_message_gate.down_proj.weight");
    t = t.replace("_message_gate.forget_weight", "_message_gate.forget_gate_proj.weight");
    t = t.replace("_message_gate.gain_weight", "_message_gate.message_gate_proj.weight");
    t = t.replace("attn_sconv.", "post_attention_convolution.");
    t = t.replace("mlp_sconv.", "post_mlp_convolution.");
    t = t.replace("mlp_norm.", "post_attention_layernorm.");
    t = t.replace("attn_norm.", "input_layernorm.");
    t = t.replace("q_input_norm.", "q_input_layernorm.");
    t = t.replace("k_input_norm.", "k_input_layernorm.");
    t = t.replace("v_input_norm.", "v_input_layernorm.");
    t = t.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias");
    t = t.replace("w13_weight", "gate_up_proj.weight");
    t = t.replace("w2_weight", "down_proj.weight");
    // Catch-all last: only matches a literal `.attn.` segment.
    t = t.replace(".attn.", ".self_attn.");
    (t, swap)
}

/// Map a checkpoint key (original `model.llm.*` or MLX
/// `model.language_model.*` layout) onto our split-layer parameter paths.
fn rename_inkling2_key(key: &str, schedule: &[bool]) -> Renamed {
    if key.contains("mtp") {
        return Renamed::Skip; // Stage 3: the DSpark speculator.
    }
    if let Some(rest) = key
        .strip_prefix("model.vision_tower.")
        .or_else(|| key.strip_prefix("model.visual."))
    {
        // MLX-format keys are already in tower vocabulary; original-format
        // keys need the checkpoint.py renames. `backbone.` is the original
        // prefix for everything below the tower.
        let rest = rest.strip_prefix("backbone.").unwrap_or(rest);
        let mut t = rest.to_owned();
        // Original (PyTorch) format names first.
        if t.starts_with("ln_pre.") {
            t = format!("pre_layernorm.{}", &t[7..]);
        }
        if t.starts_with("proj_in.") {
            t = format!("merger_linear_1.{}", &t[8..]);
        }
        if t.starts_with("proj_out.") {
            t = format!("merger_linear_2.{}", &t[9..]);
        }
        t = t.replace(".position_embedding.weight", ".position_embedding");
        t = t.replace(".ln_1.", ".layernorm_before.");
        t = t.replace(".ln_2.", ".layernorm_after.");
        t = t.replace(".mlp.c_fc.", ".mlp.fc1.");
        t = t.replace(".mlp.c_proj.", ".mlp.fc2.");
        t = t.replace(".ls_1.gamma", ".lambda_1");
        t = t.replace(".ls_2.gamma", ".lambda_2");
        // Both formats nest the embeddings under `embeddings.`; our tower
        // keeps them flat. `merger.linear_*` and `mlp.fc*` map onto the
        // rustified field names.
        if let Some(e) = t.strip_prefix("embeddings.") {
            t = e.to_owned();
        }
        if let Some(m) = t.strip_prefix("merger.linear_1.") {
            t = format!("merger_linear_1.{m}");
        }
        if let Some(m) = t.strip_prefix("merger.linear_2.") {
            t = format!("merger_linear_2.{m}");
        }
        t = t.replace(".mlp.fc1.", ".mlp_fc1.");
        t = t.replace(".mlp.fc2.", ".mlp_fc2.");
        return Renamed::Map {
            path: format!("model.vision_tower.{t}"),
            swap_conv_axes: false,
        };
    }
    if key.starts_with("model.visual.") || key.starts_with("model.vision_tower.") {
        return Renamed::Skip; // unreachable; kept for safety with the ViT tower.
    }
    if key.starts_with("lm_head.") {
        return Renamed::Map { path: key.to_owned(), swap_conv_axes: false };
    }
    let Some((rest, orig_format)) = [
        key.strip_prefix("model.llm.").map(|r| (r, true)),
        key.strip_prefix("model.language_model.").map(|r| (r, false)),
    ]
    .into_iter()
    .flatten()
    .next()
    else {
        return Renamed::Skip;
    };

    if orig_format {
        if let Some(t) = rest.strip_prefix("unembed.") {
            return Renamed::Map { path: format!("lm_head.{t}"), swap_conv_axes: false };
        }
        if let Some(t) = rest.strip_prefix("embed.") {
            return Renamed::Map { path: format!("model.embed_tokens.{t}"), swap_conv_axes: false };
        }
        if rest == "attn_res.output_query" {
            return Renamed::Map {
                path: "model.final_input.query".into(),
                swap_conv_axes: false,
            };
        }
        if let Some(n) = rest.strip_prefix("attn_res.mlp_queries.") {
            return Renamed::Map {
                path: format!("model.layers.{n}.mlp_input.query"),
                swap_conv_axes: false,
            };
        }
        if rest == "attn_res.cross_pass_queries" {
            return Renamed::CrossPassQueries { kv: false };
        }
        if rest == "attn_res.cross_pass_kv_queries" {
            return Renamed::CrossPassQueries { kv: true };
        }
        if let Some(n) = rest.strip_prefix("attn_res.attn_queries.") {
            let Ok(n) = n.parse::<i32>() else {
                return Renamed::Skip;
            };
            // Query i belongs to layer i + 1 (layer 0 has none).
            return Renamed::Map {
                path: format!("model.layers.{}.attention_input.query", n + 1),
                swap_conv_axes: false,
            };
        }
    } else {
        for (seg, out) in [
            ("embed_tokens.", "model.embed_tokens."),
            ("embed_norm.", "model.embed_norm."),
            ("norm.", "model.norm."),
        ] {
            if let Some(t) = rest.strip_prefix(seg) {
                return Renamed::Map { path: format!("{out}{t}"), swap_conv_axes: false };
            }
        }
        if rest == "final_input.query" {
            return Renamed::Map {
                path: "model.final_input.query".into(),
                swap_conv_axes: false,
            };
        }
        if rest == "message_input.query" {
            return Renamed::Map {
                path: "model.message_input.query".into(),
                swap_conv_axes: false,
            };
        }
    }

    let Some(t) = rest.strip_prefix("layers.") else {
        return Renamed::Skip;
    };
    let Some((n_str, tail)) = t.split_once('.') else {
        return Renamed::Skip;
    };
    let Ok(abs) = n_str.parse::<usize>() else {
        return Renamed::Skip;
    };
    let Some(&is_local) = schedule.get(abs) else {
        return Renamed::Skip;
    };
    // Position within the local/global vector.
    let pos = schedule[..=abs]
        .iter()
        .filter(|&&l| l == is_local)
        .count()
        - 1;
    let (tail, swap) = if orig_format {
        rename_layer_tail(tail)
    } else {
        (tail.to_owned(), false)
    };

    // Attention-struct fields vs common fields.
    let path = if let Some((field, gate_tail)) = [
        "q_message_gate",
        "k_message_gate",
        "v_message_gate",
        "mlp_message_gate",
    ]
    .into_iter()
    .find_map(|p| tail.strip_prefix(p).map(|r| (p.trim_end_matches("_message_gate"), r.strip_prefix('.'))))
    .and_then(|(f, r)| r.map(|r| (f, r)))
    {
        // Loop-core message gates live on the common layer.
        format!(
            "model.{}_layers.{pos}.common.message_gates.{field}.{gate_tail}",
            if is_local { "local" } else { "global" }
        )
    } else if tail.starts_with("input_layernorm.")
        || tail.starts_with("q_input_layernorm.")
        || tail.starts_with("k_input_layernorm.")
        || tail.starts_with("v_input_layernorm.")
    {
        format!("model.{}_layers.{pos}.self_attn.{tail}", if is_local { "local" } else { "global" })
    } else if let Some(rest) = tail.strip_prefix("self_attn.") {
        // Attention-core tensors live on the wrapped `Attention` module; the
        // wrapper's own convs and input norms sit beside `inner`.
        const ATTENTION_CORE: [&str; 10] = [
            "q_proj", "k_proj", "v_proj", "r_proj", "o_proj", "gate_proj",
            "sink_proj", "rel_logits_proj", "q_l2_clip", "rel_l2_clip",
        ];
        let inner = ATTENTION_CORE
            .iter()
            .any(|f| rest == *f || rest.starts_with(&format!("{f}.")));
        let sep = if inner { "self_attn.inner." } else { "self_attn." };
        format!(
            "model.{}_layers.{pos}.{sep}{rest}",
            if is_local { "local" } else { "global" }
        )
    } else {
        format!(
            "model.{}_layers.{pos}.common.{tail}",
            if is_local { "local" } else { "global" }
        )
    };
    Renamed::Map { path, swap_conv_axes: swap }
}

/// Load an inkling2/inkling2_loop checkpoint directory.
pub fn load_inkling2_model<P: AsRef<Path>>(model_dir: P) -> Result<Inkling2CausalLM, ModelError> {
    use std::collections::HashSet;

    let dir = model_dir.as_ref();
    let args: Inkling2Args =
        serde_json::from_reader(std::fs::File::open(dir.join("config.json"))?)?;
    let quant = crate::load_checkpoint_quantization_settings(dir)?;
    tracing::info!(
        layers = args.text_config.num_hidden_layers,
        hidden_size = args.text_config.hidden_size,
        experts_per_tok = args.text_config.num_experts_per_tok,
        "Loading inkling2 model"
    );
    let schedule = args.text_config.schedule();
    let mut model = Inkling2CausalLM::new(args, quant.as_ref())?;

    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| x == "safetensors") && !p.ends_with("mtp.safetensors")
        })
        .collect();
    files.sort();

    let mut params = model.parameters_mut().flatten();
    let mut assigned: HashSet<String> = HashSet::new();
    let mut cross_pass_q: Option<Array> = None;
    let mut cross_pass_kv: Option<Array> = None;
    for file in &files {
        let loaded = Array::load_safetensors(file)
            .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
        for (key, value) in loaded {
            match rename_inkling2_key(&key, &schedule) {
                Renamed::Skip => {
                    tracing::debug!(key = %key, "inkling2: skipped checkpoint key");
                }
                Renamed::CrossPassQueries { kv } => {
                    if kv {
                        cross_pass_kv = Some(value);
                    } else {
                        cross_pass_q = Some(value);
                    }
                }
                Renamed::Map { path, swap_conv_axes } => {
                    let value = if swap_conv_axes {
                        value.swap_axes(1, 2).map_err(|e| {
                            ModelError::UnsupportedModel(format!(
                                "inkling2 conv weight swap failed for {key}: {e}"
                            ))
                        })?
                    } else {
                        value
                    };
                    // Reference loader keeps the gate controllers in f32
                    // (down_proj stays in its checkpoint dtype).
                    let value = if path.ends_with("forget_gate_proj.weight")
                        || path.ends_with("message_gate_proj.weight")
                    {
                        value.as_dtype(Dtype::Float32).map_err(|e| {
                            ModelError::UnsupportedModel(format!(
                                "inkling2 gate weight f32 cast failed for {key}: {e}"
                            ))
                        })?
                    } else {
                        value
                    };
                    if let Some(param) = params.get_mut(path.as_str()) {
                        **param = value;
                        assigned.insert(path);
                    } else {
                        tracing::warn!(key = %key, path = %path, "inkling2: no parameter for key");
                    }
                }
            }
        }
    }

    // Assemble `model.message_input.query` `[n_core, 4, D]` f32 from the
    // two stashed cross-pass tensors: the q tensor holds `[q, mlp]` rows and
    // the kv tensor `[k, v]`, interleaved as q, k, v, mlp (reference
    // `sanitize`).
    if let (Some(qm), Some(kv)) = (cross_pass_q.take(), cross_pass_kv.take()) {
        let d = qm.dim(i32::try_from(qm.ndim()).unwrap_or(2) - 1);
        let q = qm.reshape(&[-1, 2, d])?; // [n, 2, D]
        let kv = kv.reshape(&[-1, 2, d])?; // [n, 2, D]
        let query = ops::concatenate_axis(
            &[
                &q.index((.., 0..1, ..)),
                &kv,
                &q.index((.., 1..2, ..)),
            ],
            1,
        )?
        .as_dtype(Dtype::Float32)?;
        let path = "model.message_input.query";
        if let Some(param) = params.get_mut(path) {
            **param = query;
            assigned.insert(path.to_string());
        } else {
            tracing::warn!(
                path,
                "inkling2: cross-pass queries present but model has no message_input"
            );
        }
    }

    // Completeness: every non-aux parameter must have been assigned. Aux
    // tensors (scales/biases/signs) are legitimately absent for dense tensors.
    let missing: Vec<String> = params
        .keys()
        .filter(|p| {
            let key: &str = p;
            !assigned.contains(key)
                && !key.ends_with(".scales")
                && !key.ends_with(".biases")
                && !key.ends_with(".signs")
                && !key.ends_with(".global_scale")
                && !key.ends_with(".bias") // [0] = checkpoint carries none
        })
        .map(|p| p.to_string())
        .collect();
    if !missing.is_empty() {
        let sample = missing.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
        return Err(ModelError::UnsupportedModel(format!(
            "inkling2: {} parameters missing from checkpoint (e.g. {sample})",
            missing.len()
        )));
    }

    // Recover each expert band's packed format from the loaded shapes: the
    // release quantizes layers 0-19 as NVFP4 g16 (+per-expert global_scale)
    // and 20-23 as MXFP8 g32, none of which config.json's quantization block
    // declares (it only describes the dense affine tensors).
    let (hidden, intermediate) = (
        model.args.text_config.hidden_size,
        model.args.text_config.intermediate_size,
    );
    for layer in &mut model.model.local_layers {
        let experts = &mut layer.common.mlp.experts;
        experts.gate_up_proj.infer_format(hidden);
        experts.down_proj.infer_format(intermediate);
    }
    for layer in &mut model.model.global_layers {
        let experts = &mut layer.common.mlp.experts;
        experts.gate_up_proj.infer_format(hidden);
        experts.down_proj.infer_format(intermediate);
    }

    model
        .eval()
        .map_err(|e| ModelError::Io(std::io::Error::other(e.to_string())))?;
    Ok(model)
}


#[allow(clippy::panic, clippy::unwrap_used)]
#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::module::Param;

    /// Tiny text config mirroring the mlx-lm inkling2 test (no loop).
    fn tiny_text_args() -> Inkling2TextArgs {
        serde_json::from_str(
            r#"{
                "hidden_size": 64,
                "num_hidden_layers": 8,
                "vocab_size": 128,
                "unpadded_vocab_size": 120,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 2,
                "swa_head_dim": 16,
                "sliding_window_size": 8,
                "local_layer_ids": [0, 1, 2, 3, 4, 6],
                "d_rel": 4,
                "rel_extent": 8,
                "log_scaling_n_floor": 4,
                "log_scaling_alpha": 0.1,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 3.0,
                "rel_l2_clip_threshold": 2.0,
                "sconv_kernel_size": 4,
                "n_layers_per_attn_res_block": 3,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "intermediate_size": 64,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 2.0,
                "final_logit_softcapping": 30.0
            }"#,
        )
        .unwrap()
    }

    /// Same tiny config plus a loop: core layers 1..4 run 3 passes.
    fn looped_text_args() -> Inkling2TextArgs {
        let mut args = tiny_text_args();
        args.loop_config = Some(InklingLoopConfig {
            core_start: 1,
            core_end: 4,
            num_passes: 3,
            gate_rank: 8,
            is_varloop: false,
        });
        args
    }

    /// Fill every parameter with seeded random values: clip scales near one,
    /// norms near one, expert stacks quantized affine (32, 4) like a real
    /// checkpoint, everything else fan-in scaled normals.
    /// Fill every parameter with seeded random values. QLinear/QEmbedding
    /// modules already carry real dense dims (`linear` builds dense when the
    /// checkpoint is unquantized), so they only need values; raw `Param`
    /// placeholders are rebuilt from the config dims by path.
    fn randomize(model: &mut Inkling2CausalLM) {
        mlx_rs::random::seed(0);
        let text = model.args.text_config.clone();
        let (hidden, k) = (text.hidden_size, text.sconv_kernel_size);
        let (h_full, hd_full) = (text.num_attention_heads, text.head_dim);
        let (h_swa, hd_swa) = (text.swa_num_attention_heads, text.swa_head_dim);
        let kv_local = text.swa_num_key_value_heads * text.swa_head_dim;
        let kv_global = text.num_key_value_heads * text.head_dim;
        let r_local = text.sliding_window_size;
        let r_global = text.rel_extent;
        let n_core = text
            .loop_config
            .as_ref()
            .map_or(0, |lc| (lc.core_end - lc.core_start).max(0));
        let mut params = model.parameters_mut().flatten();
        let mut missing: Vec<String> = Vec::new();
        for (path, slot) in params.iter_mut() {
            let (shape, dtype): (&[i32], Dtype) = if path.ends_with("embed_tokens.weight") {
                (&[text.vocab_size, hidden], Dtype::Bfloat16)
            } else if path.contains(".self_attn.k_sconv.conv1d.weight")
                || path.contains(".self_attn.v_sconv.conv1d.weight")
            {
                let dims = if path.contains("local_layers") {
                    kv_local
                } else {
                    kv_global
                };
                (&[dims, 1, k], Dtype::Bfloat16)
            } else if path.ends_with("post_attention_convolution.conv1d.weight")
                || path.ends_with("post_mlp_convolution.conv1d.weight")
            {
                (&[hidden, 1, k], Dtype::Bfloat16)
            } else if path.ends_with("sconv.static_weight") {
                (&[k, kv_global], Dtype::Bfloat16)
            } else if path.ends_with("rel_logits_proj.proj") {
                let extent = if path.contains("local_layers") {
                    r_local
                } else {
                    r_global
                };
                (&[text.d_rel, extent], Dtype::Float32)
            } else if path.ends_with("q_l2_clip.scale") {
                let dims = if path.contains("local_layers") {
                    (h_swa, hd_swa)
                } else {
                    (h_full, hd_full)
                };
                (&[dims.0, dims.1], Dtype::Bfloat16)
            } else if path.ends_with("rel_l2_clip.scale") {
                let heads = if path.contains("local_layers") {
                    h_swa
                } else {
                    h_full
                };
                (&[heads, text.d_rel], Dtype::Bfloat16)
            } else if path.ends_with("attention_input.query") {
                let queries = if path.contains("local_layers") { 1 } else { 3 };
                (&[queries, hidden], Dtype::Float32)
            } else if path.ends_with("mlp_input.query")
                || path.ends_with("final_input.query")
            {
                (&[1, hidden], Dtype::Float32)
            } else if path.ends_with("message_input.query") {
                (&[n_core, 4, hidden], Dtype::Float32)
            } else if path.ends_with("mlp.gate.weight") {
                (&[text.n_routed_experts, hidden], Dtype::Float32)
            } else if path.ends_with("e_score_correction_bias") {
                (&[text.n_routed_experts], Dtype::Float32) // zeros, like training init
            } else if path.ends_with(".scales")
                || path.ends_with(".biases")
                || path.ends_with(".signs")
                || path.ends_with("experts.gate_up_proj.global_scale")
                || path.ends_with("experts.down_proj.global_scale")
            {
                // Dense-mode QLinear aux placeholders (and absent band scales):
                // intentionally empty until a quantized checkpoint fills them.
                continue;
            } else if path.ends_with("experts.gate_up_proj.weight")
                || path.ends_with("experts.down_proj.weight")
            {
                continue; // expert stacks are rebuilt below (need [E, out, in])
            } else if path.ends_with("norm.weight") || path.ends_with("layernorm.weight") {
                // Keep the [hidden] shape from construction.
                ((**slot).shape(), Dtype::Bfloat16)
            } else if path.ends_with("forget_gate_proj.weight")
                || path.ends_with("message_gate_proj.weight")
            {
                ((**slot).shape(), Dtype::Float32)
            } else if path.ends_with("down_proj.weight") {
                // Message-gate `down` (experts handled above); checkpoint bf16.
                ((**slot).shape(), Dtype::Bfloat16)
            } else {
                // QLinear dense projections: keep constructed shape.
                ((**slot).shape(), Dtype::Bfloat16)
            };
            let raw =
                mlx_rs::random::normal::<f32>(shape, None, None, None).unwrap();
            let scaled = if path.ends_with("e_score_correction_bias") {
                Array::zeros::<f32>(shape).unwrap()
            } else if path.ends_with("clip.scale") {
                mlx_rs::random::uniform::<f32, f32>(1.0, 1.5, shape, None).unwrap()
            } else if path.ends_with("norm.weight") || path.ends_with("layernorm.weight") {
                raw.multiply(&Array::from_slice::<f32>(&[0.1], &[1]))
                    .unwrap()
                    .add(&Array::from_slice::<f32>(&[1.0], &[1]))
                    .unwrap()
            } else if path.ends_with("embed_tokens.weight") || path.ends_with("lm_head.weight")
            {
                raw.multiply(&Array::from_slice::<f32>(&[0.05], &[1])).unwrap()
            } else {
                let fan_in = *shape.last().unwrap_or(&1) as f32;
                raw.multiply(&Array::from_slice::<f32>(&[fan_in.powf(-0.5)], &[1]))
                    .unwrap()
            };
            **slot = scaled.as_dtype(dtype).unwrap();
        }
        // Expert stacks: quantize random [E, out, in] tensors so the gather
        // path runs the real affine quantized matmul.
        let (experts, intermediate) = (text.n_routed_experts, text.intermediate_size);
        let quantized = |out: i32, input: i32| {
            let raw = mlx_rs::random::normal::<f32>(&[experts, out, input], None, None, None)
                .unwrap();
            let (weight, scales, biases) = ops::quantize(&raw, 32, 4).unwrap();
            (weight, scales, biases)
        };
        for common in model
            .model
            .local_layers
            .iter_mut()
            .map(|l| &mut l.common)
            .chain(model.model.global_layers.iter_mut().map(|l| &mut l.common))
        {
            let mlp = &mut common.mlp;
            let (w, s, b) = quantized(2 * intermediate, hidden);
            mlp.experts.gate_up_proj.weight = Param::new(w);
            mlp.experts.gate_up_proj.scales = Param::new(s);
            mlp.experts.gate_up_proj.biases = Param::new(b);
            mlp.experts.gate_up_proj.mode = crate::quant_mode::QuantMode::Affine;
            mlp.experts.gate_up_proj.bits = 4;
            mlp.experts.gate_up_proj.group_size = 32;
            let (w, s, b) = quantized(hidden, intermediate);
            mlp.experts.down_proj.weight = Param::new(w);
            mlp.experts.down_proj.scales = Param::new(s);
            mlp.experts.down_proj.biases = Param::new(b);
            mlp.experts.down_proj.mode = crate::quant_mode::QuantMode::Affine;
            mlp.experts.down_proj.bits = 4;
            mlp.experts.down_proj.group_size = 32;
        }
        // Belt and suspenders: no [1] placeholders may survive randomize.
        let params = model.parameters().flatten();
        for (path, arr) in params.iter() {
            let aux = path.ends_with(".scales")
                || path.ends_with(".biases")
                || path.ends_with(".signs")
                || path.ends_with("global_scale")
                || path.ends_with("e_score_correction_bias");
            if arr.size() <= 1 && !aux {
                missing.push(path.to_string());
            }
        }
        assert!(
            missing.is_empty(),
            "unrandomized placeholder params: {missing:?}"
        );
        model.eval().unwrap();
    }

    fn tiny_model(args: Inkling2TextArgs) -> Inkling2CausalLM {
        let model_args = Inkling2Args {
            model_type: "inkling2".to_owned(),
            text_config: args,
            vision_config: None,
            image_token_id: 127,
        };
        let mut model = Inkling2CausalLM::new(model_args, None).unwrap();
        randomize(&mut model);
        model
    }

    fn tokens(count: i32, vocab: i32) -> Array {
        let raw =
            mlx_rs::random::uniform::<f32, f32>(0.0, vocab as f32, &[1, count], None).unwrap();
        ops::floor(&raw).unwrap().as_dtype(Dtype::Uint32).unwrap()
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let diff = a
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(&b.as_dtype(Dtype::Float32).unwrap())
            .unwrap();
        ops::abs(&diff).unwrap().max(None).unwrap().item::<f32>()
    }

    #[test]
    fn forward_shape_and_dtype() {
        let mut model = crate::AnyModel::Inkling2(tiny_model(tiny_text_args()));
        let mut cache = model.make_cache().unwrap();
        let inputs = Array::from_slice::<u32>(&[0, 1], &[1, 2]);
        let out = model.forward(&inputs, None, &mut cache).unwrap();
        // `forward` is the generation step: logits for the last position.
        assert_eq!(out.shape(), &[1, 1, 120]);
        assert_eq!(out.dtype(), Dtype::Float32);
        let mut cache = model.make_cache().unwrap();
        let all = model.forward_all_logits(&inputs, None, &mut cache).unwrap();
        assert_eq!(all.shape(), &[1, 2, 120]);
        assert!(max_abs_diff(&all.index((.., -1..)), &out) < 1e-5);
    }

    #[test]
    /// `forward` returns last-position logits; the cached reference is
    /// `forward_all_logits`, sliced at each chunk's last position.
    fn cached_matches_full_no_loop() {
        let mut model = tiny_model(tiny_text_args());
        let tokens = tokens(20, 120);
        let full = {
            let mut cache = model.make_cache();
            model.forward_all_logits(&tokens, None, &mut cache).unwrap()
        };
        let last = |out: &Array| out.index((.., -1..));
        let at = |pos: i32| full.index((.., pos..pos + 1));
        let mut cache = model.make_cache();
        let c1 = model
            .forward(&tokens.index((.., 0..6)), None, &mut cache)
            .unwrap();
        assert!(max_abs_diff(&last(&c1), &at(5)) < 2e-3, "chunk1 diverged");
        let c2 = model
            .forward(&tokens.index((.., 6..12)), None, &mut cache)
            .unwrap();
        assert!(max_abs_diff(&last(&c2), &at(11)) < 2e-3, "chunk2 diverged");
        for i in 12..20 {
            let step = model
                .forward(&tokens.index((.., i..i + 1)), None, &mut cache)
                .unwrap();
            assert!(
                max_abs_diff(&step, &at(i)) < 2e-3,
                "decode step {i} diverged: {}",
                max_abs_diff(&step, &at(i))
            );
        }
    }

    #[test]
    fn loop_visit_count_and_cache_slots() {
        let args = looped_text_args();
        // 8 layers + 3 core layers × 2 extra passes = 14 visits.
        let visits = args.visits();
        assert_eq!(visits.len(), 14, "visits: {visits:?}");
        let model = tiny_model(looped_text_args());
        assert_eq!(model.make_cache().len(), 14);
    }

    #[test]
    fn cached_matches_full_looped() {
        let mut model = tiny_model(looped_text_args());
        let tokens = tokens(12, 120);
        let full = {
            let mut cache = model.make_cache();
            model.forward_all_logits(&tokens, None, &mut cache).unwrap()
        };
        let at = |pos: i32| full.index((.., pos..pos + 1));
        let mut cache = model.make_cache();
        let mut out = Array::zeros::<f32>(&[1, 0, 120]).unwrap();
        for i in 0..12 {
            let step = model
                .forward(&tokens.index((.., i..i + 1)), None, &mut cache)
                .unwrap();
            let d = max_abs_diff(&step, &at(i));
            assert!(d < 4e-3, "looped decode step {i} diverged: {d}");
            out = ops::concatenate_axis(&[&out, &step], 1).unwrap();
        }
        let _ = out;
    }

    #[test]
    fn sliding_kv_slab_matches_copies_across_compaction_and_rollback() -> Result<(), Exception> {
        let make = |use_slab| InklingRotatingCache {
            max_size: 17,
            use_slab,
            ..InklingRotatingCache::default()
        };
        let reference = &mut make(false);
        let mut slab = make(true);
        for round in 0..100 {
            let width = if round % 7 == 0 { 31 } else { 4 };
            let base = round * 1000;
            let keys = ops::arange::<_, i32>(base, base + width * 6, 1)?
                .as_dtype(Dtype::Float32)?
                .reshape(&[1, 2, width, 3])?;
            let values = keys.as_dtype(Dtype::Bfloat16)?;
            let (rk, rv) = reference.update_and_fetch(keys.clone(), values.clone())?;
            let (sk, sv) = slab.update_and_fetch(keys, values)?;
            assert_eq!(sk.shape(), rk.shape());
            assert_eq!(sv.shape(), rv.shape());
            assert_eq!(max_abs_diff(&sk, &rk), 0.0);
            assert_eq!(max_abs_diff(&sv, &rv), 0.0);
            assert_eq!(slab.offset, reference.offset);
            if round % 3 == 0 {
                reference.trim_by(3);
                slab.trim_by(3);
            }
            if round == 50 {
                slab = slab.try_deep_clone()?;
            }
        }
        Ok(())
    }

    #[test]
    fn speculative_verify_trims_kv_and_convolutions() {
        let mut model = tiny_model(looped_text_args());
        let input = tokens(21, 120);
        for committed in 1..=4 {
            let mut verified = model.make_cache();
            let mut reference = model.make_cache();
            let prompt = input.index((.., ..16));
            model.forward(&prompt, None, &mut verified).unwrap().eval().unwrap();
            model.forward(&prompt, None, &mut reference).unwrap().eval().unwrap();
            for slot in verified.iter_mut().flatten() {
                slot.begin_verify();
            }
            let (_, taps) = model.forward_draft_taps(
                &input.index((.., 16..20)), &mut verified, &[0, 14], true,
            ).unwrap();
            assert_eq!(taps.len(), 2);
            assert!(taps.iter().all(|tap| tap.dim(1) == 4));
            for slot in verified.iter_mut().flatten() {
                slot.commit_verified((4 - committed) as usize);
                assert_eq!(slot.offset(), 16 + committed);
            }
            model.forward(&input.index((.., 16..16 + committed)), None, &mut reference)
                .unwrap().eval().unwrap();
            let next = input.index((.., 20..));
            let actual = model.forward(&next, None, &mut verified).unwrap();
            let expected = model.forward(&next, None, &mut reference).unwrap();
            let diff = max_abs_diff(&actual, &expected);
            assert!(diff < 4e-3, "commit {committed} rows: {diff}");
        }
    }

    #[test]
    fn last_loop_cache_keeps_one_kv_per_physical_layer() -> Result<(), Exception> {
        let mut model = tiny_model(looped_text_args());
        let mut cache = model.make_cache_with_last_loop_kv(true);
        let mut stock = model.make_cache_with_last_loop_kv(false);
        let input = tokens(21, 120);
        let prompt = input.index((.., ..8));
        let shared_logits = model.forward(&prompt, None, &mut cache)?;
        let stock_logits = model.forward(&prompt, None, &mut stock)?;
        assert_eq!(max_abs_diff(&shared_logits, &stock_logits), 0.0);
        model.forward(&input.index((.., 8..16)), None, &mut cache)?.eval()?;
        let kv_slots = cache.iter().flatten().filter(|slot| slot.eval_targets().len() > 4).count();
        assert_eq!(kv_slots, 8);

        let mut reference = cache
            .iter()
            .map(|slot| slot.as_ref().map(InklingLayerCache::try_deep_clone).transpose())
            .collect::<Result<Vec<_>, _>>()?;
        for slot in cache.iter_mut().flatten() {
            slot.begin_verify();
        }
        model.forward_all_logits(&input.index((.., 16..20)), None, &mut cache)?.eval()?;
        for slot in cache.iter_mut().flatten() {
            slot.commit_verified(3);
            assert_eq!(slot.offset(), 17);
        }
        model.forward(&input.index((.., 16..17)), None, &mut reference)?.eval()?;
        let next = input.index((.., 20..));
        let actual = model.forward(&next, None, &mut cache)?;
        let expected = model.forward(&next, None, &mut reference)?;
        let diff = max_abs_diff(&actual, &expected);
        assert!(diff < 4e-3, "rollback diverged: {diff}");
        Ok(())
    }

    #[test]
    fn expert_format_inference() {
        // nvfp4: [E, 2304, 288] uint32 weight, [E, 2304, 144] uint8 scales.
        let mut proj = ExpertProj::affine(&QuantizationSettings::new(32, 4), "test").unwrap();
        proj.weight = Param::new(Array::zeros::<u32>(&[128, 2304, 288]).unwrap());
        proj.scales = Param::new(Array::zeros::<u8>(&[128, 2304, 144]).unwrap());
        proj.infer_format(2304);
        assert_eq!(proj.mode, crate::quant_mode::QuantMode::NvFp4);
        assert_eq!((proj.bits, proj.group_size), (4, 16));

        // mxfp8: [E, 2304, 576] / [E, 2304, 72].
        let mut proj = ExpertProj::affine(&QuantizationSettings::new(32, 4), "test").unwrap();
        proj.weight = Param::new(Array::zeros::<u32>(&[128, 2304, 576]).unwrap());
        proj.scales = Param::new(Array::zeros::<u8>(&[128, 2304, 72]).unwrap());
        proj.infer_format(2304);
        assert_eq!(proj.mode, crate::quant_mode::QuantMode::MxFp8);
        assert_eq!((proj.bits, proj.group_size), (8, 32));

        // affine 4-bit g64: bf16 scales.
        let mut proj = ExpertProj::affine(&QuantizationSettings::new(32, 4), "test").unwrap();
        proj.weight = Param::new(Array::zeros::<u32>(&[128, 2304, 288]).unwrap());
        proj.scales = Param::new(
            Array::zeros::<f32>(&[128, 2304, 36])
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
        );
        proj.infer_format(2304);
        assert_eq!(proj.mode, crate::quant_mode::QuantMode::Affine);
        assert_eq!((proj.bits, proj.group_size), (4, 64));
    }
}

/// Cross-language stage isolation against the reference fixtures written by
/// `/tmp/dump_ref_l0.py` (mlx-lm 2086, f32, layer 0 of the real 4-bit
/// checkpoint). Run:
///   cargo test --release -p higgs-models isolate_l0 -- --ignored --nocapture
#[cfg(test)]
mod isolate {
    use super::*;

    fn maxabs(a: &Array) -> f32 {
        ops::abs(a)
            .and_then(|x| x.max(None))
            .map(|m| m.item::<f32>())
            .unwrap_or(f32::NAN)
    }

    fn diff(a: &Array, b: &Array) -> f32 {
        let d = a
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(&b.as_dtype(Dtype::Float32).unwrap())
            .unwrap();
        maxabs(&d)
    }

    #[test]
    #[ignore = "needs the real checkpoint + /tmp/inkling-parity fixtures"]
    fn isolate_l0() {
        let dir = std::env::var("HIGGS_INKLING_DIR").expect("HIGGS_INKLING_DIR");
        let mut model = load_inkling2_model(&dir).unwrap();
        for p in model.parameters_mut().flatten().into_values() {
            if p.dtype() == Dtype::Bfloat16 {
                *p = p.as_dtype(Dtype::Float32).unwrap();
            }
        }
        let pieces: std::collections::HashMap<String, Array> =
            Array::load_safetensors("/tmp/inkling-parity/ref_l0_pieces.safetensors")
                .unwrap()
                .into_iter()
                .collect();
        let get = |k: &str| pieces.get(k).unwrap();

        let mut model = model;
        let layer = &mut model.model.local_layers[0];
        let hn = get("hn").clone();

        // 1. sconv on the reference's exact k_proj output.
        let k_ref_proj = get("k_proj").clone();
        let (k, _) = layer.self_attn.k_sconv.forward(&k_ref_proj, None).unwrap();
        println!("sconv on ref k_proj: maxabs {:.5}", maxabs(&k));

        // 2. attention stage-by-stage on the reference's exact normed input.
        let inner = &mut layer.self_attn.inner;
        let q = inner.q_proj.forward(&hn).unwrap();
        let r = inner.r_proj.forward(&hn).unwrap();
        let kp = inner.k_proj.forward(&hn).unwrap();
        let vp = inner.v_proj.forward(&hn).unwrap();
        println!("proj diffs: q {:.5} k {:.5} v {:.5} r {:.5}",
            diff(&q, get("q_proj")), diff(&kp, get("k_proj")),
            diff(&vp, get("v_proj")), diff(&r, get("r_proj")));
        let (k, _) = layer.self_attn.k_sconv.forward(&kp, None).unwrap();
        let (v, _) = layer.self_attn.v_sconv.forward(&vp, None).unwrap();
        println!("sconv diffs: k {:.5} v {:.5}",
            diff(&k, get("k_sconv")), diff(&v, get("v_sconv")));
        // clips / norms / rel bias, replicating `attend` order.
        let (b, l) = (1usize, hn.dim(1));
        let (hq, hkv, d) = (inner.num_heads, inner.num_kv_heads, inner.head_dim);
        let mut qh = q.reshape(&[b as i32, l, hq, d]).unwrap();
        let mut kh = k.reshape(&[b as i32, l, hkv, d]).unwrap();
        let mut vh = v.reshape(&[b as i32, l, hkv, d]).unwrap();
        let mut rel = r.reshape(&[b as i32, l, hq, inner.d_rel]).unwrap();
        qh = l2_clip(&qh, &inner.q_l2_clip.scale, inner.q_l2_clip.threshold).unwrap();
        kh = l2_clip(&kh, &Array::from_f32(1.0), inner.k_clip_threshold).unwrap();
        vh = rms_norm_no_weight(&vh, inner.eps).unwrap();
        rel = l2_clip(&rel, &inner.rel_l2_clip.scale, inner.rel_l2_clip.threshold).unwrap();
        println!("clip diffs: q {:.5} k {:.5} v {:.5} rel {:.5}",
            diff(&qh, get("q2")), diff(&kh, get("kk2")), diff(&vh, get("vv2")), diff(&rel, get("rel2")));
        let pb = rel.matmul(&inner.rel_logits_proj.proj).unwrap();
        println!("pb diff {:.5} (ref maxabs 10.9584)", diff(&pb, get("pb")));
        let sinks_h = inner.sink_proj.forward(&hn).unwrap();
        let gate_h = inner.gate_proj.forward(&hn).unwrap();
        println!(
            "sinks diff {:.5} gate diff {:.5} (ref maxabs sinks {:.5} gate {:.5})",
            diff(&sinks_h, get("sinks")),
            diff(&gate_h, get("gate")),
            maxabs(get("sinks")),
            maxabs(get("gate"))
        );
        // Manual reference math: q@k^T*scale + bias-mask, sinks as an extra
        // softmax column, drop it, @v (exactly `_attention_reference`).
        let scale = inner.scale;
        let qt = qh.transpose_axes(&[0, 2, 1, 3]).unwrap();
        let kt = kh.transpose_axes(&[0, 2, 1, 3]).unwrap();
        let vt = vh.transpose_axes(&[0, 2, 1, 3]).unwrap();
        let pbt = pb.transpose_axes(&[0, 2, 1, 3]).unwrap();
        let (hq2, lq) = (hq, l);
        let sk = kt.dim(2);
        let r_ext = pbt.dim(-1);
        let pos_q = Array::from_slice(
            &(0..lq).map(|i| i as f32).collect::<Vec<_>>(),
            &[lq as i32],
        );
        let pos_k = Array::from_slice(
            &(0..sk).map(|i| i as f32).collect::<Vec<_>>(),
            &[sk as i32],
        );
        let dist = pos_q
            .reshape(&[lq as i32, 1])
            .unwrap()
            .subtract(&pos_k.reshape(&[1, sk as i32]).unwrap())
            .unwrap();
        let clipped = ops::clip(&dist, (0.0, (r_ext - 1) as f32)).unwrap().as_dtype(Dtype::Uint32).unwrap();
        let bias_rows = &pbt; // [B, Hq, L, R] after transpose
        let gathered = bias_rows.take_along_axis(
            &clipped.reshape(&[1, 1, lq, sk as i32]).unwrap(),
            -1,
        )
        .unwrap();
        let dist_lt = dist
            .lt(Array::from_f32(r_ext as f32))
            .unwrap();
        let dist_ge0 = dist.ge(Array::from_f32(0.0)).unwrap();
        let zero = Array::from_f32(0.0);
        let bias = ops::r#where(&dist_lt, &gathered, &zero).unwrap();
        let visible = dist_ge0;
        let neg_inf = Array::from_f32(f32::NEG_INFINITY);
        let mask = ops::r#where(&visible, &bias, &neg_inf).unwrap();
        let gq = hq / hkv;
        let qt_g = qt.reshape(&[1, hkv, gq, lq, d]).unwrap();
        let kt_g = kt.transpose_axes(&[0, 1, 3, 2]).unwrap().reshape(&[1, hkv, 1, d, sk]).unwrap();
        let logits = qt_g.matmul(&kt_g).unwrap().reshape(&[1, hq, lq, sk]).unwrap()
            .multiply(Array::from_f32(scale))
            .unwrap()
            .add(&ops::broadcast_to(&mask, &[1, hq2, lq, sk as i32]).unwrap())
            .unwrap();
        let sinks_ref = get("sinks");
        let sinks_t = sinks_ref
            .transpose_axes(&[0, 2, 1])
            .unwrap()
            .reshape(&[1, hq2, lq, 1])
            .unwrap();
        let combined = ops::concatenate_axis(&[&logits, &sinks_t], -1).unwrap();
        let probs = ops::softmax_axis(&combined, -1, true).unwrap();
        let probs = probs.index((.., .., .., 0..sk));
        let manual = probs
            .reshape(&[1, hkv, gq, lq, sk])
            .unwrap()
            .matmul(&vt.reshape(&[1, hkv, 1, sk, d]).unwrap())
            .unwrap()
            .reshape(&[1, hq2, lq, d])
            .unwrap()
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap()
            .reshape(&[1, l, hq * d])
            .unwrap();
        let gate_sig = mlx_rs::nn::sigmoid(get("gate").as_dtype(Dtype::Float32).unwrap()).unwrap();
        let manual_gated = manual.multiply(&gate_sig).unwrap();
        let manual_full = layer.self_attn.inner.o_proj.forward(&manual_gated).unwrap();
        println!(
            "manual: diff-vs-ref {:.5}  (ref {:.5})",
            diff(&manual_full, get("attn_out")),
            maxabs(get("attn_out"))
        );
        let out = layer
            .self_attn
            .inner
            .attend_nocache(&hn, &q, &k, &v, &r)
            .unwrap();
        println!(
            "attn: maxabs {:.5}  diff-vs-ref {:.5}  diff-vs-manual {:.5}",
            maxabs(&out),
            diff(&out, get("attn_out")),
            diff(&out, &manual_full)
        );

        // 3. MoE on the reference's exact post-norm mlp input.
        let mlp_out = layer.common.mlp.forward(get("mlp_normed")).unwrap();
        println!(
            "moe: maxabs {:.5}  diff-vs-ref {:.5}  (ref 7.05018)",
            maxabs(&mlp_out),
            diff(&mlp_out, get("mlp_out"))
        );

        // 4. MoE drill on the reference's exact token-0 pieces.
        let moe: std::collections::HashMap<String, Array> =
            Array::load_safetensors("/tmp/inkling-parity/ref_moe_pieces.safetensors")
                .unwrap()
                .into_iter()
                .collect();
        let x0 = moe.get("x0").unwrap();
        let (inds, weights) = layer.common.mlp.route(x0, false).unwrap();
        let idx = inds.index((0, 0, ..));
        let w = weights.index((0, 0, ..));
        let idx_vec: Vec<i32> = idx.as_dtype(Dtype::Int32).unwrap().flatten(None, None).unwrap().try_as_slice::<i32>().unwrap().to_vec();
        let w_vec: Vec<f32> = w.index(0).try_as_slice::<f32>().unwrap().to_vec();
        println!("higgs inds[0,0] {idx_vec:?}");
        println!("higgs w[0,0] {w_vec:?}");
        // gate_up gather with the reference's own selection on its own x0.
        let ref_sel = moe.get("sel0").unwrap().as_dtype(Dtype::Uint32).unwrap();
        let mlp = &layer.common.mlp;
        let (b, l, d) = (x0.dim(0), x0.dim(1), x0.dim(2));
        let k = mlp.top_k;
        let x_exp = x0.reshape(&[b, l, 1, 1, d]).unwrap();
        let gu = &mlp.experts.gate_up_proj;
        let gu_raw = crate::quant_mode::gather_qmm_mode(
            &x_exp, &gu.weight, &gu.scales, &gu.biases, &ref_sel, true,
            gu.group_size, gu.bits, gu.mode, false,
        )
        .unwrap()
        .squeeze_axes(&[-2])
        .unwrap();
        let gu_scaled = gu.scale_by_global(&gu_raw, &ref_sel).unwrap();
        println!(
            "higgs gu_raw maxabs {:.5} gu_scaled {:.5} (ref gu_out_e 2.18422)",
            maxabs(&gu_raw), maxabs(&gu_scaled)
        );
        println!(
            "diff gu_scaled vs ref gu_out_e: {:.5}",
            diff(&gu_scaled.index((.., .., 0, ..)), moe.get("gu_out_e").unwrap())
        );
        // activation on the reference's own gate_up output
        let ref_gu = moe.get("gu_out_e").unwrap();
        let gu_pairs = ref_gu.reshape(&[b, l, -1, 2]).unwrap();
        let gate = gu_pairs.index((.., .., .., 0));
        let up = gu_pairs.index((.., .., .., 1));
        let act = softcapped_swiglu(&gate, &up, mlp.gate_softcap, mlp.up_softcap).unwrap();
        println!(
            "act: maxabs {:.5} diff-vs-ref {:.5} (ref 3.01697)",
            maxabs(&act), diff(&act, moe.get("act_e").unwrap())
        );
    }

    /// Layer 5 (first global) end-to-end on the reference's exact inputs.
    #[test]
    #[ignore = "needs the real checkpoint + /tmp/inkling-parity fixtures"]
    fn isolate_l5() {
        let dir = std::env::var("HIGGS_INKLING_DIR").expect("HIGGS_INKLING_DIR");
        let mut model = load_inkling2_model(&dir).unwrap();
        for p in model.parameters_mut().flatten().into_values() {
            if p.dtype() == Dtype::Bfloat16 {
                *p = p.as_dtype(Dtype::Float32).unwrap();
            }
        }
        let load_map = |p: &str| -> std::collections::HashMap<String, Array> {
            Array::load_safetensors(p)
                .unwrap()
                .into_iter()
                .collect()
        };
        let fin = load_map("/tmp/inkling-parity/ref_l5_in.safetensors");
        let fout = load_map("/tmp/inkling-parity/ref_l5_out.safetensors");
        let st = load_map("/tmp/inkling-parity/ref_l5_stages.safetensors");
        let at = load_map("/tmp/inkling-parity/ref_l5_attn.safetensors");
        let h_in = fin.get("h_in").unwrap().clone();
        let bs_in = fin.get("block_states").unwrap().clone();

        let args = model.args.text_config.clone();
        // End-to-end (fresh cache slot 5).
        let cache = model.make_cache();
        let mut slot = cache.into_iter().nth(5).flatten().unwrap();
        let (h_out, bs_out) = Inkling2CausalLM::forward_global(
            &mut model.model.global_layers[0],
            &args,
            h_in.clone(),
            Some(bs_in.clone()),
            &mut slot,
            5,
            None,
        )
        .unwrap();
        println!(
            "l5 e2e: diff-vs-ref {:.5} (higgs {:.5}, ref 264.63403)",
            diff(&h_out, fout.get("h_out").unwrap()),
            maxabs(&h_out)
        );
        println!(
            "l5 blocks: diff-vs-ref {:.5}",
            diff(&bs_out.unwrap(), fout.get("block_states").unwrap())
        );

        // attend assembly on validated pieces.
        let layer5 = &mut model.model.global_layers[0];
        let x32 = h_in.as_dtype(Dtype::Float32).unwrap();
        let normed_residual = rms_norm_no_weight(&x32, args.rms_norm_eps).unwrap();
        let ai = layer5
            .common
            .attention_input
            .as_ref()
            .unwrap()
            .forward(Some(&bs_in), &normed_residual)
            .unwrap();
        let q_in = ai.index((.., .., 0, ..));
        let k_in = ai.index((.., .., 1, ..));
        let v_in = ai.index((.., .., 2, ..));
        let qn = layer5
            .self_attn
            .q_input_layernorm
            .forward(&q_in)
            .unwrap();
        let kn = layer5
            .self_attn
            .k_input_layernorm
            .forward(&k_in)
            .unwrap();
        let vn = layer5
            .self_attn
            .v_input_layernorm
            .forward(&v_in)
            .unwrap();
        let q2 = layer5.self_attn.inner.q_proj.forward(&qn).unwrap();
        let r2 = layer5.self_attn.inner.r_proj.forward(&qn).unwrap();
        let kp2 = layer5.self_attn.inner.k_proj.forward(&kn).unwrap();
        let vp2 = layer5.self_attn.inner.v_proj.forward(&vn).unwrap();
        let (kc2, _) = layer5
            .self_attn
            .k_sconv
            .forward(&kp2, &k_in.as_dtype(Dtype::Float32).unwrap(), None)
            .unwrap();
        let (vc2, _) = layer5
            .self_attn
            .v_sconv
            .forward(&vp2, &v_in.as_dtype(Dtype::Float32).unwrap(), None)
            .unwrap();
        println!(
            "pieces: q {:.2e} r {:.2e} kc {:.2e} vc {:.2e} pb-gate-check",
            diff(&q2, st.get("q_proj").unwrap()),
            diff(&r2, st.get("r_proj").unwrap()),
            diff(&kc2, st.get("k_conv").unwrap()),
            diff(&vc2, st.get("v_conv").unwrap())
        );
        let mut fresh = crate::cache::SteppingKeyValueCache::new();
        let attended = layer5
            .self_attn
            .inner
            .attend(&qn, &q2, &kc2, &vc2, &r2, None, KvStore::Stepping(&mut fresh))
            .unwrap();
        let mut rot = InklingRotatingCache::new(1024);
        let attended_rot = layer5
            .self_attn
            .inner
            .attend(&qn, &q2, &kc2, &vc2, &r2, None, KvStore::Rotating(&mut rot))
            .unwrap();
        println!(
            "l5 attend-rotating: diff-vs-ref {:.5}",
            diff(&attended_rot, at.get("attn_out").unwrap())
        );
        // Manual math on the same pieces (mirrors `_attention_reference`).
        let inner5 = &layer5.self_attn.inner;
        let (b, l) = (1usize, qn.dim(1) as usize);
        let (hq, hkv, d) = (
            inner5.num_heads as usize,
            inner5.num_kv_heads as usize,
            inner5.head_dim as usize,
        );
        let d_rel = inner5.d_rel as usize;
        // clips
        let qh = l2_clip(
            &q2.reshape(&[1, l as i32, hq as i32, d as i32]).unwrap(),
            &inner5.q_l2_clip.scale,
            inner5.q_l2_clip.threshold,
        )
        .unwrap();
        let kh = l2_clip(
            &kc2.reshape(&[1, l as i32, hkv as i32, d as i32]).unwrap(),
            &Array::from_f32(1.0),
            inner5.k_clip_threshold,
        )
        .unwrap();
        let vh = rms_norm_no_weight(
            &vc2.reshape(&[1, l as i32, hkv as i32, d as i32]).unwrap(),
            inner5.eps,
        )
        .unwrap();
        let rel = l2_clip(
            &r2.reshape(&[1, l as i32, hq as i32, d_rel as i32]).unwrap(),
            &inner5.rel_l2_clip.scale,
            inner5.rel_l2_clip.threshold,
        )
        .unwrap();
        let pb = rel.matmul(&inner5.rel_logits_proj.proj).unwrap();
        let sinks5 = inner5.sink_proj.forward(&qn).unwrap();
        let gate5 = inner5.gate_proj.forward(&qn).unwrap();
        let q_c = l2_clip(&qh, &Array::from_f32(1.0), inner5.k_clip_threshold);
        println!(
            "l5 pb diff {:.5} sinks diff {:.5} gate diff {:.5}",
            diff(&pb, st.get("pb").unwrap()),
            diff(&sinks5, st.get("sinks").unwrap()),
            diff(&gate5, st.get("gate").unwrap())
        );
        let pb_t = pb.transpose_axes(&[0, 2, 1, 3]).unwrap();
        println!(
            "l5 pb[0,0,0,:4] = {:?}",
            pb_t
                .index((0, 0, 0, 0..4))
                .try_as_slice::<f32>()
                .unwrap()
                .to_vec()
        );
        let ref_pb_t = st.get("pb").unwrap().transpose_axes(&[0, 2, 1, 3]).unwrap();
        println!(
            "ref pb[0,0,0,:4] = {:?}",
            ref_pb_t
                .index((0, 0, 0, 0..4))
                .try_as_slice::<f32>()
                .unwrap()
                .to_vec()
        );
        println!(
            "l5 attend: diff-vs-ref {:.5} (ref maxabs {:.5})",
            diff(&attended, at.get("attn_out").unwrap()),
            maxabs(at.get("attn_out").unwrap())
        );
        // Manual tail on the validated attend output.
        let mut conv_fake = InklingConvState::default();
        let layer5c = &mut model.model.global_layers[0];
        let (manual_out, _) = Inkling2CausalLM::layer_tail(
            &mut layer5c.common,
            &mut conv_fake,
            attended.clone(),
            &x32,
            &normed_residual,
            Some(bs_in.clone()),
            false,
            args.rms_norm_eps,
            None,
        )
        .unwrap();
        println!(
            "l5 manual-tail: diff-vs-ref {:.5} (higgs {:.5})",
            diff(&manual_out, fout.get("h_out").unwrap()),
            maxabs(&manual_out)
        );
    }
}

// ---------------------------------------------------------------------------
// VisionModel integration (engine image path)
// ---------------------------------------------------------------------------

/// Each `<|unused_200054|>` marker expands to that image's block count as
/// `IMAGE_TOKEN_INDEX` sentinels (per-image counts, unlike LLaVA's fixed k).
fn expand_inkling_markers(tokens: &mut Vec<u32>, marker_id: u32, per_image: &[usize]) {
    let mut img = 0usize;
    let original = std::mem::take(tokens);
    for t in original {
        if t == marker_id && img < per_image.len() {
            tokens.extend(std::iter::repeat_n(
                crate::vision::IMAGE_TOKEN_INDEX as u32,
                per_image[img],
            ));
            img += 1;
        } else {
            tokens.push(t);
        }
    }
}

impl Inkling2CausalLM {
    pub fn has_vision_tower(&self) -> bool {
        self.model.vision_tower.is_some()
    }

    /// Raw full-vocab LM-head logits (no softcap, no unpadded slice) — the
    /// DSpark drafter's base/bias projection.
    pub fn lm_head_raw(&mut self, hidden: &Array) -> Result<Array, Exception> {
        self.lm_head.forward(hidden)
    }

    /// The target's embedded + normed anchor `[1, 1, hidden]` for the
    /// DSpark block embedding.
    pub fn embed_anchor(&mut self, token: u32) -> Result<Array, Exception> {
        let ids = Array::from_slice::<u32>(&[token], &[1, 1]);
        let emb = self.model.embed_tokens.forward(&ids)?;
        Ok(self.model.embed_norm.forward(&emb)?)
    }

    /// Generation-step logits over pre-merged input embeddings
    /// `[1, L, hidden]` (the multimodal splice path).
    pub fn forward_from_embeddings(
        &mut self,
        embeddings: &Array,
        cache: &mut Vec<Option<InklingLayerCache>>,
    ) -> Result<Array, Exception> {
        if cache.is_empty() {
            *cache = self.make_cache();
        }
        let (h, blocks) = self.forward_states(embeddings, cache.as_mut_slice())?;
        self.head(&h, blocks.as_ref())
    }
}

impl crate::vision::VisionModel for Inkling2CausalLM {
    fn vision_capabilities(&self) -> crate::vision::VisionCapabilities {
        crate::vision::VisionCapabilities {
            families: vec!["inkling2"],
            image_sizes: vec![],
            supported_media: vec![
                "image/png",
                "image/jpeg",
                "image/webp",
                "image/gif",
                "image/bmp",
            ],
            layout_kind: crate::vision::ImageTokenLayoutKind::Sentinel,
        }
    }

    fn image_marker_text(&self) -> &'static str {
        "<|unused_200054|>"
    }

    /// Reference `Processor`: pad each image up to a multiple of the 40px
    /// block with **-1 on the 0..255 scale** (padding flows through the same
    /// `(x/255 - 0.5)/0.5` normalization), CHW float32, no resizing. Images
    /// stack onto a zero canvas that is cropped back per image before encode.
    fn preprocess_images(
        &self,
        images: &[crate::vision::ImageInput],
    ) -> Result<crate::vision::ImageBatch, crate::vision::VisionError> {
        use crate::vision::{ImageBatch, VisionError};
        let Some(tower) = &self.model.vision_tower else {
            return Err(VisionError::Preprocess(
                "inkling2 model has no vision tower".to_owned(),
            ));
        };
        let a = &tower.args;
        let block = a.native_patch_size * a.adapter_merge_size;
        if block <= 0 {
            return Err(VisionError::Preprocess("invalid block size".into()));
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            clippy::as_conversions
        )]
        let mut planes = Vec::new();
        let mut per_image_tokens = Vec::new();
        let mut image_sizes = Vec::new();
        let mut max_h = 0usize;
        let mut max_w = 0usize;
        for img in images {
            let decoded = image::load_from_memory(&img.bytes)
                .map_err(|e| VisionError::Decode(e.to_string()))?
                .to_rgb8();
            let (w, h) = decoded.dimensions();
            let (h, w) = (h as usize, w as usize);
            let rows = h.div_ceil(block as usize);
            let cols = w.div_ceil(block as usize);
            let (ch, cw) = (rows * block as usize, cols * block as usize);
            // CHW plane, -1 on the raw scale in the pad region.
            let mut plane = vec![-1.0f32; 3 * ch * cw];
            for y in 0..h {
                for x in 0..w {
                    let px = decoded.get_pixel(x as u32, y as u32);
                    let base = y * cw + x;
                    plane[base] = f32::from(px.0[0]);
                    plane[ch * cw + base] = f32::from(px.0[1]);
                    plane[2 * ch * cw + base] = f32::from(px.0[2]);
                }
            }
            for v in &mut plane {
                *v = (*v / 255.0 - 0.5) / 0.5;
            }
            planes.push((plane, ch, cw));
            per_image_tokens.push(rows * cols);
            image_sizes.push((ch as u32, cw as u32));
            max_h = max_h.max(ch);
            max_w = max_w.max(cw);
        }
        // Zero-padded common canvas; `encode` crops to each image's own
        // block-padded size so the outer zeros never reach the tower.
        let arrays = planes
            .iter()
            .map(|(plane, ch, cw)| {
                let mut full = vec![0.0f32; 3 * max_h * max_w];
                for c in 0..3 {
                    for y in 0..*ch {
                        let src = (c * ch + y) * cw;
                        let dst = (c * max_h + y) * max_w;
                        full[dst..dst + cw].copy_from_slice(&plane[src..src + cw]);
                    }
                }
                Array::from_slice(&full, &[3, max_h as i32, max_w as i32])
            })
            .collect::<Vec<_>>();
        let pixel_values = if arrays.len() == 1 {
            arrays[0].clone().expand_dims(0).map_err(|e| {
                crate::vision::VisionError::Preprocess(e.to_string())
            })?
        } else {
            ops::stack(&arrays).map_err(|e| crate::vision::VisionError::Preprocess(e.to_string()))?
        };
        Ok(ImageBatch {
            pixel_values,
            per_image_tokens,
            image_sizes,
            image_offsets: vec![],
            layout: crate::vision::ImageTokenLayout::default(),
        })
    }

    fn postprocess_image_tokens(
        &self,
        tokens: &mut Vec<u32>,
        tokenizer: &tokenizers::Tokenizer,
        batch: &crate::vision::ImageBatch,
    ) -> Result<(), crate::vision::VisionError> {
        let marker = tokenizer
            .token_to_id("<|unused_200054|>")
            .unwrap_or(self.args.image_token_id as u32);
        expand_inkling_markers(tokens, marker, &batch.per_image_tokens);
        Ok(())
    }

    fn forward_multimodal(
        &mut self,
        input_ids: &Array,
        batch: &crate::vision::ImageBatch,
        cache: &mut crate::AnyCache,
    ) -> Result<Array, Exception> {
        let crate::AnyCache::Inkling(c) = cache else {
            return Err(Exception::custom(
                "inkling2 multimodal forward requires an Inkling cache",
            ));
        };
        if input_ids.dim(0) != 1 {
            return Err(Exception::custom("inkling2 vision supports batch 1"));
        }
        let Some(tower) = self.model.vision_tower.as_mut() else {
            return Err(Exception::custom("inkling2 model has no vision tower"));
        };
        // Encode each image crop in order.
        let mut feats = Vec::new();
        for (i, &(h, w)) in batch.image_sizes.iter().enumerate() {
            let crop = batch.pixel_values.index((
                i as i32,
                ..,
                0..h as i32,
                0..w as i32,
            ));
            feats.push(tower.encode(&crop)?);
        }
        let image_features = ops::concatenate_axis(&feats.iter().collect::<Vec<_>>(), 0)?;
        // Sentinel -> 0 for the embedding lookup; merge overwrites them.
        let sentinel = Array::from_slice::<i32>(&[crate::vision::IMAGE_TOKEN_INDEX], &[1]);
        let ids32 = input_ids.as_dtype(Dtype::Int32)?;
        let is_sentinel = ids32.eq(&sentinel)?;
        let safe = mlx_rs::ops::r#where(
            &is_sentinel,
            &Array::from_slice::<i32>(&[0], &[1]),
            &ids32,
        )?;
        let text_embeddings = self.model.embed_tokens.forward(&safe)?;
        let combined = crate::vision::merge_embeddings(
            &ids32,
            &text_embeddings,
            &image_features,
            batch,
        )?;
        self.forward_from_embeddings(&combined, c)
    }
}

#[cfg(test)]
mod isolate_vision {
    use super::*;

    fn maxabs(a: &Array) -> f32 {
        ops::abs(a)
            .and_then(|x| x.max(None))
            .map(|m| m.item::<f32>())
            .unwrap_or(f32::NAN)
    }

    fn diff(a: &Array, b: &Array) -> f32 {
        let d = a
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(&b.as_dtype(Dtype::Float32).unwrap())
            .unwrap();
        maxabs(&d)
    }

    /// Tower output parity vs the reference fixtures: preprocess + encode on
    /// the real 4-bit checkpoint, fixture from `/tmp/dump (mlx-lm 2086)`.
    #[test]
    #[ignore = "needs the real checkpoint + /tmp/inkling-parity fixtures"]
    fn isolate_vision_tower() {
        let dir = std::env::var("HIGGS_INKLING_DIR").expect("HIGGS_INKLING_DIR");
        let mut model = load_inkling2_model(&dir).unwrap();
        assert!(model.has_vision_tower(), "tower must load from vision_config");

        let fixtures: std::collections::HashMap<String, Array> =
            Array::load_safetensors("/tmp/inkling-parity/ref_vision.safetensors")
                .unwrap()
                .into_iter()
                .collect();
        // 1. encode the reference's exact preprocessed pixels.
        let feats = {
            let tower = model.model.vision_tower.as_mut().unwrap();
            tower.encode(fixtures.get("pixels").unwrap()).unwrap()
        };
        let tower_diff = {
            let a = feats.as_dtype(Dtype::Float32).unwrap();
            let b = fixtures.get("features").unwrap();
            let d = a.subtract(&b.as_dtype(Dtype::Float32).unwrap()).unwrap();
            ops::abs(&d).and_then(|x| x.max(None)).map(|m| m.item::<f32>()).unwrap()
        };
        println!("tower: maxabs {:.5} diff-vs-ref {tower_diff:.5}", {
            ops::abs(&feats).and_then(|x| x.max(None)).map(|m| m.item::<f32>()).unwrap()
        });
        // bf16 noise across 23 layers; the f32-equivalent check is the
        // patch-projection/embeddings stage below.
        assert!(tower_diff < 0.05, "vision tower diverged: {tower_diff}");

        // 2. preprocess the PNG ourselves and compare pixels.
        let bytes = std::fs::read("/tmp/inkling-parity/test_image.png").unwrap();
        let inputs = [crate::vision::ImageInput {
            position: 0,
            message_index: 0,
            bytes,
            media_type: "image/png".to_owned(),
            detail: crate::vision::ImageDetail::default(),
            max_dims: None,
        }];
        use crate::vision::VisionModel as _;
        let batch = model.preprocess_images(&inputs).unwrap();
        assert_eq!(batch.per_image_tokens, vec![6]);
        println!(
            "preprocess pixels diff-vs-ref {:.5}",
            diff(&batch.pixel_values, fixtures.get("pixels").unwrap())
        );
    }
}

/// End-to-end multimodal parity: marker expansion -> preprocess -> tower ->
/// splice -> looped forward, against the mlx-lm 2086 fixtures.
#[cfg(test)]
mod isolate_mm {
    use super::*;

    #[test]
    #[ignore = "needs the real checkpoint + /tmp/inkling-parity fixtures"]
    fn isolate_multimodal() {
        use crate::vision::VisionModel as _;
        let dir = std::env::var("HIGGS_INKLING_DIR").expect("HIGGS_INKLING_DIR");
        let mut model = load_inkling2_model(&dir).unwrap();
        let fx: std::collections::HashMap<String, Array> =
            Array::load_safetensors("/tmp/inkling-parity/ref_mm.safetensors")
                .unwrap()
                .into_iter()
                .collect();
        // Collapse the expanded marker run back to a single marker, then let
        // the engine-side expansion rebuild it (exactly what the route does).
        let ids: Vec<i32> = fx.get("ids").unwrap().try_as_slice::<i32>().unwrap().to_vec();
        let marker = model.args.image_token_id;
        let mut tokens: Vec<u32> = Vec::new();
        let mut in_run = false;
        for &t in &ids {
            if t == marker {
                if !in_run {
                    tokens.push(t as u32);
                }
                in_run = true;
            } else {
                in_run = false;
                tokens.push(t as u32);
            }
        }
        let want_full: Vec<i32> = fx
            .get("ids_full")
            .unwrap()
            .try_as_slice::<i32>()
            .unwrap()
            .to_vec();

        let bytes = std::fs::read("/tmp/inkling-parity/test_image.png").unwrap();
        let inputs = [crate::vision::ImageInput {
            position: 0,
            message_index: 0,
            bytes,
            media_type: "image/png".to_owned(),
            detail: crate::vision::ImageDetail::default(),
            max_dims: None,
        }];
        let batch = model.preprocess_images(&inputs).unwrap();
        assert_eq!(batch.per_image_tokens, vec![6]);
        model
            .postprocess_image_tokens(&mut tokens, &tokenizer(), &batch)
            .unwrap();
        assert_eq!(tokens.len(), want_full.len() - 8, "expansion length");

        // Prefill through the multimodal path (sentinels + splice), then
        // plain text decode steps on the same cache.
        let mut cache = model.make_cache();
        let prefill = Array::from_slice(&tokens, &[1, tokens.len() as i32])
            .as_dtype(Dtype::Uint32)
            .unwrap();
        let mut any_cache = crate::AnyCache::Inkling(std::mem::take(&mut cache));
        let mut logits = model
            .forward_multimodal(&prefill, &batch, &mut any_cache)
            .unwrap();
        let mut cache = match any_cache {
            crate::AnyCache::Inkling(c) => c,
            _ => unreachable!(),
        };
        let mut got: Vec<i32> = Vec::new();
        let mut feed: Vec<u32> = Vec::new();
        for step in 0..8_usize {
            if step > 0 {
                let input = Array::from_slice(&feed, &[1, feed.len() as i32])
                    .as_dtype(Dtype::Uint32)
                    .unwrap();
                logits = model.forward(&input, None, &mut cache).unwrap();
            }
            let last: Vec<f32> = logits
                .index((0, -1..))
                .as_dtype(Dtype::Float32)
                .unwrap()
                .try_as_slice::<f32>()
                .unwrap()
                .to_vec();
            let argmax = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as i32)
                .unwrap();
            if step == 0 {
                let ref_last: Vec<f32> = fx
                    .get("logits_first")
                    .unwrap()
                    .try_as_slice::<f32>()
                    .unwrap()
                    .to_vec();
                let maxdiff = last
                    .iter()
                    .zip(&ref_last)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let ref_argmax = ref_last
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap();
                println!("mm logits maxdiff {maxdiff:.5} (argmax {argmax} vs {ref_argmax})");
            }
            got.push(argmax);
            feed = vec![argmax as u32];
        }
        let want: Vec<i32> = want_full[ids.len()..].to_vec();
        println!("greedy mine {got:?} ref {want:?}");
        // bf16 gate, same standard as the text-path parity gate: greedy
        // agreement >= 6/8 (a single near-tie flip compounds over 8 greedy
        // steps through the 48-visit loop).
        let agree = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        assert!(agree >= 6, "greedy agreement {agree}/8: mine {got:?} ref {want:?}");
    }

    fn tokenizer() -> tokenizers::Tokenizer {
        let dir = std::env::var("HIGGS_INKLING_DIR").unwrap();
        tokenizers::Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json"))
            .unwrap()
    }
}
