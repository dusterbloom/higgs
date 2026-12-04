//! Qwen4 gated attention with query-dependent selection of compressed key blocks.

use super::{Linear, TextConfig, Weights};
use mlx_rs::{
    Array,
    error::Exception,
    fast,
    ops::{self, indexing::IndexOp},
};

/// Completed 256-token steps stay in one immutable prefix, with a second
/// buffer for the open step. Forks share the prefix and keep their own tail.
/// Each stored array is compact [B, H, rows, D].
const CACHE_STEP: i32 = 256;

#[derive(Clone, Debug, Default)]
struct StepRows {
    prefix: Option<Array>,
    tail: Option<Array>,
}

impl StepRows {
    fn prefix_len(&self) -> i32 {
        self.prefix.as_ref().map_or(0, |p| p.dim(2))
    }

    fn len(&self) -> i32 {
        self.prefix_len() + self.tail.as_ref().map_or(0, |t| t.dim(2))
    }

    fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.prefix.iter().chain(&self.tail)
    }

    fn append(&self, rows: &Array, step: i32) -> Result<Self, Exception> {
        if rows.ndim() != 4 || rows.dim(2) <= 0 || step <= 0 {
            return Err(Exception::custom("invalid Qwen4 cache append geometry"));
        }
        if let Some(old) = self.arrays().next()
            && (old.shape()[..2] != rows.shape()[..2]
                || old.dim(3) != rows.dim(3)
                || old.dtype() != rows.dtype())
        {
            return Err(Exception::custom(
                "Qwen4 cache batch, head geometry or dtype changed",
            ));
        }
        let count = rows.dim(2);
        let len = self.len();
        let total = len
            .checked_add(count)
            .ok_or_else(|| Exception::custom("Qwen4 cache length overflow"))?;
        let completed = total / step * step;
        let mut next = self.clone();
        if completed > self.prefix_len() {
            let consumed = completed - len;
            let head = rows.index((.., .., ..consumed, ..));
            let parts = self
                .arrays()
                .chain(std::iter::once(&head))
                .collect::<Vec<_>>();
            // Single-view concatenate may alias the raw QK projection. Compact
            // it explicitly so the physical storage agrees with byte accounting.
            next.prefix = Some(if parts.len() == 1 {
                crate::metal_kernel::materialized_device_copy_lazy(&head)?
            } else {
                ops::concatenate_axis(&parts, 2)?
            });
            next.tail = if consumed < count {
                Some(crate::metal_kernel::materialized_device_copy_lazy(
                    &rows.index((.., .., consumed.., ..)),
                )?)
            } else {
                None
            };
        } else {
            next.tail = Some(match &self.tail {
                Some(tail) => ops::concatenate_axis(&[tail, rows], 2)?,
                None => crate::metal_kernel::materialized_device_copy_lazy(rows)?,
            });
        }
        Ok(next)
    }

    /// Most ranges are slices of one buffer. Only a crossing interval needs a copy.
    fn range(&self, start: i32, end: i32) -> Result<Array, Exception> {
        if start < 0 || start >= end || end > self.len() {
            return Err(Exception::custom("Qwen4 cache row range out of bounds"));
        }
        let boundary = self.prefix_len();
        match (&self.prefix, &self.tail) {
            (Some(p), _) if end <= boundary => Ok(p.index((.., .., start..end, ..))),
            (_, Some(t)) if start >= boundary => {
                Ok(t.index((.., .., start - boundary..end - boundary, ..)))
            }
            (Some(p), Some(t)) => ops::concatenate_axis(
                &[
                    p.index((.., .., start..boundary, ..)),
                    t.index((.., .., ..end - boundary, ..)),
                ],
                2,
            ),
            _ => Err(Exception::custom("incomplete Qwen4 cache storage")),
        }
    }

    /// Absolute [B, Q, N] row IDs, shared by every KV head, to [B, H, Q, N, D].
    /// Both gathers are bounded by the selection size even for a million-token prefix.
    fn gather(&self, ids: &Array) -> Result<Array, Exception> {
        fn from_buffer(a: &Array, ids: &Array) -> Result<Array, Exception> {
            let [b, h, t, d] = *a.shape() else {
                return Err(Exception::custom("invalid Qwen4 KV geometry"));
            };
            if ids.ndim() != 3 || ids.dim(0) != b {
                return Err(Exception::custom("invalid Qwen4 KV gather indices"));
            }
            let flat_heads = b
                .checked_mul(h)
                .and_then(|n| n.checked_mul(t))
                .ok_or_else(|| Exception::custom("Qwen4 KV gather exceeds i32 range"))?;
            let bases = ops::arange::<_, i32>(0, flat_heads, t)?.reshape(&[b, h, 1, 1])?;
            let rows = ids.expand_dims(1)?.add(bases)?;
            a.reshape(&[-1, d])?.take_axis(&rows, 0)
        }
        let ids = ids.as_type::<i32>()?;
        match (&self.prefix, &self.tail) {
            (Some(p), Some(t)) => {
                let boundary = Array::from_int(p.dim(2));
                let left = from_buffer(p, &ops::minimum(&ids, Array::from_int(p.dim(2) - 1))?)?;
                let right = from_buffer(
                    t,
                    &ops::maximum(ids.subtract(&boundary)?, Array::from_int(0))?,
                )?;
                ops::which(
                    ids.lt(&boundary)?.expand_dims(1)?.expand_dims(-1)?,
                    left,
                    right,
                )
            }
            (Some(a), None) | (None, Some(a)) => from_buffer(a, &ids),
            (None, None) => Err(Exception::custom("cannot gather from empty Qwen4 KV cache")),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct AttentionCache {
    keys: StepRows,
    values: StepRows,
    raw: StepRows,
    pooled: StepRows,
}

impl AttentionCache {
    pub(super) fn len(&self) -> i32 {
        self.keys.len()
    }
    pub(super) fn eval_targets(&self) -> impl Iterator<Item = &Array> {
        self.keys
            .arrays()
            .chain(self.values.arrays())
            .chain(self.raw.arrays())
            .chain(self.pooled.arrays())
    }
    pub(super) fn keys(&self) -> Result<Array, Exception> {
        self.keys.range(0, self.len())
    }
    pub(super) fn values(&self) -> Result<Array, Exception> {
        self.values.range(0, self.len())
    }
    #[cfg(test)]
    pub(super) fn index_keys(&self) -> Result<Array, Exception> {
        self.raw.range(0, self.len())?.squeeze_axes(&[1])
    }
    fn pooled_range(&self, start: i32, end: i32) -> Result<Array, Exception> {
        self.pooled.range(start, end)
    }
    fn gather_kv(&self, ids: &Array) -> Result<(Array, Array), Exception> {
        Ok((self.keys.gather(ids)?, self.values.gather(ids)?))
    }
}

#[derive(Debug)]
pub(super) struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Array,
    k_norm: Array,
    index_qk_proj: Linear,
    index_q_norm: Array,
    index_k_norm: Array,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    index_heads: i32,
    index_dim: i32,
    block_size: i32,
    block_budget: i32,
    rotary_dim: i32,
    theta: f32,
    eps: f32,
}
const TOPK_KEY_BLOCK: i32 = 4096;
const QUERY_BLOCK: usize = 32;

/// Merge one global block-score interval into a bounded rolling top-k.
fn merge_topk(
    previous: Option<(Array, Array)>,
    scores: Array,
    start: i32,
    top_k: i32,
) -> Result<(Array, Array), Exception> {
    let end = start
        .checked_add(scores.dim(-1))
        .ok_or_else(|| Exception::custom("Qwen4 index block range overflow"))?;
    let columns = ops::broadcast_to(&ops::arange::<_, i32>(start, end, 1)?, scores.shape())?;
    let (scores, columns) = if let Some((best, ids)) = previous {
        (
            ops::concatenate_axis(&[&best, &scores], -1)?,
            ops::concatenate_axis(&[&ids, &columns], -1)?,
        )
    } else {
        (scores, columns)
    };
    let top = ops::argpartition_axis(&scores.negative()?, top_k - 1, -1)?.index((.., .., ..top_k));
    Ok((
        scores.take_along_axis(&top, -1)?,
        columns.take_along_axis(&top, -1)?,
    ))
}

/// Expand selected complete blocks plus each query's partial block to absolute
/// token rows. Invalid top-k fillers and future tail rows remain masked.
fn selected_tokens(
    best: &Array,
    ids: &Array,
    offset: i32,
    tokens: i32,
    block_size: i32,
) -> Result<(Array, Array), Exception> {
    let (batch, queries) = (ids.dim(0), ids.dim(1));
    let positions =
        ops::arange::<_, i32>(offset, offset + queries, 1)?.reshape(&[1, queries, 1])?;
    let complete = positions
        .add(Array::from_int(1))?
        .floor_divide(Array::from_int(block_size))?;
    let complete = ops::broadcast_to(&complete, &[batch, queries, 1])?;
    let blocks = ops::concatenate_axis(&[ids, &complete], -1)?;
    let rows = blocks
        .expand_dims(-1)?
        .multiply(Array::from_int(block_size))?
        .add(ops::arange::<_, i32>(0, block_size, 1)?)?
        .reshape(&[batch, queries, -1])?;
    let picked = ops::concatenate_axis(
        &[
            &best.gt(Array::from_f32(f32::NEG_INFINITY))?,
            &Array::ones::<bool>(&[batch, queries, 1])?,
        ],
        -1,
    )?;
    let valid = ops::repeat_axis::<bool>(picked, block_size, -1)?
        .logical_and(rows.le(&positions)?)?
        .logical_and(rows.lt(Array::from_int(tokens))?)?;
    Ok((ops::minimum(&rows, Array::from_int(tokens - 1))?, valid))
}

/// SDPA over per-query gathered K/V rows. Query rows become batch entries so
/// each one can carry a different sparse key set while retaining GQA grouping.
fn gathered_attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    valid: &Array,
    scale: f32,
) -> Result<Array, Exception> {
    let [batch, heads, queries, dim] = *q.shape() else {
        return Err(Exception::custom("invalid Qwen4 sparse query geometry"));
    };
    let [key_batch, kv_heads, key_queries, selected, key_dim] = *keys.shape() else {
        return Err(Exception::custom("invalid Qwen4 sparse key geometry"));
    };
    if values.shape() != keys.shape()
        || valid.shape() != [batch, queries, selected]
        || key_batch != batch
        || key_queries != queries
        || key_dim != dim
        || kv_heads <= 0
        || heads % kv_heads != 0
    {
        return Err(Exception::custom(
            "inconsistent Qwen4 sparse attention geometry",
        ));
    }
    if queries == 1 {
        // Match mlx-lm's decode path: one full-head GQA SDPA. Splitting each
        // KV group into a separate batch changes the reduction arithmetic at
        // the first sparse-selection boundary.
        return fast::scaled_dot_product_attention(
            q,
            &keys.squeeze_axes(&[2])?,
            &values.squeeze_axes(&[2])?,
            scale,
            Some((&valid.expand_dims(1)?).into()),
            None,
        );
    }
    let rows = batch
        .checked_mul(queries)
        .ok_or_else(|| Exception::custom("Qwen4 sparse attention batch overflow"))?;
    let heads_per_kv = heads / kv_heads;
    let mask = valid.reshape(&[rows, 1, 1, selected])?;
    let mut groups = Vec::with_capacity(kv_heads as usize);
    for head in 0..kv_heads {
        let q_group = q
            .index((.., head * heads_per_kv..(head + 1) * heads_per_kv, .., ..))
            .swap_axes(1, 2)?
            .reshape(&[rows, heads_per_kv, 1, dim])?;
        let k_group = keys
            .index((.., head, .., .., ..))
            .reshape(&[rows, 1, selected, dim])?;
        let v_group = values
            .index((.., head, .., .., ..))
            .reshape(&[rows, 1, selected, dim])?;
        groups.push(
            fast::scaled_dot_product_attention(
                &q_group,
                &k_group,
                &v_group,
                scale,
                Some((&mask).into()),
                None,
            )?
            .reshape(&[batch, queries, heads_per_kv, dim])?,
        );
    }
    ops::concatenate_axis(&groups.iter().collect::<Vec<_>>(), 2)?.swap_axes(1, 2)
}

#[cfg(test)]
fn selected_token_mask(
    scores: &Array,
    offset: i32,
    tokens: i32,
    block_size: i32,
    top_k: i32,
) -> Result<Array, Exception> {
    let complete = ops::arange::<_, i32>(offset + 1, offset + 1 + scores.dim(1), 1)?
        .reshape(&[1, scores.dim(1), 1])?
        .floor_divide(Array::from_int(block_size))?;
    let block_ids = ops::arange::<_, i32>(0, scores.dim(2), 1)?;
    let visible = ops::r#where(
        &block_ids.lt(&complete)?,
        scores,
        &Array::from_f32(f32::NEG_INFINITY),
    )?;
    let (best, ids) = merge_topk(None, visible, 0, top_k)?;
    let (rows, valid) = selected_tokens(&best, &ids, offset, tokens, block_size)?;
    let scatter_rows = ops::r#where(&valid, &rows, &Array::from_int(tokens))?;
    Array::zeros::<bool>(&[scores.dim(0), scores.dim(1), tokens + 1])?
        .put_along_axis(&scatter_rows, &Array::from_bool(true), -1)?
        .index((.., .., ..tokens))
        .expand_dims(1)
}

impl Attention {
    pub(super) fn load(w: &Weights<'_>, prefix: &str, cfg: &TextConfig) -> Result<Self, Exception> {
        let linear = |name, width_in, width_out| {
            let proj = w.linear(&format!("{prefix}.{name}"))?;
            if proj.shape().len() != 2
                || proj.shape()[0] != width_out
                || proj.input_width() != width_in
            {
                return Err(Exception::custom(format!(
                    "invalid Qwen4 projection {prefix}.{name}"
                )));
            }
            Ok(proj)
        };
        let norm = |name, dim| {
            let weight = w.tensor(&format!("{prefix}.{name}.weight"))?;
            if weight.shape() != [dim] {
                return Err(Exception::custom(format!(
                    "invalid Qwen4 norm {prefix}.{name}"
                )));
            }
            Ok(weight)
        };
        let hidden = cfg.hidden_size;
        let q_width = cfg.num_attention_heads * cfg.head_dim;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let index_width = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let rotary_dim = (cfg.head_dim as f32 * cfg.rope_parameters.partial_rotary_factor) as i32;
        if rotary_dim <= 0
            || rotary_dim % 2 != 0
            || rotary_dim > cfg.head_dim
            || rotary_dim > cfg.indexer_head_dim
            || !cfg.rope_parameters.rope_theta.is_finite()
            || cfg.rope_parameters.rope_theta <= 0.0
        {
            return Err(Exception::custom(
                "unsupported Qwen4 attention rotary dimensions or theta",
            ));
        }
        Ok(Self {
            q_proj: linear("q_proj", hidden, 2 * q_width)?,
            k_proj: linear("k_proj", hidden, kv_width)?,
            v_proj: linear("v_proj", hidden, kv_width)?,
            o_proj: linear("o_proj", q_width, hidden)?,
            q_norm: norm("q_norm", cfg.head_dim)?,
            k_norm: norm("k_norm", cfg.head_dim)?,
            index_qk_proj: linear("indexer.index_qk_proj", hidden, index_width)?,
            index_q_norm: norm("indexer.q_layernorm", cfg.indexer_head_dim)?,
            index_k_norm: norm("indexer.k_layernorm", cfg.indexer_head_dim)?,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            dim: cfg.head_dim,
            index_heads: cfg.indexer_n_heads,
            index_dim: cfg.indexer_head_dim,
            block_size: cfg.indexer_compress_ratio,
            block_budget: cfg.indexer_budget / cfg.indexer_compress_ratio,
            rotary_dim,
            theta: cfg.rope_parameters.rope_theta,
            eps: cfg.rms_norm_eps,
        })
    }

    fn rotate(&self, x: &Array, offset: i32, scale: f32) -> Result<Array, Exception> {
        fast::rope(x, self.rotary_dim, false, self.theta, scale, offset, None)
    }

    /// Score completed compressed blocks without materializing the full
    /// [batch, query, history-block] matrix. IDs remain absolute while the
    /// score tensor is reduced to the rolling budget after every key window.
    fn select_tokens(
        &self,
        queries: &Array,
        cache: &AttentionCache,
        offset: i32,
        blocks: i32,
    ) -> Result<(Array, Array), Exception> {
        let query_count = queries.dim(2);
        let complete = ops::arange::<_, i32>(offset + 1, offset + 1 + query_count, 1)?
            .reshape(&[1, query_count, 1])?
            .floor_divide(Array::from_int(self.block_size))?;
        // mlx-lm scores every block at once for decode/speculative verification;
        // larger prefills bound the live score matrix to 4096 key blocks.
        let step = if query_count <= 16 {
            blocks
        } else {
            TOPK_KEY_BLOCK.max(self.block_budget)
        };
        let mut selected = None;
        for start in (0..blocks).step_by(step as usize) {
            let end = (start + step).min(blocks);
            let pooled = cache
                .pooled_range(start, end)?
                .as_type::<f32>()?
                .swap_axes(-2, -1)?;
            let scores = queries.matmul(&pooled)?;
            let scores = ops::maximum(&scores, Array::from_f32(0.))?
                .sum_axis(1, false)?
                .divide(Array::from_f32((self.index_dim as f32).sqrt()))?;
            let visible = ops::arange::<_, i32>(start, end, 1)?.lt(&complete)?;
            let scores = ops::r#where(&visible, &scores, &Array::from_f32(f32::NEG_INFINITY))?;
            selected = Some(merge_topk(selected, scores, start, self.block_budget)?);
        }
        let (best, ids) = selected
            .ok_or_else(|| Exception::custom("cannot select from an empty Qwen4 block cache"))?;
        selected_tokens(&best, &ids, offset, cache.len(), self.block_size)
    }

    fn updated_cache(
        &self,
        cache: &AttentionCache,
        k: &Array,
        v: &Array,
        raw_keys: &Array,
    ) -> Result<AttentionCache, Exception> {
        let keys = cache.keys.append(k, CACHE_STEP)?;
        let values = cache.values.append(v, CACHE_STEP)?;
        let raw = cache.raw.append(&raw_keys.expand_dims(1)?, CACHE_STEP)?;
        let first = cache.pooled.len();
        let end = raw.len() / self.block_size;
        let pooled = if first == end {
            cache.pooled.clone()
        } else {
            // Include the previous incomplete group's rows only when the new
            // input completes it. Already normalized/rotated groups are reused.
            let rows = raw.range(first * self.block_size, end * self.block_size)?;
            let means = rows
                .reshape(&[rows.dim(0), end - first, self.block_size, self.index_dim])?
                .as_type::<f32>()?
                .mean_axis(2, false)?
                .as_dtype(rows.dtype())?;
            let normed = fast::rms_norm(&means, &self.index_k_norm, self.eps)?.expand_dims(1)?;
            let rotated = self.rotate(&normed, first, self.block_size as f32)?;
            cache
                .pooled
                .append(&rotated, (CACHE_STEP / self.block_size).max(1))?
        };
        Ok(AttentionCache {
            keys,
            values,
            raw,
            pooled,
        })
    }

    pub(super) fn forward(
        &self,
        x: &Array,
        cache: &mut AttentionCache,
    ) -> Result<Array, Exception> {
        let (b, s) = (x.dim(0), x.dim(1));
        let offset = cache.len();
        let q_gate = self
            .q_proj
            .forward(x)?
            .reshape(&[b, s, self.heads, 2 * self.dim])?;
        let q = q_gate.index((.., .., .., ..self.dim));
        let gate = q_gate
            .index((.., .., .., self.dim..))
            .reshape(&[b, s, -1])?;
        let q = fast::rms_norm(&q, &self.q_norm, self.eps)?.swap_axes(1, 2)?;
        let q = self.rotate(&q, offset, 1.)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, s, self.kv_heads, self.dim])?;
        let k = fast::rms_norm(&k, &self.k_norm, self.eps)?.swap_axes(1, 2)?;
        let k = self.rotate(&k, offset, 1.)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, s, self.kv_heads, self.dim])?
            .swap_axes(1, 2)?;
        let qk = self.index_qk_proj.forward(x)?;
        let split = self.index_heads * self.index_dim;
        let next = self.updated_cache(cache, &k, &v, &qk.index((.., .., split..)))?;
        let blocks = next.pooled.len();
        let scale = 1. / (self.dim as f32).sqrt();
        // Until another complete block is available, all complete blocks and
        // the partial tail fit. Right-aligned causality also handles cached chunks.
        let token_budget = self
            .block_budget
            .checked_mul(self.block_size)
            .ok_or_else(|| Exception::custom("Qwen4 sparse token budget overflow"))?;
        let output = if next.len() <= token_budget {
            let keys = next.keys()?;
            let values = next.values()?;
            fast::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                scale,
                Some(fast::ScaledDotProductAttentionMask::Causal),
                None,
            )?
        } else {
            let index_q =
                qk.index((.., .., ..split))
                    .reshape(&[b, s, self.index_heads, self.index_dim])?;
            let index_q =
                fast::rms_norm(&index_q, &self.index_q_norm, self.eps)?.swap_axes(1, 2)?;
            let index_q = self.rotate(&index_q, offset, 1.)?.as_type::<f32>()?;
            let fused = if s > 1 && super::block::pinned_mlx_backend() {
                let (rows, valid) = self.select_tokens(&index_q, &next, offset, blocks)?;
                match (next.keys.prefix.as_ref(), next.values.prefix.as_ref()) {
                    (Some(keys), Some(values)) => super::sparse_prefill::indexed_attention(
                        &q,
                        keys,
                        next.keys.tail.as_ref(),
                        values,
                        next.values.tail.as_ref(),
                        &rows,
                        &valid,
                        scale,
                    )?,
                    _ => None,
                }
            } else {
                None
            };
            if let Some(output) = fused {
                output
            } else {
                let mut chunks = Vec::new();
                // Unsupported geometry retains the bounded gathered fallback:
                // neither score memory nor selected K/V grows with query width.
                for start in (0..s).step_by(QUERY_BLOCK) {
                    let end = (start + QUERY_BLOCK as i32).min(s);
                    let (rows, valid) = self.select_tokens(
                        &index_q.index((.., .., start..end, ..)),
                        &next,
                        offset + start,
                        blocks,
                    )?;
                    let (keys, values) = next.gather_kv(&rows)?;
                    chunks.push(gathered_attention(
                        &q.index((.., .., start..end, ..)),
                        &keys,
                        &values,
                        &valid,
                        scale,
                    )?);
                }
                ops::concatenate_axis(&chunks, 2)?
            }
        };
        let output = output
            .swap_axes(1, 2)?
            .reshape(&[b, s, -1])?
            .multiply(ops::sigmoid(&gate)?)?;
        let output = self.o_proj.forward(&output)?;
        *cache = next;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_topk_keeps_global_ids_across_the_4096_block_boundary() -> Result<(), Exception> {
        let first = ops::arange::<_, f32>(0, 4096, 1)?.reshape(&[1, 1, 4096])?;
        let second = ops::arange::<_, f32>(4096, 4101, 1)?.reshape(&[1, 1, 5])?;
        let (best, ids) = merge_topk(None, first, 0, 3)?;
        let (_, ids) = merge_topk(Some((best, ids)), second, 4096, 3)?;
        let mut ids = ids.as_slice::<i32>().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [4098, 4099, 4100]);
        Ok(())
    }

    #[test]
    fn gathered_attention_matches_dense_masked_gqa() -> Result<(), Exception> {
        let q = Array::from_slice(
            &[
                1., 0., 0., 1., 0.5, 0.5, -0.5, 1., 0., 1., 1., 0., 1., -0.5, 0.5, 0.5,
            ],
            &[1, 4, 2, 2],
        );
        let keys = Array::from_slice(
            &[
                1., 0., 0., 1., 1., 1., -1., 0., 0., 1., 1., 0., 1., -1., 0., -1.,
            ],
            &[1, 2, 4, 2],
        );
        let values = Array::from_slice(
            &[
                1., 2., 3., 4., 5., 6., 7., 8., 2., 1., 4., 3., 6., 5., 8., 7.,
            ],
            &[1, 2, 4, 2],
        );
        // Query 0 reads rows 0, 2; query 1 reads rows 1, 2, 3. The last
        // gathered slot for query 0 is a masked filler.
        let gathered_k = ops::stack_axis(
            &[
                ops::stack_axis(
                    &[
                        keys.index((0, 0, 0)),
                        keys.index((0, 0, 2)),
                        keys.index((0, 0, 3)),
                    ],
                    0,
                )?,
                ops::stack_axis(
                    &[
                        keys.index((0, 0, 1)),
                        keys.index((0, 0, 2)),
                        keys.index((0, 0, 3)),
                    ],
                    0,
                )?,
                ops::stack_axis(
                    &[
                        keys.index((0, 1, 0)),
                        keys.index((0, 1, 2)),
                        keys.index((0, 1, 3)),
                    ],
                    0,
                )?,
                ops::stack_axis(
                    &[
                        keys.index((0, 1, 1)),
                        keys.index((0, 1, 2)),
                        keys.index((0, 1, 3)),
                    ],
                    0,
                )?,
            ],
            0,
        )?
        .reshape(&[1, 2, 2, 3, 2])?;
        let gathered_v = ops::stack_axis(
            &[
                ops::stack_axis(
                    &[
                        values.index((0, 0, 0)),
                        values.index((0, 0, 2)),
                        values.index((0, 0, 3)),
                    ],
                    0,
                )?,
                ops::stack_axis(
                    &[
                        values.index((0, 0, 1)),
                        values.index((0, 0, 2)),
                        values.index((0, 0, 3)),
                    ],
                    0,
                )?,
                ops::stack_axis(
                    &[
                        values.index((0, 1, 0)),
                        values.index((0, 1, 2)),
                        values.index((0, 1, 3)),
                    ],
                    0,
                )?,
                ops::stack_axis(
                    &[
                        values.index((0, 1, 1)),
                        values.index((0, 1, 2)),
                        values.index((0, 1, 3)),
                    ],
                    0,
                )?,
            ],
            0,
        )?
        .reshape(&[1, 2, 2, 3, 2])?;
        let valid = Array::from_slice(&[true, true, false, true, true, true], &[1, 2, 3]);
        let sparse = gathered_attention(&q, &gathered_k, &gathered_v, &valid, 0.5)?;
        let dense_mask = Array::from_slice(
            &[true, false, true, false, false, true, true, true],
            &[1, 1, 2, 4],
        );
        let dense = fast::scaled_dot_product_attention(
            &q,
            &keys,
            &values,
            0.5,
            Some((&dense_mask).into()),
            None,
        )?;
        assert!(
            sparse
                .subtract(&dense)?
                .abs()?
                .max(None)?
                .item::<f32>()
                < 1e-6
        );

        // Decode uses one GQA SDPA over every query head, exactly as mlx-lm;
        // it must preserve the same selected-row mask as the multirow path.
        let decode = gathered_attention(
            &q.index((.., .., ..1, ..)),
            &gathered_k.index((.., .., ..1, .., ..)),
            &gathered_v.index((.., .., ..1, .., ..)),
            &valid.index((.., ..1, ..)),
            0.5,
        )?;
        assert!(
            decode
                .subtract(dense.index((.., .., ..1, ..)))?
                .abs()?
                .max(None)?
                .item::<f32>()
                < 1e-6
        );
        Ok(())
    }

    #[test]
    fn published_qsa_budget_evicts_only_when_the_513th_block_completes() -> Result<(), Exception> {
        let block_size = 4;
        let top_k = 512;
        let total_tokens = 2053;
        let blocks = total_tokens / block_size;
        // Each newer block outranks every older one. Compare a cached seven-token
        // append with individual rows at exactly the production block boundaries.
        let scores = ops::arange::<_, f32>(0, blocks, 1)?.reshape(&[1, 1, blocks])?;
        let chunk = ops::broadcast_to(&scores, &[1, 7, blocks])?;
        let masks = selected_token_mask(&chunk, 2046, total_tokens, block_size, top_k)?;
        for tokens in [2047, 2048, 2049, 2051, 2052, 2053] {
            let oldest = if tokens >= 2052 { 4 } else { 0 };
            let expected: Vec<i32> = (0..total_tokens)
                .map(|pos| i32::from((oldest..tokens).contains(&pos)))
                .collect();
            let row = masks.index((0, 0, tokens - 2047, ..)).as_type::<i32>()?;
            assert_eq!(row.as_slice::<i32>(), expected, "append row at {tokens}");
            // Single-query sparse decode uses only the completed blocks in this cache.
            if tokens / block_size > top_k {
                let decode = selected_token_mask(&scores, tokens - 1, tokens, block_size, top_k)?;
                assert_eq!(
                    decode.as_type::<i32>()?.as_slice::<i32>(),
                    &expected[..tokens as usize]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn block_selection_respects_completed_groups_and_keeps_partial_tail() -> Result<(), Exception> {
        // Two selected blocks of two tokens. Batch 0 prefers earlier blocks,
        // batch 1 prefers later ones. Queries straddle the first eviction.
        let scores = Array::from_slice(&[3., 2., 1., 1., 2., 3.], &[2, 1, 3]);
        let scores = ops::broadcast_to(&scores, &[2, 4, 3])?;
        let mask = selected_token_mask(&scores, 3, 7, 2, 2)?;
        let expected = [
            // Rows end at tokens 3, 4, 5 and 6, respectively.
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 1],
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 1, 1],
        ];
        assert_eq!(mask.shape(), &[2, 1, 4, 7]);
        assert_eq!(
            mask.as_type::<i32>()?.as_slice::<i32>(),
            expected.as_flattened()
        );
        let decode = selected_token_mask(&scores.index((.., 3..4, ..)), 6, 7, 2, 2)?;
        assert_eq!(
            decode.as_type::<i32>()?.as_slice::<i32>(),
            [1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1]
        );
        Ok(())
    }
}

#[cfg(test)]
mod cache_storage_tests {
    use super::*;

    #[test]
    fn immutable_cache_gathers_absolute_rows_after_branching_at_a_step() -> Result<(), Exception> {
        let values = Array::from_iter((0..2 * 2 * 260).map(|i| i as f32), &[2, 2, 260, 1]);
        let original = StepRows::default().append(&values.index((.., .., ..255, ..)), 256)?;
        let after_step = original.append(&values.index((.., .., 255..257, ..)), 256)?;
        let checkpoint = after_step.clone();
        let long = after_step.append(&values.index((.., .., 257..260, ..)), 256)?;
        let different = checkpoint.append(
            &Array::full::<f32>(&[2, 2, 2, 1], Array::from_f32(-9.))?,
            256,
        )?;
        let prefix_ptr = checkpoint
            .prefix
            .as_ref()
            .unwrap()
            .as_slice::<f32>()
            .as_ptr();
        assert_eq!(
            long.prefix.as_ref().unwrap().as_slice::<f32>().as_ptr(),
            prefix_ptr
        );
        assert_eq!(
            different
                .prefix
                .as_ref()
                .unwrap()
                .as_slice::<f32>()
                .as_ptr(),
            prefix_ptr
        );
        assert_eq!(original.len(), 255);
        assert_eq!(checkpoint.len(), 257);
        assert_eq!(long.len(), 260);
        assert_eq!(different.len(), 259);
        let ids = Array::from_slice(&[0, 255, 257, 259, 1, 254, 256, 258], &[2, 2, 2]);
        let got = long.gather(&ids)?;
        assert_eq!(got.shape(), &[2, 2, 2, 2, 1]);
        assert_eq!(
            got.as_slice::<f32>(),
            &[
                0., 255., 257., 259., 260., 515., 517., 519., 521., 774., 776., 778., 781., 1034.,
                1036., 1038.
            ]
        );
        assert_eq!(
            different
                .range(257, 259)?
                .add(Array::from_f32(9.))?
                .abs()?
                .max(None)?
                .item::<f32>(),
            0.
        );
        assert_eq!(
            checkpoint.range(255, 257)?.as_slice::<f32>(),
            &[255., 256., 515., 516., 775., 776., 1035., 1036.]
        );
        Ok(())
    }
    #[test]
    fn incremental_pool_matches_pytorch_at_the_production_selection_boundary()
    -> Result<(), Exception> {
        let model = crate::qwen4::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4/mini-mlx"),
        )
        .unwrap();
        let crate::qwen4::AttentionLayer::Full(attn) = &model.layers[3].attention else {
            panic!("expected indexed attention in mini fixture")
        };
        let mut cache = AttentionCache::default();
        let raw = Array::from_iter(
            (0..2053).flat_map(|t| (0..4).map(move |d| ((3 * t + 5 * d) % 17 - 8) as f32 * 0.125)),
            &[1, 2053, 4],
        );
        let mut start = 0;
        for end in [2047, 2048, 2049, 2051, 2052, 2053] {
            let dummy = Array::zeros::<f32>(&[1, 1, end - start, 1])?;
            let previous_blocks = cache.pooled.len();
            let previous = cache.pooled.tail.clone();
            cache = attn.updated_cache(&cache, &dummy, &dummy, &raw.index((.., start..end, ..)))?;
            assert_eq!(cache.len(), end);
            assert_eq!(cache.pooled.len(), end / 4);
            if previous_blocks == end / 4
                && let Some(previous) = previous
            {
                assert_eq!(
                    previous.as_slice::<f32>().as_ptr(),
                    cache
                        .pooled
                        .tail
                        .as_ref()
                        .unwrap()
                        .as_slice::<f32>()
                        .as_ptr()
                );
            }
            // Two scalar K/V channels, four index channels, four float32 values per completed block.
            assert_eq!(
                cache.eval_targets().map(Array::nbytes).sum::<usize>(),
                ((6 * end + 4 * (end / 4)) * 4) as usize
            );
            start = end;
        }
        let dummy = Array::zeros::<f32>(&[1, 1, 2053, 1])?;
        let whole = attn.updated_cache(&AttentionCache::default(), &dummy, &dummy, &raw)?;
        let difference = cache
            .pooled_range(0, 513)?
            .subtract(whole.pooled_range(0, 513)?)?
            .abs()?
            .max(None)?
            .item::<f32>();
        assert!(
            difference < 3e-5,
            "chunked vs whole pooled keys: {difference}"
        );
        // FP32 PyTorch mean of four raw keys, RMS normalization and half-split
        // RoPE evaluated at absolute block starts 2040, 2044, and 2048.
        let golden = [
            1.5575254,
            0.8485917,
            0.9231365,
            -0.04215333,
            -0.6263124,
            -1.8761659,
            -0.26036662,
            -0.14103734,
            0.8616947,
            -0.3499385,
            -1.709093,
            0.46258882,
        ];
        for (a, b) in cache
            .pooled_range(510, 513)?
            .as_slice::<f32>()
            .iter()
            .zip(golden)
        {
            assert!((a - b).abs() < 3e-5, "{a} versus {b}");
        }
        Ok(())
    }
}
