//! Fused Qwen4 sparse-prefill attention for pinned MLX 0.32.5.
//!
//! The Metal body is derived from MLX-LM's MIT-licensed
//! `kernels/sparse_attention.py` at `7b35ab57159442082a64f0a8282ea61b4940cd17`.
//! It supports only Qwen4's M4 GQA prefill geometry and returns `None` for a
//! caller to use its existing gathered-SDPA fallback.

use super::block;
use crate::metal_kernel::{FastKernel, TemplateArg};
use mlx_rs::{Array, Dtype, error::Exception, ops};
use std::{ffi::CString, sync::OnceLock};

const HEADS: i32 = 16;
const KV_HEADS: i32 = 2;
const DIM: i32 = 256;
const WN: i32 = 8;

fn kernel() -> &'static FastKernel {
    static KERNEL: OnceLock<FastKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        let source = CString::new(include_str!("sparse_prefill.metal"))
            .expect("Qwen4 sparse Metal source contains no NUL");
        let header = CString::new(include_str!("sparse_prefill.metalh"))
            .expect("Qwen4 sparse Metal header contains no NUL");
        FastKernel::new(
            c"qwen4_sparse_prefill_gqa_simdgroup_matrix_u2_1",
            &[
                c"q",
                c"key_prefix",
                c"key_tail",
                c"value_prefix",
                c"value_tail",
                c"idx",
                c"scale",
                c"prefix_rows",
                c"tail_rows",
            ],
            &[c"out"],
            &source,
            &header,
        )
    })
}

fn rows(a: &Array) -> Option<i32> {
    (a.ndim() == 4 && a.dim(0) == 1 && a.dim(1) == KV_HEADS && a.dim(2) > 0 && a.dim(3) == DIM)
        .then(|| a.dim(2))
}

/// Fused selected-row GQA.  `q` is `[1,16,Q,256]`; cache buffers are
/// `[1,2,T,256]`; `rows` and `valid` are `[1,Q,topk]` with absolute row IDs.
/// The prefix and tail are read independently: no long-cache concatenate occurs.
pub(super) fn indexed_attention(
    q: &Array,
    key_prefix: &Array,
    key_tail: Option<&Array>,
    value_prefix: &Array,
    value_tail: Option<&Array>,
    rows_in: &Array,
    valid: &Array,
    scale: f32,
) -> Result<Option<Array>, Exception> {
    let dtype_ok = matches!(q.dtype(), Dtype::Bfloat16 | Dtype::Float16);
    if !block::pinned_mlx_backend()
        || !crate::utils::is_base_m4(crate::utils::apple_cpu_brand())
        || q.shape().len() != 4
        || q.shape()[..2] != [1, HEADS]
        || q.dim(2) <= 1
        || q.dim(3) != DIM
        || !dtype_ok
        || key_prefix.dtype() != q.dtype()
        || value_prefix.dtype() != q.dtype()
        || !matches!(
            (rows(key_prefix), rows(value_prefix)),
            (Some(kr), Some(vr)) if kr == vr
        )
        || rows_in.ndim() != 3
        || valid.ndim() != 3
        || rows_in.shape() != valid.shape()
        || rows_in.shape()[..2] != [1, q.dim(2)]
        || rows_in.dim(2) <= 0
        || !scale.is_finite()
    {
        return Ok(None);
    }
    let tail = match (key_tail, value_tail) {
        (None, None) => None,
        (Some(k), Some(v))
            if k.dtype() == q.dtype()
                && v.dtype() == q.dtype()
                && matches!((rows(k), rows(v)), (Some(kr), Some(vr)) if kr == vr) =>
        {
            Some((k, v))
        }
        _ => return Ok(None),
    };
    let prefix_rows = key_prefix.dim(2);
    let tail_rows = tail.map_or(0, |(k, _)| k.dim(2));
    if prefix_rows.checked_add(tail_rows).is_none() {
        return Ok(None);
    }
    let q = q.reshape(&[HEADS, q.dim(2), DIM])?;
    let kp = key_prefix.reshape(&[KV_HEADS, prefix_rows, DIM])?;
    let vp = value_prefix.reshape(&[KV_HEADS, prefix_rows, DIM])?;
    // MLX may bind short arrays through `constant`; keep the unused split-tail
    // input device-addressable even when the tail has no rows.
    let dummy = ops::zeros_dtype(&[64], q.dtype())?;
    let (kt, vt) = match tail {
        Some((k, v)) => (
            k.reshape(&[KV_HEADS, tail_rows, DIM])?,
            v.reshape(&[KV_HEADS, tail_rows, DIM])?,
        ),
        None => (dummy.clone(), dummy),
    };
    let raw = rows_in.as_type::<i32>()?;
    let idx = ops::r#where(valid, &raw, &Array::from_int(-1))?.squeeze_axes(&[0])?;
    let topk = idx.dim(1);
    let block = 32 * WN;
    let padded = (topk + block - 1) / block * block;
    let idx = if padded == topk {
        idx
    } else {
        ops::concatenate_axis(
            &[
                &idx,
                &Array::full::<i32>(&[q.dim(1), padded - topk], &Array::from_int(-1))?,
            ],
            1,
        )?
    };
    let output = kernel().apply(
        &[
            &q,
            &kp,
            &kt,
            &vp,
            &vt,
            &idx,
            // MLX emits rank-zero inputs as Metal references. The shader indexes
            // these scalar buffers, matching Python's `mx.array([value])` ABI.
            &Array::from_slice(&[scale], &[1]),
            &Array::from_slice(&[prefix_rows], &[1]),
            &Array::from_slice(&[tail_rows], &[1]),
        ],
        &[
            TemplateArg::Dtype(c"T", q.dtype()),
            TemplateArg::Int(c"R", DIM),
            TemplateArg::Int(c"TOPK", padded),
            TemplateArg::Int(c"WN", WN),
            TemplateArg::Int(c"G", HEADS / KV_HEADS),
            TemplateArg::Int(c"KVH", KV_HEADS),
        ],
        [32 * WN, q.dim(1) * KV_HEADS, 1],
        [32 * WN, 1, 1],
        &[(&[HEADS, q.dim(1), DIM], q.dtype())],
    )?;
    let [out] = output
        .try_into()
        .map_err(|_| Exception::custom("Qwen4 sparse-prefill kernel returned wrong outputs"))?;
    Ok(Some(out.reshape(&[1, HEADS, q.dim(1), DIM])?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_split_buffers_match_contiguous_selected_attention() -> Result<(), Exception> {
        // This is intentionally a pinned-M4 test: other hardware must take the
        // gathered fallback rather than silently testing a different kernel.
        if !block::pinned_mlx_backend()
            || !crate::utils::is_base_m4(crate::utils::apple_cpu_brand())
        {
            return Ok(());
        }
        let q = ops::arange::<_, f32>(0, HEADS * 3 * DIM, 1)?
            .reshape(&[1, HEADS, 3, DIM])?
            .multiply(Array::from_f32(1.0 / 8192.))?
            .as_dtype(Dtype::Bfloat16)?;
        let kp = ops::arange::<_, f32>(0, KV_HEADS * 3 * DIM, 1)?
            .reshape(&[1, KV_HEADS, 3, DIM])?
            .multiply(Array::from_f32(1.0 / 4096.))?
            .as_dtype(Dtype::Bfloat16)?;
        let kt = ops::arange::<_, f32>(0, KV_HEADS * 2 * DIM, 1)?
            .reshape(&[1, KV_HEADS, 2, DIM])?
            .multiply(Array::from_f32(-1.0 / 3072.))?
            .as_dtype(Dtype::Bfloat16)?;
        let vp = ops::arange::<_, f32>(0, KV_HEADS * 3 * DIM, 1)?
            .reshape(&[1, KV_HEADS, 3, DIM])?
            .multiply(Array::from_f32(1.0 / 2048.))?
            .as_dtype(Dtype::Bfloat16)?;
        let vt = ops::arange::<_, f32>(0, KV_HEADS * 2 * DIM, 1)?
            .reshape(&[1, KV_HEADS, 2, DIM])?
            .multiply(Array::from_f32(-1.0 / 1536.))?
            .as_dtype(Dtype::Bfloat16)?;
        let keys = ops::concatenate_axis(&[&kp, &kt], 2)?;
        let values = ops::concatenate_axis(&[&vp, &vt], 2)?;
        // Non-monotonic rows cross the split and each query masks a different fill.
        let rows = Array::from_slice(
            &[0_i32, 4, 2, 1, 3, 4, 3, 1, 0, 2, 2, 4, 1, 3, 0],
            &[1, 3, 5],
        );
        let valid = Array::from_slice(
            &[
                true, true, true, false, true, true, false, true, true, true, false, true, true,
                true, false,
            ],
            &[1, 3, 5],
        );
        let split = indexed_attention(&q, &kp, Some(&kt), &vp, Some(&vt), &rows, &valid, 0.0625)?
            .expect("pinned M4 geometry must use fused split-cache kernel");
        let contiguous = indexed_attention(&q, &keys, None, &values, None, &rows, &valid, 0.0625)?
            .expect("pinned M4 geometry must use fused contiguous kernel");
        split.eval()?;
        contiguous.eval()?;
        let error = split
            .as_dtype(Dtype::Float32)?
            .subtract(contiguous.as_dtype(Dtype::Float32)?)?
            .abs()?
            .max(None)?
            .item::<f32>();
        assert!(
            error.is_finite(),
            "sparse output contains non-finite values"
        );
        assert_eq!(error, 0.0, "split cache maximum error {error}");
        Ok(())
    }
}
