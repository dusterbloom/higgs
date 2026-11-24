//! Single-query relative attention for chronological Inkling KV caches.

use std::{ffi::CString, sync::OnceLock};

use mlx_rs::{Array, Dtype, error::Exception};

use crate::metal_kernel::{FastKernel, TemplateArg};

const KEYS_PER_TILE: i32 = 32;
const HEAD_DIM: i32 = 128;

pub(super) fn forward(
    q: &Array,
    k: &Array,
    v: &Array,
    bias: &Array,
    sinks: &Array,
    scale: f32,
    window: i32,
) -> Result<Array, Exception> {
    static TILE: OnceLock<FastKernel> = OnceLock::new();
    static MERGE: OnceLock<FastKernel> = OnceLock::new();

    let tile = TILE.get_or_init(|| {
        let source = CString::new(include_str!("inkling2_decode_attention.metal"))
            .expect("Metal source has no interior NUL");
        FastKernel::new_strided(
            c"inkling2_decode_attention_tile",
            &[c"q", c"k", c"v", c"bias", c"sinks", c"scale"],
            &[c"out"],
            &source,
            c"",
        )
    });
    let heads = q.dim(1);
    let keys = k.dim(2);
    let visible = if window > 0 { keys.min(window) } else { keys };
    let tiles = (visible - 1) / KEYS_PER_TILE + 1;
    let output_shape = [1, heads, 1, HEAD_DIM];
    // The last two entries hold the tile's softmax maximum and denominator.
    let partial_shape = [1, heads, tiles, HEAD_DIM + 2];
    let shape = if tiles == 1 {
        &output_shape
    } else {
        &partial_shape
    };
    let scale = Array::from_f32(scale);
    let mut outputs = tile.apply(
        &[q, k, v, bias, sinks, &scale],
        &[
            TemplateArg::Int(c"GROUP_SIZE", heads / k.dim(1)),
            TemplateArg::Int(c"WINDOW", window),
            TemplateArg::Bool(c"DIRECT", tiles == 1),
        ],
        [tiles * HEAD_DIM, heads, 1],
        [HEAD_DIM, 1, 1],
        &[(shape, Dtype::Float32)],
    )?;
    let partial = outputs
        .pop()
        .ok_or_else(|| Exception::custom("missing Inkling attention tile"))?;
    if tiles == 1 {
        return Ok(partial);
    }

    let merge = MERGE.get_or_init(|| {
        let source = CString::new(include_str!("inkling2_decode_attention_merge.metal"))
            .expect("Metal source has no interior NUL");
        FastKernel::new(
            c"inkling2_decode_attention_merge",
            &[c"partial", c"sinks"],
            &[c"out"],
            &source,
            c"",
        )
    });
    merge
        .apply(
            &[&partial, sinks],
            &[],
            [HEAD_DIM, heads, 1],
            [HEAD_DIM, 1, 1],
            &[(&output_shape, Dtype::Float32)],
        )?
        .pop()
        .ok_or_else(|| Exception::custom("missing Inkling attention output"))
}
