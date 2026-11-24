use std::sync::OnceLock;

use mlx_rs::{Array, Dtype, error::Exception};

use crate::metal_kernel::{FastKernel, TemplateArg};

/// Gather scores for an already-selected single-token route and normalize
/// in MLX's FP32 reduction order. Expert selection remains in the caller.
pub(super) fn route_weights(
    scores: &Array,
    ids: &Array,
    route_scale: f32,
) -> Result<Array, Exception> {
    static KERNEL: OnceLock<FastKernel> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        FastKernel::new(
            c"inkling2_decode_route_weights",
            &[c"scores", c"ids", c"route_scale"],
            &[c"out"],
            cr"
                #pragma clang fp contract(off)
                float values[8];
                float total = 0.f;
                for (int slot = 0; slot < 8; ++slot) {
                    const float score = scores[ids[slot]];
                    values[slot] = score;
                    total += score;
                }
                const float denom = 1.f / (total + 1e-20f);
                for (int slot = 0; slot < 8; ++slot) {
                    out[slot] = (values[slot] * denom) * route_scale;
                }
            ",
            c"",
        )
    });
    kernel
        .apply(
            &[scores, ids, &Array::from_f32(route_scale)],
            &[],
            [1, 1, 1],
            [1, 1, 1],
            &[(&[1, 1, 8], Dtype::Float32)],
        )?
        .pop()
        .ok_or_else(|| Exception::custom("Inkling router weight kernel returned no output"))
}

/// Packed matmul returns one BF16 row per route. Scale, interleaved
/// gate/up activation, and the cast for the down projection share one pass.
pub(super) fn activate(
    raw: &Array,
    experts: &Array,
    scales: &Array,
    gate_cap: f32,
    up_cap: f32,
) -> Result<Array, Exception> {
    let &[b, positions, routes, width] = raw.shape() else {
        return Err(Exception::custom("expected Inkling gate/up rows"));
    };
    let rows = b * positions * routes;
    if raw.dtype() != Dtype::Bfloat16
        || experts.dtype() != Dtype::Uint32
        || experts.shape() != [b, positions, routes]
        || !valid_scales(scales)
        || rows <= 0
        || width <= 0
        || width % 2 != 0
    {
        return Err(Exception::custom("invalid Inkling gate/up kernel inputs"));
    }

    static KERNEL: OnceLock<FastKernel> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        FastKernel::new(
            c"inkling2_moe_activation",
            &[c"raw", c"experts", c"scales", c"caps"],
            &[c"out"],
            cr"
                const uint col = thread_position_in_grid.x;
                const uint row = thread_position_in_grid.y;
                const size_t i = size_t(row) * I + col;
                float gate = float(raw[2 * i]);
                float up = float(raw[2 * i + 1]);
                if constexpr (SCALED) {
                    const float scale = scales[experts[row]] * (1.0f / (6.0f * 448.0f));
                    gate *= scale;
                    up *= scale;
                }
                // Match MLX unary Sigmoid and Tanh on FP32.
                const float y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
                const float sigmoid = gate < 0.0f ? y : 1.0f - y;
                const float capped_g = metal::precise::tanh(gate / caps[0]) * caps[0];
                const float capped_u = metal::precise::tanh(up / caps[1]) * caps[1];
                out[i] = bfloat16_t((capped_g * sigmoid) * capped_u);
            ",
            c"",
        )
    });
    let inner = width / 2;
    let caps = Array::from_slice(&[gate_cap, up_cap], &[2]);
    let scaled = scales.size() > 0;
    let scale_input = if scaled { scales } else { &caps };
    kernel
        .apply(
            &[raw, experts, scale_input, &caps],
            &[
                TemplateArg::Int(c"I", inner),
                TemplateArg::Bool(c"SCALED", scaled),
            ],
            [inner, rows, 1],
            [128.min(inner), 1, 1],
            &[(&[b, positions, routes, inner], Dtype::Bfloat16)],
        )?
        .pop()
        .ok_or_else(|| Exception::custom("Inkling activation kernel returned no output"))
}

/// Reduce down-projection rows in the original route order.
/// MLX's small-column FP32 sum accumulates the eight routes in ascending order.
pub(super) fn combine(
    raw: &Array,
    experts: &Array,
    scales: &Array,
    inverse: Option<&Array>,
    weights: &Array,
) -> Result<Array, Exception> {
    let &[b, l, 8] = weights.shape() else {
        return Err(Exception::custom("expected eight Inkling routes per token"));
    };
    let &[_, _, _, width] = raw.shape() else {
        return Err(Exception::custom("expected Inkling down rows"));
    };
    let tokens = b * l;
    let rows = tokens * 8;
    let layout = if let Some(inverse) = inverse {
        if inverse.dtype() != Dtype::Uint32 || inverse.shape() != [rows] {
            return Err(Exception::custom("invalid Inkling route permutation"));
        }
        [1, rows, 1]
    } else {
        [b, l, 8]
    };
    if raw.dtype() != Dtype::Bfloat16
        || weights.dtype() != Dtype::Float32
        || experts.dtype() != Dtype::Uint32
        || experts.shape() != layout
        || raw.shape()[..3] != layout
        || !valid_scales(scales)
        || rows <= 0
        || width <= 0
    {
        return Err(Exception::custom("invalid Inkling route reduction inputs"));
    }

    static KERNEL: OnceLock<FastKernel> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        FastKernel::new(
            c"inkling2_moe_combine",
            &[c"raw", c"experts", c"scales", c"inverse", c"weights"],
            &[c"out"],
            cr"
                #pragma clang fp contract(off)
                const uint col = thread_position_in_grid.x;
                const uint token = thread_position_in_grid.y;
                float sum = 0.0f;
                for (uint slot = 0; slot < 8; ++slot) {
                    const size_t route = size_t(token) * 8 + slot;
                    const size_t row = SORTED ? inverse[route] : route;
                    float value = float(raw[size_t(row) * D + col]);
                    if constexpr (SCALED) {
                        const float scale = scales[experts[row]] * (1.0f / (6.0f * 448.0f));
                        value *= scale;
                    }
                    sum += value * weights[route];
                }
                out[size_t(token) * D + col] = bfloat16_t(sum);
            ",
            c"",
        )
    });
    let scaled = scales.size() > 0;
    let scale_input = if scaled { scales } else { weights };
    kernel
        .apply(
            &[
                raw,
                experts,
                scale_input,
                inverse.unwrap_or(experts),
                weights,
            ],
            &[
                TemplateArg::Int(c"D", width),
                TemplateArg::Bool(c"SCALED", scaled),
                TemplateArg::Bool(c"SORTED", inverse.is_some()),
            ],
            [width, tokens, 1],
            [128.min(width), 1, 1],
            &[(&[b, l, width], Dtype::Bfloat16)],
        )?
        .pop()
        .ok_or_else(|| Exception::custom("Inkling route reduction kernel returned no output"))
}

fn valid_scales(scales: &Array) -> bool {
    scales.size() == 0 || (scales.ndim() == 1 && scales.dtype() == Dtype::Float32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::indexing::IndexOp;

    #[test]
    fn decode_route_weights_match_mlx() -> Result<(), Exception> {
        let scores = Array::from_slice(
            &[0.9f32, 0.001, 0.12, 0.2, 0.78, 0.98, 0.88, 0.32, 0.57, 0.42],
            &[1, 1, 10],
        );
        let scale = 2.827;
        let ids = Array::from_slice::<u32>(&[4, 1, 7, 3, 2, 5, 9, 6], &[1, 1, 8]);
        let values = scores.take_along_axis(&ids, -1)?;
        let denom = values
            .sum_axes(&[-1], true)?
            .add(Array::from_f32(1e-20))?
            .reciprocal()?;
        let expected = values.multiply(&denom)?.multiply(Array::from_f32(scale))?;
        let actual = route_weights(&scores, &ids, scale)?;
        assert_eq!(actual.as_slice::<f32>(), expected.as_slice::<f32>());
        Ok(())
    }

    #[test]
    fn sorted_epilogues_match_mlx_with_and_without_expert_scales() -> Result<(), Exception> {
        let rows = 48;
        let inner = 33;
        let data: Vec<f32> = (0..rows * inner * 2)
            .map(|i| ((i * 83 % 521) - 260) as f32 / 13.0)
            .collect();
        let raw = Array::from_slice(&data, &[1, rows, 1, 2 * inner]).as_dtype(Dtype::Bfloat16)?;
        let ids: Vec<u32> = (0..rows).map(|r| (r / 12) as u32).collect();
        let experts = Array::from_slice(&ids, &[1, rows, 1]);
        let permutation: Vec<u32> = (0..rows).map(|r| ((r * 7) % rows) as u32).collect();
        let inverse = Array::from_slice(&permutation, &[rows]);
        let routes: Vec<f32> = (0..rows).map(|r| 0.19 + (r % 13) as f32 / 9.0).collect();
        let weights = Array::from_slice(&routes, &[2, 3, 8]);

        for scales in [
            Array::from_slice::<f32>(&[], &[0]),
            Array::from_slice(&[0.9f32, 8.0, 1413.7, 3190.0], &[4]),
        ] {
            let raw32 = raw.as_dtype(Dtype::Float32)?;
            let scaled = if scales.size() == 0 {
                raw32
            } else {
                let factors = scales
                    .take_axis(&experts, 0)?
                    .multiply(Array::from_f32(1.0 / (6.0 * 448.0)))?;
                raw32.multiply(&factors.expand_dims(-1)?)?
            };
            let pairs = scaled.reshape(&[1, rows, 1, inner, 2])?;
            let expected = super::super::softcapped_swiglu(
                &pairs.index((.., .., .., .., 0)),
                &pairs.index((.., .., .., .., 1)),
                4.0,
                25.0,
            )?
            .as_dtype(Dtype::Bfloat16)?;
            let activation = activate(&raw, &experts, &scales, 4.0, 25.0)?;
            assert_eq!(
                activation.as_dtype(Dtype::Float32)?.as_slice::<f32>(),
                expected.as_dtype(Dtype::Float32)?.as_slice::<f32>()
            );

            let expected = scaled
                .reshape(&[rows, 2 * inner])?
                .take_axis(&inverse, 0)?
                .reshape(&[2, 3, 8, 2 * inner])?
                .multiply(&weights.expand_dims(-1)?)?
                .sum_axes(&[-2], false)?
                .as_dtype(Dtype::Bfloat16)?;
            let reduced = combine(&raw, &experts, &scales, Some(&inverse), &weights)?;
            assert_eq!(
                reduced.as_dtype(Dtype::Float32)?.as_slice::<f32>(),
                expected.as_dtype(Dtype::Float32)?.as_slice::<f32>()
            );

            // An unsorted decode row already has experts in reduction order.
            let ordered_raw = raw.reshape(&[rows, 2 * inner])?.take_axis(&inverse, 0)?;
            let ordered_ids = experts.reshape(&[rows])?.take_axis(&inverse, 0)?;
            let first_raw = ordered_raw
                .index((..8, ..))
                .reshape(&[1, 1, 8, 2 * inner])?;
            let first_ids = ordered_ids.index(..8).reshape(&[1, 1, 8])?;
            let first_weights = weights
                .reshape(&[-1, 8])?
                .index((..1, ..))
                .reshape(&[1, 1, 8])?;
            let reduced = combine(&first_raw, &first_ids, &scales, None, &first_weights)?;
            assert_eq!(
                reduced.as_dtype(Dtype::Float32)?.as_slice::<f32>(),
                expected
                    .index((0..1, 0..1, ..))
                    .as_dtype(Dtype::Float32)?
                    .as_slice::<f32>()
            );
            let expected_activation = activation
                .reshape(&[rows, inner])?
                .take_axis(&inverse, 0)?
                .index((..8, ..));
            let actual_activation = activate(&first_raw, &first_ids, &scales, 4.0, 25.0)?;
            assert_eq!(
                actual_activation
                    .as_dtype(Dtype::Float32)?
                    .as_slice::<f32>(),
                expected_activation
                    .as_dtype(Dtype::Float32)?
                    .as_slice::<f32>()
            );
        }
        Ok(())
    }
}
