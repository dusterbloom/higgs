//! Qwen4 gated residual streams in the converted MLX layout.
use mlx_rs::{Array, error::Exception, fast, nn, ops, ops::indexing::IndexOp};

use super::{Linear, TextConfig, Weights};

/// The converted scales already include the reference model's `1 + w` offset.
/// Each stream has its own learned scale and computes its own RMS.
pub(super) fn group_norm(
    x: &Array,
    weight: &Array,
    hidden: i32,
    eps: f32,
) -> Result<Array, Exception> {
    let [batch, length, features] = *x.shape() else {
        return Err(Exception::custom(
            "expected [batch, tokens, streams * hidden]",
        ));
    };
    if hidden <= 0 || features % hidden != 0 || weight.shape() != [features] {
        return Err(Exception::custom(
            "invalid Qwen4 grouped RMSNorm dimensions",
        ));
    }
    let grouped = x.reshape(&[batch, length, features / hidden, hidden])?;
    // mlx-rs requires an explicit scale for fast RMSNorm. The converted model
    // rounds each normalized group to the activation dtype before the affine.
    let ones = ops::ones_dtype(&[hidden], x.dtype())?;
    fast::rms_norm(&grouped, &ones, eps)?
        .reshape(x.shape())?
        .multiply(weight)
}

pub(super) fn expand(embeddings: &Array, count: i32) -> Result<Array, Exception> {
    if embeddings.ndim() != 3 || count < 1 {
        return Err(Exception::custom(
            "invalid Qwen4 residual expansion dimensions",
        ));
    }
    ops::tile(embeddings, &[1, 1, count])
}

pub(super) fn inject(streams: &Array, branch: &Array, gates: &Array) -> Result<Array, Exception> {
    let contribution = branch.expand_dims(-2)?.multiply(gates.expand_dims(-1)?)?;
    streams.add(contribution.flatten(-2, -1)?)
}

#[derive(Debug)]
pub(super) struct Mixer {
    norm_weight: Array,
    down: Linear,
    up: Linear,
    count: i32,
    hidden: i32,
    rank: i32,
    eps: f32,
    final_mixer: bool,
}

impl Mixer {
    pub(super) fn load(
        w: &Weights<'_>,
        prefix: &str,
        cfg: &TextConfig,
        final_mixer: bool,
    ) -> Result<Self, Exception> {
        let down = w.linear(&format!("{prefix}.input_mix_weight_down"))?;
        let up = w.linear(&format!("{prefix}.input_mix_weight_up"))?;
        let norm_weight = w.tensor(&format!("{prefix}.hc_norm.weight"))?;
        let width = cfg.hc_count * cfg.hidden_size;
        let rows = cfg.hc_lowrank + if final_mixer { 0 } else { cfg.hc_count };
        if down.shape().len() != 2
            || down.shape()[0] != rows
            || down.input_width() != width
            || up.shape().len() != 2
            || up.shape()[0] != width
            || up.input_width() != cfg.hc_lowrank
            || norm_weight.shape() != [width]
        {
            return Err(Exception::custom(format!(
                "invalid fused Qwen4 mixer dimensions at {prefix}"
            )));
        }
        Ok(Self {
            norm_weight,
            down,
            up,
            count: cfg.hc_count,
            hidden: cfg.hidden_size,
            rank: cfg.hc_lowrank,
            eps: cfg.rms_norm_eps,
            final_mixer,
        })
    }

    pub(super) fn mix(&self, streams: &Array) -> Result<(Array, Option<Array>), Exception> {
        let normalized = group_norm(streams, &self.norm_weight, self.hidden, self.eps)?;
        let down = self
            .down
            .forward(&normalized)?
            .divide(Array::from_f32(self.count as f32).as_dtype(normalized.dtype())?)?;
        let low_rank = nn::silu(down.index((.., .., ..self.rank)))?;
        let gates = ops::sigmoid(self.up.forward(&low_rank)?)?;
        let shape = [streams.dim(0), streams.dim(1), self.count, self.hidden];
        let mixed = gates
            .reshape(&shape)?
            .multiply(normalized.reshape(&shape)?)?
            .mean_axis(-2, false)?;
        let injection = if self.final_mixer {
            None
        } else {
            Some(
                ops::sigmoid(down.index((.., .., self.rank..)))?
                    .multiply(Array::from_f32(2.0).as_dtype(down.dtype())?)?,
            )
        };
        Ok((mixed, injection))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expansion_and_injection_keep_streams_contiguous() {
        let x = Array::from_slice(&[1., 2., 3., 4.], &[1, 2, 2]);
        let gates = Array::from_slice(&[1., -1., 2., 0.], &[1, 2, 2]);
        let streams = expand(&x, 2).unwrap();
        let result = inject(&streams, &x, &gates).unwrap();
        assert_eq!(result.shape(), &[1, 2, 4]);
        assert_eq!(result.as_slice::<f32>(), [2., 4., 0., 0., 9., 12., 3., 4.]);
    }

    #[test]
    fn mixer_splits_the_fused_injection_rows_and_reduces_the_final_streams() {
        for dtype in [mlx_rs::Dtype::Float32, mlx_rs::Dtype::Bfloat16] {
            let weights = |data: &[f32], shape: &[i32]| Linear {
                weight: Array::from_slice(data, shape).as_dtype(dtype).unwrap(),
                params: None,
            };
            let mut mixer = Mixer {
                norm_weight: Array::from_slice(&[1., 2., 1.5, 0.75], &[4])
                    .as_dtype(dtype)
                    .unwrap(),
                down: weights(
                    &[0.1, -0.2, 0.3, -0.4, 0.2, 0.4, 0.6, 0.8, -1., 0.5, -0.5, 1.],
                    &[3, 4],
                ),
                up: weights(&[1., 2., -2., 0.5], &[4, 1]),
                count: 2,
                hidden: 2,
                rank: 1,
                eps: 1e-6,
                final_mixer: false,
            };
            let x = Array::from_slice(&[1., 2., -3., 4.], &[1, 1, 4])
                .as_dtype(dtype)
                .unwrap();
            let (mixed, gates) = mixer.mix(&x).unwrap();
            let close = |x: &Array, y: &[f32]| {
                assert_eq!(x.dtype(), dtype);
                let tol = if dtype == mlx_rs::Dtype::Float32 {
                    2e-6
                } else {
                    0.01
                };
                assert!(
                    x.as_type::<f32>()
                        .unwrap()
                        .as_slice::<f32>()
                        .iter()
                        .zip(y)
                        .all(|(a, b)| (a - b).abs() < tol)
                )
            };
            close(&mixed, &[-0.24195622, 0.7034674]);
            close(&gates.unwrap(), &[1.2574652, 1.4848802]);
            mixer.down = weights(&[0.1, -0.2, 0.3, -0.4], &[1, 4]);
            mixer.final_mixer = true;
            let (mixed, gates) = mixer.mix(&x).unwrap();
            close(&mixed, &[-0.24195622, 0.7034674]);
            assert!(gates.is_none());
        }
    }
}
