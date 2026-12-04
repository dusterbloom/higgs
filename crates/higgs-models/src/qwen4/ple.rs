//! Qwen4 per-layer n-gram embedding and dilated depthwise convolution.
use mlx_rs::{Array, Stream, error::Exception, nn, ops, ops::indexing::IndexOp};

use std::collections::HashMap;

use super::{
    Linear, TextConfig, Weights,
    ple_file::{FileTable, FileTensor},
    residual::group_norm,
};

#[derive(Clone, Debug, Default)]
pub struct PleCache {
    /// Original text IDs, with EOS left-padding for a short first call.
    pub previous_ids: Option<Array>,
    /// Normalized gated values before the depthwise convolution, `[B, history, C]`.
    pub convolution: Option<Array>,
}

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn next_prime(mut n: i32) -> Result<i32, Exception> {
    loop {
        n = n
            .checked_add(1)
            .ok_or_else(|| Exception::custom("Qwen4 n-gram head exceeds i32 range"))?;
        if n == 2 {
            return Ok(n);
        }
        if n < 2 || n % 2 == 0 {
            continue;
        }
        let mut d = 3;
        while d <= n / d && n % d != 0 {
            d += 2;
        }
        if d > n / d {
            return Ok(n);
        }
    }
}

/// mlx-rs does not wrap mlx_bitwise_xor. Apply it on the current inference
/// stream alongside the other hash arithmetic.
#[allow(unsafe_code)]
fn xor(a: &Array, b: &Array) -> Result<Array, Exception> {
    unsafe {
        let mut result = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_bitwise_xor(
            &raw mut result,
            a.as_ptr(),
            b.as_ptr(),
            Stream::task_local_or_default().as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(result);
            return Err(Exception::custom("Qwen4 n-gram bitwise XOR failed"));
        }
        Ok(Array::from_ptr(result))
    }
}

/// Gather into a bounded allocation so a slice cannot retain the full prompt.
pub(super) fn keep_last(x: &Array, keep: i32) -> Result<Array, Exception> {
    let end = x.dim(1);
    let rows = Array::arange::<i32, i32>(Some(end - keep), end, None)?;
    x.take_axis(&rows, 1)
}

#[derive(Debug)]
struct NgramHash {
    sizes: Vec<i32>,
    divisors: Vec<Array>,
    multipliers: Vec<Array>,
    eos: i32,
}

impl NgramHash {
    fn new(
        vocab: i32,
        order: i32,
        heads_per_ngram: i32,
        base: i32,
        seed: i32,
        ordinal: usize,
        eos: i32,
    ) -> Result<Self, Exception> {
        if vocab <= 0
            || !(0..vocab).contains(&eos)
            || order != 3
            || heads_per_ngram <= 0
            || base <= 0
        {
            return Err(Exception::custom("invalid Qwen4 n-gram hash parameters"));
        }
        let heads = heads_per_ngram as usize * (order as usize - 1);
        let mut size = base - 1;
        // The global head ordinal selects the prime. The converter splits the
        // table on cumulative head offsets; row IDs within each shard are local.
        for _ in 0..ordinal
            .checked_mul(heads)
            .ok_or_else(|| Exception::custom("invalid Qwen4 PLE ordinal"))?
        {
            size = next_prime(size)?;
        }
        let mut sizes = Vec::with_capacity(heads);
        for _ in 0..heads {
            size = next_prime(size)?;
            sizes.push(size);
        }
        let divisors = sizes
            .chunks(heads_per_ngram as usize)
            .map(|d| Array::from_iter(d.iter().map(|&v| i64::from(v)), &[heads_per_ngram]))
            .collect();
        let seed = (i64::from(seed) as u64).wrapping_add(10007u64.wrapping_mul(ordinal as u64));
        let half = (i64::MAX as u64 / vocab as u64 / 2).max(1);
        let multipliers = (1..=order as u64)
            .map(|i| {
                let rnd = splitmix64(seed.wrapping_add(GAMMA.wrapping_mul(i)));
                Array::from_slice(&[(2 * (rnd % half) + 1) as i64], &[])
            })
            .collect();
        Ok(Self {
            sizes,
            divisors,
            multipliers,
            eos,
        })
    }

    fn lookup(&self, ids: &Array, previous: Option<&Array>) -> Result<(Array, Array), Exception> {
        let [batch, length] = *ids.shape() else {
            return Err(Exception::custom(
                "expected [batch, tokens] for Qwen4 PLE IDs",
            ));
        };
        if batch <= 0 || length <= 0 {
            return Err(Exception::custom("empty Qwen4 PLE input"));
        }
        let eos = Array::from_int(self.eos);
        let prefix = match previous {
            Some(p) if p.shape() == [batch, 2] => p.clone(),
            Some(_) => return Err(Exception::custom("invalid Qwen4 PLE token history")),
            None => Array::full::<i32>(&[batch, 2], &eos)?,
        };
        let history = ops::concatenate_axis(&[prefix, ids.as_type::<i32>()?], 1)?;
        let current = history.index((.., 2..));
        let prev = history.index((.., 1..1 + length));
        // EOS itself uses the preceding segment. At the following position the
        // earlier token is hidden, including when EOS ended the previous call.
        let older = ops::which(prev.eq(&eos)?, &eos, history.index((.., ..length)))?;
        let hash2 = xor(
            &current.multiply(&self.multipliers[0])?,
            &prev.multiply(&self.multipliers[1])?,
        )?;
        let hash3 = xor(&hash2, &older.multiply(&self.multipliers[2])?)?;
        let rows2 = hash2.expand_dims(-1)?.remainder(&self.divisors[0])?;
        let rows3 = hash3.expand_dims(-1)?.remainder(&self.divisors[1])?;
        Ok((
            ops::concatenate_axis(&[rows2, rows3], -1)?.as_type::<i32>()?,
            keep_last(&history, 2)?,
        ))
    }
}

#[derive(Debug)]
pub(super) struct Ple {
    hash: NgramHash,
    tables: Vec<FileTable>,
    key: Linear,
    value: Linear,
    norm_key: Array,
    norm_query: Array,
    norm_conv: Array,
    conv: Array,
    hidden: i32,
    count: i32,
    dilation: i32,
    keep: i32,
    eps: f32,
}

impl Ple {
    pub(super) fn load(
        w: &Weights<'_>,
        prefix: &str,
        cfg: &TextConfig,
        ordinal: usize,
        extents: &HashMap<String, FileTensor>,
    ) -> Result<Self, Exception> {
        let hash = NgramHash::new(
            cfg.vocab_size,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            cfg.ngram_vocab_size_base,
            cfg.seed,
            ordinal,
            cfg.eos_token_id,
        )?;
        let width = cfg.hidden_size * cfg.hc_count;
        let heads = i32::try_from(hash.sizes.len())
            .map_err(|_| Exception::custom("too many Qwen4 n-gram heads"))?;
        if cfg.ple_embed_dim % heads != 0 {
            return Err(Exception::custom(
                "Qwen4 PLE width must be divisible by head count",
            ));
        }
        let mut tables = Vec::with_capacity(hash.sizes.len());
        for (h, rows) in hash.sizes.iter().enumerate() {
            let name = format!("{prefix}.ple_embedding.ngram_embedding.{h}");
            let table = w.linear(&name)?;
            if table.shape().len() != 2
                || table.shape()[0] != *rows
                || table.input_width() != cfg.ple_embed_dim / heads
            {
                return Err(Exception::custom(format!(
                    "invalid Qwen4 n-gram table shape at {name}"
                )));
            }
            tables.push(FileTable::new(extents, &name, &table)?);
        }
        let key = w.linear(&format!("{prefix}.key_proj"))?;
        let value = w.linear(&format!("{prefix}.value_proj"))?;
        let conv = w.tensor(&format!("{prefix}.conv1d.weight"))?;
        let norm_key = w.tensor(&format!("{prefix}.norm_key.weight"))?;
        let norm_query = w.tensor(&format!("{prefix}.norm_query.weight"))?;
        let norm_conv = w.tensor(&format!("{prefix}.norm_conv.weight"))?;
        if conv.shape() != [width, cfg.ple_conv_kernel_size, 1]
            || [&norm_key, &norm_query, &norm_conv]
                .iter()
                .any(|a| a.shape() != [width])
            || key.shape().len() != 2
            || key.shape()[0] != width
            || key.input_width() != cfg.ple_embed_dim
            || value.shape().len() != 2
            || value.shape()[0] != cfg.hidden_size
            || value.input_width() != cfg.ple_embed_dim
        {
            return Err(Exception::custom(format!(
                "invalid converted Qwen4 PLE dimensions at {prefix}"
            )));
        }
        Ok(Self {
            hash,
            tables,
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv,
            hidden: cfg.hidden_size,
            count: cfg.hc_count,
            dilation: cfg.ngram_size,
            keep: (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size,
            eps: cfg.rms_norm_eps,
        })
    }

    pub(super) fn forward(
        &self,
        streams: &Array,
        ids: &Array,
        state: &mut PleCache,
    ) -> Result<Array, Exception> {
        let (rows, previous_ids) = self.hash.lookup(ids, state.previous_ids.as_ref())?;
        let (b, t) = (ids.dim(0), ids.dim(1));
        let width = self.count * self.hidden;
        if streams.shape() != [b, t, width] {
            return Err(Exception::custom(
                "Qwen4 PLE streams and input IDs disagree",
            ));
        }
        let mut embeddings = Vec::with_capacity(self.tables.len());
        let rows = rows.reshape(&[-1])?;
        let rows = rows
            .try_as_slice::<i32>()
            .map_err(|e| Exception::custom(format!("Qwen4 PLE row IDs: {e}")))?;
        for (h, table) in self.tables.iter().enumerate() {
            let ids: Vec<_> = rows[h..]
                .iter()
                .step_by(self.tables.len())
                .copied()
                .collect();
            embeddings.push(table.gather_rows(&ids)?.reshape(&[b, t, -1])?);
        }
        let embeddings = ops::concatenate_axis(&embeddings, -1)?;
        let shape = [b, t, self.count, self.hidden];
        let key = group_norm(
            &self.key.forward(&embeddings)?,
            &self.norm_key,
            self.hidden,
            self.eps,
        )?
        .reshape(&shape)?;
        let query =
            group_norm(streams, &self.norm_query, self.hidden, self.eps)?.reshape(&shape)?;
        let score = key
            .multiply(&query)?
            .sum_axis(-1, true)?
            .divide(Array::from_f32((self.hidden as f32).sqrt()).as_dtype(key.dtype())?)?;
        let gate = ops::maximum(score.abs()?, Array::from_f32(1e-6).as_dtype(score.dtype())?)?
            .sqrt()?
            .multiply(ops::sign(&score)?)?;
        let value = self.value.forward(&embeddings)?.expand_dims(-2)?;
        let gated = ops::sigmoid(&gate)?
            .multiply(value)?
            .reshape(&[b, t, width])?;
        let normalized = group_norm(&gated, &self.norm_conv, self.hidden, self.eps)?;
        let prefix = match &state.convolution {
            Some(p) if p.shape() == [b, self.keep, width] => p.clone(),
            Some(_) => return Err(Exception::custom("invalid Qwen4 PLE convolution history")),
            None => ops::zeros_dtype(&[b, self.keep, width], normalized.dtype())?,
        };
        let full = ops::concatenate_axis(&[prefix, normalized], 1)?;
        let convolved = ops::conv1d(&full, &self.conv, 1, 0, self.dilation, width)?;
        let output = gated.add(nn::silu(&convolved)?)?;
        *state = PleCache {
            previous_ids: Some(previous_ids),
            convolution: Some(keep_last(&full, self.keep)?),
        };
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_local_rows_match_reference_across_eos_and_chunk_boundaries() {
        // Official default seed, second PLE layer, two heads per n-gram order.
        let hash = NgramHash::new(23, 3, 2, 11, 1234, 1, 2).unwrap();
        let tokens = [3, 5, 2, 7, 9, 10];
        let expected = [
            18, 5, 0, 15, 15, 10, 5, 11, 0, 8, 22, 18, 3, 3, 26, 13, 18, 4, 23, 35, 17, 13, 4, 14,
        ];
        for cut in 1..tokens.len() {
            let first = Array::from_slice(&tokens[..cut], &[1, cut as i32]);
            let rest = Array::from_slice(&tokens[cut..], &[1, (tokens.len() - cut) as i32]);
            let (left, history) = hash.lookup(&first, None).unwrap();
            let (right, history) = hash.lookup(&rest, Some(&history)).unwrap();
            let joined = ops::concatenate_axis(&[left, right], 1).unwrap();
            assert_eq!(joined.as_slice::<i32>(), expected);
            assert_eq!(history.as_slice::<i32>(), [9, 10]);
        }
    }

    #[test]
    fn gated_dilated_convolution_matches_scalar_reference_for_every_chunk_size() {
        for dtype in [mlx_rs::Dtype::Float32, mlx_rs::Dtype::Bfloat16] {
            let dense = |data: &[f32], shape: &[i32]| Linear {
                weight: Array::from_slice(data, shape).as_dtype(dtype).unwrap(),
                params: None,
            };
            let hash = NgramHash::new(23, 3, 2, 11, 1234, 1, 2).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let tables = hash
                .sizes
                .iter()
                .enumerate()
                .map(|(h, &size)| {
                    let rows = (0..size)
                        .map(|r| (r - 7 + h as i32) as f32 * 0.1)
                        .collect::<Vec<_>>();
                    let linear = dense(&rows, &[size, 1]);
                    let prefix = format!("model.layers.0.ple.ple_embedding.ngram_embedding.{h}");
                    let path = dir.path().join(format!("{h}.safetensors"));
                    Array::save_safetensors(
                        [(format!("{prefix}.weight"), &linear.weight)],
                        None,
                        &path,
                    )
                    .unwrap();
                    let extents = super::super::ple_file::table_extents(&path).unwrap();
                    FileTable::new(&extents, &prefix, &linear).unwrap()
                })
                .collect();
            let norm = ops::ones_dtype(&[4], dtype).unwrap();
            let ple = Ple {
                hash,
                tables,
                key: dense(
                    &[
                        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                    ],
                    &[4, 4],
                ),
                value: dense(&[0., 1., 0., 0.5, 1., 0., -0.2, 0.], &[2, 4]),
                norm_key: norm.clone(),
                norm_query: norm.clone(),
                norm_conv: norm,
                conv: Array::from_slice(&[0.4, -0.2, 0.4, -0.2, 0.4, -0.2, 0.4, -0.2], &[4, 2, 1])
                    .as_dtype(dtype)
                    .unwrap(),
                hidden: 2,
                count: 2,
                dilation: 3,
                keep: 3,
                eps: 1e-6,
            };
            let ids = [3, 5, 2, 7, 9, 10];
            // Independent scalar calculation of per-stream RMS, signed-square-root gating and both taps.
            let expected = [
                0.2968071, 0.8023481, 0.2750587, 0.7443524, 0.4630722, 0.4946023, 0.4775194,
                0.5100127, 0.126067, -0.1244171, 0.5985972, -0.6704517, 0.1221649, 0.3245198,
                0.190486, -0.0489677, 1.1082615, 0.7241832, 1.1090833, 0.7246337, 0.9453208,
                0.5177655, 0.9797089, 0.546993,
            ];
            for chunk_size in 1..=ids.len() {
                let mut state = PleCache::default();
                let mut outputs = Vec::new();
                for chunk in ids.chunks(chunk_size) {
                    let len = chunk.len() as i32;
                    let hidden = Array::from_slice(
                        &[1f32, -0.3, 0.7, 1.3].repeat(chunk.len()),
                        &[1, len, 4],
                    )
                    .as_dtype(dtype)
                    .unwrap();
                    let ids = Array::from_slice(chunk, &[1, len]);
                    outputs.push(ple.forward(&hidden, &ids, &mut state).unwrap());
                }
                let result = ops::concatenate_axis(&outputs, 1).unwrap();
                assert_eq!(result.dtype(), dtype);
                let tol = if dtype == mlx_rs::Dtype::Float32 {
                    3e-6
                } else {
                    0.015
                };
                for (a, b) in result
                    .as_type::<f32>()
                    .unwrap()
                    .as_slice::<f32>()
                    .iter()
                    .zip(expected)
                {
                    assert!((a - b).abs() < tol, "chunk={chunk_size}: {a} versus {b}");
                }
                assert_eq!(state.convolution.unwrap().shape(), &[1, 3, 4]);
            }
        }
    }
}
