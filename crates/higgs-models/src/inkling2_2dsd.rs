//! Native MLX drafter for the depth-conditioned Inkling 2 2DSD checkpoint.
//!
//! The released VarLoop sidecar is a dense Qwen3 DFlash trunk plus a learned
//! mask and a rank-256 vanilla Markov head.  Verified final-loop target taps
//! become persistent DFlash context.  Taps from an earlier loop depth are
//! staged only for the current proposal, which leaves the interface ready for
//! the in-flight spans used by the full two-dimensional scheduler.

use std::path::Path;

use half::bf16;
use mlx_rs::{
    Array,
    error::Exception,
    ops::{self, indexing::IndexOp},
};
use serde::Deserialize;

use crate::{
    dflash::{DFlashCache, DFlashDrafter, load_dflash_drafter},
    error::ModelError,
};

#[derive(Debug, Clone, Deserialize)]
struct DFlashMetadata {
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct MarkovMetadata {
    markov_rank: i32,
    markov_head_type: String,
    #[serde(default)]
    sample_from_anchor: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct LoopedMetadata {
    target_loops: usize,
    feature_layers_per_loop: Vec<usize>,
    input_format: String,
    target_head: TargetHeadMetadata,
    dspark: MarkovMetadata,
}

#[derive(Debug, Clone, Deserialize)]
struct TargetHeadMetadata {
    kind: String,
    softcap: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct ExportConfig {
    architectures: Vec<String>,
    hidden_size: i32,
    block_size: i32,
    vocab_size: i32,
    num_hidden_layers: i32,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    dflash_config: DFlashMetadata,
    loopedtf_drafter: LoopedMetadata,
}

/// Public geometry and loop binding of the released VarLoop drafter.
#[derive(Debug, Clone)]
pub struct Inkling2DsdConfig {
    pub hidden_size: i32,
    pub block_size: i32,
    pub vocab_size: i32,
    pub target_layer_ids: Vec<usize>,
    pub feature_layers_per_loop: Vec<usize>,
    pub target_loops: usize,
    pub mask_token_id: u32,
    pub final_logit_softcapping: f32,
    pub markov_rank: i32,
}

/// Target context for one proposal leaf.
///
/// `depth == target_loops` appends `taps` to the persistent verified prefix.
/// A shallower depth stages the taps as temporary in-flight context and leaves
/// the verified-prefix cache unchanged.
#[derive(Debug, Clone, Copy)]
pub struct Inkling2DsdContext<'a> {
    pub depth: usize,
    pub taps: &'a [Array],
}

/// Greedy proposals and the corresponding normalized trunk rows.
#[derive(Debug)]
pub struct Inkling2DsdProposal {
    /// `[B, cap]`, target-vocabulary token ids.
    pub tokens: Array,
    /// `[B, cap, H]`, rows used by the shared target head.
    pub hidden: Array,
}

pub type Inkling2DsdCache = DFlashCache;

/// Loaded dense trunk, learned mask, and vanilla Markov transition factors.
#[derive(Debug)]
pub struct Inkling2DsdDrafter {
    inner: DFlashDrafter,
    mask_embedding: Array,
    markov_w1: Array,
    markov_w2: Array,
    pub config: Inkling2DsdConfig,
}

impl Inkling2DsdDrafter {
    #[must_use]
    pub fn make_cache(&self) -> Inkling2DsdCache {
        self.inner.make_cache()
    }

    /// Materialize verified final-loop taps without running a proposal block.
    pub fn prime_final_context(
        &mut self,
        taps: &[Array],
        cache: &mut Inkling2DsdCache,
    ) -> Result<(), Exception> {
        self.inner.prime_taps(taps, cache)
    }

    /// Build `[anchor | learned masks]`, run the parallel trunk, then select
    /// at most `cap` tokens left-to-right with the checkpoint's Markov bias.
    pub fn propose<F>(
        &mut self,
        anchor_token: u32,
        anchor_embed: &Array,
        cap: usize,
        context: Inkling2DsdContext<'_>,
        cache: &mut Inkling2DsdCache,
        mut target_head: F,
    ) -> Result<Inkling2DsdProposal, Exception>
    where
        F: FnMut(&Array) -> Result<Array, Exception>,
    {
        if context.depth == 0 || context.depth > self.config.target_loops {
            return Err(Exception::custom(format!(
                "2DSD context depth {} is outside 1..={}",
                context.depth, self.config.target_loops
            )));
        }
        let block = usize::try_from(self.config.block_size)
            .map_err(|_| Exception::custom("2DSD block size is negative"))?;
        if cap >= block {
            return Err(Exception::custom(format!(
                "2DSD cap {cap} exceeds maximum {}",
                block.saturating_sub(1)
            )));
        }
        let shape = anchor_embed.shape();
        if shape.len() != 3 || shape[1] != 1 || shape[2] != self.config.hidden_size {
            return Err(Exception::custom(format!(
                "2DSD anchor must be [B, 1, {}], got {shape:?}",
                self.config.hidden_size
            )));
        }
        if context.taps.is_empty() {
            return Err(Exception::custom(
                "2DSD proposal requires newly available target taps",
            ));
        }
        if cap == 0 {
            if context.depth == self.config.target_loops {
                self.prime_final_context(context.taps, cache)?;
            }
            return Ok(Inkling2DsdProposal {
                tokens: ops::zeros::<u32>(&[shape[0], 0])?,
                hidden: ops::zeros_dtype(
                    &[shape[0], 0, self.config.hidden_size],
                    anchor_embed.dtype(),
                )?,
            });
        }

        let masks = ops::broadcast_to(
            &self
                .mask_embedding
                .as_dtype(anchor_embed.dtype())?
                .reshape(&[1, 1, self.config.hidden_size])?,
            &[
                shape[0],
                self.config.block_size - 1,
                self.config.hidden_size,
            ],
        )?;
        let noise = ops::concatenate_axis(&[anchor_embed, &masks], 1)?;
        let transaction = self.inner.stage_forward(&noise, context.taps, cache)?;
        let hidden = transaction.hidden().index((
            ..,
            1..1 + i32::try_from(cap).map_err(|_| Exception::custom("2DSD cap exceeds i32"))?,
            ..,
        ));
        let raw_logits = target_head(&hidden)?;
        let logits_shape = raw_logits.shape();
        if logits_shape.len() != 3
            || logits_shape[0] != shape[0]
            || logits_shape[1] != i32::try_from(cap).unwrap_or(-1)
            || logits_shape[2] < self.config.vocab_size
        {
            return Err(Exception::custom(format!(
                "2DSD target head must return [B, {cap}, V >= {}], got {logits_shape:?}",
                self.config.vocab_size
            )));
        }
        let base_logits = raw_logits.index((.., .., ..self.config.vocab_size));
        let tokens =
            vanilla_markov_greedy(&base_logits, &self.markov_w1, &self.markov_w2, anchor_token)?;

        // Final-loop rows are verified prefix context. Earlier-loop rows are a
        // speculative span: dropping the transaction leaves the live cache at
        // its previous boundary while `hidden`/`tokens` retain the lazy graph.
        if context.depth == self.config.target_loops {
            transaction.commit(cache)?;
        }
        Ok(Inkling2DsdProposal { tokens, hidden })
    }
}

/// Load the published Inkling VarLoop sidecar. The base DFlash loader owns the
/// dense trunk; this loader additionally consumes the tensors and PyTorch mask
/// archive that distinguish the DSpark artifact.
pub fn load_inkling2_2dsd_drafter(path: &Path) -> Result<Inkling2DsdDrafter, ModelError> {
    let config_text = std::fs::read_to_string(path.join("config.json")).map_err(|error| {
        ModelError::Io(std::io::Error::other(format!(
            "reading 2DSD config.json: {error}"
        )))
    })?;
    let raw: ExportConfig = serde_json::from_str(&config_text)?;
    validate_config(&raw)?;

    let mut markov_w1 = None;
    let mut markov_w2 = None;
    for (name, value) in Array::load_safetensors(&path.join("model.safetensors"))
        .map_err(|error| ModelError::Io(std::io::Error::other(error.to_string())))?
    {
        match name.as_str() {
            "markov_head.markov_w1.weight" => markov_w1 = Some(value),
            "markov_head.markov_w2.weight" => markov_w2 = Some(value),
            _ => {}
        }
    }
    let markov_w1 = markov_w1
        .ok_or_else(|| ModelError::MissingWeight("2DSD markov_head.markov_w1.weight".into()))?;
    let markov_w2 = markov_w2
        .ok_or_else(|| ModelError::MissingWeight("2DSD markov_head.markov_w2.weight".into()))?;
    let expected_markov = [raw.vocab_size, raw.loopedtf_drafter.dspark.markov_rank];
    if markov_w1.shape() != expected_markov || markov_w2.shape() != expected_markov {
        return Err(ModelError::ShapeMismatch(format!(
            "2DSD Markov weights must both be {expected_markov:?}, got {:?} and {:?}",
            markov_w1.shape(),
            markov_w2.shape()
        )));
    }

    let mask_embedding = load_mask_embedding(
        &path.join("mask_embedding.pt"),
        raw.dflash_config.mask_token_id,
        raw.hidden_size,
    )?;
    let inner = load_dflash_drafter(path)?;
    crate::mlx_exec::eval([&markov_w1, &markov_w2, &mask_embedding])?;

    Ok(Inkling2DsdDrafter {
        inner,
        mask_embedding,
        markov_w1,
        markov_w2,
        config: Inkling2DsdConfig {
            hidden_size: raw.hidden_size,
            block_size: raw.block_size,
            vocab_size: raw.vocab_size,
            target_layer_ids: raw.dflash_config.target_layer_ids,
            feature_layers_per_loop: raw.loopedtf_drafter.feature_layers_per_loop,
            target_loops: raw.loopedtf_drafter.target_loops,
            mask_token_id: raw.dflash_config.mask_token_id,
            final_logit_softcapping: raw.loopedtf_drafter.target_head.softcap,
            markov_rank: raw.loopedtf_drafter.dspark.markov_rank,
        },
    })
}

fn validate_config(raw: &ExportConfig) -> Result<(), ModelError> {
    let loops = &raw.loopedtf_drafter;
    let valid = raw.architectures == ["DFlashDraftModel"]
        && raw.hidden_size > 0
        && raw.block_size >= 2
        && raw.vocab_size > 0
        && raw.num_hidden_layers > 0
        && raw.num_attention_heads > 0
        && raw.num_key_value_heads > 0
        && raw.num_attention_heads % raw.num_key_value_heads == 0
        && raw.head_dim > 0
        && raw.dflash_config.target_layer_ids.len() == loops.feature_layers_per_loop.len()
        && !raw.dflash_config.target_layer_ids.is_empty()
        && loops.target_loops > 0
        && loops.input_format == "loop-context"
        && loops.target_head.kind == "inkling2-shared"
        && loops.target_head.softcap > 0.0
        && loops.dspark.markov_rank > 0
        && loops.dspark.markov_head_type == "vanilla"
        && !loops.dspark.sample_from_anchor;
    if !valid {
        return Err(ModelError::UnsupportedModel(
            "invalid or unsupported Inkling 2DSD export metadata".into(),
        ));
    }
    Ok(())
}

fn load_mask_embedding(path: &Path, expected_id: u32, hidden: i32) -> Result<Array, ModelError> {
    let archive = std::fs::read(path).map_err(|error| {
        ModelError::Io(std::io::Error::other(format!(
            "reading {}: {error}",
            path.display()
        )))
    })?;
    let pickle = stored_zip_entry(&archive, "/data.pkl")
        .map_err(|message| ModelError::UnsupportedModel(format!("2DSD mask archive: {message}")))?;
    let actual_id = pickle_mask_token_id(pickle).ok_or_else(|| {
        ModelError::UnsupportedModel("2DSD mask archive has no mask_token_id".into())
    })?;
    if actual_id != expected_id {
        return Err(ModelError::UnsupportedModel(format!(
            "2DSD mask token mismatch: config={expected_id}, archive={actual_id}"
        )));
    }
    let bytes = stored_zip_entry(&archive, "/data/0")
        .map_err(|message| ModelError::UnsupportedModel(format!("2DSD mask archive: {message}")))?;
    let hidden = usize::try_from(hidden)
        .map_err(|_| ModelError::UnsupportedModel("2DSD hidden size is negative".into()))?;
    if bytes.len() != hidden.saturating_mul(2) {
        return Err(ModelError::ShapeMismatch(format!(
            "2DSD mask embedding expected {} BF16 bytes, got {}",
            hidden.saturating_mul(2),
            bytes.len()
        )));
    }
    let values = bytes
        .chunks_exact(2)
        .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
        .collect::<Vec<_>>();
    Ok(Array::from_slice(
        &values,
        &[i32::try_from(hidden)
            .map_err(|_| ModelError::UnsupportedModel("2DSD hidden size exceeds i32".into()))?],
    ))
}

/// Return an uncompressed ZIP member selected by its path suffix.
///
/// PyTorch writes a data descriptor after each payload, leaving the sizes in
/// the local header at zero. The central directory is therefore authoritative.
fn stored_zip_entry<'a>(archive: &'a [u8], suffix: &str) -> Result<&'a [u8], String> {
    fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
        Some(u16::from_le_bytes(
            bytes.get(offset..offset + 2)?.try_into().ok()?,
        ))
    }
    fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
        Some(u32::from_le_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        ))
    }

    let search_start = archive.len().saturating_sub(65_557);
    let eocd_rel = archive[search_start..]
        .windows(4)
        .rposition(|window| window == b"PK\x05\x06")
        .ok_or_else(|| "missing ZIP end-of-central-directory record".to_owned())?;
    let eocd = search_start + eocd_rel;
    let entries = usize::from(
        u16_at(archive, eocd + 10).ok_or_else(|| "truncated ZIP directory count".to_owned())?,
    );
    let mut cursor = usize::try_from(
        u32_at(archive, eocd + 16).ok_or_else(|| "truncated ZIP directory offset".to_owned())?,
    )
    .map_err(|_| "ZIP directory offset exceeds usize".to_owned())?;

    for _ in 0..entries {
        if archive.get(cursor..cursor + 4) != Some(b"PK\x01\x02") {
            return Err("invalid ZIP central-directory header".into());
        }
        let method = u16_at(archive, cursor + 10)
            .ok_or_else(|| "truncated ZIP compression method".to_owned())?;
        let compressed = usize::try_from(
            u32_at(archive, cursor + 20)
                .ok_or_else(|| "truncated ZIP compressed size".to_owned())?,
        )
        .map_err(|_| "ZIP compressed size exceeds usize".to_owned())?;
        let uncompressed = usize::try_from(
            u32_at(archive, cursor + 24)
                .ok_or_else(|| "truncated ZIP uncompressed size".to_owned())?,
        )
        .map_err(|_| "ZIP uncompressed size exceeds usize".to_owned())?;
        let name_len = usize::from(
            u16_at(archive, cursor + 28).ok_or_else(|| "truncated ZIP name size".to_owned())?,
        );
        let extra_len = usize::from(
            u16_at(archive, cursor + 30).ok_or_else(|| "truncated ZIP extra size".to_owned())?,
        );
        let comment_len = usize::from(
            u16_at(archive, cursor + 32).ok_or_else(|| "truncated ZIP comment size".to_owned())?,
        );
        let local = usize::try_from(
            u32_at(archive, cursor + 42)
                .ok_or_else(|| "truncated ZIP local-header offset".to_owned())?,
        )
        .map_err(|_| "ZIP local-header offset exceeds usize".to_owned())?;
        let name_start = cursor + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| "ZIP name size overflow".to_owned())?;
        let name = std::str::from_utf8(
            archive
                .get(name_start..name_end)
                .ok_or_else(|| "truncated ZIP member name".to_owned())?,
        )
        .map_err(|_| "ZIP member name is not UTF-8".to_owned())?;
        if name.ends_with(suffix) {
            if method != 0 || compressed != uncompressed {
                return Err(format!("ZIP member {name:?} is compressed"));
            }
            if archive.get(local..local + 4) != Some(b"PK\x03\x04") {
                return Err(format!("ZIP member {name:?} has an invalid local header"));
            }
            let local_name = usize::from(
                u16_at(archive, local + 26)
                    .ok_or_else(|| "truncated ZIP local name size".to_owned())?,
            );
            let local_extra = usize::from(
                u16_at(archive, local + 28)
                    .ok_or_else(|| "truncated ZIP local extra size".to_owned())?,
            );
            let data_start = local
                .checked_add(30)
                .and_then(|value| value.checked_add(local_name))
                .and_then(|value| value.checked_add(local_extra))
                .ok_or_else(|| "ZIP payload offset overflow".to_owned())?;
            let data_end = data_start
                .checked_add(uncompressed)
                .ok_or_else(|| "ZIP payload size overflow".to_owned())?;
            return archive
                .get(data_start..data_end)
                .ok_or_else(|| format!("ZIP member {name:?} payload is truncated"));
        }
        cursor = name_end
            .checked_add(extra_len)
            .and_then(|value| value.checked_add(comment_len))
            .ok_or_else(|| "ZIP directory entry size overflow".to_owned())?;
    }
    Err(format!("ZIP member ending in {suffix:?} was not found"))
}

fn pickle_mask_token_id(bytes: &[u8]) -> Option<u32> {
    let key = b"mask_token_id";
    let start = bytes.windows(key.len()).position(|window| window == key)? + key.len();
    let tail = bytes.get(start..start.saturating_add(24).min(bytes.len()))?;
    let opcode = tail.iter().position(|&byte| byte == b'J')?;
    let raw: [u8; 4] = tail.get(opcode + 1..opcode + 5)?.try_into().ok()?;
    u32::try_from(i32::from_le_bytes(raw)).ok()
}

fn vanilla_markov_greedy(
    base_logits: &Array,
    markov_w1: &Array,
    markov_w2: &Array,
    anchor_token: u32,
) -> Result<Array, Exception> {
    let shape = base_logits.shape();
    if shape.len() != 3 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 {
        return Err(Exception::custom(format!(
            "2DSD base logits must be nonempty [B, S, V], got {shape:?}"
        )));
    }
    let vocab = shape[2];
    if markov_w1.shape().len() != 2
        || markov_w2.shape().len() != 2
        || markov_w1.shape()[0] != vocab
        || markov_w2.shape() != markov_w1.shape()
    {
        return Err(Exception::custom("2DSD Markov weight shape mismatch"));
    }
    if anchor_token >= u32::try_from(vocab).unwrap_or(0) {
        return Err(Exception::custom(
            "2DSD anchor token is outside draft vocabulary",
        ));
    }
    let mut previous = Array::from_slice(
        &vec![anchor_token; usize::try_from(shape[0]).unwrap_or(0)],
        &[shape[0]],
    );
    let output = markov_w2.transpose_axes(&[1, 0])?;
    let mut tokens = Vec::with_capacity(usize::try_from(shape[1]).unwrap_or(0));
    for slot in 0..shape[1] {
        let embedding = markov_w1.take_axis(&previous, 0)?;
        let bias = embedding.matmul(&output)?;
        previous = mlx_rs::argmax_axis!(&base_logits.index((.., slot, ..)).add(&bias)?, -1)?;
        tokens.push(previous.expand_dims(1)?);
    }
    ops::concatenate_axis(&tokens.iter().collect::<Vec<_>>(), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored_zip(name: &str, payload: &[u8]) -> Vec<u8> {
        let name = name.as_bytes();
        let mut bytes = Vec::new();
        let put16 = |out: &mut Vec<u8>, value: u16| out.extend_from_slice(&value.to_le_bytes());
        let put32 = |out: &mut Vec<u8>, value: u32| out.extend_from_slice(&value.to_le_bytes());

        put32(&mut bytes, 0x0403_4b50);
        put16(&mut bytes, 20);
        put16(&mut bytes, 0x0008); // data descriptor follows
        put16(&mut bytes, 0); // stored
        put16(&mut bytes, 0);
        put16(&mut bytes, 0);
        put32(&mut bytes, 0);
        put32(&mut bytes, 0); // sizes intentionally absent in local header
        put32(&mut bytes, 0);
        put16(&mut bytes, name.len() as u16);
        put16(&mut bytes, 0);
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(payload);
        put32(&mut bytes, 0x0807_4b50);
        put32(&mut bytes, 0);
        put32(&mut bytes, payload.len() as u32);
        put32(&mut bytes, payload.len() as u32);

        let central = bytes.len() as u32;
        put32(&mut bytes, 0x0201_4b50);
        put16(&mut bytes, 20);
        put16(&mut bytes, 20);
        put16(&mut bytes, 0x0008);
        put16(&mut bytes, 0);
        put16(&mut bytes, 0);
        put16(&mut bytes, 0);
        put32(&mut bytes, 0);
        put32(&mut bytes, payload.len() as u32);
        put32(&mut bytes, payload.len() as u32);
        put16(&mut bytes, name.len() as u16);
        put16(&mut bytes, 0);
        put16(&mut bytes, 0);
        put16(&mut bytes, 0);
        put16(&mut bytes, 0);
        put32(&mut bytes, 0);
        put32(&mut bytes, 0); // local header offset
        bytes.extend_from_slice(name);

        let central_size = bytes.len() as u32 - central;
        put32(&mut bytes, 0x0605_4b50);
        put16(&mut bytes, 0);
        put16(&mut bytes, 0);
        put16(&mut bytes, 1);
        put16(&mut bytes, 1);
        put32(&mut bytes, central_size);
        put32(&mut bytes, central);
        put16(&mut bytes, 0);
        bytes
    }

    #[test]
    fn extracts_stored_torch_zip_entry_using_central_directory_sizes() {
        let archive = stored_zip("mask_embedding/data/0", &[1, 2, 3, 4]);
        assert_eq!(
            stored_zip_entry(&archive, "/data/0").unwrap(),
            &[1, 2, 3, 4]
        );
    }

    #[test]
    fn vanilla_markov_conditions_each_slot_on_the_previous_greedy_token() {
        // slot 0 base selects token 1; its Markov row then changes slot 1 to token 2.
        let base = mlx_rs::Array::from_slice(&[1.0_f32, 2.0, 0.0, 2.0, 1.0, 0.0], &[1, 2, 3]);
        let w1 = mlx_rs::Array::from_slice(&[0.0_f32, 2.0, 0.0], &[3, 1]);
        let w2 = mlx_rs::Array::from_slice(&[0.0_f32, 0.0, 2.0], &[3, 1]);
        let tokens = vanilla_markov_greedy(&base, &w1, &w2, 0).unwrap();
        tokens.eval().unwrap();
        assert_eq!(tokens.shape(), &[1, 2]);
        assert_eq!(tokens.try_as_slice::<u32>().unwrap(), &[1, 2]);
    }

    #[test]
    #[ignore = "requires the published 2DSD drafter artifact"]
    fn published_drafter_loads_and_proposes_three_tokens() {
        let path = std::env::var_os("HIGGS_2DSD_DRAFTER")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/tmp/higgs-2dsd-models/drafter".into());
        if !path.join("model.safetensors").is_file() {
            return;
        }
        let mut draft = load_inkling2_2dsd_drafter(&path).unwrap();
        let mut cache = draft.make_cache();
        let anchor = mlx_rs::Array::zeros::<half::bf16>(&[1, 1, draft.config.hidden_size]).unwrap();
        let taps = (0..draft.config.target_layer_ids.len())
            .map(|_| mlx_rs::Array::zeros::<half::bf16>(&[1, 1, draft.config.hidden_size]).unwrap())
            .collect::<Vec<_>>();
        let depth = draft.config.target_loops;
        let vocab = draft.config.vocab_size;
        let proposal = draft
            .propose(
                0,
                &anchor,
                3,
                Inkling2DsdContext { depth, taps: &taps },
                &mut cache,
                |hidden| {
                    mlx_rs::ops::zeros_dtype(&[hidden.dim(0), hidden.dim(1), vocab], hidden.dtype())
                },
            )
            .unwrap();
        crate::mlx_exec::eval([&proposal.tokens, &proposal.hidden]).unwrap();
        assert_eq!(proposal.tokens.shape(), &[1, 3]);
        assert_eq!(cache.position(), 1);
    }
}
