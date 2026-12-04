#![allow(
    clippy::items_after_statements,
    clippy::significant_drop_tightening,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::manual_let_else
)]

use std::borrow::Cow;
use std::ops::{Deref, DerefMut, Range};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use higgs_models::mlx_exec::{async_eval, eval};
use higgs_models::{
    AnyCache, AnyModel, LogprobArrays, SamplingParams, Speculation, apply_penalties,
    cache::{SteppingKeyValueCache, turboquant_activation_threshold},
    dflash::{DFlashCache, DFlashConfig, DFlashDrafter, accept_prefix},
    inkling2_2dsd::{Inkling2DsdDrafter, load_inkling2_2dsd_drafter},
    inkling2_2dsd_decode::Inkling2DsdDecode,
    sample,
    spec_prefill::{
        HardKeepSpan, PrefillPlanMetadata, PrefillScoreConfig, PrefillScoreMode, SurvivalPlan,
        adaptive_keep_ratio_from_importance, select_survivors_with_hard_keep,
    },
    turboquant::KvCacheConfig,
    vision::{ImageBatch, ImageInput, VisionCapabilities, VisionError, VisionModel},
};
use mlx_rs::{
    Array, Dtype, Stream,
    ops::indexing::{IndexOp, NewAxis},
    with_new_default_stream,
};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::{
    cache::{
        DEFAULT_MAX_DISK_BLOCKS, DEFAULT_MIN_TOKENS_TO_PERSIST, DiskPrefixCache,
        DiskPrefixCacheConfig, PagedKvCache,
        paired::{
            DflashTapFrontier, LivePair, LivePairDecodeLease, PairedCacheError, RetainedState,
            SessionDsparkPublication,
        },
    },
    chat_template::{ChatMessage, ChatPromptMode, ChatTemplateRenderer},
    decode::token_ledger::{LedgerError, RetentionAction, SpeculativeTicket, TokenLedger},
    engine::{
        GenerationOutput, RequestExecutionPath, StreamingOutput,
        invalidate_request_allocation_capture, record_request_execution,
        record_request_memory_high_water, record_request_radix_growth_bytes,
        record_request_retained_bytes,
    },
    error::EngineError,
    mlx_tuning::{
        MemoryPhase, MlxRuntimeTuning, RequestMemorySampler, metal_recommended_working_set_bytes,
    },
    model_loader,
    paged_prefix_cache::{
        DEFAULT_BLOCK_SIZE, PagedPairedLookupPlan, PairedPrepareTicket, PairedTouchToken,
    },
    scheduler::RoundRobinScheduler,
};

/// Default maximum number of cached prefixes.
const DEFAULT_PREFIX_CACHE_SIZE: usize = 8;
const DEFAULT_PAGED_KV_BLOCK_SIZE: usize = 64;
const HYBRID_CHECKPOINT_BLOCKS: usize = 1;
/// Shortest system preamble worth its own hybrid checkpoint (a GDN snapshot
/// costs ~65 MB on Clover; 512 tokens are ~1.3 s of prefill).
const PREAMBLE_CHECKPOINT_MIN_TOKENS: usize = 512;
pub const DEFAULT_PFLASH_KEEP_RATIO_MAX: f32 = 0.75;
pub const DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO: f32 = 0.60;
pub const DEFAULT_PFLASH_PLAN_CACHE: bool = true;
pub const DEFAULT_PFLASH_PLAN_CACHE_ENTRIES: usize = 64;
pub const DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD: usize = 128;
/// Default `<think>` budget (tokens) when a request omits `reasoning_budget`.
const DEFAULT_THINKING_BUDGET: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetainedKvStorage {
    Dense,
    TurboQuantWithinCap,
    TurboQuantOverCap,
}

fn retained_kv_storage(config: KvCacheConfig, total_tokens: usize) -> RetainedKvStorage {
    retained_kv_storage_at(config, total_tokens, turboquant_activation_threshold())
}

fn retained_kv_storage_at(
    config: KvCacheConfig,
    total_tokens: usize,
    activation_threshold: i32,
) -> RetainedKvStorage {
    let over_dense_cap = config.max_session_tokens > 0 && total_tokens > config.max_session_tokens;
    if over_dense_cap {
        RetainedKvStorage::TurboQuantOverCap
    } else if config.is_turboquant()
        && i32::try_from(total_tokens).is_ok_and(|tokens| tokens >= activation_threshold)
    {
        RetainedKvStorage::TurboQuantWithinCap
    } else {
        RetainedKvStorage::Dense
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct GenerationPromptSuffixes {
    no_thinking: Box<[u32]>,
    thinking: Box<[u32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillCompressionMode {
    Off,
    Auto,
    Always,
}

impl Default for PrefillCompressionMode {
    fn default() -> Self {
        Self::Off
    }
}

impl GenerationPromptSuffixes {
    #[must_use]
    fn for_request(&self, enable_thinking: bool) -> &[u32] {
        if enable_thinking {
            &self.thinking
        } else {
            &self.no_thinking
        }
    }
}

fn generation_prompt_suffix(
    template: &ChatTemplateRenderer,
    tokenizer: &Tokenizer,
    enable_thinking: bool,
) -> Option<Box<[u32]>> {
    let test_msg = [ChatMessage {
        reasoning_content: None,
        role: "user".to_owned(),
        content: "x".to_owned(),
        tool_calls: None,
    }];
    let with_gen = template
        .apply_with_thinking(&test_msg, None, true, enable_thinking)
        .ok()?;
    let without_gen = template
        .apply_with_thinking(&test_msg, None, false, enable_thinking)
        .ok()?;
    let toks_with = tokenizer.encode(with_gen.as_str(), false).ok()?;
    let toks_without = tokenizer.encode(without_gen.as_str(), false).ok()?;
    toks_with
        .get_ids()
        .strip_prefix(toks_without.get_ids())
        .map(Into::into)
}

fn exact_generation_body<'a>(prompt: &'a [u32], generation_suffix: &[u32]) -> Option<&'a [u32]> {
    if generation_suffix.is_empty() || generation_suffix.len() >= prompt.len() {
        return None;
    }
    prompt.strip_suffix(generation_suffix)
}

/// Snapshot boundary for a hybrid two-phase prefill store.
///
/// Floors to the prefix-cache block size so the stored entry is block-aligned
/// and its KV layers can be paged (a GDN snapshot is only valid at the exact
/// attention boundary it was computed at). A body shorter than one block has
/// no aligned boundary and is therefore NOT split: the two-phase body/suffix
/// split must reproduce a single-pass forward bit-for-bit, and the
/// non-block-aligned split does not (the recurrent GDN/SSM state diverges,
/// producing degenerate logits on short generation suffixes — observed as
/// `!`-repetition in thinking mode). Returning 0 keeps the single-pass prefill
/// and merely drops hybrid caching for bodies shorter than one block, where a
/// cached prefix is never reused anyway.
fn hybrid_checkpoint_boundary(body_len: usize) -> usize {
    let quantum = DEFAULT_BLOCK_SIZE.saturating_mul(HYBRID_CHECKPOINT_BLOCKS);
    body_len / quantum * quantum
}

fn pflash_cache_source_and_request_tail<'a>(
    prompt: &'a [u32],
    generation_suffix: &[u32],
) -> (&'a [u32], &'a [u32]) {
    let Some(body) = exact_generation_body(prompt, generation_suffix) else {
        return (prompt, &[]);
    };
    let tail = prompt.get(body.len()..).unwrap_or_default();
    (body, tail)
}

fn pflash_cache_source_and_request_tail_with_boundary<'a>(
    prompt: &'a [u32],
    generation_suffix: &[u32],
    body_token_count: Option<usize>,
) -> (&'a [u32], &'a [u32]) {
    if let Some(body_token_count) = body_token_count
        && body_token_count <= prompt.len()
    {
        let body = prompt.get(..body_token_count).unwrap_or_default();
        let tail = prompt.get(body_token_count..).unwrap_or_default();
        return (body, tail);
    }
    pflash_cache_source_and_request_tail(prompt, generation_suffix)
}

fn dflash_accepts_pflash_plan(
    compressed: Option<&SurvivalPlan>,
    sparse_taps_available: bool,
) -> bool {
    // Identity plans (and `None`) leave the survivor and source domains
    // identical, so the existing drafter radix path is unchanged.
    // A non-contiguous PFlash plan can only feed dSpark when sparse target
    // taps are captured at resident-row resolution — otherwise the drafter
    // has no context frontier matching the compressed survivor sequence.
    compressed.is_none_or(|plan| plan.is_contiguous_identity() || sparse_taps_available)
}

fn dflash_sparse_taps_available_for_pflash_plan(
    compressed: Option<&SurvivalPlan>,
    dflash_is_dspark: bool,
    model_supports_sparse_prefill: bool,
) -> bool {
    compressed.is_some_and(|plan| {
        !plan.is_contiguous_identity() && dflash_is_dspark && model_supports_sparse_prefill
    })
}

fn pflash_actual_keep_ratio(source_tokens: usize, kept_tokens: usize) -> f32 {
    if source_tokens == 0 {
        return 0.0;
    }
    kept_tokens as f32 / source_tokens as f32
}

fn pflash_auto_plan_worth_executing(
    source_tokens: usize,
    kept_tokens: usize,
    max_auto_prefill_ratio: f32,
) -> bool {
    pflash_actual_keep_ratio(source_tokens, kept_tokens) <= max_auto_prefill_ratio
}

const DEFAULT_PFLASH_FULL_SCORE_MAX_TOKENS: usize = 8192;

#[must_use]
pub fn resolve_pflash_full_score_max_tokens(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_PFLASH_FULL_SCORE_MAX_TOKENS)
}

fn pflash_full_score_max_tokens() -> usize {
    let raw = std::env::var("HIGGS_PREFLASH_FULL_SCORE_MAX_TOKENS").ok();
    resolve_pflash_full_score_max_tokens(raw.as_deref())
}

fn pflash_full_score_budget_exceeded(
    score_mode: PrefillScoreMode,
    source_tokens: usize,
    max_score_tokens: usize,
) -> bool {
    score_mode == PrefillScoreMode::Full && source_tokens > max_score_tokens
}

#[must_use]
pub fn resolve_pflash_min_free_memory_mb(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(2048)
}

/// Trace MLX allocator counters at a prefill stage (`RUST_LOG=higgs_mem=debug`).
/// Read-only: `peak_mb` is the process high-water mark, so this never disturbs
/// the request memory sampler's own peak window.
#[allow(unsafe_code)]
fn trace_mlx_memory(stage: &str, tokens: usize) {
    if !tracing::enabled!(target: "higgs_mem", tracing::Level::DEBUG) {
        return;
    }
    let (mut active, mut peak, mut cache) = (0usize, 0usize, 0usize);
    unsafe {
        mlx_sys::mlx_get_active_memory(&raw mut active);
        mlx_sys::mlx_get_peak_memory(&raw mut peak);
        mlx_sys::mlx_get_cache_memory(&raw mut cache);
    }
    let mb = |b: usize| b / (1024 * 1024);
    tracing::debug!(target: "higgs_mem", stage, tokens, active_mb = mb(active), peak_mb = mb(peak), cache_mb = mb(cache));
}

fn prefill_min_free_memory_mb() -> usize {
    let raw = std::env::var("HIGGS_PREFLASH_MIN_FREE_MB").ok();
    resolve_pflash_min_free_memory_mb(raw.as_deref())
}

#[must_use]
pub fn resolve_dflash_block_size_override(raw: Option<&str>) -> Option<i32> {
    raw.and_then(|value| value.parse::<i32>().ok())
        .filter(|value| *value >= 1)
}

#[must_use]
pub fn resolve_dspark_draft_cap_override(raw: Option<&str>) -> Option<i32> {
    raw.and_then(|value| value.parse::<i32>().ok())
        .filter(|value| *value >= 1)
}

#[must_use]
pub fn resolve_dflash_min_block_override(raw: Option<&str>) -> Option<i32> {
    raw.and_then(|value| value.parse::<i32>().ok())
        .filter(|value| *value >= 1)
}

fn resolve_optional_dflash_path(
    explicit: Option<&Path>,
    environment: Option<&str>,
    policy: higgs_models::progress::OptionalLoadPolicy,
) -> Option<std::path::PathBuf> {
    match policy {
        higgs_models::progress::OptionalLoadPolicy::Allow => explicit
            .map(Path::to_path_buf)
            .or_else(|| environment.map(std::path::PathBuf::from)),
        higgs_models::progress::OptionalLoadPolicy::Suppress => None,
    }
}

fn begin_optional_model_load(
    path: &Path,
    kind: higgs_models::progress::OptionalModelKind,
) -> Result<Option<crate::mlx_tuning::ModelLoadEstimate>, EngineError> {
    if higgs_models::progress::optional_load_policy()
        == higgs_models::progress::OptionalLoadPolicy::Suppress
    {
        return Ok(None);
    }
    let model_type = model_loader::ModelConfig::from_dir(path)
        .map(|config| config.model_type)
        .unwrap_or_else(|_| "unknown".to_owned());
    let estimate = crate::mlx_tuning::model_load_estimate(path, &model_type)
        .map_err(|error| EngineError::Generation(format!("optional model estimate: {error}")))?;
    higgs_models::progress::report_load_boundary(
        higgs_models::progress::LoadBoundary::BeforeOptionalModel {
            artifact_bytes: estimate.artifact_bytes,
            workspace_bytes: estimate.workspace_upper_bound_bytes,
            kind,
        },
    )?;
    if higgs_models::progress::optional_load_policy()
        == higgs_models::progress::OptionalLoadPolicy::Suppress
    {
        Ok(None)
    } else {
        Ok(Some(estimate))
    }
}

fn finish_optional_model_load(
    estimate: crate::mlx_tuning::ModelLoadEstimate,
    kind: higgs_models::progress::OptionalModelKind,
    disposition: higgs_models::progress::OptionalModelDisposition,
) -> Result<(), EngineError> {
    higgs_models::progress::report_load_boundary(
        higgs_models::progress::LoadBoundary::AfterOptionalModel {
            artifact_bytes: estimate.artifact_bytes,
            kind,
            disposition,
        },
    )?;
    Ok(())
}

fn optional_model_error_is_capacity(error: &EngineError) -> bool {
    matches!(
        error,
        EngineError::Model(higgs_models::error::ModelError::LoadCapacity(_))
    )
}

fn optional_model_error_is_suppressed(error: &EngineError) -> bool {
    matches!(
        error,
        EngineError::Model(higgs_models::error::ModelError::OptionalLoadSuppressed)
    )
}

fn discard_optional_model_load(
    estimate: crate::mlx_tuning::ModelLoadEstimate,
    kind: higgs_models::progress::OptionalModelKind,
) -> Result<(), EngineError> {
    finish_optional_model_load(
        estimate,
        kind,
        higgs_models::progress::OptionalModelDisposition::Discarded,
    )
}

fn retain_optional_model_load(
    estimate: crate::mlx_tuning::ModelLoadEstimate,
    kind: higgs_models::progress::OptionalModelKind,
) -> Result<higgs_models::progress::OptionalModelDisposition, EngineError> {
    match finish_optional_model_load(
        estimate,
        kind,
        higgs_models::progress::OptionalModelDisposition::Retained,
    ) {
        Ok(()) => Ok(higgs_models::progress::OptionalModelDisposition::Retained),
        Err(error) if optional_model_error_is_suppressed(&error) => {
            discard_optional_model_load(estimate, kind)?;
            Ok(higgs_models::progress::OptionalModelDisposition::Discarded)
        }
        Err(error) => Err(error),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PFlashPlanCacheConfig {
    version: u32,
    score_mode: PrefillScoreMode,
    exit_layer: usize,
    keep_floor_bits: u32,
    keep_ceiling_bits: u32,
    chunk: usize,
    avgpool: usize,
    lookahead: usize,
}

#[derive(Clone, Debug)]
struct PFlashPlanCacheEntry {
    source_tokens: Vec<u32>,
    plan: SurvivalPlan,
    config: PFlashPlanCacheConfig,
    last_used: u64,
}

#[derive(Clone, Debug)]
struct PFlashPlanCacheHit {
    source_len: usize,
    plan: SurvivalPlan,
}

#[derive(Clone, Debug)]
struct PFlashScoreOutcome {
    plan: SurvivalPlan,
    score_ms: f64,
    select_ms: f64,
    effective_keep_ratio: f32,
    score_budget_fallback: bool,
}

/// Request-local prompt policy for lossy PFlash compression.
///
/// Ranges are half-open token offsets in the full rendered prompt. They are
/// interpreted before the generation suffix is split off.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PFlashPromptPolicy {
    pub hard_keep_ranges: Vec<Range<usize>>,
    pub body_token_count: Option<usize>,
}

#[derive(Default)]
struct PFlashPlanCache {
    entries: Vec<PFlashPlanCacheEntry>,
    tick: u64,
}

impl PFlashPlanCache {
    fn find_longest_prefix(
        &mut self,
        tokens: &[u32],
        config: PFlashPlanCacheConfig,
    ) -> Option<PFlashPlanCacheHit> {
        self.tick = self.tick.wrapping_add(1);
        let mut best_index = None;
        let mut best_len = 0usize;
        for (index, entry) in self.entries.iter().enumerate() {
            let len = entry.source_tokens.len();
            if entry.config == config
                && len > best_len
                && len <= tokens.len()
                && tokens.starts_with(&entry.source_tokens)
                && entry.plan.source_token_count == len
            {
                best_index = Some(index);
                best_len = len;
            }
        }
        let index = best_index?;
        let entry = self.entries.get_mut(index)?;
        entry.last_used = self.tick;
        Some(PFlashPlanCacheHit {
            source_len: entry.source_tokens.len(),
            plan: entry.plan.clone(),
        })
    }

    fn store(
        &mut self,
        tokens: &[u32],
        plan: SurvivalPlan,
        config: PFlashPlanCacheConfig,
        max_entries: usize,
    ) {
        if tokens.is_empty() || plan.source_token_count != tokens.len() {
            return;
        }
        if plan.target_sparse_prefill_plan().is_err() {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.config == config && entry.source_tokens == tokens)
        {
            entry.plan = plan;
            entry.last_used = self.tick;
            return;
        }
        self.entries.retain(|entry| {
            !(entry.config == config
                && entry.source_tokens.len() < tokens.len()
                && tokens.starts_with(&entry.source_tokens))
        });
        self.entries.push(PFlashPlanCacheEntry {
            source_tokens: tokens.to_vec(),
            plan,
            config,
            last_used: self.tick,
        });
        while self.entries.len() > max_entries {
            let evict_index = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(index, _)| index)
                .unwrap_or(0);
            self.entries.remove(evict_index);
        }
    }
}

fn any_model_variant_name(model: &AnyModel) -> &'static str {
    match model {
        AnyModel::Transformer(_) => "Transformer",
        AnyModel::Qwen3Next(_) => "Qwen3Next",
        AnyModel::Qwen3Moe(_) => "Qwen3Moe",
        AnyModel::Gemma2(_) => "Gemma2",
        AnyModel::Gemma3(_) => "Gemma3",
        AnyModel::Gemma4(_) => "Gemma4",
        AnyModel::Phi3(_) => "Phi3",
        AnyModel::Starcoder2(_) => "Starcoder2",
        AnyModel::LlavaQwen2(_) => "LlavaQwen2",
        AnyModel::QwenVl(_) => "QwenVl",
        AnyModel::DeepSeekV2(_) => "DeepSeekV2",
        AnyModel::BonsaiQ1(_) => "BonsaiQ1",
        AnyModel::Lfm2Moe(_) => "Lfm2Moe",
        AnyModel::Lfm3(_) => "Lfm3",
        AnyModel::Qwen4(_) => "Qwen4",
        AnyModel::Inkling2(_) => "Inkling2",
    }
}

#[allow(unsafe_code)]
fn pflash_free_memory_mb() -> Result<usize, EngineError> {
    let mut active_memory: usize = 0;
    let mut memory_limit: usize = 0;
    unsafe {
        if mlx_sys::mlx_get_active_memory(&raw mut active_memory as *mut _) != 0 {
            return Err(EngineError::Generation(
                "failed to query MLX active memory for PFlash guard".to_owned(),
            ));
        }
        if mlx_sys::mlx_get_memory_limit(&raw mut memory_limit as *mut _) != 0 {
            return Err(EngineError::Generation(
                "failed to query MLX memory limit for PFlash guard".to_owned(),
            ));
        }
    }
    if memory_limit == 0 {
        return Ok(usize::MAX);
    }
    let free_bytes = memory_limit.saturating_sub(active_memory);
    Ok(free_bytes / (1024 * 1024))
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn inserted_byte_span(with_insert: &str, without_insert: &str) -> Option<Range<usize>> {
    if with_insert == without_insert {
        return None;
    }
    let with = with_insert.as_bytes();
    let without = without_insert.as_bytes();
    let mut prefix = 0usize;
    while prefix < with.len() && prefix < without.len() && with.get(prefix) == without.get(prefix) {
        prefix += 1;
    }
    prefix = floor_char_boundary(with_insert, prefix);

    let mut suffix = 0usize;
    while suffix < with.len().saturating_sub(prefix)
        && suffix < without.len().saturating_sub(prefix)
        && with.get(with.len() - 1 - suffix) == without.get(without.len() - 1 - suffix)
    {
        suffix += 1;
    }
    let end = ceil_char_boundary(with_insert, with_insert.len().saturating_sub(suffix));
    (prefix < end).then_some(prefix..end)
}

fn token_len_for_text(tokenizer: &Tokenizer, text: &str) -> Result<usize, EngineError> {
    tokenizer
        .encode(text, false)
        .map(|encoding| encoding.get_ids().len())
        .map_err(|e| EngineError::Tokenization(e.to_string()))
}

fn contains_real_user_query(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|message| {
        if message.role != "user" {
            return false;
        }
        let content = message.content.trim();
        !(content.starts_with("<tool_response>") && content.ends_with("</tool_response>"))
    })
}

fn pflash_current_user_start_token(
    renderer: &ChatTemplateRenderer,
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    tail_start_message: usize,
    tools: Option<&[serde_json::Value]>,
    enable_thinking: bool,
) -> Result<usize, EngineError> {
    if tail_start_message == 0 {
        return Ok(0);
    }

    let before_tail_messages = &messages[..tail_start_message];
    if contains_real_user_query(before_tail_messages) {
        let before_tail =
            renderer.apply_with_thinking(before_tail_messages, tools, false, enable_thinking)?;
        return token_len_for_text(tokenizer, &before_tail);
    }

    const SENTINEL: &str = "__HIGGS_PFLASH_CURRENT_USER_START__";
    let mut probe_messages = before_tail_messages.to_vec();
    probe_messages.push(ChatMessage {
        reasoning_content: None,
        role: "user".to_owned(),
        content: SENTINEL.to_owned(),
        tool_calls: None,
    });
    let rendered = renderer.apply_with_thinking(&probe_messages, tools, false, enable_thinking)?;
    let Some(marker_start) = rendered.rfind(SENTINEL) else {
        return Ok(0);
    };
    token_len_for_text(tokenizer, &rendered[..marker_start])
}

fn token_range_for_byte_span(
    tokenizer: &Tokenizer,
    prompt: &str,
    byte_span: Range<usize>,
) -> Result<Option<Range<usize>>, EngineError> {
    let start = floor_char_boundary(prompt, byte_span.start);
    let end = ceil_char_boundary(prompt, byte_span.end);
    if start >= end {
        return Ok(None);
    }
    let token_start = token_len_for_text(tokenizer, &prompt[..start])?;
    let token_end = token_len_for_text(tokenizer, &prompt[..end])?;
    Ok((token_start < token_end).then_some(token_start..token_end))
}

fn push_merged_token_range(
    ranges: &mut Vec<Range<usize>>,
    total_tokens: usize,
    range: Range<usize>,
) {
    let start = range.start.min(total_tokens);
    let end = range.end.min(total_tokens);
    if start >= end {
        return;
    }
    ranges.push(start..end);
    ranges.sort_by_key(|range| (range.start, range.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        if let Some(last) = merged.last_mut()
            && range.start < last.end
        {
            last.end = last.end.max(range.end);
            continue;
        }
        merged.push(range);
    }
    *ranges = merged;
}

fn clipped_hard_keep_spans(ranges: &[Range<usize>], start: usize, end: usize) -> Vec<HardKeepSpan> {
    ranges
        .iter()
        .filter_map(|range| {
            let lo = range.start.max(start);
            let hi = range.end.min(end);
            (lo < hi).then(|| HardKeepSpan::new(lo - start, hi - start))
        })
        .collect()
}

/// Acquire a `Mutex` lock, recovering from poison by reusing the inner data.
/// Used in this crate to keep session-management methods infallible while
/// still satisfying `clippy::unwrap_used`.
fn lock_or_recover<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// How many leading tokens a non-empty retained cache already covers, if
/// `prior_tokens` is a strict prefix of `full`. `None` means the
/// conversation diverged (client edited/retried/reordered) or didn't grow — the
/// caller must then fall back to a clean full prefill. The cache-poisoning guard.
fn continuation_prior_len(prior_tokens: &[u32], full: &[u32]) -> Option<usize> {
    let prior = prior_tokens.len();
    if prior == 0 || prior >= full.len() || full.get(..prior) != Some(prior_tokens) {
        None
    } else {
        Some(prior)
    }
}

fn retained_continuation_prior_len(
    prior_tokens: &[u32],
    full: &[u32],
    run_mode: SessionRunMode,
) -> Option<usize> {
    // Prefill-only can publish an already-retained boundary without evaluating
    // an empty suffix. A published zero-token cache is likewise a valid explicit
    // boundary, even though the generic strict-prefix guard rejects empties.
    if run_mode == SessionRunMode::PrefillOnly && prior_tokens == full {
        Some(prior_tokens.len())
    } else if prior_tokens.is_empty() && !full.is_empty() {
        Some(0)
    } else {
        continuation_prior_len(prior_tokens, full)
    }
}

fn canonical_prompt_extension<'a>(
    retained_tokens: &[u32],
    prompt_tokens: &'a [u32],
) -> Option<&'a [u32]> {
    prompt_tokens
        .starts_with(retained_tokens)
        .then_some(prompt_tokens)
}

fn common_prefix_token_len(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left, right)| left == right)
        .count()
}

#[derive(Debug, PartialEq, Eq)]
struct TokenDivergenceDiagnostic {
    retained_sha256: String,
    candidate_prefix_sha256: String,
    window_start: usize,
    window_end: usize,
    retained_window: Vec<u32>,
    candidate_window: Vec<u32>,
}

fn token_ids_sha256(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((tokens.len() as u64).to_le_bytes());
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    hasher
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

fn token_divergence_diagnostic(
    retained: &[u32],
    candidate: &[u32],
    divergence_token: usize,
    radius: usize,
) -> TokenDivergenceDiagnostic {
    let candidate_prefix_len = retained.len().min(candidate.len());
    let window_start = divergence_token.saturating_sub(radius);
    let window_end = divergence_token
        .saturating_add(radius)
        .min(retained.len().max(candidate.len()));
    TokenDivergenceDiagnostic {
        retained_sha256: token_ids_sha256(retained),
        candidate_prefix_sha256: token_ids_sha256(&candidate[..candidate_prefix_len]),
        window_start,
        window_end,
        retained_window: retained
            .get(window_start..window_end.min(retained.len()))
            .unwrap_or_default()
            .to_vec(),
        candidate_window: candidate
            .get(window_start..window_end.min(candidate.len()))
            .unwrap_or_default()
            .to_vec(),
    }
}

fn continuation_reject_reason(prior_tokens: &[u32], full: &[u32]) -> &'static str {
    if prior_tokens.is_empty() {
        "empty_retained"
    } else if prior_tokens.len() >= full.len() {
        "not_growing"
    } else {
        "token_mismatch"
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionPrefillStrategy {
    Continue {
        session_id: u64,
    },
    BootstrapExact {
        session_id: u64,
        reason: SessionBootstrapReason,
    },
    BootstrapPFlash {
        session_id: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionBootstrapReason {
    ColdPromptTooLarge {
        prompt_tokens: usize,
        max_prefill_tokens: usize,
    },
    LargeSuffix {
        suffix_tokens: usize,
        max_prefill_tokens: usize,
    },
    DivergedOrNotGrowing,
}

fn session_prefill_strategy(
    session_id: u64,
    retained_tokens: Option<&[u32]>,
    continuation_candidate: &[u32],
    max_prefill_tokens: usize,
    pflash_bootstrap_eligible: bool,
) -> SessionPrefillStrategy {
    let Some(retained_tokens) = retained_tokens else {
        if continuation_candidate.len() <= max_prefill_tokens {
            return SessionPrefillStrategy::Continue { session_id };
        }
        if pflash_bootstrap_eligible {
            return SessionPrefillStrategy::BootstrapPFlash { session_id };
        }
        return SessionPrefillStrategy::BootstrapExact {
            session_id,
            reason: SessionBootstrapReason::ColdPromptTooLarge {
                prompt_tokens: continuation_candidate.len(),
                max_prefill_tokens,
            },
        };
    };

    let prior = retained_tokens.len();
    if prior >= continuation_candidate.len()
        || continuation_candidate.get(..prior) != Some(retained_tokens)
    {
        return SessionPrefillStrategy::BootstrapExact {
            session_id,
            reason: SessionBootstrapReason::DivergedOrNotGrowing,
        };
    }

    let suffix_tokens = continuation_candidate.len() - prior;
    if suffix_tokens <= max_prefill_tokens {
        SessionPrefillStrategy::Continue { session_id }
    } else {
        SessionPrefillStrategy::BootstrapExact {
            session_id,
            reason: SessionBootstrapReason::LargeSuffix {
                suffix_tokens,
                max_prefill_tokens,
            },
        }
    }
}

fn session_prompt_trace_metrics(
    retained_tokens: Option<&[u32]>,
    prompt_tokens: &[u32],
    candidate_tokens: &[u32],
    tool_payload: SessionPromptTracePayloadStats,
    outcome: SessionPromptTraceOutcome,
) -> SessionPromptTraceMetrics {
    let Some(retained) = retained_tokens else {
        return SessionPromptTraceMetrics {
            prompt_tokens: prompt_tokens.len(),
            retained_tokens: 0,
            candidate_tokens: candidate_tokens.len(),
            suffix_tokens: candidate_tokens.len(),
            common_prefix_tokens: 0,
            divergence_token: None,
            boundary_splice: false,
            tool_result_messages: tool_payload.messages,
            tool_result_bytes: tool_payload.bytes,
            tool_result_largest_bytes: tool_payload.largest_bytes,
            outcome,
        };
    };

    let common_prefix_tokens = common_prefix_token_len(retained, candidate_tokens);
    let retained_prefix_of_candidate = !retained.is_empty()
        && retained.len() < candidate_tokens.len()
        && common_prefix_tokens == retained.len();
    let retained_prefix_of_prompt = !retained.is_empty()
        && retained.len() < prompt_tokens.len()
        && prompt_tokens.get(..retained.len()) == Some(retained);
    let divergence_token = if retained_prefix_of_candidate {
        None
    } else {
        Some(common_prefix_tokens)
    };
    let suffix_tokens = if retained_prefix_of_candidate {
        candidate_tokens.len().saturating_sub(retained.len())
    } else {
        candidate_tokens.len()
    };

    SessionPromptTraceMetrics {
        prompt_tokens: prompt_tokens.len(),
        retained_tokens: retained.len(),
        candidate_tokens: candidate_tokens.len(),
        suffix_tokens,
        common_prefix_tokens,
        divergence_token,
        boundary_splice: !retained_prefix_of_prompt && retained_prefix_of_candidate,
        tool_result_messages: tool_payload.messages,
        tool_result_bytes: tool_payload.bytes,
        tool_result_largest_bytes: tool_payload.largest_bytes,
        outcome,
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn common_prefix_bytes(left: &str, right: &str) -> usize {
    left.as_bytes()
        .iter()
        .zip(right.as_bytes())
        .take_while(|(l, r)| l == r)
        .count()
}

#[cfg_attr(not(test), allow(dead_code))]
fn preview_around(text: &str, byte_pos: usize) -> String {
    let start = char_boundary_at_or_before(text, byte_pos.saturating_sub(80));
    let end = char_boundary_at_or_after(text, byte_pos.saturating_add(80));
    text.get(start..end).unwrap_or_default().to_owned()
}

#[cfg_attr(not(test), allow(dead_code))]
fn char_boundary_at_or_before(text: &str, byte_pos: usize) -> usize {
    let pos = byte_pos.min(text.len());
    (0..=pos)
        .rev()
        .find(|idx| text.is_char_boundary(*idx))
        .unwrap_or(0)
}

#[cfg_attr(not(test), allow(dead_code))]
fn char_boundary_at_or_after(text: &str, byte_pos: usize) -> usize {
    let pos = byte_pos.min(text.len());
    (pos..=text.len())
        .find(|idx| text.is_char_boundary(*idx))
        .unwrap_or(text.len())
}

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

#[derive(Debug)]
struct RenderedMessageSegment<'a> {
    text_without_end: &'a str,
    end_start: Option<usize>,
    end_after: Option<usize>,
}

#[cfg_attr(not(test), allow(dead_code))]
fn message_boundary_delta<'a>(retained_text: &str, full_text: &'a str) -> Option<&'a str> {
    let retained_segments = rendered_message_segments(retained_text)?;
    let full_segments = rendered_message_segments(full_text)?;
    let covered = retained_segments.len();
    if covered == 0 || full_segments.len() < covered {
        return None;
    }

    for (retained, fresh) in retained_segments
        .iter()
        .zip(full_segments.iter())
        .take(covered)
    {
        if !segments_compatible(retained, fresh) {
            return None;
        }
    }

    let covered_segment = &full_segments[covered - 1];
    let end_start = covered_segment.end_start?;
    let end_after = covered_segment.end_after?;

    let trimmed = retained_text.trim_end_matches('\n');
    if trimmed.ends_with(IM_END) {
        full_text.get(end_after..)
    } else {
        full_text.get(end_start..)
    }
}

fn rendered_message_segments(text: &str) -> Option<Vec<RenderedMessageSegment<'_>>> {
    let mut segments = Vec::new();
    let mut pos = 0usize;

    while let Some(relative_start) = text.get(pos..)?.find(IM_START) {
        let start = pos + relative_start;
        // Allow leading content (e.g. BOS token) before the first segment,
        // but enforce whitespace-only separation between subsequent segments.
        if pos > 0 && !text.get(pos..start)?.trim().is_empty() {
            return None;
        }

        let body_start = start + IM_START.len();
        let next_start = text
            .get(body_start..)?
            .find(IM_START)
            .map(|relative| body_start + relative);
        let frame_end = next_start.unwrap_or(text.len());
        let frame = text.get(body_start..frame_end)?;
        let candidate_end = frame.rfind(IM_END).map(|relative| body_start + relative);
        let structural_end = candidate_end.filter(|candidate| {
            let end_after = candidate + IM_END.len();
            text.get(end_after..frame_end)
                .is_some_and(|tail| tail.trim().is_empty())
        });

        let Some(end_start) = structural_end else {
            // A later message start proves this frame was expected to close.
            // Without one, this is the normal partially-generated final
            // message and any literal end marker remains message content.
            if next_start.is_some() {
                return None;
            }
            let partial = text.get(start..)?;
            segments.push(RenderedMessageSegment {
                text_without_end: partial,
                end_start: None,
                end_after: None,
            });
            return Some(segments);
        };

        let end_after = end_start + IM_END.len();
        let body = text.get(body_start..end_start)?;
        if body.contains(IM_START) {
            return None;
        }

        segments.push(RenderedMessageSegment {
            text_without_end: text.get(start..end_start)?,
            end_start: Some(end_start),
            end_after: Some(end_after),
        });
        pos = end_after;
    }

    if !text.get(pos..)?.trim().is_empty() {
        return None;
    }
    Some(segments)
}

fn segments_compatible(
    retained: &RenderedMessageSegment<'_>,
    fresh: &RenderedMessageSegment<'_>,
) -> bool {
    let Some(role) = segment_role(retained.text_without_end) else {
        return false;
    };
    if segment_role(fresh.text_without_end) != Some(role) {
        return false;
    }
    if role == "assistant" {
        return true;
    }
    normalized_segment(retained.text_without_end) == normalized_segment(fresh.text_without_end)
}

fn segment_role(segment: &str) -> Option<&str> {
    segment
        .strip_prefix(IM_START)?
        .split_once('\n')
        .map(|(role, _)| role)
}

fn normalized_segment(segment: &str) -> String {
    let without_think = strip_think_blocks(segment);
    canonicalize_tool_calls(&without_think)
        .trim_end_matches('\n')
        .to_owned()
}

fn canonicalize_tool_calls(text: &str) -> String {
    let parsed = crate::tool_parser::parse_tool_calls(text, None);
    if parsed.tool_calls.is_empty() {
        return text.to_owned();
    }

    let mut out = parsed.text.trim_end_matches('\n').to_owned();
    for call in parsed.tool_calls {
        out.push_str("\n<tool_call:");
        out.push_str(&call.name);
        out.push(':');
        out.push_str(&canonical_json_value(&call.arguments));
        out.push('>');
    }
    out
}

fn canonical_json_value(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Array(values) => {
            let body = values
                .iter()
                .map(canonical_json_value)
                .collect::<Vec<_>>()
                .join(",");
            format!("[{body}]")
        }
        serde_json::Value::Object(map) => {
            let mut entries = map.iter().collect::<Vec<_>>();
            entries.sort_by(|(left, _), (right, _)| left.cmp(right));
            let body = entries
                .into_iter()
                .map(|(key, value)| {
                    let key = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_owned());
                    format!("{key}:{}", canonical_json_value(value))
                })
                .collect::<Vec<_>>()
                .join(",");
            format!("{{{body}}}")
        }
        _ => serde_json::to_string(value).unwrap_or_else(|_| "null".to_owned()),
    }
}

fn strip_think_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find(THINK_START) {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + THINK_START.len()..];
        let Some(end) = after_start.find(THINK_END) else {
            out.push_str(&rest[start..]);
            return out;
        };
        rest = &after_start[end + THINK_END.len()..];
        if let Some(after_blank) = rest.strip_prefix("\n\n") {
            rest = after_blank;
        }
    }

    out.push_str(rest);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeculationRoute {
    DFlash,
    MtpFamily,
    /// Clover `LowConfidence` block diffusion (opt-in only, never `Auto`).
    Diffusion,
    /// Clover self-speculation (opt-in only, never `Auto`).
    SelfSpec,
    Autoregressive,
}

/// Self-speculation is exact greedy (penalties apply per verify row);
/// sampling decodes autoregressively.
fn self_spec_greedy(params: &SamplingParams) -> bool {
    params.temperature <= f32::EPSILON
}

fn paired_dflash_exact_domain(params: &SamplingParams, thinking_enabled: bool) -> bool {
    !thinking_enabled
        && params.temperature <= f32::EPSILON
        && (params.top_p - 1.0).abs() <= f32::EPSILON
        && params.top_k.is_none()
        && params.min_p.is_none()
        && !params.has_penalties()
}

fn resolve_speculation_route(
    selector: Speculation,
    dflash_eligible: bool,
    mtp_family_eligible: bool,
    diffusion_eligible: bool,
) -> SpeculationRoute {
    match selector {
        Speculation::None => SpeculationRoute::Autoregressive,
        Speculation::Diffusion => {
            if diffusion_eligible {
                SpeculationRoute::Diffusion
            } else {
                SpeculationRoute::Autoregressive
            }
        }
        Speculation::SelfSpec => {
            if diffusion_eligible {
                SpeculationRoute::SelfSpec
            } else {
                SpeculationRoute::Autoregressive
            }
        }
        Speculation::Mtp => {
            if mtp_family_eligible {
                SpeculationRoute::MtpFamily
            } else {
                SpeculationRoute::Autoregressive
            }
        }
        Speculation::DFlash => {
            if dflash_eligible {
                SpeculationRoute::DFlash
            } else {
                SpeculationRoute::Autoregressive
            }
        }
        Speculation::Auto => {
            if dflash_eligible {
                SpeculationRoute::DFlash
            } else if mtp_family_eligible {
                SpeculationRoute::MtpFamily
            } else {
                SpeculationRoute::Autoregressive
            }
        }
    }
}

#[allow(clippy::float_cmp)]
fn stateless_mtp_family_eligible(
    params: &SamplingParams,
    constraint_active: bool,
    logprobs: bool,
) -> bool {
    !constraint_active && !logprobs && params.temperature == 0.0 && !params.has_penalties()
}

/// Native Inkling 2DSD preserves the target's greedy output only. It does not
/// yet own sampled-history, constraints, multimodal, logprob, or thinking
/// transitions, so requests outside this domain stay on ordinary AR decoding.
#[allow(clippy::float_cmp, clippy::fn_params_excessive_bools)]
fn stateless_inkling2_2dsd_eligible(
    params: &SamplingParams,
    thinking_enabled: bool,
    constraint_active: bool,
    has_images: bool,
    logprobs: bool,
    pflash_active: bool,
) -> bool {
    !thinking_enabled
        && !constraint_active
        && !has_images
        && !logprobs
        && !pflash_active
        && params.temperature == 0.0
        && (params.top_p - 1.0).abs() <= f32::EPSILON
        && params.top_k.is_none()
        && params.min_p.is_none()
        && !params.has_penalties()
        && params.speculation.allows_dflash()
}

fn session_ledger_error(error: LedgerError) -> EngineError {
    EngineError::Generation(format!("session token ledger: {error}"))
}

fn session_pair_error(error: PairedCacheError) -> EngineError {
    EngineError::Generation(format!("session live dSpark pair: {error}"))
}

fn radix_pair_error(error: PairedCacheError) -> EngineError {
    EngineError::Generation(format!("radix live dSpark pair: {error}"))
}

fn send_session_stream_output(
    sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
    output: StreamingOutput,
) -> Result<(), EngineError> {
    sender
        .blocking_send(output)
        .map_err(|_| EngineError::Cancelled)
}

#[derive(Debug, Clone, Copy)]
struct RetentionLimits {
    max_sessions: usize,
    max_session_tokens: usize,
    max_bytes: usize,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct RetentionMutation {
    evicted: usize,
    expired_leases: usize,
    broken_leases: usize,
    oversized: bool,
}

#[derive(Debug, Eq, PartialEq)]
pub struct RetainedReservationClaim {
    session_id: u64,
    owner: u64,
}

impl RetainedReservationClaim {
    #[must_use]
    pub const fn owner_id(&self) -> u64 {
        self.owner
    }
}

#[derive(Debug)]
struct RetainedReservation {
    owner: u64,
    reserved_bytes: usize,
    published: bool,
}

#[derive(Debug, Default)]
struct RetainedReservations {
    owners: std::collections::HashMap<u64, RetainedReservation>,
    next_owner: u64,
}

impl RetainedReservations {
    fn claim_replacing(
        &mut self,
        session_id: u64,
        retired_session_ids: &[u64],
        reserved_bytes: usize,
    ) -> Option<RetainedReservationClaim> {
        for retired in retired_session_ids {
            if *retired != session_id {
                self.owners.remove(retired);
            }
        }
        if !self.owners.is_empty() {
            return None;
        }
        self.next_owner = self.next_owner.checked_add(1)?;
        self.owners.insert(
            session_id,
            RetainedReservation {
                owner: self.next_owner,
                reserved_bytes,
                published: false,
            },
        );
        Some(RetainedReservationClaim {
            session_id,
            owner: self.next_owner,
        })
    }

    fn release(&mut self, claim: RetainedReservationClaim) -> bool {
        if self.owners.get(&claim.session_id).map(|entry| entry.owner) != Some(claim.owner) {
            return false;
        }
        self.owners.remove(&claim.session_id);
        true
    }

    fn remove_session(&mut self, session_id: u64) -> bool {
        self.owners.remove(&session_id).is_some()
    }

    fn is_reserved(&self, session_id: u64) -> bool {
        self.owners.contains_key(&session_id)
    }

    fn reserved_ids(&self) -> std::collections::HashSet<u64> {
        self.owners.keys().copied().collect()
    }

    fn mark_published(&mut self, session_id: u64) {
        if let Some(entry) = self.owners.get_mut(&session_id) {
            entry.published = true;
        }
    }

    fn floor_bytes(&self) -> usize {
        self.owners
            .values()
            .fold(0usize, |sum, entry| sum.saturating_add(entry.reserved_bytes))
    }

    fn retain_sessions(&mut self, keep: &std::collections::HashSet<u64>) {
        self.owners
            .retain(|session_id, entry| !entry.published || keep.contains(session_id));
    }
}

fn validate_retained_allocation_floor(requested: usize, floor: usize) -> Result<(), usize> {
    if requested < floor {
        Err(floor)
    } else {
        Ok(())
    }
}

fn retained_capacity_floor_bytes(promised_bytes: usize, protected_actual_bytes: usize) -> usize {
    promised_bytes.max(protected_actual_bytes)
}

fn swap_retained_capacity_above_floor(
    capacity_retained_bytes: &AtomicUsize,
    requested: usize,
    promised_bytes: usize,
    protected_actual_bytes: usize,
) -> Result<usize, usize> {
    let floor = retained_capacity_floor_bytes(promised_bytes, protected_actual_bytes);
    validate_retained_allocation_floor(requested, floor)?;
    Ok(capacity_retained_bytes.swap(requested, Ordering::AcqRel))
}

fn apply_retained_capacity_limit_atomic(
    reservations: &std::sync::Mutex<RetainedReservations>,
    retained: &std::sync::Mutex<std::collections::HashMap<u64, RetainedKv>>,
    capacity_retained_bytes: &AtomicUsize,
    retained_bytes: usize,
    policy: CachePressurePolicy,
) -> Result<RetentionMutation, usize> {
    let reservations = lock_or_recover(reservations);
    let mut retained = lock_or_recover(retained);
    let reserved_ids = reservations.reserved_ids();
    let protected_actual_bytes = reserved_ids.iter().fold(0usize, |sum, session_id| {
        sum.saturating_add(
            retained
                .get(session_id)
                .map_or(0, |entry| entry.state.estimated_bytes()),
        )
    });
    let previous = swap_retained_capacity_above_floor(
        capacity_retained_bytes,
        retained_bytes,
        reservations.floor_bytes(),
        protected_actual_bytes,
    )?;
    if retained_bytes >= previous {
        return Ok(RetentionMutation::default());
    }
    Ok(enforce_retained_byte_limit(
        &mut retained,
        &reserved_ids,
        retained_bytes,
        policy,
    ))
}

/// Registry pressure intent for cache enforcement. Admission reclamation may
/// only evict unleased entries; ordinary policy reductions honor their hard
/// allocation and therefore revoke the minimum remaining leases when needed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CachePressurePolicy {
    Admission,
    Normal,
    Critical,
}

fn enforce_retained_byte_limit(
    map: &mut std::collections::HashMap<u64, RetainedKv>,
    reserved: &std::collections::HashSet<u64>,
    max_bytes: usize,
    policy: CachePressurePolicy,
) -> RetentionMutation {
    let now = std::time::Instant::now();
    let mut result = RetentionMutation::default();
    for entry in map.values_mut() {
        if entry.lease_expires_at.is_some_and(|expiry| expiry <= now) {
            entry.lease_expires_at = None;
            result.expired_leases = result.expired_leases.saturating_add(1);
        }
    }
    let mut total = map.values().fold(0usize, |sum, entry| {
        sum.saturating_add(entry.state.estimated_bytes())
    });
    while total > max_bytes {
        let Some(id) = map
            .iter()
            .filter(|(id, entry)| !reserved.contains(id) && entry.lease_expires_at.is_none())
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(&id, _)| id)
        else {
            break;
        };
        if let Some(entry) = map.remove(&id) {
            total = total.saturating_sub(entry.state.estimated_bytes());
            result.evicted = result.evicted.saturating_add(1);
        }
    }
    while total > max_bytes && policy != CachePressurePolicy::Admission {
        let Some(id) = map
            .iter()
            .filter(|(id, _)| !reserved.contains(id))
            .filter_map(|(&id, entry)| entry.lease_expires_at.map(|expiry| (id, expiry)))
            .min_by_key(|(_, expiry)| *expiry)
            .map(|(id, _)| id)
        else {
            break;
        };
        if let Some(entry) = map.remove(&id) {
            total = total.saturating_sub(entry.state.estimated_bytes());
            result.evicted = result.evicted.saturating_add(1);
            result.broken_leases = result.broken_leases.saturating_add(1);
        }
    }
    result
}

fn stash_into_bounded_with_reservations(
    map: &mut std::collections::HashMap<u64, RetainedKv>,
    reserved: &std::collections::HashSet<u64>,
    session_id: u64,
    state: RetainedState,
    limits: RetentionLimits,
    source: RetainedPromptSource,
) -> RetentionMutation {
    if !reserved.is_empty() && !reserved.contains(&session_id) {
        return RetentionMutation::default();
    }
    let now = std::time::Instant::now();
    let mut result = RetentionMutation::default();
    for entry in map.values_mut() {
        if entry.lease_expires_at.is_some_and(|expiry| expiry <= now) {
            entry.lease_expires_at = None;
            result.expired_leases = result.expired_leases.saturating_add(1);
        }
    }

    let state_bytes = state.estimated_bytes();
    if (limits.max_session_tokens > 0 && state.tokens().len() > limits.max_session_tokens)
        || state_bytes > limits.max_bytes
    {
        // Too large to retain — also forget any prior smaller cache for this id
        // so it can't linger past the cap. Not counted as an eviction.
        if !reserved.contains(&session_id)
            && map
                .remove(&session_id)
                .is_some_and(|prior| prior.lease_expires_at.is_some_and(|expiry| expiry > now))
        {
            result.broken_leases = result.broken_leases.saturating_add(1);
        }
        result.oversized = true;
        return result;
    }
    let lease_expires_at = map
        .get(&session_id)
        .and_then(|prior| prior.lease_expires_at)
        .filter(|expiry| *expiry > now);
    map.insert(
        session_id,
        RetainedKv {
            state,
            last_used: now,
            lease_expires_at,
            source,
        },
    );
    let cap = limits.max_sessions.max(1);
    let total_bytes = |entries: &std::collections::HashMap<u64, RetainedKv>| {
        entries.values().fold(0usize, |total, entry| {
            total.saturating_add(entry.state.estimated_bytes())
        })
    };
    while map.len() > cap || total_bytes(map) > limits.max_bytes {
        let unleased_oldest = map
            .iter()
            .filter(|(id, kept)| !reserved.contains(id) && kept.lease_expires_at.is_none())
            .min_by_key(|(_, kept)| kept.last_used)
            .map(|(&id, _)| id);
        match unleased_oldest {
            Some(id) => {
                if map
                    .remove(&id)
                    .is_some_and(|entry| entry.lease_expires_at.is_some())
                {
                    result.broken_leases = result.broken_leases.saturating_add(1);
                }
                result.evicted = result.evicted.saturating_add(1);
            }
            None => break,
        }
    }
    result
}

#[cfg(test)]
fn stash_into_bounded_with_source(
    map: &mut std::collections::HashMap<u64, RetainedKv>,
    session_id: u64,
    state: RetainedState,
    limits: RetentionLimits,
    source: RetainedPromptSource,
) -> RetentionMutation {
    stash_into_bounded_with_reservations(
        map,
        &std::collections::HashSet::new(),
        session_id,
        state,
        limits,
        source,
    )
}

#[cfg(test)]
fn stash_into_bounded(
    map: &mut std::collections::HashMap<u64, RetainedKv>,
    session_id: u64,
    state: RetainedState,
    limits: RetentionLimits,
) -> RetentionMutation {
    stash_into_bounded_with_source(
        map,
        session_id,
        state,
        limits,
        RetainedPromptSource::GeneratedAssistantReplay,
    )
}

#[cfg(test)]
fn stash_into(
    map: &mut std::collections::HashMap<u64, RetainedKv>,
    session_id: u64,
    state: RetainedState,
    max_sessions: usize,
    max_session_tokens: usize,
) -> usize {
    stash_into_bounded(
        map,
        session_id,
        state,
        RetentionLimits {
            max_sessions,
            max_session_tokens,
            max_bytes: usize::MAX,
        },
    )
    .evicted
}

fn retention_token_cap(
    config: KvCacheConfig,
    target_only_cap_exempt: bool,
    state: &RetainedState,
) -> usize {
    if target_only_cap_exempt && state.allows_target_only_cap_exemption() {
        0
    } else {
        config.max_session_tokens
    }
}

const fn successor_fits_retention_token_cap(
    prompt_tokens: usize,
    output_reserve_tokens: u32,
    max_session_tokens: usize,
) -> bool {
    max_session_tokens == 0
        || prompt_tokens.saturating_add(output_reserve_tokens as usize) <= max_session_tokens
}

#[cfg(test)]
mod successor_cap_tests {
    use super::successor_fits_retention_token_cap;

    #[test]
    fn legacy_cap_reserves_the_full_requested_output() {
        assert!(successor_fits_retention_token_cap(28_672, 4_096, 32_768));
        assert!(!successor_fits_retention_token_cap(28_673, 4_096, 32_768));
    }
}

const fn continued_dspark_cold_retry_allowed(
    continued: bool,
    retried_cold: bool,
    stream_output_emitted: bool,
) -> bool {
    continued && !retried_cold && !stream_output_emitted
}

/// Drop retained caches idle longer than `ttl`; returns how many were removed.
/// Pure map logic, unit-testable without a model.
#[cfg_attr(not(test), allow(dead_code))]
fn evict_idle_from(
    map: &mut std::collections::HashMap<u64, RetainedKv>,
    ttl: std::time::Duration,
) -> usize {
    evict_idle_except_from(map, ttl, &std::collections::HashSet::new()).evicted
}

fn evict_idle_except_from(
    map: &mut std::collections::HashMap<u64, RetainedKv>,
    ttl: std::time::Duration,
    active: &std::collections::HashSet<u64>,
) -> RetentionMutation {
    let now = std::time::Instant::now();
    let mut result = RetentionMutation::default();
    map.retain(|session_id, kept| {
        if kept.lease_expires_at.is_some_and(|expiry| expiry <= now) {
            kept.lease_expires_at = None;
            result.expired_leases = result.expired_leases.saturating_add(1);
        }
        let keep = active.contains(session_id)
            || kept.lease_expires_at.is_some()
            || kept.last_used.elapsed() < ttl;
        if !keep {
            result.evicted = result.evicted.saturating_add(1);
        }
        keep
    });
    result
}

fn parse_enabled_flag(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "true" | "on" | "yes") => Some(true),
        Some("0" | "false" | "off" | "no") => Some(false),
        _ => None,
    }
}

fn experimental_paged_kv_enabled() -> bool {
    parse_enabled_flag(std::env::var("HIGGS_EXPERIMENTAL_PAGED_KV").ok().as_deref())
        .unwrap_or(false)
}

fn prefix_cache_enabled() -> bool {
    parse_enabled_flag(std::env::var("HIGGS_PREFIX_CACHE").ok().as_deref()).unwrap_or(true)
}

fn cache_policy_allows_prefix_cache(allow_prefix_cache: bool) -> bool {
    allow_prefix_cache && prefix_cache_enabled()
}

fn prompt_lookup_enabled() -> bool {
    parse_enabled_flag(std::env::var("HIGGS_PROMPT_LOOKUP").ok().as_deref()).unwrap_or(false)
}

fn unchecked_prompt_lookup_enabled() -> bool {
    parse_enabled_flag(
        std::env::var("HIGGS_PROMPT_LOOKUP_UNCHECKED")
            .ok()
            .as_deref(),
    )
    .unwrap_or(false)
}

fn mtp_adaptive_draft_enabled() -> bool {
    parse_enabled_flag(std::env::var("HIGGS_MTP_ADAPTIVE_DRAFT").ok().as_deref()).unwrap_or(false)
}

fn mtp_prompt_lookup_enabled() -> bool {
    parse_enabled_flag(std::env::var("HIGGS_MTP_PROMPT_LOOKUP").ok().as_deref()).unwrap_or(false)
}

fn adaptive_draft_depth_for_cap(configured_max: usize) -> crate::mtp::AdaptiveDraftDepth {
    crate::mtp::AdaptiveDraftDepth::new(configured_max, configured_max)
}

fn mtp_prefill_priming_enabled() -> bool {
    parse_enabled_flag(std::env::var("HIGGS_MTP_PRIME_PREFILL").ok().as_deref()).unwrap_or(true)
}

/// DFlash confidence-truncation threshold (`HIGGS_DFLASH_CONF_TRUNC`, a
/// drafter top-1 probability in (0,1]); `None` disables truncation.
///
/// Training-free port of DSpark's confidence scheduler: verify only the
/// prefix of the draft block the drafter itself is confident about, skip the
/// doomed tail. Extra profitable on MoE targets, where verify cost scales
/// with verified positions (unique experts activated), unlike dense targets.
/// Default 0.5 (measured on Qwen3.6-35B-A3B: code 56->70 tok/s now beating
/// MTP, deterministic 87->92, prose unchanged and still MTP-floored, all
/// byte-exact gates green). Set to `0` to disable.
fn dflash_conf_trunc_threshold() -> Option<f32> {
    static THRESHOLD: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *THRESHOLD.get_or_init(|| match std::env::var("HIGGS_DFLASH_CONF_TRUNC") {
        Err(_) => Some(0.5),
        Ok(raw) => raw
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|t| *t > 0.0 && *t <= 1.0),
    })
}

fn validate_dspark_target(model: &AnyModel, config: &DFlashConfig) -> Result<(), EngineError> {
    if !config.is_dspark() {
        return Ok(());
    }
    let AnyModel::Qwen3Next(target) = model else {
        return Err(EngineError::Generation(
            "Prism dSpark requires a Qwen3.5/Qwen3Next target".to_owned(),
        ));
    };
    if target.args.hidden_size != config.hidden_size {
        return Err(EngineError::Generation(format!(
            "dSpark/target hidden-size mismatch: draft={} target={}",
            config.hidden_size, target.args.hidden_size
        )));
    }
    if target.args.vocab_size != config.vocab_size {
        return Err(EngineError::Generation(format!(
            "dSpark/target vocabulary mismatch: draft={} target={}",
            config.vocab_size, target.args.vocab_size
        )));
    }
    let target_layers = usize::try_from(target.args.num_hidden_layers)
        .map_err(|_| EngineError::Generation("negative target layer count".to_owned()))?;
    let taps = config.target_layer_ids();
    if taps.is_empty()
        || taps.iter().any(|&layer| layer >= target_layers)
        || !taps
            .windows(2)
            .all(|pair| matches!(pair, [left, right] if left < right))
    {
        return Err(EngineError::Generation(format!(
            "invalid dSpark target taps {taps:?} for {target_layers} target layers"
        )));
    }
    Ok(())
}

/// Device-resident draft tokens plus an optional already-materialized host copy.
struct DflashProposal {
    tokens: Array,
    host_tokens: Option<Vec<u32>>,
}

impl DflashProposal {
    fn host_tokens(&self) -> Result<Vec<u32>, EngineError> {
        self.host_tokens.clone().map_or_else(
            || {
                Ok(self
                    .tokens
                    .reshape(&[-1])
                    .map_err(EngineError::Mlx)?
                    .as_slice::<u32>()
                    .to_vec())
            },
            Ok,
        )
    }
}

fn dflash_verify_input(anchor: i32, proposal: &DflashProposal) -> Result<Array, EngineError> {
    let draft_count = *proposal
        .tokens
        .shape()
        .get(1)
        .ok_or_else(|| EngineError::Generation("draft proposal missing T axis".to_owned()))?;
    if draft_count <= 0 {
        return Err(EngineError::Generation(
            "draft proposal must contain at least one token".to_owned(),
        ));
    }
    let anchor_array = Array::from_slice(&[anchor], &[1, 1]);
    let draft_i32 = proposal
        .tokens
        .as_dtype(mlx_rs::Dtype::Int32)
        .map_err(EngineError::Mlx)?;
    mlx_rs::ops::concatenate_axis(&[&anchor_array, &draft_i32], 1).map_err(EngineError::Mlx)
}

fn dflash_canonical_target_is_terminal(
    position: usize,
    target: u32,
    draft_tokens: &[u32],
    eos_token_ids: &[u32],
    textual_stop: bool,
    think_close_token: Option<u32>,
) -> bool {
    draft_tokens
        .get(position)
        .is_none_or(|draft| *draft != target)
        || eos_token_ids.contains(&target)
        || textual_stop
        || think_close_token == Some(target)
}

fn dflash_new_stop_prefix_len<E, F>(
    existing: &[u32],
    candidates: &[u32],
    stop_sequences: &[String],
    mut decode: F,
) -> Result<Option<usize>, E>
where
    F: FnMut(&[u32]) -> Result<String, E>,
{
    if stop_sequences.is_empty() {
        return Ok(None);
    }
    let mut prefix = Vec::with_capacity(existing.len() + candidates.len());
    prefix.extend_from_slice(existing);
    let mut previous_text = decode(&prefix)?;
    for (index, &candidate) in candidates.iter().enumerate() {
        prefix.push(candidate);
        let text = decode(&prefix)?;
        let mut common_prefix = previous_text
            .as_bytes()
            .iter()
            .zip(text.as_bytes())
            .take_while(|(left, right)| left == right)
            .count();
        while common_prefix > 0 && !text.is_char_boundary(common_prefix) {
            common_prefix -= 1;
        }
        let new_len = text.len().saturating_sub(common_prefix);
        if new_len > 0 && find_stop_in_tail(&text, new_len, stop_sequences).is_some() {
            return Ok(Some(index + 1));
        }
        previous_text = text;
    }
    Ok(None)
}

fn dflash_resolve_target_then_draft<T, D, FT, FD>(
    resolve_target: FT,
    resolve_draft: FD,
) -> Result<(T, D), EngineError>
where
    FT: FnOnce() -> Result<T, EngineError>,
    FD: FnOnce() -> Result<D, EngineError>,
{
    // This ordering is a performance invariant: target resolution is the
    // round's synchronization barrier, while the proposal remains on-device.
    let target = resolve_target()?;
    let draft = resolve_draft()?;
    Ok((target, draft))
}

/// Narrow only dSpark's sequential proposal/verify prefix at a hard output
/// boundary. The diffusion trunk retains its fixed trained block size.
fn dflash_tail_draft_cap(configured: i32, remaining: usize, is_dspark: bool) -> i32 {
    if !is_dspark {
        return configured;
    }
    let useful = remaining.saturating_sub(1).max(1);
    let useful = i32::try_from(useful).unwrap_or(i32::MAX);
    configured.min(useful)
}

/// Turn a DFlash/dSpark trunk output into draft tokens.
///
/// Modal DFlash uses the target output head on positions `1..` and retains the
/// existing training-free confidence truncation. Prism dSpark instead owns a
/// Q4 output head and sequential Markov resampler. dSpark tokens stay lazy and
/// device-resident so target verification is the round's only host barrier.
fn dflash_propose_tokens(
    model: &AnyModel,
    drafter: &DFlashDrafter,
    draft_hidden: &Array,
    anchor: i32,
    draft_cap: i32,
    dspark_target_head: bool,
) -> Result<DflashProposal, EngineError> {
    let dspark_hidden = if drafter.config.is_dspark() {
        draft_hidden.index((.., ..draft_cap, ..))
    } else {
        draft_hidden.clone()
    };
    if drafter.config.is_dflash2() {
        // DFlash2 walks the candidate selector over positions 1.. (the masked
        // slots) starting from `anchor`. `forward_all_logits_from_hidden`
        // applies the target's (bound) output head to the draft trunk.
        let sliced = draft_hidden.index((.., 1.., ..));
        let logits = model
            .forward_all_logits_from_hidden(&sliced)
            .map_err(EngineError::Mlx)?;
        let tokens = drafter
            .propose_dflash2_tokens(&sliced, &logits, anchor)
            .map_err(EngineError::Mlx)?
            .ok_or_else(|| {
                EngineError::Generation("DFlash2 candidate selector missing".to_owned())
            })?;
        return Ok(DflashProposal {
            tokens,
            host_tokens: None,
        });
    }
    let target_logits = if drafter.config.is_dspark() && dspark_target_head {
        Some(
            model
                .forward_all_logits_from_hidden(&dspark_hidden)
                .map_err(EngineError::Mlx)?,
        )
    } else {
        None
    };
    if let Some(tokens) = drafter
        .propose_dspark_tokens(&dspark_hidden, anchor, target_logits.as_ref())
        .map_err(EngineError::Mlx)?
    {
        return Ok(DflashProposal {
            tokens,
            host_tokens: None,
        });
    }

    let draft_hidden_sliced = draft_hidden.index((.., 1.., ..));
    let draft_logits = model
        .forward_all_logits_from_hidden(&draft_hidden_sliced)
        .map_err(EngineError::Mlx)?;
    let draft_token_arr = mlx_rs::argmax_axis!(&draft_logits, -1).map_err(EngineError::Mlx)?;
    let conf_logp = if dflash_conf_trunc_threshold().is_some() {
        let max_l = mlx_rs::ops::max_axis(&draft_logits, -1, None).map_err(EngineError::Mlx)?;
        let lse = mlx_rs::ops::logsumexp_axis(&draft_logits, -1, None).map_err(EngineError::Mlx)?;
        Some(
            max_l
                .subtract(&lse)
                .map_err(EngineError::Mlx)?
                .as_dtype(mlx_rs::Dtype::Float32)
                .map_err(EngineError::Mlx)?,
        )
    } else {
        None
    };
    match conf_logp.as_ref() {
        Some(logp) => eval([&draft_token_arr, logp]).map_err(EngineError::Mlx)?,
        None => eval([&draft_token_arr]).map_err(EngineError::Mlx)?,
    }
    let mut draft = draft_token_arr
        .reshape(&[-1])
        .map_err(EngineError::Mlx)?
        .as_slice::<u32>()
        .to_vec();
    if let (Some(threshold), Some(logp)) = (dflash_conf_trunc_threshold(), conf_logp.as_ref()) {
        let logp_flat = logp.reshape(&[-1]).map_err(EngineError::Mlx)?;
        let logp_values = logp_flat.as_slice::<f32>();
        let log_threshold = threshold.ln();
        let keep = logp_values
            .iter()
            .take(draft.len())
            .take_while(|&&value| value >= log_threshold)
            .count()
            .max(1);
        draft.truncate(keep);
    }
    let draft_len = i32::try_from(draft.len())
        .map_err(|_| EngineError::Generation("draft length overflow i32".to_owned()))?;
    Ok(DflashProposal {
        tokens: Array::from_slice(&draft, &[1, draft_len]),
        host_tokens: Some(draft),
    })
}

/// Whether MTP speculative decode may run for this request.
///
/// MTP requires a model with MTP heads, greedy decoding (temperature == 0),
/// no constraints, and no logprobs. Requests carrying images must never take
/// the MTP path: draft logits at image positions are meaningless, so image
/// requests always fall back to the plain decode path.
#[allow(clippy::float_cmp, clippy::fn_params_excessive_bools)]
fn mtp_allowed(
    enable_mtp: bool,
    has_mtp: bool,
    has_images: bool,
    constrained: bool,
    logprobs: bool,
    temperature: f32,
) -> bool {
    enable_mtp && has_mtp && !has_images && !constrained && !logprobs && temperature == 0.0
}

fn parse_env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn prompt_lookup_config() -> crate::mtp::PromptLookupConfig {
    let defaults = crate::mtp::PromptLookupConfig::default();
    crate::mtp::PromptLookupConfig {
        max_drafts: parse_env_usize("HIGGS_PROMPT_LOOKUP_DRAFT_N_MAX", defaults.max_drafts),
        max_ngram: parse_env_usize("HIGGS_PROMPT_LOOKUP_NGRAM_MAX", defaults.max_ngram),
        max_window: parse_env_usize("HIGGS_PROMPT_LOOKUP_WINDOW", defaults.max_window),
    }
}

fn estimate_paged_kv_blocks(
    target_bytes: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
) -> usize {
    let bytes_per_token = num_kv_heads
        .saturating_mul(head_dim)
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<half::f16>())
        .max(1);
    let bytes_per_block = bytes_per_token.saturating_mul(block_size).max(1);
    (target_bytes / bytes_per_block).clamp(256, 4096)
}

#[allow(unsafe_code)]
pub(crate) fn should_clear_mlx_cache_after_prefill() -> bool {
    parse_enabled_flag(
        std::env::var("HIGGS_CLEAR_CACHE_AFTER_PREFILL")
            .ok()
            .as_deref(),
    )
    .unwrap_or(false)
}

#[allow(unsafe_code)]
pub fn maybe_clear_mlx_cache(enabled: bool, reason: &str) {
    if !enabled {
        return;
    }

    let rc = unsafe { mlx_sys::mlx_clear_cache() };
    if rc == 0 {
        tracing::debug!(reason, "Cleared MLX allocator cache");
    } else {
        tracing::warn!(reason, rc, "Failed to clear MLX allocator cache");
    }
}

/// Configure MLX's large-model working set on Apple Silicon.
///
/// By default we mirror upstream `mlx-lm` and raise MLX's wired limit to the
/// device's `max_recommended_working_set_size`. Set
/// `HIGGS_WIRED_LIMIT_MODE=legacy` to restore the older conservative
/// `memory_limit/cache_limit` behavior, or `HIGGS_NO_MEM_LIMIT=1` to skip both.
#[allow(unsafe_code)]
pub(crate) fn set_wired_limit_to_max(enabled: bool) {
    if !enabled {
        tracing::info!("MLX wired-limit escalation disabled by config");
        return;
    }
    if let Some(max_rec) =
        metal_recommended_working_set_bytes().and_then(|bytes| usize::try_from(bytes).ok())
    {
        unsafe {
            let wired_mode = std::env::var("HIGGS_WIRED_LIMIT_MODE").ok();
            let no_mem_limit = std::env::var("HIGGS_NO_MEM_LIMIT").ok();
            let allocator_policy = crate::runtime_identity::resolve_mlx_allocator_policy(
                no_mem_limit.as_deref(),
                wired_mode.as_deref(),
            );
            let mut prev_mem: usize = 0;
            let mut prev_cache: usize = 0;
            let mut prev_wired: usize = 0;

            match allocator_policy {
                crate::runtime_identity::MlxAllocatorPolicy::Legacy => {
                    let mem_limit = max_rec * 3 / 4;
                    let cache_limit = max_rec / 2;
                    mlx_sys::mlx_set_memory_limit(&raw mut prev_mem, mem_limit);
                    mlx_sys::mlx_set_cache_limit(&raw mut prev_cache, cache_limit);
                    tracing::info!(
                        mode = "legacy",
                        max_recommended_mb = max_rec / (1024 * 1024),
                        memory_limit_mb = mem_limit / (1024 * 1024),
                        cache_limit_mb = cache_limit / (1024 * 1024),
                        prev_mem_mb = prev_mem / (1024 * 1024),
                        prev_cache_mb = prev_cache / (1024 * 1024),
                        "Configured MLX legacy memory/cache caps",
                    );
                }
                crate::runtime_identity::MlxAllocatorPolicy::WiredLimit => {
                    mlx_sys::mlx_set_wired_limit(&raw mut prev_wired, max_rec);
                    // Unused allocator buffers are not KV/session state. Leaving
                    // MLX's large default cache here lets changing prefill shapes
                    // retain gigabytes and trigger OS pressure below the live
                    // tensor budget. Bound reuse without limiting active arrays.
                    let cache_limit = 256 * 1024 * 1024;
                    mlx_sys::mlx_set_cache_limit(&raw mut prev_cache, cache_limit);
                    tracing::info!(
                        mode = "mlx_wired_limit",
                        max_recommended_mb = max_rec / (1024 * 1024),
                        wired_limit_mb = max_rec / (1024 * 1024),
                        cache_limit_mb = cache_limit / (1024 * 1024),
                        prev_cache_mb = prev_cache / (1024 * 1024),
                        prev_wired_mb = prev_wired / (1024 * 1024),
                        "Configured MLX wired limit",
                    );
                }
                crate::runtime_identity::MlxAllocatorPolicy::Disabled => tracing::info!(
                    mode = "disabled",
                    max_recommended_mb = max_rec / (1024 * 1024),
                    "Skipped MLX memory-limit configuration",
                ),
            }
        }
    }
}

/// Session state for batched generation.
#[derive(Debug, Clone)]
pub struct Session {
    /// Stable session identifier used by the scheduler and paged KV cache.
    pub id: u64,
    /// Prompt plus generated token IDs accumulated so far for this session.
    pub tokens: Vec<u32>,
    /// Whether generation for this session has already terminated.
    pub finished: bool,
    /// Maximum number of completion tokens allowed for this session.
    pub max_tokens: usize,
}

/// Cumulative cache-effectiveness counters (lock-free), surfaced via
/// [`SimpleEngine::cache_stats`] for observability.
#[derive(Default)]
struct CacheMetrics {
    radix_lookups: AtomicU64,
    radix_hits: AtomicU64,
    paired_radix_lookups: AtomicU64,
    paired_radix_hits: AtomicU64,
    prefill_saved_tokens: AtomicU64,
    pflash_attempts: AtomicU64,
    pflash_used: AtomicU64,
    pflash_fallbacks: AtomicU64,
    pflash_skipped_unprofitable: AtomicU64,
    pflash_plan_cache_hits: AtomicU64,
    pflash_last_source_tokens: AtomicU64,
    pflash_last_kept_tokens: AtomicU64,
    pflash_last_cache_prefix_tokens: AtomicU64,
    pflash_last_suffix_tokens: AtomicU64,
    pflash_last_request_tail_tokens: AtomicU64,
    pflash_last_score_ms: AtomicU64,
    pflash_last_select_ms: AtomicU64,
    pflash_last_total_ms: AtomicU64,
    pflash_last_effective_keep_ratio_ppm: AtomicU64,
    continuations: AtomicU64,
    session_prompt_traces: AtomicU64,
    session_prompt_prefix_misses: AtomicU64,
    session_prompt_boundary_splices: AtomicU64,
    session_bootstrap_exact: AtomicU64,
    session_bootstrap_pflash: AtomicU64,
    session_last_prompt_tokens: AtomicU64,
    session_last_retained_tokens: AtomicU64,
    session_last_candidate_tokens: AtomicU64,
    session_last_suffix_tokens: AtomicU64,
    session_last_common_prefix_tokens: AtomicU64,
    session_last_divergence_token_plus_one: AtomicU64,
    session_last_tool_result_messages: AtomicU64,
    session_last_tool_result_bytes: AtomicU64,
    session_last_tool_result_largest_bytes: AtomicU64,
    sessions_evicted: AtomicU64,
    retention_oversized_drops: AtomicU64,
    retention_last_oversized_bytes: AtomicU64,
    retention_last_oversized_tokens: AtomicU64,
    expired_leases: AtomicU64,
    broken_leases: AtomicU64,
    prefill_only_requests: AtomicU64,
    required_continuation_misses: AtomicU64,
    stateless_large_prefills: AtomicU64,
}

struct PendingContinuationMetrics {
    continuations: u64,
    prefill_saved_tokens: u64,
}

impl PendingContinuationMetrics {
    fn new(continued: bool, prompt_tokens: u32, prefilled_tokens: u32) -> Self {
        Self {
            continuations: u64::from(continued),
            prefill_saved_tokens: if continued {
                u64::from(prompt_tokens.saturating_sub(prefilled_tokens))
            } else {
                0
            },
        }
    }

    fn commit(self, metrics: &CacheMetrics) {
        if self.continuations > 0 {
            metrics
                .continuations
                .fetch_add(self.continuations, Ordering::Relaxed);
            metrics
                .prefill_saved_tokens
                .fetch_add(self.prefill_saved_tokens, Ordering::Relaxed);
        }
    }
}

/// Route-level outcome for a session generation and prompt/cache trace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionOutcome {
    #[default]
    Continued,
    ExactBootstrap,
    PFlashBootstrap,
}

/// Whether a session request decodes a completion or only publishes prompt KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionRunMode {
    Generation,
    PrefillOnly,
}

/// Cold-prefill behavior when a retained session cannot continue exactly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionContinuationPolicy {
    #[default]
    BestEffort,
    RequireContinuation,
}

/// Reports whether a required-continuation streaming request has atomically
/// reserved its retained cache before the HTTP response is opened.
pub type SessionStreamAcceptance = tokio::sync::oneshot::Sender<Result<(), u64>>;

fn acknowledge_required_dspark_resumption(
    continuation_policy: SessionContinuationPolicy,
    resumed: bool,
    session_id: u64,
    acceptance: &mut Option<SessionStreamAcceptance>,
) -> Result<(), EngineError> {
    if continuation_policy != SessionContinuationPolicy::RequireContinuation {
        return Ok(());
    }

    if resumed {
        if let Some(acceptance) = acceptance.take() {
            let _ = acceptance.send(Ok(()));
        }
        Ok(())
    } else {
        if let Some(acceptance) = acceptance.take() {
            let _ = acceptance.send(Err(session_id));
        }
        Err(EngineError::RetainedSessionUnavailable(session_id))
    }
}

fn dspark_cold_retry_allowed_for_policy(
    continuation_policy: SessionContinuationPolicy,
    continued: bool,
    retried_cold: bool,
    stream_output_emitted: bool,
) -> bool {
    continuation_policy == SessionContinuationPolicy::BestEffort
        && continued_dspark_cold_retry_allowed(continued, retried_cold, stream_output_emitted)
}

#[cfg(test)]
std::thread_local! {
    static PREFILL_SAMPLE_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
static REQUIRED_POST_ADMISSION_EVICT_SESSION: AtomicU64 = AtomicU64::new(0);

fn sample_prefill_logits(logits: &Array, params: &SamplingParams) -> Result<Array, EngineError> {
    #[cfg(test)]
    PREFILL_SAMPLE_COUNT.with(|count| count.set(count.get().saturating_add(1)));
    sample(logits, params).map_err(EngineError::Mlx)
}

#[cfg(test)]
fn reset_prefill_sample_count() {
    PREFILL_SAMPLE_COUNT.with(|count| count.set(0));
}

#[cfg(test)]
fn prefill_sample_count() -> u64 {
    PREFILL_SAMPLE_COUNT.with(std::cell::Cell::get)
}

pub type SessionPromptTraceOutcome = SessionOutcome;

/// Content-safe session prompt/cache trace surfaced through [`CacheStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionPromptTraceMetrics {
    pub prompt_tokens: usize,
    pub retained_tokens: usize,
    pub candidate_tokens: usize,
    pub suffix_tokens: usize,
    pub common_prefix_tokens: usize,
    /// `None` means the retained token list is a strict prefix of the candidate.
    pub divergence_token: Option<usize>,
    /// True when the canonical chat render was not an exact token extension,
    /// but route-level message-boundary splicing rebuilt `retained ++ delta`.
    pub boundary_splice: bool,
    pub tool_result_messages: usize,
    pub tool_result_bytes: usize,
    pub tool_result_largest_bytes: usize,
    pub outcome: SessionPromptTraceOutcome,
}

/// Snapshot of cache effectiveness for the `/metrics` endpoint.
#[derive(Debug, Clone, Copy)]
pub struct CacheStats {
    /// Radix prefix-cache lookups on the normal generate path.
    pub radix_lookups: u64,
    /// Radix prefix-cache hits (a stored prefix was reused).
    pub radix_hits: u64,
    /// Memory-only paired target/dSpark radix lookups.
    pub paired_radix_lookups: u64,
    /// Paired radix hits that materialized and forked both cache halves.
    pub paired_radix_hits: u64,
    /// Prompt tokens NOT re-prefilled thanks to reuse (radix + continuation).
    pub prefill_saved_tokens: u64,
    /// PFlash scoring/planning attempts after config/request eligibility checks.
    pub pflash_attempts: u64,
    /// PFlash plans accepted for target execution.
    pub pflash_used: u64,
    /// PFlash attempts that fell back or errored before target execution.
    pub pflash_fallbacks: u64,
    /// Auto PFlash plans skipped because survivor prefill would cost more than exact cache reuse.
    pub pflash_skipped_unprofitable: u64,
    /// In-memory PFlash stable-body plan-cache hits.
    pub pflash_plan_cache_hits: u64,
    /// Source prompt tokens for the most recent accepted PFlash plan.
    pub pflash_last_source_tokens: u64,
    /// Survivor tokens for the most recent accepted PFlash plan.
    pub pflash_last_kept_tokens: u64,
    /// Stable-body prefix tokens reused from the PFlash plan cache.
    pub pflash_last_cache_prefix_tokens: u64,
    /// Stable-body suffix tokens scored or identity-appended this turn.
    pub pflash_last_suffix_tokens: u64,
    /// Request-specific generation-suffix tokens identity-appended after body planning.
    pub pflash_last_request_tail_tokens: u64,
    /// Scorer wall time for the most recent accepted PFlash plan.
    pub pflash_last_score_ms: u64,
    /// Survivor-selection wall time for the most recent accepted PFlash plan.
    pub pflash_last_select_ms: u64,
    /// End-to-end PFlash planning wall time for the most recent accepted plan.
    pub pflash_last_total_ms: u64,
    /// Effective adaptive keep ratio for the most recent accepted plan, parts per million.
    pub pflash_last_effective_keep_ratio_ppm: u64,
    /// Per-session continuations (a retained cache was reused).
    pub continuations: u64,
    /// Session prompt/cache observations recorded by the route.
    pub session_prompt_traces: u64,
    /// Observed retained-token prefix mismatches after route reconciliation.
    pub session_prompt_prefix_misses: u64,
    /// Canonical render mismatches repaired by message-boundary splicing.
    pub session_prompt_boundary_splices: u64,
    /// Diverged/cold sessions routed through exact retained prefill.
    pub session_bootstrap_exact: u64,
    /// Cold oversized sessions routed through degraded stateless PFlash prefill.
    pub session_bootstrap_pflash: u64,
    /// Prompt tokens for the most recent session prompt/cache trace.
    pub session_last_prompt_tokens: u64,
    /// Retained tokens for the most recent session prompt/cache trace.
    pub session_last_retained_tokens: u64,
    /// Candidate tokens passed to the exact retained-cache guard most recently.
    pub session_last_candidate_tokens: u64,
    /// Candidate suffix tokens beyond the retained prefix for the most recent trace.
    pub session_last_suffix_tokens: u64,
    /// Common retained/candidate token prefix length for the most recent trace.
    pub session_last_common_prefix_tokens: u64,
    /// First divergence token plus one for the most recent trace; 0 means none.
    pub session_last_divergence_token_plus_one: u64,
    /// Tool-result messages present in the most recent session request.
    pub session_last_tool_result_messages: u64,
    /// Tool-result payload bytes present in the most recent session request.
    pub session_last_tool_result_bytes: u64,
    /// Largest single tool-result payload in the most recent session request.
    pub session_last_tool_result_largest_bytes: u64,
    /// Retained sessions evicted (count cap + idle TTL).
    pub sessions_evicted: u64,
    /// Retained states rejected because one entry exceeded a live hard limit.
    pub retention_oversized_drops: u64,
    pub retention_last_oversized_bytes: usize,
    pub retention_last_oversized_tokens: usize,
    /// Current registry-published retained-state byte ceiling.
    pub retained_bytes_limit: usize,
    /// Currently retained per-session caches.
    pub retained_sessions: usize,
    /// Conservative total bytes owned by retained per-session cache state.
    pub retained_bytes: usize,
    /// Existing retained sessions currently protected from idle eviction.
    pub active_leases: usize,
    /// Leases observed expiring during retention maintenance.
    pub expired_leases: u64,
    /// Active leases broken to enforce hard count or byte bounds.
    pub broken_leases: u64,
    /// Session requests that performed prefill-only publication.
    pub prefill_only_requests: u64,
    /// Required-continuation requests rejected before a cold prefill.
    pub required_continuation_misses: u64,
    /// Stateless (no session routing) requests whose prompt was large enough
    /// to warrant a warning before the cold prefill ran.
    pub stateless_large_prefills: u64,
    /// Currently retained sessions that own an inseparable target/dSpark pair.
    pub retained_paired_sessions: usize,
    /// Conservative target bytes retained by paired sessions.
    pub retained_paired_target_bytes: usize,
    /// Conservative dSpark bytes retained by paired sessions.
    pub retained_paired_dflash_bytes: usize,
    /// Currently stored radix prefixes.
    pub radix_entries: usize,
    /// Bytes actually held by the radix trie, counting each shared block once.
    pub radix_resident_bytes: usize,
    /// Bytes the same entries would hold with no block sharing (each entry's
    /// whole prefix stored on its own). `logical - resident` is the paging win.
    pub radix_logical_bytes: usize,
    /// Currently stored paired radix endpoints.
    pub paired_radix_entries: usize,
    /// Conservative target bytes retained by paired radix endpoints.
    pub paired_radix_target_bytes: usize,
    /// Conservative dSpark bytes retained by paired radix endpoints.
    pub paired_radix_dflash_bytes: usize,
}

/// Conservative resident bytes already owned by retained and radix caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheResidency {
    pub retained_bytes: u64,
    pub radix_resident_bytes: u64,
}

impl CacheResidency {
    #[must_use]
    pub const fn new(retained_bytes: u64, radix_resident_bytes: u64) -> Self {
        Self {
            retained_bytes,
            radix_resident_bytes,
        }
    }

    #[must_use]
    pub fn total_bytes(self) -> Option<u64> {
        self.retained_bytes.checked_add(self.radix_resident_bytes)
    }
}

impl CacheStats {
    /// Project the existing cache `estimated_bytes` totals into the controller's
    /// checked byte domain without exposing cache implementation details.
    #[must_use]
    pub fn memory_residency(&self) -> Option<CacheResidency> {
        Some(CacheResidency::new(
            u64::try_from(self.retained_bytes).ok()?,
            u64::try_from(self.radix_resident_bytes).ok()?,
        ))
    }
}

/// Simple single-request inference engine with paged KV caching.
///
/// Uses paged KV cache for efficient memory management during single-request
/// generation. Session-based batched stepping APIs are not wired to real decode
/// yet and return explicit errors instead of placeholder output.
/// `DFlash` block-diffusion speculative decoding state, held alongside the
/// target model when a drafter is loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DFlashVerifyMode {
    /// Fold the target's ordinary one-token transition until first rejection.
    /// This is the fail-closed fallback for dSpark models outside the validated
    /// block-verifier domain or when explicitly requested via
    /// `HIGGS_DFLASH_VERIFY_MODE=canonical`.
    CanonicalS1,
    /// Experimental S>1 target forward plus GDN innovation-tape commit.
    BatchedTape,
}

impl DFlashVerifyMode {
    fn for_drafter(is_dspark: bool, configured: Option<&str>) -> Self {
        if !is_dspark {
            return Self::BatchedTape;
        }
        match configured
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("block" | "batched" | "batched-tape") => Self::BatchedTape,
            Some("canonical" | "sequential" | "s1") | None => Self::CanonicalS1,
            // Unknown values fail closed instead of silently enabling an
            // unproven numerical schedule.
            Some(_) => Self::CanonicalS1,
        }
    }

    /// Resolve the verifier inside the policy boundary it can preserve.
    ///
    /// The tape verifier does not yet own a transactional RNG/history or a
    /// forced-token policy. Those requests therefore use the commit-only S=1
    /// oracle even when block mode was selected for greedy profiling.
    #[allow(clippy::float_cmp)]
    fn for_request(
        self,
        is_dspark: bool,
        params: &SamplingParams,
        forced_token_policy: bool,
    ) -> Self {
        if is_dspark && (params.temperature != 0.0 || params.has_penalties() || forced_token_policy)
        {
            Self::CanonicalS1
        } else {
            self
        }
    }
}

/// Target-state ownership for one `DFlash` verification round.
///
/// A canonical round contains only already-committed S=1 transitions. A tape
/// round owns every artifact needed to select one prefix from tentative S>1
/// state. Keeping those cases distinct prevents a later output policy from
/// accidentally applying rollback to committed state, or skipping rollback on
/// tentative state.
enum DFlashVerifyRound {
    Committed {
        target_tokens: Vec<u32>,
        output_tokens: Vec<u32>,
        taps: Vec<Array>,
        pending_replaced: bool,
        expected_taps: usize,
    },
    TentativeTape {
        target_rows: i32,
        target_tokens: Vec<u32>,
        output_tokens: Vec<u32>,
        taps: Vec<Array>,
        layer_tapes: Vec<Option<higgs_models::qwen3_next::GdnLayerTape>>,
        pending_replaced: bool,
        expected_taps: usize,
    },
}

struct CanonicalDflashRound {
    anchor_ticket: SpeculativeTicket,
    successors: Vec<u32>,
    tap_frontier: DflashTapFrontier,
    draft_tokens: Vec<u32>,
    draft_matches: usize,
}

struct CanonicalDflashCommit {
    anchor_ticket: SpeculativeTicket,
    successors: Vec<u32>,
    draft_tokens: Vec<u32>,
    draft_matches: usize,
}

struct CanonicalCommittedPayload {
    successors: Vec<u32>,
    draft_tokens: Vec<u32>,
    draft_matches: usize,
}

/// Drive one canonical dSpark ledger transaction through a caller-supplied
/// cache-transition backend.
///
/// This is the sole implementation of anchor-ticket creation, exact history
/// derivation, and speculative ledger commit. Stateless decoding supplies a
/// raw-frontier backend; retained sessions supply a move-only pair lease that
/// validates the replacement frontier before returning the commit capability.
/// Delivery and termination policy intentionally remain outside this boundary.
fn drive_canonical_dspark_round<F>(
    ledger: &mut TokenLedger,
    advance_and_validate: F,
) -> Result<CanonicalCommittedPayload, EngineError>
where
    F: FnOnce(SpeculativeTicket, &[u32]) -> Result<CanonicalDflashCommit, EngineError>,
{
    let pending_anchor = ledger.pending_token().ok_or_else(|| {
        EngineError::Generation("canonical dSpark ledger lost its pending token".to_owned())
    })?;
    if ledger.emitted_tokens().last().copied() != Some(pending_anchor) {
        return Err(EngineError::Generation(
            "canonical dSpark output tail does not match its pending ledger anchor".to_owned(),
        ));
    }
    let history_end = ledger
        .emitted_tokens()
        .len()
        .checked_sub(1)
        .ok_or_else(|| {
            EngineError::Generation("canonical dSpark ledger has no pending anchor".to_owned())
        })?;
    let anchor_ticket = ledger
        .begin_speculative_round()
        .map_err(session_ledger_error)?;
    let history_before_anchor = ledger.emitted_tokens().get(..history_end).ok_or_else(|| {
        EngineError::Generation(
            "canonical dSpark history boundary exceeds emitted tokens".to_owned(),
        )
    })?;
    let commit = advance_and_validate(anchor_ticket, history_before_anchor)?;
    commit.commit_ledger(ledger)
}

/// Correct-by-construction retained-session decode ownership.
///
/// The live pair lease and its pair-bound token ledger move together through
/// every speculative round and the final cache-only transition. Response
/// tokens are read from the ledger rather than mirrored in a second mutable
/// vector, so the publication boundary has exactly one authority.
struct SessionDsparkDecodeState {
    lease: LivePairDecodeLease,
    ledger: TokenLedger,
}

impl SessionDsparkDecodeState {
    fn begin(pair: LivePair, first_token: u32) -> Result<Self, EngineError> {
        let (lease, pair_key) = pair.begin_decode().map_err(session_pair_error)?;
        let mut ledger = TokenLedger::new_paired(pair_key);
        ledger
            .emit_pending(first_token)
            .map_err(session_ledger_error)?;
        Ok(Self { lease, ledger })
    }

    #[must_use]
    fn tokens(&self) -> &[u32] {
        self.ledger.emitted_tokens()
    }

    #[must_use]
    fn len(&self) -> usize {
        self.tokens().len()
    }

    #[must_use]
    fn pending_token(&self) -> Option<u32> {
        self.ledger.pending_token()
    }

    /// Advance one canonical target-authoritative round.
    ///
    /// The model transition runs inside the move-only pair lease. Only after the
    /// lease validates the replacement frontier may the canonical commit update
    /// the token ledger.
    fn run_round<F>(self, advance: F) -> Result<(Self, CanonicalCommittedPayload), EngineError>
    where
        F: FnOnce(
            &mut AnyCache,
            &mut DFlashCache,
            DflashTapFrontier,
            SpeculativeTicket,
            &[u32],
        ) -> Result<(DflashTapFrontier, CanonicalDflashCommit), EngineError>,
    {
        let Self { lease, mut ledger } = self;
        let mut continued_lease = None;
        let committed =
            drive_canonical_dspark_round(&mut ledger, |anchor_ticket, history_before_anchor| {
                let (lease, commit) = lease
                    .run(|target_cache, draft_cache, tap_frontier| {
                        advance(
                            target_cache,
                            draft_cache,
                            tap_frontier,
                            anchor_ticket,
                            history_before_anchor,
                        )
                    })
                    .map_err(session_pair_error)?;
                continued_lease = Some(lease);
                Ok(commit)
            })?;
        let lease = continued_lease.ok_or_else(|| {
            EngineError::Generation(
                "session dSpark round completed without its validated live-pair lease".to_owned(),
            )
        })?;
        Ok((Self { lease, ledger }, committed))
    }

    /// Align the response-visible tail, reunite the exact pair-bound ledger
    /// proof with its lease, and return the sole publishable live pair.
    fn finish<F>(
        self,
        eos_token_ids: &[u32],
        cache_only_forward: F,
    ) -> Result<(LivePair, Vec<u32>), EngineError>
    where
        F: FnOnce(
            &mut AnyCache,
            &mut DFlashCache,
            DflashTapFrontier,
            u32,
        ) -> Result<DflashTapFrontier, EngineError>,
    {
        let Self { lease, mut ledger } = self;
        let lease = match ledger.retention_action(eos_token_ids) {
            RetentionAction::Ready { .. } => lease,
            RetentionAction::ExcludeEos { .. } => {
                ledger
                    .exclude_pending_eos(eos_token_ids)
                    .map_err(session_ledger_error)?;
                lease
            }
            RetentionAction::CacheOnlyForward { token } => {
                let ticket = ledger
                    .begin_cache_only_forward()
                    .map_err(session_ledger_error)?;
                let (lease, ()) = lease
                    .run(|target_cache, draft_cache, tap_frontier| {
                        let next_frontier =
                            cache_only_forward(target_cache, draft_cache, tap_frontier, token)?;
                        Ok::<_, EngineError>((next_frontier, ()))
                    })
                    .map_err(session_pair_error)?;
                ledger
                    .complete_cache_only_forward(ticket)
                    .map_err(session_ledger_error)?;
                lease
            }
            RetentionAction::ForwardInFlight { token } => {
                return Err(EngineError::Generation(format!(
                    "session token {token} still has a cache-only forward in flight"
                )));
            }
        };

        let visible_tokens = ledger.emitted_tokens().to_vec();
        let proof = ledger.into_paired_proof().map_err(session_ledger_error)?;
        let pair = lease.finish(proof).map_err(session_pair_error)?;
        Ok((pair, visible_tokens))
    }
}

impl CanonicalDflashRound {
    /// Replace only the sole successor that remains absent from target KV.
    ///
    /// Canonical verification has already forwarded every earlier successor
    /// as the next S=1 input. Replacing any of those would make the published
    /// token sequence disagree with target state; the final successor is safe
    /// because it is deliberately pending.
    fn replace_pending_successor(&mut self, token: u32) -> Result<(), EngineError> {
        let pending = self.successors.last_mut().ok_or_else(|| {
            EngineError::Generation(
                "canonical DFlash round has no pending successor to replace".to_owned(),
            )
        })?;
        *pending = token;
        Ok(())
    }

    /// Publish a canonical round into any output path backed by a token ledger.
    ///
    /// Both buffered/streaming stateless generation and retained sessions use
    /// this adapter. The move-only ticket binds the target transition to the
    /// exact visible anchor; the typed frontier binds its successors to the
    /// exact target rows advanced by that transition.
    fn into_lease_parts(self) -> Result<(DflashTapFrontier, CanonicalDflashCommit), EngineError> {
        let Self {
            anchor_ticket,
            successors,
            tap_frontier,
            draft_tokens,
            draft_matches,
        } = self;
        let accepted_rows = i32::try_from(successors.len()).map_err(|_| {
            EngineError::Generation("session dSpark accepted row count overflow".to_owned())
        })?;
        let frontier_rows = tap_frontier.rows()?;
        if frontier_rows != accepted_rows {
            return Err(EngineError::Generation(format!(
                "session dSpark tap/token mismatch: taps={frontier_rows} tokens={accepted_rows}"
            )));
        }
        Ok((
            tap_frontier,
            CanonicalDflashCommit {
                anchor_ticket,
                successors,
                draft_tokens,
                draft_matches,
            },
        ))
    }
}

impl CanonicalDflashCommit {
    fn commit_ledger(
        self,
        ledger: &mut TokenLedger,
    ) -> Result<CanonicalCommittedPayload, EngineError> {
        let Self {
            anchor_ticket,
            successors,
            draft_tokens,
            draft_matches,
        } = self;
        let anchor = anchor_ticket.token();
        if ledger.emitted_tokens().last().copied() != Some(anchor) {
            return Err(EngineError::Generation(format!(
                "canonical dSpark anchor mismatch: ledger={anchor} emitted={:?}",
                ledger.emitted_tokens().last()
            )));
        }
        ledger
            .complete_speculative_round(anchor_ticket, &successors)
            .map_err(session_ledger_error)?;
        Ok(CanonicalCommittedPayload {
            successors,
            draft_tokens,
            draft_matches,
        })
    }
}

impl DFlashVerifyRound {
    fn committed(target_tokens: Vec<u32>, taps: Vec<Array>, expected_taps: usize) -> Self {
        let output_tokens = target_tokens.clone();
        Self::Committed {
            target_tokens,
            output_tokens,
            taps,
            pending_replaced: false,
            expected_taps,
        }
    }

    fn output_tokens(&self) -> &[u32] {
        match self {
            Self::Committed { output_tokens, .. } | Self::TentativeTape { output_tokens, .. } => {
                output_tokens
            }
        }
    }

    fn target_tokens(&self) -> &[u32] {
        match self {
            Self::Committed { target_tokens, .. } | Self::TentativeTape { target_tokens, .. } => {
                target_tokens
            }
        }
    }

    fn target_rows(&self) -> Result<i32, EngineError> {
        match self {
            Self::Committed { target_tokens, .. } => i32::try_from(target_tokens.len())
                .map_err(|_| EngineError::Generation("committed target rows overflow".to_owned())),
            Self::TentativeTape { target_rows, .. } => Ok(*target_rows),
        }
    }

    fn validate_output_boundary(&self) -> Result<i32, EngineError> {
        let target_rows = self.target_rows()?;
        let (taps, expected_taps) = match self {
            Self::Committed {
                taps,
                expected_taps,
                ..
            }
            | Self::TentativeTape {
                taps,
                expected_taps,
                ..
            } => (taps, *expected_taps),
        };
        if taps.len() != expected_taps {
            return Err(EngineError::Generation(format!(
                "verifier returned {} taps for {expected_taps} configured layers",
                taps.len()
            )));
        }
        let target_count = i32::try_from(self.target_tokens().len())
            .map_err(|_| EngineError::Generation("target token count overflow".to_owned()))?;
        if target_count != target_rows {
            return Err(EngineError::Generation(format!(
                "verifier produced {target_count} target tokens for {target_rows} rows"
            )));
        }
        let output_count = i32::try_from(self.output_tokens().len())
            .map_err(|_| EngineError::Generation("output token count overflow".to_owned()))?;
        if output_count <= 0 || output_count > target_rows {
            return Err(EngineError::Generation(format!(
                "verifier retained {output_count} outputs for {target_rows} target rows"
            )));
        }
        if matches!(self, Self::Committed { .. }) && output_count != target_rows {
            return Err(EngineError::Generation(format!(
                "committed verifier advanced {target_rows} rows but output policy retained {output_count}"
            )));
        }
        let (target_tokens, output_tokens, pending_replaced) = match self {
            Self::Committed {
                target_tokens,
                output_tokens,
                pending_replaced,
                ..
            }
            | Self::TentativeTape {
                target_tokens,
                output_tokens,
                pending_replaced,
                ..
            } => (target_tokens, output_tokens, pending_replaced),
        };
        let output_len = usize::try_from(output_count)
            .map_err(|_| EngineError::Generation("negative verifier output count".to_owned()))?;
        let exact_prefix_len = output_len.saturating_sub(usize::from(*pending_replaced));
        if target_tokens.get(..exact_prefix_len) != output_tokens.get(..exact_prefix_len) {
            return Err(EngineError::Generation(
                "verifier outputs are not a prefix of target tokens".to_owned(),
            ));
        }
        for (tap_index, tap) in taps.iter().enumerate() {
            let tap_rows = tap.shape().get(1).copied().ok_or_else(|| {
                EngineError::Generation(format!("verifier tap {tap_index} has no token axis"))
            })?;
            if tap_rows != target_rows {
                return Err(EngineError::Generation(format!(
                    "verifier tap {tap_index} has {tap_rows} rows for {target_rows} target rows"
                )));
            }
        }
        Ok(output_count)
    }

    /// Replace the final pending output token without pretending that a later
    /// target transition was conditioned on the replacement. Tentative rows
    /// after `index` are discarded transactionally; committed rounds may only
    /// replace their already-final row.
    fn replace_pending_output(&mut self, index: usize, token: u32) -> Result<(), EngineError> {
        let committed = matches!(self, Self::Committed { .. });
        let (output_tokens, pending_replaced) = match self {
            Self::Committed {
                output_tokens,
                pending_replaced,
                ..
            }
            | Self::TentativeTape {
                output_tokens,
                pending_replaced,
                ..
            } => (output_tokens, pending_replaced),
        };
        if index >= output_tokens.len() {
            return Err(EngineError::Generation(format!(
                "pending replacement index {index} exceeds {} verifier outputs",
                output_tokens.len()
            )));
        }
        if committed && index + 1 != output_tokens.len() {
            return Err(EngineError::Generation(
                "committed verifier cannot replace a non-final output".to_owned(),
            ));
        }
        output_tokens.truncate(index + 1);
        let pending = output_tokens.last_mut().ok_or_else(|| {
            EngineError::Generation("pending replacement removed every output".to_owned())
        })?;
        *pending = token;
        *pending_replaced = true;
        Ok(())
    }

    fn commit_target_state(
        self,
        model: &AnyModel,
        cache: &mut AnyCache,
    ) -> Result<(Vec<u32>, Vec<Array>), EngineError> {
        let output_count = self.validate_output_boundary()?;
        match &self {
            Self::TentativeTape {
                target_rows,
                layer_tapes,
                ..
            } if output_count < *target_rows => {
                model
                    .replay_tape_rollback(
                        layer_tapes,
                        cache,
                        output_count,
                        *target_rows - output_count,
                    )
                    .map_err(EngineError::Mlx)?;
            }
            Self::Committed { .. } | Self::TentativeTape { .. } => {}
        }
        Ok(match self {
            Self::Committed {
                output_tokens,
                taps,
                ..
            }
            | Self::TentativeTape {
                output_tokens,
                taps,
                ..
            } => (output_tokens, taps),
        })
    }
}

struct DFlashState {
    drafter: Mutex<DFlashDrafter>,
    tap_layers: Vec<usize>,
    block_size: i32,
    /// Number of dSpark positions sent through its vocabulary head and target
    /// verifier. The non-causal trunk still runs at its full trained block.
    draft_cap: i32,
    is_dspark: bool,
    /// Use Bonsai's packed Q1 target head for base logits instead of dSpark's
    /// frozen Q4 copy. Verification keeps output exact either way.
    dspark_target_head: bool,
    verify_mode: DFlashVerifyMode,
    mask_token_id: i32,
}

/// Native VarLoop 2DSD state. It deliberately stays stateless at the engine
/// boundary until its cache/session semantics have their own parity coverage.
struct Inkling2DsdState {
    drafter: Mutex<Inkling2DsdDrafter>,
}

#[derive(Clone, Copy, Debug)]
struct DflashPromptPartition<'a> {
    prompt: &'a [u32],
    body_end: usize,
}

impl<'a> DflashPromptPartition<'a> {
    #[must_use]
    fn new(prompt: &'a [u32], generation_suffix: &[u32]) -> Option<Self> {
        let body_end = exact_generation_body(prompt, generation_suffix)?.len();
        Some(Self { prompt, body_end })
    }

    #[must_use]
    fn body(self) -> &'a [u32] {
        self.prompt.get(..self.body_end).unwrap_or_default()
    }

    #[must_use]
    fn from_boundary(self, boundary: usize) -> Option<&'a [u32]> {
        (boundary <= self.prompt.len())
            .then(|| self.prompt.get(boundary..))
            .flatten()
    }
}

struct DflashPrefillOutcome {
    cache: AnyCache,
    draft_cache: DFlashCache,
    logits: Array,
    taps: Vec<Array>,
    reused_prefix_len: usize,
}

struct DflashPairedPrefixPlan {
    lookup: Option<PagedPairedLookupPlan>,
    publication_ticket: PairedPrepareTicket,
}

/// Defers paired-radix LRU mutation until every model/MLX guard has dropped.
///
/// The lookup plan owns immutable target/dSpark handles, so cache eviction
/// after selection cannot invalidate the in-flight request. The one-shot touch
/// is only an LRU refresh and may safely fail closed if the endpoint was
/// cleared or replaced while the request ran.
struct DeferredPairedTouch<'a> {
    prefix_cache: &'a Mutex<DiskPrefixCache>,
    token: Option<PairedTouchToken>,
}

impl<'a> DeferredPairedTouch<'a> {
    const fn new(prefix_cache: &'a Mutex<DiskPrefixCache>) -> Self {
        Self {
            prefix_cache,
            token: None,
        }
    }

    fn arm(&mut self, token: PairedTouchToken) {
        debug_assert!(
            self.token.is_none(),
            "one dSpark request may arm at most one paired-radix touch"
        );
        self.token = Some(token);
    }
}

impl Drop for DeferredPairedTouch<'_> {
    fn drop(&mut self) {
        let Some(token) = self.token.take() else {
            return;
        };
        if higgs_models::mlx_exec::held() {
            debug_assert!(
                false,
                "paired-radix LRU touch must run after releasing the MLX execution gate"
            );
            return;
        }
        let touched = match self.prefix_cache.try_lock() {
            Ok(mut cache) => Some(cache.touch_memory_paired(token)),
            Err(std::sync::TryLockError::Poisoned(error)) => {
                Some(error.into_inner().touch_memory_paired(token))
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                tracing::debug!("Skipping contended paired dSpark radix LRU touch");
                None
            }
        };
        if touched == Some(false) {
            tracing::debug!("Skipping stale paired dSpark radix LRU touch");
        }
    }
}

impl DflashPrefillOutcome {
    #[allow(clippy::too_many_arguments)]
    fn validated(
        cache: AnyCache,
        draft_cache: DFlashCache,
        logits: Array,
        taps: Vec<Array>,
        reused_prefix_len: usize,
        expected_target_boundary: i32,
        expected_taps: usize,
    ) -> Result<Self, EngineError> {
        cache
            .validate_absolute_boundary(expected_target_boundary)
            .map_err(EngineError::Mlx)?;
        DflashTapFrontier::validate_parts(
            draft_cache.position(),
            expected_target_boundary,
            &taps,
            expected_taps,
        )?;
        Ok(Self {
            cache,
            draft_cache,
            logits,
            taps,
            reused_prefix_len,
        })
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
struct GenerationPhaseTiming {
    prefill: std::time::Duration,
    decode: std::time::Duration,
    request: std::time::Duration,
    decode_tokens: u32,
}

pub struct SimpleEngine {
    model: Mutex<AnyModel>,
    prefix_cache: Mutex<DiskPrefixCache>,
    /// Paged KV cache for session-based generation
    paged_cache: Option<Mutex<PagedKvCache>>,
    /// Session scheduler for continuous batching
    scheduler: Mutex<RoundRobinScheduler>,
    /// Active sessions
    sessions: Mutex<std::collections::HashMap<u64, Session>>,
    /// Retained per-conversation live KV caches for cache-resident multi-turn
    /// tool loops (suffix-only prefill across tool hops). Keyed by session id.
    retained: Mutex<std::collections::HashMap<u64, RetainedKv>>,
    /// Retained slots claimed before seed inference. Reserved entries are an
    /// ACK floor: ordinary LRU and live leases cannot displace them.
    retained_reservations: Mutex<RetainedReservations>,
    /// Per-`session_id` serialization locks, held for the whole duration of a
    /// `generate_continued` call so two concurrent requests for the same
    /// conversation can never interleave their take/generate/stash of the
    /// retained cache — the second queues behind the first and then continues
    /// from its result (or full-prefills if it diverged). Pruned in
    /// `evict_idle_retained`. Distinct sessions do not contend on this lock; they
    /// still serialize on the model lock for GPU work.
    session_locks: Mutex<std::collections::HashMap<u64, std::sync::Arc<Mutex<()>>>>,
    /// Cumulative cache-effectiveness counters (observability only).
    cache_metrics: CacheMetrics,
    tokenizer: Tokenizer,
    template: Option<ChatTemplateRenderer>,
    model_name: String,
    is_vlm: bool,
    vlm_image_size: Option<i32>,
    eos_token_ids: Vec<u32>,
    /// Control tokens stripped from decoded output (EOS + `<|…|>` chat
    /// delimiters + classic sentinels), while content-bearing special tokens
    /// (tool-call markup, `<think>`) are preserved. See [`Self::decode_tokens`].
    /// Wrapped in `Arc` so each request's streaming [`IncrementalDetok`] shares
    /// the same set and strips identically to `decode_tokens`.
    decode_skip_ids: std::sync::Arc<std::collections::HashSet<u32>>,
    /// Whether to enable thinking mode (Qwen3.5 `<think>` tags).
    enable_thinking: bool,
    /// Token ID for `</think>`, resolved from the tokenizer at load time.
    /// `None` if the tokenizer doesn't know this token (thinking is unavailable).
    think_close_token: Option<u32>,
    /// Request-mode-specific exact trailing tokens added by
    /// `add_generation_prompt=true`. A reusable boundary is accepted only when
    /// the request prompt ends in the corresponding proven suffix.
    gen_prompt_suffixes: GenerationPromptSuffixes,
    kv_cache_config: KvCacheConfig,
    capacity_retained_bytes: AtomicUsize,
    tuning: MlxRuntimeTuning,
    /// Optional `DFlash` block-diffusion speculative decoding state, enabled
    /// when `HIGGS_DFLASH_PATH` points at a drafter checkpoint.
    dflash: Option<DFlashState>,
    /// Native VarLoop 2DSD drafter, available only for Inkling2 targets.
    inkling2_2dsd: Option<Inkling2DsdState>,
    /// Clover block-diffusion settings (`speculation = "diffusion"`); `Some`
    /// only for checkpoints that support block preview.
    clover: Option<CloverDiffusion>,
    prefill_drafter: Option<std::sync::Arc<std::sync::Mutex<AnyModel>>>,
    prefill_compression: PrefillCompressionMode,
    prefill_keep_ratio: f32,
    prefill_threshold: usize,
    prefill_chunk: usize,
    prefill_avgpool: usize,
    prefill_lookahead: usize,
    prefill_score_mode: PrefillScoreMode,
    prefill_exit_layer: usize,
    prefill_keep_ratio_max: f32,
    prefill_max_auto_prefill_ratio: f32,
    prefill_plan_cache: bool,
    prefill_plan_cache_entries: usize,
    prefill_suffix_identity_threshold: usize,
    session_max_suffix_prefill_tokens: usize,
    pflash_plan_cache: Mutex<PFlashPlanCache>,
    last_dflash_accepts: std::sync::Mutex<Vec<u32>>,
    /// Proposed draft tokens that matched the target before output truncation,
    /// recorded once per DFlash round for exact acceptance telemetry.
    last_dflash_draft_matches: std::sync::Mutex<Vec<u32>>,
    /// Proposed draft-token count per round (the final length-bounded round may
    /// be narrower than the configured cap).
    last_dflash_draft_counts: std::sync::Mutex<Vec<u32>>,
    /// Most recent plain-AR phase timing. Kept alongside the existing DFlash
    /// telemetry so the paired release harness can compare identical phase
    /// boundaries without scraping rounded tracing output.
    last_ar_timing: std::sync::Mutex<Option<GenerationPhaseTiming>>,
    /// Most recent DFlash phase timing, using the same first-token/prefill and
    /// remaining-token/decode convention as [`Self::last_ar_timing`].
    last_dflash_timing: std::sync::Mutex<Option<GenerationPhaseTiming>>,
}

/// A live KV cache retained across tool turns for a conversation, so the next
/// turn prefills only the new suffix instead of re-prefilling the whole history.
/// The retained state owns both cache and exact prefix key; this wrapper adds
/// only the last-touched stamp used for idle eviction.
struct RetainedKv {
    state: RetainedState,
    last_used: std::time::Instant,
    lease_expires_at: Option<std::time::Instant>,
    source: RetainedPromptSource,
}

/// Identifies which canonical token contract produced a retained cache.
///
/// Generated assistant text may require the existing message-boundary replay
/// reconciliation because detokenize→retokenize is not BPE-stable. A
/// prefill-only request has no generated text: its route token array is the
/// sole authority and must never enter that replay renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetainedPromptSource {
    GeneratedAssistantReplay,
    CanonicalPrefill,
}

fn select_continuation_candidate(
    source: RetainedPromptSource,
    canonical_prompt_tokens: &[u32],
) -> Option<Vec<u32>> {
    match source {
        RetainedPromptSource::CanonicalPrefill => Some(canonical_prompt_tokens.to_vec()),
        RetainedPromptSource::GeneratedAssistantReplay => None,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RetainedPairedStats {
    entries: usize,
    target_bytes: usize,
    dflash_bytes: usize,
}

fn retained_paired_stats(
    retained: &std::collections::HashMap<u64, RetainedKv>,
) -> RetainedPairedStats {
    retained
        .values()
        .fold(RetainedPairedStats::default(), |mut stats, entry| {
            if let Some((target_bytes, dflash_bytes)) = entry.state.paired_estimated_bytes() {
                stats.entries = stats.entries.saturating_add(1);
                stats.target_bytes = stats.target_bytes.saturating_add(target_bytes);
                stats.dflash_bytes = stats.dflash_bytes.saturating_add(dflash_bytes);
            }
            stats
        })
}

/// Intermediate state after prefix cache lookup and model locking.
struct RequestMlxExecution {
    gate: higgs_models::mlx_exec::MlxExecToken,
    sampler: Option<RequestMemorySampler>,
    phase: MemoryPhase,
}

impl RequestMlxExecution {
    fn acquire() -> Self {
        let mut gate = higgs_models::mlx_exec::acquire();
        let sampler = match RequestMemorySampler::start(MemoryPhase::Prefill, &mut gate) {
            Ok(sampler) => Some(sampler),
            Err(error) => {
                tracing::warn!(%error, "request prefill allocation sampling unavailable");
                invalidate_request_allocation_capture();
                None
            }
        };
        Self {
            gate,
            sampler,
            phase: MemoryPhase::Prefill,
        }
    }

    fn begin_decode(&mut self) {
        if self.phase == MemoryPhase::Decode {
            return;
        }
        self.finish_phase();
        self.phase = MemoryPhase::Decode;
        self.sampler = match RequestMemorySampler::start(MemoryPhase::Decode, &mut self.gate) {
            Ok(sampler) => Some(sampler),
            Err(error) => {
                tracing::warn!(%error, "request decode allocation sampling unavailable");
                invalidate_request_allocation_capture();
                None
            }
        };
    }

    fn finish_phase(&mut self) {
        if let Some(sampler) = self.sampler.take() {
            match sampler.finish(&mut self.gate) {
                Ok(sample) => record_request_memory_high_water(sample),
                Err(error) => {
                    tracing::warn!(%error, ?self.phase, "request allocation sample discarded");
                    invalidate_request_allocation_capture();
                }
            }
        }
    }
}

impl Deref for RequestMlxExecution {
    type Target = higgs_models::mlx_exec::MlxExecToken;

    fn deref(&self) -> &Self::Target {
        &self.gate
    }
}

impl DerefMut for RequestMlxExecution {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.gate
    }
}

impl Drop for RequestMlxExecution {
    fn drop(&mut self) {
        self.finish_phase();
    }
}

struct PreparedGeneration<'a> {
    model: MutexGuard<'a, AnyModel>,
    cache: AnyCache,
    actual_prompt_tokens: Vec<u32>,
    prompt_array: Array,
    prompt_len: u32,
    image_batch: Option<ImageBatch>,
    /// Prompt tokens genuinely served from reused KV state this turn: the radix
    /// prefix-cache hit length, or the retained-session prefix on the
    /// continuation path.
    ///
    /// This is NOT `prompt_len - actual_prompt_tokens.len()`. PFlash compressive
    /// prefill also shrinks `actual_prompt_tokens`, by *discarding* low-salience
    /// tokens that are never prefilled and never reused, so that difference
    /// over-reports reuse whenever PFlash is active (measured: a 1798-token
    /// prompt with 422 survivors reported 1376 "cached" tokens against 0 actual
    /// cache reuse). `usage.prompt_tokens_details.cached_tokens` is documented as
    /// reused KV, so it must come from the cache hit itself.
    reused_prefix_tokens: u32,
    /// Snapshot of the cache at the conversation boundary (full prompt minus
    /// the generation-prompt suffix), captured for HYBRID caches only. Hybrid
    /// (GDN/SSM) state can't be trimmed after the fact, so the only way to store
    /// a clone that excludes the non-recurring gen-suffix (`<|im_start|>
    /// assistant\n…`, which never reappears at the same position once the
    /// assistant's real reply is in history) is to snapshot it BEFORE the suffix
    /// is prefilled. `None` for dense caches (block-pageable, suffix stripped at
    /// store time) and for multimodal/suffix-less paths.
    stored_clone: Option<AnyCache>,
    /// Process-global MLX-execution gate, held for the whole prefill + decode +
    /// stash scope. This is the single sanctioned acquisition that makes every
    /// `eval` / `async_eval` on this path pass the gate's `debug_assert`. Declared
    /// last so it is dropped *after* the model guard — the gate is released only
    /// once no more eval can occur on this generation.
    _mlx_gate: RequestMlxExecution,
}

/// Result of [`SimpleEngine::generate_with_prune`], carrying the sweep metrics
/// alongside the text.
#[derive(Debug, Clone)]
pub struct PrunedGeneration {
    /// Decoded completion text.
    pub text: String,
    /// Number of completion tokens generated.
    pub completion_tokens: u32,
    /// Peak resident KV length (tokens) across the decode — the memory headline.
    pub peak_resident_kv: u32,
    /// Wall-clock decode seconds (excludes prefill), for tokens/s.
    pub decode_seconds: f32,
    /// How many decode steps triggered a prune.
    pub pruned_steps: u32,
}

/// Configuration for [`SimpleEngine::generate_self_maintained`].
#[derive(Debug, Clone, Copy)]
pub struct SelfMaintainCfg {
    /// Per-segment generation budget. A segment that hits this without finishing
    /// (no EOS) triggers a checkpoint — this is the context-length trigger.
    pub seg_max_tokens: u32,
    /// Token budget for each self-summary checkpoint.
    pub summary_max_tokens: u32,
    /// Safety cap on the number of segments.
    pub max_segments: u32,
    /// Whether to render prompts in thinking mode.
    pub enable_thinking: bool,
}

/// Result of [`SimpleEngine::generate_self_maintained`].
#[derive(Debug, Clone)]
pub struct SelfMaintainedOutput {
    /// Text of the final (answer-bearing) segment.
    pub text: String,
    /// Number of segments generated (1 = finished in one shot, no checkpoint).
    pub segments: u32,
    /// Peak resident KV across all segments — bounded by task + segment budget,
    /// constant in the number of segments (the self-maintenance memory win).
    pub peak_resident_kv: u32,
    /// Total completion tokens across segments and summaries.
    pub total_tokens: u32,
    /// The model-authored progress summaries used to carry state across segments.
    pub summaries: Vec<String>,
}

/// Result of [`SimpleEngine::generate_session`] — a cache-resident turn whose
/// prefill cost is `prefilled_tokens` (the suffix), not the whole conversation.
#[derive(Debug, Clone)]
pub struct SessionGeneration {
    /// Decoded completion text for this turn.
    pub text: String,
    /// Completion tokens generated this turn.
    pub completion_tokens: u32,
    /// Why generation stopped (`"stop"` for EOS, `"length"` for the budget).
    pub finish_reason: String,
    /// Total prompt length for this turn (full conversation).
    pub prompt_tokens: u32,
    /// Tokens actually prefilled this turn — the headline win. On a continued
    /// turn this is just the new suffix (tool result + generation prompt), not
    /// `prompt_tokens`.
    pub prefilled_tokens: u32,
    /// Explicit admission/execution outcome for this session turn.
    pub outcome: SessionOutcome,
    /// Whether a retained cache was reused (true) or a clean prefill ran (false).
    /// A `true` means the retained boundary was reused. KV remains dense and
    /// exact below both the session-token cap and TurboQuant activation boundary;
    /// retention becomes lossy only after crossing one of those boundaries.
    pub continued: bool,
}

/// Content-free prompt payload counters carried into session trace metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionPromptTracePayloadStats {
    pub messages: usize,
    pub bytes: usize,
    pub largest_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct PFlashLoadSettings {
    prefill_drafter_configured: bool,
    prefill_keep_ratio: f32,
    prefill_chunk: usize,
    prefill_avgpool: usize,
    prefill_lookahead: usize,
    prefill_score_mode: PrefillScoreMode,
    prefill_exit_layer: usize,
    prefill_keep_ratio_max: f32,
    prefill_max_auto_prefill_ratio: f32,
    prefill_plan_cache: bool,
    prefill_plan_cache_entries: usize,
}

impl PFlashLoadSettings {
    fn validate(self) -> Result<(), EngineError> {
        if !self.prefill_keep_ratio.is_finite() || !(0.02..=0.95).contains(&self.prefill_keep_ratio)
        {
            return Err(EngineError::Generation(format!(
                "invalid PFlash settings: prefill_keep_ratio={} must be finite and in [0.02, 0.95]",
                self.prefill_keep_ratio
            )));
        }
        if !self.prefill_keep_ratio_max.is_finite()
            || self.prefill_keep_ratio_max < self.prefill_keep_ratio
            || self.prefill_keep_ratio_max > 0.95
        {
            return Err(EngineError::Generation(format!(
                "invalid PFlash settings: prefill_keep_ratio_max={} must be finite and in [{}, 0.95]",
                self.prefill_keep_ratio_max, self.prefill_keep_ratio
            )));
        }
        if !self.prefill_max_auto_prefill_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.prefill_max_auto_prefill_ratio)
        {
            return Err(EngineError::Generation(format!(
                "invalid PFlash settings: prefill_max_auto_prefill_ratio={} must be finite and in [0.0, 1.0]",
                self.prefill_max_auto_prefill_ratio
            )));
        }
        if self.prefill_plan_cache && self.prefill_plan_cache_entries == 0 {
            return Err(EngineError::Generation(
                "invalid PFlash settings: prefill_plan_cache_entries must be >= 1".to_owned(),
            ));
        }
        if self.prefill_drafter_configured {
            if self.prefill_chunk == 0 {
                return Err(EngineError::Generation(format!(
                    "invalid PFlash settings: prefill_chunk must be >= 1, got {}",
                    self.prefill_chunk
                )));
            }
            if self.prefill_avgpool == 0 || self.prefill_avgpool % 2 == 0 {
                return Err(EngineError::Generation(format!(
                    "invalid PFlash settings: prefill_avgpool must be odd and >= 1 (symmetric smoothing window), got {}",
                    self.prefill_avgpool
                )));
            }
            if self.prefill_lookahead == 0 {
                return Err(EngineError::Generation(format!(
                    "invalid PFlash settings: prefill_lookahead must be >= 1, got {}",
                    self.prefill_lookahead
                )));
            }
            if self.prefill_score_mode == PrefillScoreMode::L7 && self.prefill_exit_layer == 0 {
                return Err(EngineError::Generation(
                    "invalid PFlash settings: prefill_exit_layer must be >= 1 when prefill_score_mode=l7"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }
}

impl SimpleEngine {
    #[allow(clippy::float_cmp)]
    fn sampled_dspark_requires_ar(&self, params: &SamplingParams) -> bool {
        self.dflash
            .as_ref()
            .is_some_and(|dflash| dflash.is_dspark && params.temperature != 0.0)
    }

    /// Whether the loaded target model exposes the sparse-prefill-with-taps
    /// `boundary`. PFlash non-contiguous plans can feed dSpark only when this
    /// is true, since dSpark's drafter context is primed from tap rows captured
    /// at survivor-row resolution during the sparse target prefill.
    fn model_supports_pflash_sparse_prefill(&self) -> bool {
        // `supports_pflash_sparse_prefill` is a cheap discriminant match on
        // AnyModel; lock briefly to read it without holding the guard across
        // any MLX work.
        let model = lock_or_recover(&self.model);
        model.supports_pflash_sparse_prefill()
    }

    /// Cheap route-level predicate for whether a stateless request may enter
    /// the PFlash compression path. The engine still owns the full policy:
    /// compatibility checks, memory guard, hard-keep spans, adaptive scoring,
    /// high-retention skip in `auto`, sparse prefill, and dSpark dispatch all
    /// remain inside `pflash_compress_if_eligible`.
    #[must_use]
    pub fn pflash_can_run_stateless_for_prompt(&self, prompt_tokens: &[u32]) -> bool {
        if self.prefill_drafter.is_none() {
            return false;
        }

        match self.prefill_compression {
            PrefillCompressionMode::Off => false,
            PrefillCompressionMode::Auto => prompt_tokens.len() >= self.prefill_threshold,
            PrefillCompressionMode::Always => true,
        }
    }

    /// Load a model and tokenizer from a directory.
    pub fn load<P: AsRef<Path>>(
        dir: P,
        kv_cache_config: KvCacheConfig,
        tuning: MlxRuntimeTuning,
        raise_wired_limit: bool,
        disk_prefix_dir: Option<&Path>,
        disk_prefix_budget: u64,
        disable_vision: bool,
    ) -> Result<Self, EngineError> {
        // `disable_vision` is a no-op on nightly (deferred): nightly's
        // `model_loader::load_model` keeps its single-argument signature and
        // loads vision-capable checkpoints with their vision tower (see
        // model_loader.rs). The parameter is retained so the state/main call
        // chain stays shape-compatible.
        let _ = disable_vision;
        // Preserve this adapter's existing file-path argument semantics while
        // forwarding its byte ceiling to the same disk prefix cache implementation.
        let disk_cache_config = disk_prefix_dir.map(|path| DiskPrefixCacheConfig {
            disk_path: path.to_path_buf(),
            max_disk_bytes: disk_prefix_budget,
            max_disk_blocks: DEFAULT_MAX_DISK_BLOCKS,
            min_tokens_to_persist: DEFAULT_MIN_TOKENS_TO_PERSIST,
        });
        Self::load_with_disk_cache(
            dir,
            kv_cache_config,
            tuning,
            raise_wired_limit,
            disk_cache_config,
        )
    }

    /// Load a model and tokenizer from a directory with an optional disk prefix
    /// cache (no `DFlash` drafter).
    pub fn load_with_disk_cache<P: AsRef<Path>>(
        dir: P,
        kv_cache_config: KvCacheConfig,
        tuning: MlxRuntimeTuning,
        raise_wired_limit: bool,
        disk_cache_config: Option<DiskPrefixCacheConfig>,
    ) -> Result<Self, EngineError> {
        Self::load_with_dflash(
            dir,
            kv_cache_config,
            tuning,
            raise_wired_limit,
            None,
            disk_cache_config,
            None,
            PrefillCompressionMode::Off,
            0.10,
            4096,
            32,
            13,
            8,
            PrefillScoreMode::Full,
            7,
            DEFAULT_PFLASH_KEEP_RATIO_MAX,
            DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
            DEFAULT_PFLASH_PLAN_CACHE,
            DEFAULT_PFLASH_PLAN_CACHE_ENTRIES,
            DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD,
            8192,
        )
    }

    /// Load a model with an optional `DFlash` speculative-decoding drafter and
    /// an optional disk prefix cache.
    ///
    /// The drafter path is taken from `dflash_path` when `Some`, otherwise from
    /// the `HIGGS_DFLASH_PATH` env var. When a drafter is present, `generate`
    /// dispatches to the block-diffusion draft-verify loop. `disk_cache_config`
    /// enables persisting prefix KV snapshots to disk; `None` keeps the cache
    /// memory-only.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn load_with_dflash<P: AsRef<Path>>(
        dir: P,
        kv_cache_config: KvCacheConfig,
        tuning: MlxRuntimeTuning,
        raise_wired_limit: bool,
        dflash_path: Option<&Path>,
        disk_cache_config: Option<DiskPrefixCacheConfig>,
        prefill_drafter_path: Option<&Path>,
        prefill_compression: PrefillCompressionMode,
        prefill_keep_ratio: f32,
        prefill_threshold: usize,
        prefill_chunk: usize,
        prefill_avgpool: usize,
        prefill_lookahead: usize,
        prefill_score_mode: PrefillScoreMode,
        prefill_exit_layer: usize,
        prefill_keep_ratio_max: f32,
        prefill_max_auto_prefill_ratio: f32,
        prefill_plan_cache: bool,
        prefill_plan_cache_entries: usize,
        prefill_suffix_identity_threshold: usize,
        session_max_suffix_prefill_tokens: usize,
    ) -> Result<Self, EngineError> {
        let optional_load_policy = higgs_models::progress::optional_load_policy();
        PFlashLoadSettings {
            prefill_drafter_configured: optional_load_policy
                == higgs_models::progress::OptionalLoadPolicy::Allow
                && prefill_drafter_path.is_some(),
            prefill_keep_ratio,
            prefill_chunk,
            prefill_avgpool,
            prefill_lookahead,
            prefill_score_mode,
            prefill_exit_layer,
            prefill_keep_ratio_max,
            prefill_max_auto_prefill_ratio,
            prefill_plan_cache,
            prefill_plan_cache_entries,
        }
        .validate()?;
        let model_dir = dir.as_ref();
        let model_name = derive_model_name(model_dir);
        let prefill_plan_cache_entries = prefill_plan_cache_entries.max(1);
        let session_max_suffix_prefill_tokens = session_max_suffix_prefill_tokens.max(1);

        tracing::info!(model_dir = %model_dir.display(), "Loading model");

        // `disable_vision` is a no-op on nightly (deferred): nightly's
        // `model_loader::load_model` keeps its single-argument signature and
        // loads vision-capable checkpoints with their vision tower. The `load`
        // entry keeps the parameter so the state/main call chain stays
        // shape-compatible.
        let model = model_loader::load_model(model_dir)?;
        let _ = model
            .make_cache_with_config(kv_cache_config)
            .map_err(EngineError::Mlx)?;
        let tokenizer = model_loader::load_tokenizer(model_dir)?;
        let image_marker = model.as_vision().map(VisionModel::image_marker_text);
        let template = ChatTemplateRenderer::try_from_model_dir(model_dir)?
            .map(|t| {
                crate::special_literals::SpecialLiterals::from_tokenizer(&tokenizer, image_marker)
                    .map(|literals| t.with_special_literals(literals))
            })
            .transpose()?;
        if template.is_none() {
            tracing::warn!("No chat template found; /v1/chat/completions will be unavailable");
        }

        // Some Qwen checkpoints (e.g. VibeThinker-3B) list only `<|endoftext|>`
        // in `eos_token_id`, but the chat template ends every turn with
        // `<|im_end|>`. Resolve the turn terminator from the tokenizer itself so
        // chat generation stops instead of running to max_tokens.
        let im_end_id = single_special_token_id(&tokenizer, "<|im_end|>");
        let base_eos = extract_eos_tokens(model_dir);
        if let Some(id) = im_end_id {
            if !base_eos.contains(&id) {
                tracing::info!(im_end = id, "Added <|im_end|> to EOS tokens from tokenizer");
            }
        }
        let eos_token_ids = with_chat_terminator(base_eos, im_end_id);

        // Control tokens that must never surface in decoded text (EOS + the
        // `<|…|>` chat-control delimiters + classic sentinels). Shared via `Arc`
        // with each request's streaming `IncrementalDetok` so streaming strips
        // identically to `decode_tokens`.
        let decode_skip_ids =
            std::sync::Arc::new(content_preserving_skip_ids(&tokenizer, &eos_token_ids));

        // Auto-detect thinking mode: Qwen3.5 models support <think> tags.
        // Override with HIGGS_ENABLE_THINKING=0/1, off/true, yes/no etc.
        let mut enable_thinking = std::env::var("HIGGS_ENABLE_THINKING")
            .ok()
            .as_deref()
            .map_or_else(
                || detect_thinking_support(model_dir),
                |v| {
                    parse_enabled_flag(Some(v))
                        .unwrap_or_else(|| detect_thinking_support(model_dir))
                },
            );

        // Resolve </think> token ID from the tokenizer. If the tokenizer
        // doesn't know this token, disable thinking to avoid injecting
        // out-of-vocab IDs into the embedding lookup.
        let think_close_token = tokenizer.encode("</think>", false).ok().and_then(|enc| {
            let ids = enc.get_ids();
            // Must encode to exactly one token to be usable as a forced stop.
            if let [single] = ids {
                Some(*single)
            } else {
                None
            }
        });
        if enable_thinking && think_close_token.is_none() {
            tracing::warn!("Tokenizer has no single </think> token; disabling thinking mode");
            enable_thinking = false;
        }
        if enable_thinking {
            tracing::info!(think_close_token, "Thinking mode enabled");
        }

        // Compute both request variants. A no-thinking override on a
        // thinking-capable model may remove `<think>\n` from the generation
        // prompt, so one load-time default is not a valid cache boundary.
        let gen_prompt_suffixes =
            template
                .as_ref()
                .map_or_else(GenerationPromptSuffixes::default, |tmpl| {
                    GenerationPromptSuffixes {
                        no_thinking: generation_prompt_suffix(tmpl, &tokenizer, false)
                            .unwrap_or_default(),
                        thinking: generation_prompt_suffix(tmpl, &tokenizer, true)
                            .unwrap_or_default(),
                    }
                });
        tracing::info!(
            no_thinking = gen_prompt_suffixes.no_thinking.len(),
            thinking = gen_prompt_suffixes.thinking.len(),
            default = gen_prompt_suffixes.for_request(enable_thinking).len(),
            "Proved request-specific generation prompt suffixes for prefix cache"
        );

        let experimental_paged_kv =
            experimental_paged_kv_enabled() && !matches!(&model, AnyModel::Qwen4(_));
        if experimental_paged_kv {
            tracing::info!(
                model_name = %model_name,
                eos_tokens = ?eos_token_ids,
                requested_mlx_profile = tuning.requested_profile().as_str(),
                effective_mlx_profile = tuning.resolved_profile().as_str(),
                chunked_prefill_threshold = tuning.chunked_prefill_threshold(),
                chunked_prefill_chunk_size = tuning.chunked_prefill_chunk_size(),
                clear_cache_after_prefill = tuning.clear_cache_after_prefill(),
                mtp_enabled = tuning.enable_mtp(),
                mtp_draft_n_max = tuning.mtp_draft_n_max(),
                paged_kv_target_mb = tuning.paged_kv_target_bytes() / (1024 * 1024),
                "Engine ready"
            );
        } else {
            tracing::info!(
                model_name = %model_name,
                eos_tokens = ?eos_token_ids,
                requested_mlx_profile = tuning.requested_profile().as_str(),
                effective_mlx_profile = tuning.resolved_profile().as_str(),
                chunked_prefill_threshold = tuning.chunked_prefill_threshold(),
                chunked_prefill_chunk_size = tuning.chunked_prefill_chunk_size(),
                clear_cache_after_prefill = tuning.clear_cache_after_prefill(),
                mtp_enabled = tuning.enable_mtp(),
                mtp_draft_n_max = tuning.mtp_draft_n_max(),
                "Engine ready"
            );
            tracing::debug!("Experimental paged KV disabled; session cache allocation skipped");
        }

        let (raw_num_kv_heads, raw_head_dim) = model
            .kv_cache_geometry()
            .map_err(|e| EngineError::Generation(format!("paged cache geometry: {e}")))?;
        let num_kv_heads = usize::try_from(raw_num_kv_heads)
            .map_err(|_| EngineError::Generation("paged cache num_kv_heads overflow".to_owned()))?;
        let head_dim = usize::try_from(raw_head_dim)
            .map_err(|_| EngineError::Generation("paged cache head_dim overflow".to_owned()))?;
        let paged_cache = experimental_paged_kv
            .then(|| {
                let num_blocks = estimate_paged_kv_blocks(
                    tuning.paged_kv_target_bytes(),
                    num_kv_heads,
                    head_dim,
                    DEFAULT_PAGED_KV_BLOCK_SIZE,
                );
                PagedKvCache::new(
                    num_blocks,
                    DEFAULT_PAGED_KV_BLOCK_SIZE,
                    num_kv_heads,
                    head_dim,
                )
                .map_err(|e| EngineError::Generation(format!("paged cache init: {e}")))
            })
            .transpose()?;

        // `draft_model` is family-routed: Inkling2 consumes the native VarLoop
        // 2DSD sidecar while every other target retains the established DFlash
        // loading path below.
        let is_inkling2_target = matches!(&model, AnyModel::Inkling2(_));
        let dflash_environment = std::env::var("HIGGS_DFLASH_PATH").ok();
        let draft_path = resolve_optional_dflash_path(
            dflash_path,
            dflash_environment.as_deref().filter(|_| !is_inkling2_target),
            higgs_models::progress::OptionalLoadPolicy::Allow,
        );
        let inkling2_2dsd = if is_inkling2_target {
            if let Some(dp) = draft_path.as_deref() {
                if let Some(optional_estimate) = begin_optional_model_load(
                    dp,
                    higgs_models::progress::OptionalModelKind::DFlash,
                )? {
                    let state = (|| -> Result<Inkling2DsdState, EngineError> {
                        tracing::info!(drafter = %dp.display(), "Loading native Inkling 2DSD drafter");
                        let drafter = load_inkling2_2dsd_drafter(dp).map_err(EngineError::Model)?;
                        let AnyModel::Inkling2(target) = &model else {
                            return Err(EngineError::Generation(
                                "Inkling 2DSD target is not Inkling2".to_owned(),
                            ));
                        };
                        Inkling2DsdDecode::validate_target(target, &drafter)
                            .map_err(EngineError::Mlx)?;
                        Ok(Inkling2DsdState {
                            drafter: Mutex::new(drafter),
                        })
                    })();
                    match state {
                        Ok(state) => {
                            let disposition = retain_optional_model_load(
                                optional_estimate,
                                higgs_models::progress::OptionalModelKind::DFlash,
                            )?;
                            if disposition
                                == higgs_models::progress::OptionalModelDisposition::Retained
                            {
                                tracing::info!(drafter = %dp.display(), "Native Inkling 2DSD enabled");
                                Some(state)
                            } else {
                                drop(state);
                                maybe_clear_mlx_cache(true, "discarded optional Inkling 2DSD load");
                                None
                            }
                        }
                        Err(error) if optional_model_error_is_suppressed(&error) => {
                            discard_optional_model_load(
                                optional_estimate,
                                higgs_models::progress::OptionalModelKind::DFlash,
                            )?;
                            maybe_clear_mlx_cache(true, "discarded optional Inkling 2DSD load");
                            None
                        }
                        Err(error) => {
                            discard_optional_model_load(
                                optional_estimate,
                                higgs_models::progress::OptionalModelKind::DFlash,
                            )?;
                            maybe_clear_mlx_cache(true, "discarded optional Inkling 2DSD load");
                            return Err(error);
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // DFlash speculative decoding: load the drafter from the explicit path
        // or HIGGS_DFLASH_PATH. Inkling2 uses the native sidecar above instead.
        let dflash = if is_inkling2_target || matches!(&model, AnyModel::Qwen4(_)) {
            None
        } else if let Some(dp) = draft_path {
            if let Some(optional_estimate) =
                begin_optional_model_load(&dp, higgs_models::progress::OptionalModelKind::DFlash)?
            {
                let state = (|| -> Result<DFlashState, EngineError> {
                    tracing::info!(drafter = %dp.display(), "Loading DFlash drafter");
                    let drafter = model_loader::load_dflash_drafter(&dp, model_dir)?;
                    validate_dspark_target(&model, &drafter.config)?;
                    let tap_layers = drafter.config.target_layer_ids().to_vec();
                    // Decode block size: HIGGS_DFLASH_BLOCK_SIZE overrides the
                    // trained block_size, clamped to [1, trained]. Smaller blocks
                    // amortize the per-round verify + lm_head cost better when the
                    // accept length plateaus below the trained block.
                    let trained_block = drafter.config.block_size;
                    let block_size = if drafter.config.is_dspark() {
                        // Prism's log-SNR pattern and Markov head are trained for
                        // the checkpoint's fixed block; match the public runtime.
                        trained_block
                    } else {
                        let raw = std::env::var("HIGGS_DFLASH_BLOCK_SIZE").ok();
                        resolve_dflash_block_size_override(raw.as_deref())
                            .map_or(trained_block, |v| v.min(trained_block))
                    };
                    let draft_cap = if drafter.config.is_dspark() {
                        let tuned_default = trained_block;
                        let raw = std::env::var("HIGGS_DSPARK_DRAFT_CAP").ok();
                        resolve_dspark_draft_cap_override(raw.as_deref())
                            .map_or(tuned_default, |v| v.min(trained_block))
                    } else {
                        trained_block
                    };
                    let dspark_target_head = drafter.config.is_dspark()
                        && (drafter.config.reuse_target_head()
                            || std::env::var("HIGGS_DSPARK_TARGET_HEAD").is_ok_and(|v| v != "0"));
                    let target_is_bonsai_lowbit = model.is_target_1bit() || model.is_target_2bit();
                    let verify_mode_raw = std::env::var("HIGGS_DFLASH_VERIFY_MODE").ok();
                    // Bonsai low-bit targets have validated block-verifier defaults:
                    // Q1 through the AC-gated row4 release benchmark and Q2 through
                    // the exact ternary row2/head path. Non-Bonsai dSpark sidecars
                    // still fail closed to CanonicalS1 unless explicitly opted in.
                    let verify_mode_raw = verify_mode_raw.or_else(|| {
                        if drafter.config.is_dspark() && target_is_bonsai_lowbit {
                            Some("block".to_owned())
                        } else {
                            None
                        }
                    });
                    let requested_verify_mode = DFlashVerifyMode::for_drafter(
                        drafter.config.is_dspark(),
                        verify_mode_raw.as_deref(),
                    );
                    let verify_rows = draft_cap.checked_add(1).ok_or_else(|| {
                        EngineError::Generation("dSpark verify row count overflow".to_owned())
                    })?;
                    let verify_mode = if drafter.config.is_dspark()
                        && requested_verify_mode == DFlashVerifyMode::BatchedTape
                    {
                        let AnyModel::Qwen3Next(target) = &model else {
                            return Err(EngineError::Generation(
                                "dSpark target is not Qwen3Next".to_owned(),
                            ));
                        };
                        let domain = target.validate_dflash_block_domain(verify_rows);
                        if let Err(reason) = domain {
                            tracing::warn!(
                                %reason,
                                verify_rows,
                                "dSpark block verifier is outside its exact model domain; using canonical S=1"
                            );
                            DFlashVerifyMode::CanonicalS1
                        } else {
                            requested_verify_mode
                        }
                    } else {
                        requested_verify_mode
                    };
                    let is_dspark = drafter.config.is_dspark();
                    let mask_token_id = drafter.config.mask_token_id();
                    tracing::info!(
                        tap_layers = ?tap_layers,
                        block_size,
                        draft_cap,
                        dspark_target_head,
                        ?verify_mode,
                        mask_token_id,
                        "DFlash drafter loaded — speculative decoding enabled"
                    );
                    Ok(DFlashState {
                        drafter: Mutex::new(drafter),
                        tap_layers,
                        block_size,
                        draft_cap,
                        is_dspark,
                        dspark_target_head,
                        verify_mode,
                        mask_token_id,
                    })
                })();
                match state {
                    Ok(state) => {
                        let disposition = retain_optional_model_load(
                            optional_estimate,
                            higgs_models::progress::OptionalModelKind::DFlash,
                        )?;
                        if disposition == higgs_models::progress::OptionalModelDisposition::Retained
                        {
                            Some(state)
                        } else {
                            drop(state);
                            maybe_clear_mlx_cache(true, "discarded optional DFlash load");
                            None
                        }
                    }
                    Err(error) if optional_model_error_is_suppressed(&error) => {
                        discard_optional_model_load(
                            optional_estimate,
                            higgs_models::progress::OptionalModelKind::DFlash,
                        )?;
                        maybe_clear_mlx_cache(true, "discarded optional DFlash load");
                        None
                    }
                    Err(error) => {
                        discard_optional_model_load(
                            optional_estimate,
                            higgs_models::progress::OptionalModelKind::DFlash,
                        )?;
                        maybe_clear_mlx_cache(true, "discarded optional DFlash load");
                        return Err(error);
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        if dflash.is_some() {
            higgs_models::progress::record_dflash_loaded();
        }

        let current_optional_policy = higgs_models::progress::optional_load_policy();
        let mut prefill_mode = match current_optional_policy {
            higgs_models::progress::OptionalLoadPolicy::Allow => prefill_compression,
            higgs_models::progress::OptionalLoadPolicy::Suppress => PrefillCompressionMode::Off,
        };
        let prefill_drafter_path = match current_optional_policy {
            higgs_models::progress::OptionalLoadPolicy::Allow => prefill_drafter_path,
            higgs_models::progress::OptionalLoadPolicy::Suppress => None,
        };
        let prefill_drafter = if prefill_mode == PrefillCompressionMode::Off {
            None
        } else if let Some(path) = prefill_drafter_path {
            let optional_estimate = begin_optional_model_load(
                path,
                higgs_models::progress::OptionalModelKind::PrefillDrafter,
            )?;
            if let Some(optional_estimate) = optional_estimate {
                match model_loader::load_model(path) {
                    Ok(drafter) => {
                        if let AnyModel::Transformer(ref transformer) = drafter {
                            let scorer_model_type = transformer.model_type().to_owned();
                            let disposition = retain_optional_model_load(
                                optional_estimate,
                                higgs_models::progress::OptionalModelKind::PrefillDrafter,
                            )?;
                            if disposition
                                == higgs_models::progress::OptionalModelDisposition::Retained
                            {
                                tracing::info!(
                                    drafter = %path.display(),
                                    scorer_model_type,
                                    mode = ?prefill_mode,
                                    score_mode = ?prefill_score_mode,
                                    keep_ratio = prefill_keep_ratio,
                                    "PFlash prefill drafter loaded — compressive-prefill scorer armed"
                                );
                                Some(std::sync::Arc::new(Mutex::new(drafter)))
                            } else {
                                drop(drafter);
                                maybe_clear_mlx_cache(
                                    true,
                                    "discarded optional prefill drafter load",
                                );
                                prefill_mode = PrefillCompressionMode::Off;
                                None
                            }
                        } else {
                            let loaded_model = any_model_variant_name(&drafter);
                            drop(drafter);
                            discard_optional_model_load(
                                optional_estimate,
                                higgs_models::progress::OptionalModelKind::PrefillDrafter,
                            )?;
                            maybe_clear_mlx_cache(true, "discarded optional prefill drafter load");
                            tracing::warn!(
                                drafter = %path.display(),
                                loaded_model,
                                "PFlash prefill_drafter must be a dense Transformer scorer; disabling prefill compression"
                            );
                            prefill_mode = PrefillCompressionMode::Off;
                            None
                        }
                    }
                    Err(error) if optional_model_error_is_suppressed(&error) => {
                        discard_optional_model_load(
                            optional_estimate,
                            higgs_models::progress::OptionalModelKind::PrefillDrafter,
                        )?;
                        maybe_clear_mlx_cache(true, "discarded optional prefill drafter load");
                        prefill_mode = PrefillCompressionMode::Off;
                        None
                    }
                    Err(error) if optional_model_error_is_capacity(&error) => {
                        return Err(error);
                    }
                    Err(error) => {
                        discard_optional_model_load(
                            optional_estimate,
                            higgs_models::progress::OptionalModelKind::PrefillDrafter,
                        )?;
                        maybe_clear_mlx_cache(true, "discarded optional prefill drafter load");
                        tracing::warn!(
                            drafter = %path.display(),
                            error = %error,
                            "Failed to load prefill drafter; falling back to uncompressed prefill"
                        );
                        prefill_mode = PrefillCompressionMode::Off;
                        None
                    }
                }
            } else {
                prefill_mode = PrefillCompressionMode::Off;
                None
            }
        } else {
            if prefill_mode != PrefillCompressionMode::Off {
                tracing::warn!(
                    mode = ?prefill_mode,
                    "Prefill compression requested but prefill_drafter is not set; disabling prefill compression"
                );
            }
            prefill_mode = PrefillCompressionMode::Off;
            None
        };
        if prefill_drafter.is_some() {
            higgs_models::progress::record_prefill_drafter_loaded();
        }

        // The process-global wired-limit mutation cannot be rolled back. Keep
        // it after strict target and optional-sidecar admission/loading so any
        // definite rejection leaves the previous process setting untouched.
        set_wired_limit_to_max(raise_wired_limit);

        // The disk format stores KV and GDN, but omits Qwen4 PLE and indexer state.
        let disk_cache_config = disk_cache_config.filter(|_| !matches!(&model, AnyModel::Qwen4(_)));
        let mut prefix_cache = disk_cache_config
            .map_or_else(
                || DiskPrefixCache::memory_only(DEFAULT_PREFIX_CACHE_SIZE, DEFAULT_BLOCK_SIZE),
                |config| match DiskPrefixCache::new(
                    DEFAULT_PREFIX_CACHE_SIZE,
                    DEFAULT_BLOCK_SIZE,
                    config,
                    num_kv_heads,
                    head_dim,
                ) {
                    Ok(cache) => cache,
                    Err(error) => {
                        tracing::warn!(
                            error = %error,
                            "Failed to initialize disk prefix cache; falling back to memory-only cache"
                        );
                        DiskPrefixCache::memory_only(DEFAULT_PREFIX_CACHE_SIZE, DEFAULT_BLOCK_SIZE)
                    }
                },
            )
            .with_max_bytes(kv_cache_config.kv_cache_bytes);
        prefix_cache.set_paired_idle_ttl(
            (kv_cache_config.retained_idle_secs > 0)
                .then(|| std::time::Duration::from_secs(kv_cache_config.retained_idle_secs)),
        );

        let clover = model.clover_args().map(|args| CloverDiffusion {
            block_size: usize::try_from(args.block_size).unwrap_or(32),
            trained_block_size: usize::try_from(args.block_size).unwrap_or(32),
            threshold: args.threshold,
            mask_token_id: args.mask_token_id,
            pad_token_id: read_pad_token_id(model_dir),
            penalties: higgs_models::clover::CloverPenalties::from_model_dir(model_dir),
        });
        let is_vlm = model.is_vlm();
        // `AnyModel::image_size` was folded into `VisionCapabilities.image_sizes`
        // on the merged models crate; take the primary encoder size when the
        // model has vision, `None` otherwise.
        let vlm_image_size = model
            .as_vision()
            .and_then(|v| v.vision_capabilities().image_sizes.first().copied());

        Ok(Self {
            model: Mutex::new(model),
            prefix_cache: Mutex::new(prefix_cache),
            paged_cache: paged_cache.map(Mutex::new),
            scheduler: Mutex::new(RoundRobinScheduler::new()),
            sessions: Mutex::new(std::collections::HashMap::new()),
            retained: Mutex::new(std::collections::HashMap::new()),
            retained_reservations: Mutex::new(RetainedReservations::default()),
            session_locks: Mutex::new(std::collections::HashMap::new()),
            cache_metrics: CacheMetrics::default(),
            tokenizer,
            template,
            model_name,
            is_vlm,
            vlm_image_size,
            eos_token_ids,
            decode_skip_ids,
            enable_thinking,
            think_close_token,
            gen_prompt_suffixes,
            capacity_retained_bytes: std::sync::atomic::AtomicUsize::new(
                kv_cache_config.max_retained_bytes,
            ),
            kv_cache_config,
            tuning,
            dflash,
            inkling2_2dsd,
            clover,
            prefill_drafter,
            prefill_compression: prefill_mode,
            prefill_keep_ratio,
            prefill_threshold,
            prefill_chunk,
            prefill_avgpool,
            prefill_lookahead,
            prefill_score_mode,
            prefill_exit_layer,
            prefill_keep_ratio_max,
            prefill_max_auto_prefill_ratio,
            prefill_plan_cache,
            prefill_plan_cache_entries,
            prefill_suffix_identity_threshold,
            session_max_suffix_prefill_tokens,
            pflash_plan_cache: Mutex::new(PFlashPlanCache::default()),
            last_dflash_accepts: Mutex::new(Vec::new()),
            last_dflash_draft_matches: Mutex::new(Vec::new()),
            last_dflash_draft_counts: Mutex::new(Vec::new()),
            last_ar_timing: Mutex::new(None),
            last_dflash_timing: Mutex::new(None),
        })
    }

    /// Get the model name.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Number of conversations holding a retained live KV cache.
    pub fn retained_session_count(&self) -> usize {
        lock_or_recover(&self.retained).len()
    }


    pub fn record_required_continuation_miss(&self) {
        self.cache_metrics
            .required_continuation_misses
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Count a stateless (no session routing) request whose prompt was large
    /// enough that its cold prefill cost deserved a warning.
    pub fn record_stateless_large_prefill(&self) {
        self.cache_metrics
            .stateless_large_prefills
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Lease an existing retained session against idle eviction. Count and byte
    /// limits remain hard and may still evict it.
    pub fn lease_retained_session(&self, session_id: u64, ttl: std::time::Duration) -> bool {
        if ttl.is_zero() {
            return false;
        }
        let ttl = ttl.min(std::time::Duration::from_secs(300));
        let session_lock = self.session_lock_for(session_id);
        let _session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(expiry) = std::time::Instant::now().checked_add(ttl) else {
            return false;
        };
        let reservations = lock_or_recover(&self.retained_reservations);
        if !reservations.owners.is_empty() && !reservations.is_reserved(session_id) {
            return false;
        }
        let mut retained = lock_or_recover(&self.retained);
        let Some(entry) = retained.get_mut(&session_id) else {
            return false;
        };
        entry.lease_expires_at = Some(expiry);
        true
    }

    #[must_use]
    pub fn active_retained_lease_count(&self) -> usize {
        let now = std::time::Instant::now();
        lock_or_recover(&self.retained)
            .values()
            .filter(|entry| entry.lease_expires_at.is_some_and(|expiry| expiry > now))
            .count()
    }

    /// Snapshot of cache effectiveness (hit rate, prefill saved, evictions,
    /// resident sizes) for observability / the `/metrics` endpoint.
    pub fn cache_stats(&self) -> CacheStats {
        let (retained_sessions, retained_bytes, active_leases, retained_paired) = {
            let retained = lock_or_recover(&self.retained);
            let now = std::time::Instant::now();
            (
                retained.len(),
                retained.values().fold(0usize, |total, entry| {
                    total.saturating_add(entry.state.estimated_bytes())
                }),
                retained
                    .values()
                    .filter(|entry| entry.lease_expires_at.is_some_and(|expiry| expiry > now))
                    .count(),
                retained_paired_stats(&retained),
            )
        };
        let (radix_entries, paired_radix, radix_bytes) = {
            let mut prefix_cache = lock_or_recover(&self.prefix_cache);
            prefix_cache.evict_idle_paired();
            (
                prefix_cache.len(),
                prefix_cache.paired_stats(),
                prefix_cache.radix_byte_stats(),
            )
        };
        CacheStats {
            radix_lookups: self.cache_metrics.radix_lookups.load(Ordering::Relaxed),
            radix_hits: self.cache_metrics.radix_hits.load(Ordering::Relaxed),
            paired_radix_lookups: self
                .cache_metrics
                .paired_radix_lookups
                .load(Ordering::Relaxed),
            paired_radix_hits: self.cache_metrics.paired_radix_hits.load(Ordering::Relaxed),
            prefill_saved_tokens: self
                .cache_metrics
                .prefill_saved_tokens
                .load(Ordering::Relaxed),
            pflash_attempts: self.cache_metrics.pflash_attempts.load(Ordering::Relaxed),
            pflash_used: self.cache_metrics.pflash_used.load(Ordering::Relaxed),
            pflash_fallbacks: self.cache_metrics.pflash_fallbacks.load(Ordering::Relaxed),
            pflash_skipped_unprofitable: self
                .cache_metrics
                .pflash_skipped_unprofitable
                .load(Ordering::Relaxed),
            pflash_plan_cache_hits: self
                .cache_metrics
                .pflash_plan_cache_hits
                .load(Ordering::Relaxed),
            pflash_last_source_tokens: self
                .cache_metrics
                .pflash_last_source_tokens
                .load(Ordering::Relaxed),
            pflash_last_kept_tokens: self
                .cache_metrics
                .pflash_last_kept_tokens
                .load(Ordering::Relaxed),
            pflash_last_cache_prefix_tokens: self
                .cache_metrics
                .pflash_last_cache_prefix_tokens
                .load(Ordering::Relaxed),
            pflash_last_suffix_tokens: self
                .cache_metrics
                .pflash_last_suffix_tokens
                .load(Ordering::Relaxed),
            pflash_last_request_tail_tokens: self
                .cache_metrics
                .pflash_last_request_tail_tokens
                .load(Ordering::Relaxed),
            pflash_last_score_ms: self
                .cache_metrics
                .pflash_last_score_ms
                .load(Ordering::Relaxed),
            pflash_last_select_ms: self
                .cache_metrics
                .pflash_last_select_ms
                .load(Ordering::Relaxed),
            pflash_last_total_ms: self
                .cache_metrics
                .pflash_last_total_ms
                .load(Ordering::Relaxed),
            pflash_last_effective_keep_ratio_ppm: self
                .cache_metrics
                .pflash_last_effective_keep_ratio_ppm
                .load(Ordering::Relaxed),
            continuations: self.cache_metrics.continuations.load(Ordering::Relaxed),
            session_prompt_traces: self
                .cache_metrics
                .session_prompt_traces
                .load(Ordering::Relaxed),
            session_prompt_prefix_misses: self
                .cache_metrics
                .session_prompt_prefix_misses
                .load(Ordering::Relaxed),
            session_prompt_boundary_splices: self
                .cache_metrics
                .session_prompt_boundary_splices
                .load(Ordering::Relaxed),
            session_bootstrap_exact: self
                .cache_metrics
                .session_bootstrap_exact
                .load(Ordering::Relaxed),
            session_bootstrap_pflash: self
                .cache_metrics
                .session_bootstrap_pflash
                .load(Ordering::Relaxed),
            session_last_prompt_tokens: self
                .cache_metrics
                .session_last_prompt_tokens
                .load(Ordering::Relaxed),
            session_last_retained_tokens: self
                .cache_metrics
                .session_last_retained_tokens
                .load(Ordering::Relaxed),
            session_last_candidate_tokens: self
                .cache_metrics
                .session_last_candidate_tokens
                .load(Ordering::Relaxed),
            session_last_suffix_tokens: self
                .cache_metrics
                .session_last_suffix_tokens
                .load(Ordering::Relaxed),
            session_last_common_prefix_tokens: self
                .cache_metrics
                .session_last_common_prefix_tokens
                .load(Ordering::Relaxed),
            session_last_divergence_token_plus_one: self
                .cache_metrics
                .session_last_divergence_token_plus_one
                .load(Ordering::Relaxed),
            session_last_tool_result_messages: self
                .cache_metrics
                .session_last_tool_result_messages
                .load(Ordering::Relaxed),
            session_last_tool_result_bytes: self
                .cache_metrics
                .session_last_tool_result_bytes
                .load(Ordering::Relaxed),
            session_last_tool_result_largest_bytes: self
                .cache_metrics
                .session_last_tool_result_largest_bytes
                .load(Ordering::Relaxed),
            sessions_evicted: self.cache_metrics.sessions_evicted.load(Ordering::Relaxed),
            retention_oversized_drops: self
                .cache_metrics
                .retention_oversized_drops
                .load(Ordering::Relaxed),
            retention_last_oversized_bytes: usize::try_from(
                self.cache_metrics
                    .retention_last_oversized_bytes
                    .load(Ordering::Relaxed),
            )
            .unwrap_or(usize::MAX),
            retention_last_oversized_tokens: usize::try_from(
                self.cache_metrics
                    .retention_last_oversized_tokens
                    .load(Ordering::Relaxed),
            )
            .unwrap_or(usize::MAX),
            retained_bytes_limit: self.capacity_retained_bytes.load(Ordering::Acquire),
            retained_sessions,
            retained_bytes,
            active_leases,
            expired_leases: self.cache_metrics.expired_leases.load(Ordering::Relaxed),
            broken_leases: self.cache_metrics.broken_leases.load(Ordering::Relaxed),
            prefill_only_requests: self
                .cache_metrics
                .prefill_only_requests
                .load(Ordering::Relaxed),
            required_continuation_misses: self
                .cache_metrics
                .required_continuation_misses
                .load(Ordering::Relaxed),
            stateless_large_prefills: self
                .cache_metrics
                .stateless_large_prefills
                .load(Ordering::Relaxed),
            retained_paired_sessions: retained_paired.entries,
            retained_paired_target_bytes: retained_paired.target_bytes,
            retained_paired_dflash_bytes: retained_paired.dflash_bytes,
            radix_entries,
            radix_resident_bytes: radix_bytes.resident_bytes,
            radix_logical_bytes: radix_bytes.logical_bytes,
            paired_radix_entries: paired_radix.entries,
            paired_radix_target_bytes: paired_radix.target_bytes,
            paired_radix_dflash_bytes: paired_radix.dflash_bytes,
        }
    }

    /// Record session prompt/cache reconciliation diagnostics.
    fn record_session_prompt_trace(&self, trace: SessionPromptTraceMetrics) {
        self.cache_metrics
            .session_prompt_traces
            .fetch_add(1, Ordering::Relaxed);
        if trace.divergence_token.is_some() {
            self.cache_metrics
                .session_prompt_prefix_misses
                .fetch_add(1, Ordering::Relaxed);
        }
        if trace.boundary_splice {
            self.cache_metrics
                .session_prompt_boundary_splices
                .fetch_add(1, Ordering::Relaxed);
        }
        match trace.outcome {
            SessionPromptTraceOutcome::Continued => {}
            SessionPromptTraceOutcome::ExactBootstrap => {
                self.cache_metrics
                    .session_bootstrap_exact
                    .fetch_add(1, Ordering::Relaxed);
            }
            SessionPromptTraceOutcome::PFlashBootstrap => {
                self.cache_metrics
                    .session_bootstrap_pflash
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        self.cache_metrics.session_last_prompt_tokens.store(
            u64::try_from(trace.prompt_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.session_last_retained_tokens.store(
            u64::try_from(trace.retained_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.session_last_candidate_tokens.store(
            u64::try_from(trace.candidate_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.session_last_suffix_tokens.store(
            u64::try_from(trace.suffix_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.session_last_common_prefix_tokens.store(
            u64::try_from(trace.common_prefix_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics
            .session_last_divergence_token_plus_one
            .store(
                trace
                    .divergence_token
                    .and_then(|idx| idx.checked_add(1))
                    .and_then(|idx| u64::try_from(idx).ok())
                    .unwrap_or(0),
                Ordering::Relaxed,
            );
        self.cache_metrics.session_last_tool_result_messages.store(
            u64::try_from(trace.tool_result_messages).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.session_last_tool_result_bytes.store(
            u64::try_from(trace.tool_result_bytes).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics
            .session_last_tool_result_largest_bytes
            .store(
                u64::try_from(trace.tool_result_largest_bytes).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
    }

    /// Number of stored prefixes in the radix prefix cache. Observability hook
    /// (and a test seam for proving prefix reuse actually happened).
    pub fn prefix_cache_len(&self) -> usize {
        lock_or_recover(&self.prefix_cache).len()
    }

    /// Apply the registry's per-model shares of the process cache envelope.
    pub fn apply_capacity_cache_limits(
        &self,
        retained_bytes: usize,
        prefix_bytes: usize,
        policy: CachePressurePolicy,
    ) -> Result<(), usize> {
        let mutation = apply_retained_capacity_limit_atomic(
            &self.retained_reservations,
            &self.retained,
            &self.capacity_retained_bytes,
            retained_bytes,
            policy,
        )?;
        self.record_retention_mutation(mutation);
        lock_or_recover(&self.prefix_cache).set_capacity_max_bytes(prefix_bytes);
        Ok(())
    }

    /// Admission-only reclamation holds the retained-cache lock across lease
    /// observation and eviction, so a concurrent lease cannot be invalidated
    /// between a snapshot and the actual removal. The returned byte count is
    /// the live leased floor the registry must acknowledge before retrying.
    pub fn reclaim_unleased_retained_for_capacity(&self, prefix_bytes: usize) -> usize {
        let (mutation, retained_bytes) = {
            let reservations = lock_or_recover(&self.retained_reservations);
            let reserved_ids = reservations.reserved_ids();
            let mut retained = lock_or_recover(&self.retained);
            let mutation = enforce_retained_byte_limit(
                &mut retained,
                &reserved_ids,
                0,
                CachePressurePolicy::Admission,
            );
            let retained_bytes = retained.values().fold(0usize, |sum, entry| {
                sum.saturating_add(entry.state.estimated_bytes())
            });
            self.capacity_retained_bytes
                .store(retained_bytes, Ordering::Release);
            (mutation, retained_bytes)
        };
        self.record_retention_mutation(mutation);
        lock_or_recover(&self.prefix_cache).set_capacity_max_bytes(prefix_bytes);
        retained_bytes
    }

    fn record_retention_mutation(&self, mutation: RetentionMutation) {
        self.cache_metrics.sessions_evicted.fetch_add(
            u64::try_from(mutation.evicted).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.expired_leases.fetch_add(
            u64::try_from(mutation.expired_leases).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.broken_leases.fetch_add(
            u64::try_from(mutation.broken_leases).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }

    /// Drop every entry in the radix prefix cache, forcing the next generation
    /// to prefill densely from scratch. Lets a caller establish a cold baseline.
    pub fn clear_prefix_cache(&self) {
        lock_or_recover(&self.prefix_cache).clear();
    }

    /// The exact token sequence the retained KV cache for `session_id` covers
    /// (prompt + generated), or `None` if nothing is retained. This is the
    /// ground truth the continuation guard ([`continuation_prior_len`]) matches
    /// against — exposed so callers can build a genuine token-prefix extension
    /// for the next turn without round-tripping generated text through the
    /// tokenizer (BPE detok→retok is not always stable).
    ///
    /// [`continuation_prior_len`]: continuation_prior_len
    pub fn retained_session_tokens(&self, session_id: u64) -> Option<Vec<u32>> {
        lock_or_recover(&self.retained)
            .get(&session_id)
            .map(|kept| kept.state.tokens().to_vec())
    }

    /// Count and explain a required continuation that cannot run as an exact
    /// retained-prefix continuation. Logged because the client only sees
    /// "unavailable": 2026-10-01's 38K-token LargeSuffix miss was invisible.
    fn required_continuation_miss(
        &self,
        session_id: u64,
        strategy: SessionPrefillStrategy,
        retained_tokens: Option<&[u32]>,
        candidate_tokens: usize,
    ) -> EngineError {
        self.cache_metrics
            .required_continuation_misses
            .fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            session_id,
            ?strategy,
            retained_tokens = retained_tokens.map(<[u32]>::len),
            candidate_tokens,
            max_suffix_prefill_tokens = self.session_max_suffix_prefill_tokens,
            "required continuation cannot continue the retained session"
        );
        EngineError::RetainedSessionUnavailable(session_id)
    }

    /// Reject and forget a retained entry whose exact token identity cannot
    /// continue the canonical request. A present-but-diverged cache is not a
    /// cold-cache miss: silently bootstrapping it can turn a cheap suffix turn
    /// into an unbounded full-context prefill.
    fn reject_diverged_retained_session(
        &self,
        session_id: u64,
        retained_tokens: Option<&[u32]>,
        candidate_tokens: &[u32],
        run_mode: SessionRunMode,
    ) -> Result<(), EngineError> {
        let Some(retained_tokens) = retained_tokens else {
            return Ok(());
        };
        if retained_continuation_prior_len(retained_tokens, candidate_tokens, run_mode).is_some() {
            return Ok(());
        }

        let reason = continuation_reject_reason(retained_tokens, candidate_tokens);
        let common_prefix_tokens = common_prefix_token_len(retained_tokens, candidate_tokens);
        let diagnostic =
            token_divergence_diagnostic(retained_tokens, candidate_tokens, common_prefix_tokens, 8);
        let invalidated = {
            let mut retained = lock_or_recover(&self.retained);
            let still_same = retained
                .get(&session_id)
                .is_some_and(|entry| entry.state.tokens() == retained_tokens);
            still_same && retained.remove(&session_id).is_some()
        };
        tracing::warn!(
            session_id,
            reason,
            invalidated,
            retained_tokens = retained_tokens.len(),
            candidate_tokens = candidate_tokens.len(),
            common_prefix_tokens,
            retained_sha256 = %diagnostic.retained_sha256,
            candidate_prefix_sha256 = %diagnostic.candidate_prefix_sha256,
            "retained session identity rejected before prefill"
        );
        Err(EngineError::RetainedSessionUnavailable(session_id))
    }

    /// Length of the token prefix `prompt_tokens` shares with the retained
    /// session state, or `None` when nothing is retained. This is the
    /// race-safe fact capacity admission charges as already cached; it must
    /// be revalidated at worker acceptance because a lease eviction or drop
    /// between admission and generation would make the real prefill larger
    /// than the reservation.
    pub fn retained_session_prefix_len(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
    ) -> Option<usize> {
        lock_or_recover(&self.retained)
            .get(&session_id)
            .map(|kept| {
                kept.state
                    .tokens()
                    .iter()
                    .zip(prompt_tokens)
                    .take_while(|(retained, prompt)| retained == prompt)
                    .count()
            })
    }

    /// Exact retained state published for one session after generation.
    pub fn retained_session_receipt(&self, session_id: u64) -> Option<(usize, usize)> {
        lock_or_recover(&self.retained)
            .get(&session_id)
            .map(|kept| (kept.state.tokens().len(), kept.state.estimated_bytes()))
    }

    fn retained_prompt_source_for_tokens(
        &self,
        session_id: u64,
        retained_tokens: &[u32],
    ) -> RetainedPromptSource {
        lock_or_recover(&self.retained)
            .get(&session_id)
            .filter(|kept| kept.state.tokens() == retained_tokens)
            .map_or(RetainedPromptSource::GeneratedAssistantReplay, |kept| {
                kept.source
            })
    }

    fn prefill_publication_source(&self, session_id: u64) -> RetainedPromptSource {
        // A fresh prefill-only request publishes route-canonical tokens. When
        // it extends an older generated-assistant cache, preserve that older
        // replay contract conservatively: the routed candidate may already
        // contain a text-reconciled suffix and must not be relabeled canonical.
        lock_or_recover(&self.retained)
            .get(&session_id)
            .map_or(RetainedPromptSource::CanonicalPrefill, |kept| kept.source)
    }

    pub const fn session_max_suffix_prefill_tokens(&self) -> usize {
        self.session_max_suffix_prefill_tokens
    }

    fn session_lock_for(&self, session_id: u64) -> std::sync::Arc<Mutex<()>> {
        std::sync::Arc::clone(
            lock_or_recover(&self.session_locks)
                .entry(session_id)
                .or_default(),
        )
    }

    #[cfg(test)]
    fn inject_post_admission_hard_eviction_for_test(&self, session_id: u64) {
        if REQUIRED_POST_ADMISSION_EVICT_SESSION
            .compare_exchange(session_id, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        for other_session_id in [session_id.wrapping_add(1), session_id.wrapping_add(2)] {
            self.stash_retained(
                other_session_id,
                RetainedState::target_only_unchecked_for_test(AnyCache::KV(Vec::new()), Vec::new()),
                false,
            );
        }
    }

    /// Drop a conversation's retained KV cache, freeing its KV memory.
    pub fn drop_retained_session(&self, session_id: u64) -> bool {
        let session_lock = self.session_lock_for(session_id);
        let _session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reservation_removed =
            lock_or_recover(&self.retained_reservations).remove_session(session_id);
        lock_or_recover(&self.retained)
            .remove(&session_id)
            .is_some()
            || reservation_removed
    }

    /// Best-effort release for the eager-reclaim endpoint; busy sessions stay retained.
    pub fn try_drop_retained_session(&self, session_id: u64) -> bool {
        let session_lock = self.session_lock_for(session_id);
        let _session_guard = match session_lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        let reservation_removed =
            lock_or_recover(&self.retained_reservations).remove_session(session_id);
        lock_or_recover(&self.retained)
            .remove(&session_id)
            .is_some()
            || reservation_removed
    }

    /// Exclusively reserve the bounded retained pool before seed inference.
    /// The current V2 contract advertises one guaranteed session, so a second
    /// reservation fails closed instead of overcommitting live KV memory.
    pub fn reserve_retained_session(&self, session_id: u64) -> Option<RetainedReservationClaim> {
        self.reserve_retained_session_replacing(session_id, &[])
    }

    pub fn reserve_retained_session_replacing(
        &self,
        session_id: u64,
        retired_session_ids: &[u64],
    ) -> Option<RetainedReservationClaim> {
        let session_lock = self.session_lock_for(session_id);
        let _session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut reservations = lock_or_recover(&self.retained_reservations);
        let mut retained = lock_or_recover(&self.retained);
        for retired_session_id in retired_session_ids {
            if *retired_session_id != session_id {
                retained.remove(retired_session_id);
            }
        }
        let claim = reservations.claim_replacing(
            session_id,
            retired_session_ids,
            self.capacity_retained_bytes.load(Ordering::Acquire),
        )?;
        let now = std::time::Instant::now();
        if retained.iter().any(|(&id, entry)| {
            id != session_id && entry.lease_expires_at.is_some_and(|expiry| expiry > now)
        }) {
            reservations.release(claim);
            return None;
        }
        retained.retain(|&id, _| id == session_id);
        Some(claim)
    }

    pub fn release_retained_reservation(&self, claim: RetainedReservationClaim) -> bool {
        lock_or_recover(&self.retained_reservations).release(claim)
    }

    /// Evict retained caches idle longer than `ttl`; returns how many were
    /// dropped. Retained caches pin real KV memory, so this must be called
    /// periodically (and `generate_continued` will also enforce a count cap).
    pub fn evict_idle_retained(&self, ttl: std::time::Duration) -> usize {
        // Never remove the published fallback for a request currently holding
        // its per-session serialization lock. Hold the lock-map guard so a new
        // request cannot enter between activity detection and retained removal;
        // hold every available session guard across removal so a request that
        // already cloned its Arc cannot enter that gap either.
        let session_locks = lock_or_recover(&self.session_locks);
        let mut active = std::collections::HashSet::new();
        let mut inactive_guards = Vec::new();
        for (&session_id, lock) in session_locks.iter() {
            match lock.try_lock() {
                Ok(guard) => {
                    inactive_guards.push(guard);
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    active.insert(session_id);
                }
                Err(std::sync::TryLockError::Poisoned(error)) => {
                    inactive_guards.push(error.into_inner());
                }
            }
        }
        let mut reservations = lock_or_recover(&self.retained_reservations);
        let mut retained = lock_or_recover(&self.retained);
        let mutation = evict_idle_except_from(&mut retained, ttl, &active);
        let keep_reservations = retained
            .keys()
            .copied()
            .chain(active.iter().copied())
            .collect();
        reservations.retain_sessions(&keep_reservations);
        drop(retained);
        drop(reservations);
        drop(inactive_guards);
        drop(session_locks);
        if mutation.evicted > 0 {
            self.cache_metrics.sessions_evicted.fetch_add(
                u64::try_from(mutation.evicted).unwrap_or(0),
                Ordering::Relaxed,
            );
        }
        if mutation.expired_leases > 0 {
            self.cache_metrics.expired_leases.fetch_add(
                u64::try_from(mutation.expired_leases).unwrap_or(0),
                Ordering::Relaxed,
            );
        }
        // Drop per-session locks no longer referenced by any in-flight request
        // (strong_count == 1 ⇒ only this map holds the Arc). Bounds the lock map
        // so a long-lived server doesn't accumulate one entry per distinct id.
        lock_or_recover(&self.session_locks)
            .retain(|_, lock| std::sync::Arc::strong_count(lock) > 1);
        mutation.evicted
    }

    /// Evict retained sessions using the configured idle TTL.
    pub fn evict_configured_idle_retained(&self) -> usize {
        let idle_secs = self.kv_cache_config.retained_idle_secs;
        if idle_secs == 0 {
            return 0;
        }
        self.evict_idle_retained(std::time::Duration::from_secs(idle_secs))
    }

    /// Non-destructive target-cache continuation lookup. The retained entry
    /// remains in the map until this request publishes a successor, so
    /// cancellation or stream disconnect falls back to the previous valid
    /// retained boundary instead of leaving the session empty.
    fn fork_target_continuable(
        &self,
        session_id: u64,
        full_tokens: &[u32],
        run_mode: SessionRunMode,
        mlx_gate: &higgs_models::mlx_exec::MlxExecToken,
    ) -> Result<Option<(AnyCache, usize)>, EngineError> {
        let mut map = lock_or_recover(&self.retained);
        let prior = match map.get(&session_id) {
            Some(entry) => {
                let retained_tokens = entry.state.tokens();
                let prior = retained_continuation_prior_len(retained_tokens, full_tokens, run_mode);
                if prior.is_none() {
                    tracing::info!(
                        session_id,
                        retained_tokens = retained_tokens.len(),
                        prompt_tokens = full_tokens.len(),
                        common_prefix_tokens =
                            common_prefix_token_len(retained_tokens, full_tokens),
                        reason = continuation_reject_reason(retained_tokens, full_tokens),
                        "retained session exact-token guard rejected prompt"
                    );
                }
                prior
            }
            None => return Ok(None),
        };
        let Some(p) = prior else {
            map.remove(&session_id); // drop the diverged/stale entry
            return Ok(None);
        };
        let Some(entry) = map.get_mut(&session_id) else {
            return Ok(None);
        };
        let cache = entry
            .state
            .fork_target_cache_for_session(mlx_gate)
            .map_err(session_pair_error)?;
        entry.last_used = std::time::Instant::now();
        Ok(Some((cache, p)))
    }

    /// Non-destructive paired-cache continuation lookup for exact dSpark
    /// sessions. Target-only retained state is left intact and the caller cold
    /// prefills; successful generation will publish a paired successor.
    fn fork_paired_continuable(
        &self,
        session_id: u64,
        full_tokens: &[u32],
        expected_taps: usize,
        mlx_gate: &higgs_models::mlx_exec::MlxExecToken,
    ) -> Result<Option<(LivePair, usize)>, EngineError> {
        let mut map = lock_or_recover(&self.retained);
        let prior = match map.get(&session_id) {
            Some(entry) => {
                let retained_tokens = entry.state.tokens();
                let prior = continuation_prior_len(retained_tokens, full_tokens);
                if prior.is_none() {
                    tracing::info!(
                        session_id,
                        retained_tokens = retained_tokens.len(),
                        prompt_tokens = full_tokens.len(),
                        common_prefix_tokens =
                            common_prefix_token_len(retained_tokens, full_tokens),
                        reason = continuation_reject_reason(retained_tokens, full_tokens),
                        "retained session exact-token guard rejected prompt"
                    );
                }
                prior
            }
            None => return Ok(None),
        };
        let Some(p) = prior else {
            map.remove(&session_id); // drop the diverged/stale entry
            return Ok(None);
        };
        let Some(prefix) = full_tokens.get(..p) else {
            return Err(EngineError::Generation(
                "retained paired session boundary exceeds prompt".to_owned(),
            ));
        };
        let Some(entry) = map.get_mut(&session_id) else {
            return Ok(None);
        };
        let forked = entry
            .state
            .fork_paired_live_for_session(prefix, expected_taps, mlx_gate)
            .map_err(session_pair_error)?;
        entry.last_used = std::time::Instant::now();
        let Some(pair) = forked else {
            return Ok(None);
        };
        Ok(Some((pair, p)))
    }

    /// Stash a live cache and the exact tokens it now represents for `session_id`,
    /// so the next turn prefills only the suffix. Caps the number of resident
    /// sessions (each pins GB-scale KV), evicting the least-recently-used.
    ///
    /// Below the session-token cap and TurboQuant activation boundary, retained
    /// KV stays dense so continuation is byte-stable with the ordinary dense
    /// path. At or beyond either boundary, the caller compresses it before
    /// publication to preserve the configured memory bound.
    #[allow(clippy::doc_markdown)]
    /// Publish an ALREADY-PREPARED retained cache (dense or TurboQuant, and
    /// evaluated by the caller while the model lock was held) into the session
    /// map. This does NO MLX work: MLX's
    /// Metal command buffer is process-global and aborts on concurrent eval, so
    /// all GPU work must stay serialized under the model lock, which this
    /// function does not hold.
    fn stash_retained_with_source(
        &self,
        session_id: u64,
        state: RetainedState,
        target_only_cap_exempt: bool,
        source: RetainedPromptSource,
    ) {
        // `target_only_cap_exempt`: the caller compressed target KV to
        // TurboQuant because it exceeded the dense token cap. Preserve the
        // historical exemption for target-only retention, but never apply it
        // to a pair whose dSpark snapshot remains uncompressed and grows with
        // context.
        let effective_cap =
            retention_token_cap(self.kv_cache_config, target_only_cap_exempt, &state);
        let token_len = state.tokens().len();
        let state_bytes = state.estimated_bytes();
        #[allow(clippy::print_stderr)] // env-gated diagnostic
        if effective_cap > 0
            && token_len > effective_cap
            && std::env::var("HIGGS_DIAG_SESSION_TIMING").is_ok_and(|v| v == "1")
        {
            eprintln!(
                "DIAG session-retain-drop: reason=max_session_tokens session_id={session_id} tokens={} cap={}",
                token_len, effective_cap
            );
        }
        let mut reservations = lock_or_recover(&self.retained_reservations);
        let reserved_ids = reservations.reserved_ids();
        let mut retained = lock_or_recover(&self.retained);
        let mutation = stash_into_bounded_with_reservations(
            &mut retained,
            &reserved_ids,
            session_id,
            state,
            RetentionLimits {
                max_sessions: self.kv_cache_config.max_retained_sessions,
                max_session_tokens: effective_cap,
                max_bytes: self.capacity_retained_bytes.load(Ordering::Acquire),
            },
            source,
        );
        let retained_bytes = retained
            .get(&session_id)
            .map_or(0, |entry| entry.state.estimated_bytes());
        if retained_bytes > 0 {
            reservations.mark_published(session_id);
        }
        drop(retained);
        drop(reservations);
        record_request_retained_bytes(u64::try_from(retained_bytes).unwrap_or(u64::MAX));
        if mutation.oversized {
            self.cache_metrics
                .retention_oversized_drops
                .fetch_add(1, Ordering::Relaxed);
            self.cache_metrics.retention_last_oversized_bytes.store(
                u64::try_from(state_bytes).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.cache_metrics.retention_last_oversized_tokens.store(
                u64::try_from(token_len).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        if mutation.evicted > 0 {
            self.cache_metrics.sessions_evicted.fetch_add(
                u64::try_from(mutation.evicted).unwrap_or(0),
                Ordering::Relaxed,
            );
        }
        if mutation.expired_leases > 0 {
            self.cache_metrics.expired_leases.fetch_add(
                u64::try_from(mutation.expired_leases).unwrap_or(0),
                Ordering::Relaxed,
            );
        }
        if mutation.broken_leases > 0 {
            self.cache_metrics.broken_leases.fetch_add(
                u64::try_from(mutation.broken_leases).unwrap_or(0),
                Ordering::Relaxed,
            );
        }
    }

    fn stash_retained(&self, session_id: u64, state: RetainedState, target_only_cap_exempt: bool) {
        self.stash_retained_with_source(
            session_id,
            state,
            target_only_cap_exempt,
            RetainedPromptSource::GeneratedAssistantReplay,
        );
    }

    /// Best-effort pre-decode checkpoint publication. Unlike final session
    /// publication, an oversized checkpoint must not delete an older usable
    /// boundary: cancellation should fall back to whatever was retained before
    /// this attempt rather than converting a cap miss into retained=0.
    fn stash_retained_checkpoint(&self, session_id: u64, state: RetainedState) {
        let effective_cap = retention_token_cap(self.kv_cache_config, false, &state);
        let token_len = state.tokens().len();
        if effective_cap > 0 && token_len > effective_cap {
            tracing::warn!(
                session_id,
                tokens = token_len,
                cap = effective_cap,
                "Skipped oversized session prompt checkpoint; preserving prior retained boundary"
            );
            return;
        }
        self.stash_retained(session_id, state, false);
    }

    /// Get a reference to the tokenizer.
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Get the model's EOS token IDs.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Whether the engine has thinking mode enabled.
    pub const fn enable_thinking(&self) -> bool {
        self.enable_thinking
    }

    /// The chat template opens `<think>` regardless of the thinking toggle.
    pub fn forces_thinking(&self) -> bool {
        self.template
            .as_ref()
            .is_some_and(ChatTemplateRenderer::forces_thinking)
    }

    /// `<think>` budget when a request omits `reasoning_budget`. A model whose
    /// template always opens `<think>` (LFM2.5) reasons by design: capping it
    /// forced `</think>` mid-thought on 99/100 IFEval prompts, so it is uncapped.
    fn default_thinking_budget(&self) -> u32 {
        if self.forces_thinking() {
            u32::MAX
        } else {
            DEFAULT_THINKING_BUDGET
        }
    }

    /// Runtime tool protocol derived from the loaded chat template. Higgs owns
    /// the model-specific parser, so clients only need the native/textual
    /// presentation decision.
    pub fn tool_call_mode(&self) -> &'static str {
        match self.template.as_ref() {
            Some(template) if template.supports_tools() => "native",
            Some(_) => "textual",
            None => "textual",
        }
    }

    /// Runtime thinking mode derived from the loaded template/engine.
    pub fn thinking_mode(&self) -> &'static str {
        if self.forces_thinking() {
            "always"
        } else if self.enable_thinking
            || self
                .template
                .as_ref()
                .is_some_and(|t| t.supports_thinking())
        {
            "optional"
        } else {
            "disabled"
        }
    }

    pub fn last_dflash_accepts(&self) -> Vec<u32> {
        self.last_dflash_accepts
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Exact pre-truncation matched-draft counts from the most recent request.
    #[must_use]
    pub fn last_dflash_draft_matches(&self) -> Vec<u32> {
        self.last_dflash_draft_matches
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Actual proposal width for every round in the most recent request.
    #[must_use]
    pub fn last_dflash_draft_counts(&self) -> Vec<u32> {
        self.last_dflash_draft_counts
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Decode-only throughput from the most recent dSpark request.
    ///
    /// This deliberately excludes model load, prefill, cache publication, and
    /// request framing. It is a narrow observability seam for real-model release
    /// gates that compare cached and uncached execution of the same decoder.
    #[doc(hidden)]
    #[must_use]
    pub fn last_dflash_decode_tokens_per_second(&self) -> Option<f64> {
        let timing = self.last_dflash_timing.lock().ok()?.as_ref().copied()?;
        let seconds = timing.decode.as_secs_f64();
        (timing.decode_tokens > 0 && seconds > 0.0)
            .then(|| f64::from(timing.decode_tokens) / seconds)
    }

    /// Prefill-phase wall time from the most recent dSpark request.
    ///
    /// This narrow observability seam lets real-model release gates distinguish
    /// saved paired prefill work from steady-state dSpark decode throughput.
    #[doc(hidden)]
    #[must_use]
    pub fn last_dflash_prefill_seconds(&self) -> Option<f64> {
        let timing = self.last_dflash_timing.lock().ok()?.as_ref().copied()?;
        Some(timing.prefill.as_secs_f64())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn last_ar_timing(&self) -> Option<GenerationPhaseTiming> {
        self.last_ar_timing.lock().map_or(None, |timing| *timing)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn last_dflash_timing(&self) -> Option<GenerationPhaseTiming> {
        self.last_dflash_timing
            .lock()
            .map_or(None, |timing| *timing)
    }

    /// Render the chat template to its prompt STRING with explicit thinking
    /// control — the exact text [`prepare_chat_prompt_with_thinking`] tokenizes.
    ///
    /// Exposed so the HTTP layer can compute a continuation delta in TEXT space:
    /// the route decodes the retained tokens (special tokens preserved) and, when
    /// this rendered string starts with that decoded prefix, re-tokenizes only
    /// the trailing slice. That keeps the cached prefix tokens byte-exact instead
    /// of round-tripping the model's generated tokens through detok→retok (BPE is
    /// not round-trip stable), so the continuation guard actually matches.
    pub fn render_chat_prompt_with_thinking(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
    ) -> Result<String, EngineError> {
        let renderer = self.template.as_ref().ok_or_else(|| {
            EngineError::Template(
                "This model has no chat template; use /v1/completions instead".to_owned(),
            )
        })?;
        renderer.apply_with_thinking(messages, tools, true, enable_thinking)
    }

    /// Apply chat template, tokenize it, and compute request-local PFlash spans.
    ///
    /// The spans are conservative: tool-template insertions and the active
    /// action tail are kept exact, while older conversation body can still be
    /// compressed and plan-cached.
    pub fn prepare_chat_prompt_with_pflash_policy(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
        mode: ChatPromptMode,
    ) -> Result<(Vec<u32>, PFlashPromptPolicy), EngineError> {
        let renderer = self.template.as_ref().ok_or_else(|| {
            EngineError::Template(
                "This model has no chat template; use /v1/completions instead".to_owned(),
            )
        })?;
        let add_generation_prompt = mode.add_generation_prompt();
        let prompt = renderer.apply_with_thinking(
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
        )?;
        let prompt_tokens = renderer.encode_prompt(&self.tokenizer, &prompt)?;
        let mut hard_keep_ranges = Vec::new();
        let without_generation_prompt =
            renderer.apply_with_thinking(messages, tools, false, enable_thinking)?;
        let body_token_count = token_len_for_text(&self.tokenizer, &without_generation_prompt)?;

        if tools.is_some() {
            let without_tools = renderer.apply_with_thinking(
                messages,
                None,
                add_generation_prompt,
                enable_thinking,
            )?;
            if let Some(byte_span) = inserted_byte_span(&prompt, &without_tools)
                && let Some(token_span) =
                    token_range_for_byte_span(&self.tokenizer, &prompt, byte_span)?
            {
                push_merged_token_range(&mut hard_keep_ranges, prompt_tokens.len(), token_span);
            }
        }

        if let Some(tail_start_message) =
            messages.iter().rposition(|message| message.role == "user")
        {
            let start = match pflash_current_user_start_token(
                renderer,
                &self.tokenizer,
                messages,
                tail_start_message,
                tools,
                enable_thinking,
            ) {
                Ok(start) => start,
                Err(error) => {
                    tracing::debug!(
                        error = %error,
                        "PFlash hard-keep prefix boundary probe failed; keeping current-tail range from prompt start"
                    );
                    0
                }
            };
            let end = body_token_count;
            push_merged_token_range(&mut hard_keep_ranges, prompt_tokens.len(), start..end);
        }

        let body_token_count = body_token_count.min(prompt_tokens.len());
        Ok((
            prompt_tokens,
            PFlashPromptPolicy {
                hard_keep_ranges,
                body_token_count: Some(body_token_count),
            },
        ))
    }

    /// Apply chat template and tokenize messages with explicit thinking control.
    pub fn prepare_chat_prompt_with_thinking(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
    ) -> Result<Vec<u32>, EngineError> {
        let prompt = self.render_chat_prompt_with_thinking(messages, tools, enable_thinking)?;
        self.encode_rendered_prompt(&prompt)
    }

    fn encode_rendered_prompt(&self, rendered: &str) -> Result<Vec<u32>, EngineError> {
        match &self.template {
            Some(renderer) => renderer.encode_prompt(&self.tokenizer, rendered),
            None => self
                .tokenizer
                .encode(rendered, false)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|e| EngineError::Tokenization(e.to_string())),
        }
    }

    /// Apply chat template and tokenize messages.
    pub fn prepare_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
    ) -> Result<Vec<u32>, EngineError> {
        self.prepare_chat_prompt_with_thinking(messages, tools, self.enable_thinking)
    }

    /// Whether the loaded model is a vision-language model.
    pub const fn is_vlm(&self) -> bool {
        self.is_vlm
    }

    /// The expected image size for the VLM's vision encoder, or `None`.
    pub const fn vlm_image_size(&self) -> Option<i32> {
        self.vlm_image_size
    }

    /// The marker text injected at each image position before tokenization.
    pub fn image_marker_text(&self) -> Option<&'static str> {
        let model = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        model.as_vision().map(VisionModel::image_marker_text)
    }

    /// Capability metadata for the loaded model, if it supports vision.
    pub fn vision_capabilities(&self) -> Option<VisionCapabilities> {
        let model = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        model.as_vision().map(VisionModel::vision_capabilities)
    }

    /// Preprocess decoded images into a family-native [`ImageBatch`] ready for
    /// the multimodal forward pass. Errors when the model has no vision.
    pub fn preprocess_images(&self, images: &[ImageInput]) -> Result<ImageBatch, VisionError> {
        let model = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let v = model
            .as_vision()
            .ok_or_else(|| VisionError::Preprocess("model has no vision".to_owned()))?;
        v.preprocess_images(images)
    }

    /// Expand image marker tokens into the sentinel runs for `batch`.
    pub fn postprocess_image_tokens(
        &self,
        tokens: &mut Vec<u32>,
        batch: &ImageBatch,
    ) -> Result<(), VisionError> {
        let model = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(v) = model.as_vision() else {
            return Ok(());
        };
        v.postprocess_image_tokens(tokens, &self.tokenizer, batch)
    }

    /// Replace image placeholder tokens with `IMAGE_TOKEN_INDEX` in the token
    /// sequence. The `<image>` token ID is looked up from the tokenizer.
    ///
    /// Superseded by [`Self::postprocess_image_tokens`] (Task 8 route rewiring);
    /// kept temporarily so existing callers compile during the transition.
    #[deprecated(note = "use postprocess_image_tokens with an ImageBatch instead")]
    #[allow(clippy::as_conversions, clippy::cast_sign_loss)]
    pub fn replace_image_tokens(&self, tokens: &mut [u32]) {
        let Some(image_token_id) = self.tokenizer.token_to_id("<image>") else {
            return;
        };
        let image_token_u32 = higgs_models::llava_qwen2::IMAGE_TOKEN_INDEX as u32;
        for token in tokens.iter_mut() {
            if *token == image_token_id {
                *token = image_token_u32;
            }
        }
    }

    /// Convert prompt length to u32, returning a descriptive error on overflow.
    fn prompt_len(prompt_tokens: &[u32]) -> Result<u32, EngineError> {
        prompt_tokens
            .len()
            .try_into()
            .map_err(|_| EngineError::Generation("Prompt too long".to_owned()))
    }

    /// Preprocess raw image inputs into a family-native [`ImageBatch`] and
    /// expand the family marker tokens in a copy of `prompt_tokens` into the
    /// sentinel run the batch expects.
    ///
    /// Runs under the model lock (the engine owns `AnyModel`, unlike the batch
    /// engine whose worker preprocesses instead). Text-only requests pass
    /// through unchanged (the tokens are borrowed, not copied). Errors are
    /// [`EngineError::Vision`] so the route can map malformed image data to a
    /// client-facing 400.
    fn resolve_images<'a>(
        &self,
        prompt_tokens: &'a [u32],
        image_inputs: Option<Vec<ImageInput>>,
    ) -> Result<(Cow<'a, [u32]>, Option<ImageBatch>), EngineError> {
        let Some(inputs) = image_inputs else {
            return Ok((Cow::Borrowed(prompt_tokens), None));
        };
        let model = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let v = model.as_vision().ok_or_else(|| {
            EngineError::Vision(VisionError::Preprocess(
                "model has no vision; cannot process images".to_owned(),
            ))
        })?;
        let batch = v.preprocess_images(&inputs)?;
        let mut tokens = prompt_tokens.to_vec();
        v.postprocess_image_tokens(&mut tokens, &self.tokenizer, &batch)?;
        Ok((Cow::Owned(tokens), Some(batch)))
    }

    /// Look up the prefix cache, lock the model, and resolve the actual tokens
    /// to feed into the forward pass.
    fn prepare_generation(
        &self,
        prompt_tokens: &[u32],
        image_batch: Option<ImageBatch>,
        checkpoint_id: Option<&str>,
        allow_prefix_cache: bool,
    ) -> Result<PreparedGeneration<'_>, EngineError> {
        let prompt_len = Self::prompt_len(prompt_tokens)?;
        let has_images = image_batch.is_some();

        // Disk lookup can scan many block-aligned candidates and hash the prompt.
        // Keep that CPU-only candidate selection outside the model lock / MLX
        // execution gate; the later materialization step still runs under the
        // gate because it rebuilds MLX arrays.
        let disk_prefix_candidate = if has_images || !allow_prefix_cache {
            None
        } else {
            let pc = self
                .prefix_cache
                .lock()
                .map_err(|e| EngineError::Generation(format!("Cache lock poisoned: {e}")))?;
            pc.find_disk_prefix_candidate(prompt_tokens, checkpoint_id, 0)
        };

        let model = self
            .model
            .lock()
            .map_err(|e| EngineError::Generation(format!("Model lock poisoned: {e}")))?;

        // Acquire the MLX-execution gate the moment we own the model, before any
        // forward/eval. Held via PreparedGeneration for the entire generation.
        let mlx_gate = RequestMlxExecution::acquire();

        // Skip prefix caching for multimodal requests: different images
        // produce different KV states even with identical token sequences.
        //
        // Cache materialization MUST run under the model lock + MLX gate: a
        // radix hit on a hybrid (GDN) entry `deep_clone`s the stored cache, and
        // a disk-snapshot hit rebuilds `KvBlock`s — both eval MLX graphs. Doing
        // that materialization before the gate ran eval concurrently with
        // another request's in-flight generation on the shared default stream,
        // and MLX's process-global Metal command buffer aborts on concurrent use
        // (observed as
        // `-[_MTLCommandBuffer addCompletedHandler:]` / `IOGPUMetalCommandBuffer
        // validate` failed assertions during a session-continuation fallback
        // prefill racing a concurrent request's prefix lookup).
        let use_prefix_cache = allow_prefix_cache && !has_images && prefix_cache_enabled();
        let prefix_match = if !use_prefix_cache {
            None
        } else {
            let mut pc = self
                .prefix_cache
                .lock()
                .map_err(|e| EngineError::Generation(format!("Cache lock poisoned: {e}")))?;
            let memory_match = pc.find_memory_prefix(prompt_tokens);
            let min_disk_prefix_len = memory_match
                .as_ref()
                .map_or(0, |matched| matched.prefix_len.saturating_add(1));
            let disk_match = disk_prefix_candidate
                .filter(|candidate| candidate.prefix_len() >= min_disk_prefix_len)
                .and_then(|candidate| pc.load_disk_prefix_candidate(prompt_tokens, candidate));
            match (disk_match, memory_match) {
                (Some(disk), Some(memory)) if memory.prefix_len > disk.prefix_len => Some(memory),
                (Some(disk), _) => Some(disk),
                (None, memory) => memory,
            }
        };
        if use_prefix_cache {
            self.cache_metrics
                .radix_lookups
                .fetch_add(1, Ordering::Relaxed);
            if let Some(ref m) = prefix_match {
                debug_assert!(
                    m.prefix_len <= prompt_tokens.len(),
                    "radix prefix_len {} exceeds prompt length {}",
                    m.prefix_len,
                    prompt_tokens.len()
                );
                self.cache_metrics
                    .radix_hits
                    .fetch_add(1, Ordering::Relaxed);
                self.cache_metrics
                    .prefill_saved_tokens
                    .fetch_add(u64::try_from(m.prefix_len).unwrap_or(0), Ordering::Relaxed);
            }
        }

        let (actual_prompt_tokens, cache) = if let Some(matched) = prefix_match {
            tracing::debug!(
                prefix_len = matched.prefix_len,
                total_len = prompt_tokens.len(),
                suffix_len = prompt_tokens.len() - matched.prefix_len,
                "Prefix cache hit — reusing cached prefix"
            );
            let suffix = prompt_tokens.get(matched.prefix_len..).unwrap_or_default();
            if suffix.is_empty() {
                tracing::debug!(
                    prompt_len = prompt_tokens.len(),
                    "Full prefix hit requires cached logits; falling back to fresh prefill"
                );
                (
                    prompt_tokens.to_vec(),
                    model
                        .make_cache_with_config(self.kv_cache_config)
                        .map_err(EngineError::Mlx)?,
                )
            } else {
                (suffix.to_vec(), matched.cache)
            }
        } else {
            (
                prompt_tokens.to_vec(),
                model
                    .make_cache_with_config(self.kv_cache_config)
                    .map_err(EngineError::Mlx)?,
            )
        };

        // What the prefill skips: 0 when a full-prompt hit fell back to a
        // fresh prefill.
        let reused_prefix_tokens =
            u32::try_from(prompt_tokens.len() - actual_prompt_tokens.len()).unwrap_or(0);
        let prompt_array = Array::from(actual_prompt_tokens.as_slice()).index(NewAxis);
        let actual_suffix_tokens = u64::try_from(actual_prompt_tokens.len()).unwrap_or(u64::MAX);
        record_request_execution(
            if actual_prompt_tokens.len() < prompt_tokens.len() {
                RequestExecutionPath::RadixHit
            } else {
                RequestExecutionPath::Cold
            },
            u64::from(prompt_len),
            actual_suffix_tokens,
        );

        Ok(PreparedGeneration {
            model,
            cache,
            actual_prompt_tokens,
            prompt_array,
            prompt_len,
            image_batch,
            reused_prefix_tokens,
            stored_clone: None,
            _mlx_gate: mlx_gate,
        })
    }

    /// Publish the stock post-prefill state to the radix prefix cache: the
    /// hybrid two-phase snapshot (`stored_clone`) when there is one, else the
    /// live cache keyed at the conversation body. Must run before any decode
    /// row enters `prepared.cache` (self-speculation verifies with fast-rows
    /// kernels whose rows are not append-stable and must never be stored).
    fn store_prefix_cache_after_prefill(
        &self,
        prompt_tokens: &[u32],
        generation_suffix: &[u32],
        prepared: &PreparedGeneration<'_>,
        checkpoint_id: Option<&str>,
    ) -> Result<(), EngineError> {
        let mut pc = self
            .prefix_cache
            .lock()
            .map_err(|e| EngineError::Generation(format!("Cache lock poisoned: {e}")))?;
        let radix_bytes_before = pc.radix_byte_stats().resident_bytes;
        // Strip the generation-prompt suffix from the key so multi-turn
        // conversations share their common history prefix (the suffix tokens
        // `<|im_start|>assistant\n…` change between turns).
        //
        // Dense KV caches block-page: the suffix is dropped at block
        // boundaries and reconstruction stays exact.
        //
        // Hybrid (GDN/SSM) caches can't be trimmed after the fact
        // (mlx-lm #980), so `run_prefill` two-phase splits a hybrid
        // prefill: it snapshots `stored_clone` at the conversation
        // boundary (BEFORE the suffix, floored to a block multiple above)
        // and keys that snapshot at ITS OWN resident length -- not a
        // second, independently recomputed `exact_generation_body` split
        // -- so the key stays exactly consistent with the flooring by
        // construction. `PagedPrefixCache::store` block-pages the
        // snapshot when that boundary is block-aligned and falls back to
        // a whole clone otherwise (see `slice_into_blocks`); either way
        // reuse is exact (no RoPE/SSM shift) AND cross-turn matching
        // fires (the conversation boundary recurs verbatim in the next
        // turn). This replaces the old "key hybrid at full length" path,
        // which was correct but never matched cross-turn (the suffix
        // diverges), forcing a full re-prefill every turn.
        let cache_to_store = prepared.stored_clone.as_ref().unwrap_or(&prepared.cache);
        let is_hybrid = matches!(cache_to_store, AnyCache::Hybrid(_));
        let stripped = if prepared.stored_clone.is_some() {
            let resident = usize::try_from(cache_to_store.resident_len()).unwrap_or(0);
            prompt_tokens.get(..resident).unwrap_or(prompt_tokens)
        } else if matches!(cache_to_store, AnyCache::Qwen4(_)) {
            // A live Qwen4 state includes every input token. Only the snapshot
            // taken before the generation suffix can be keyed at the body.
            prompt_tokens
        } else {
            exact_generation_body(prompt_tokens, generation_suffix).unwrap_or(prompt_tokens)
        };
        // Correct by construction: hybrid (GDN+KV) caches are whole-clone
        // snapshots whose KV offset cannot be trimmed after prefill. Only
        // store when the two-phase snapshot (stored_clone) exists — its
        // offset matches the stripped key exactly. Without it, the fallback
        // (prepared.cache) includes generation-suffix tokens and the
        // boundary guard in prepare_store would correctly reject the
        // mismatch (with a WARN). Skipping silently here is better: the
        // store is intentionally omitted, not attempted and rejected.
        if !is_hybrid || prepared.stored_clone.is_some() {
            pc.store(stripped, cache_to_store, checkpoint_id);
            let radix_bytes_after = pc.radix_byte_stats().resident_bytes;
            record_request_radix_growth_bytes(
                u64::try_from(radix_bytes_after.saturating_sub(radix_bytes_before))
                    .unwrap_or(u64::MAX),
            );
        }
        Ok(())
    }

    /// End of a leading ChatML system message (`<|im_start|>system ...
    /// <|im_end|>`): the preamble (instructions, tool definitions) agents
    /// repeat verbatim across conversations.
    fn system_preamble_end(&self, prompt: &[u32]) -> Option<usize> {
        let start = self.tokenizer.token_to_id("<|im_start|>")?;
        let end = self.tokenizer.token_to_id("<|im_end|>")?;
        let system = self.tokenizer.encode("system", false).ok()?;
        let [system] = system.get_ids() else {
            return None;
        };
        if prompt.first() != Some(&start) || prompt.get(1) != Some(system) {
            return None;
        }
        prompt.iter().position(|&t| t == end).map(|i| i + 1)
    }

    /// Shared-preamble checkpoint for a hybrid cache. A hybrid entry is only
    /// reusable at its exact endpoint and the body checkpoint ends inside the
    /// first user turn, so a new conversation with the same system prompt
    /// would otherwise prefill it cold. When the request has not already
    /// reused past it, prefill up to the system message's end (floored to the
    /// checkpoint quantum), store that state, and leave `prepared` as a radix
    /// hit there; the caller's body / suffix split then runs on the rest.
    /// `drafter` (self-speculation) is primed with the preamble's tap rows.
    fn store_preamble_checkpoint(
        &self,
        prompt_tokens: &[u32],
        generation_suffix: &[u32],
        prepared: &mut PreparedGeneration<'_>,
        checkpoint_id: Option<&str>,
        drafter: &mut Option<SelfSpecDrafter<'_>>,
    ) -> Result<(), EngineError> {
        if !matches!(prepared.cache, AnyCache::Hybrid(_)) || prepared.image_batch.is_some() {
            return Ok(());
        }
        let Some(reused) = prompt_tokens
            .len()
            .checked_sub(prepared.actual_prompt_tokens.len())
            .filter(|&r| prompt_tokens.get(r..) == Some(&prepared.actual_prompt_tokens[..]))
        else {
            return Ok(());
        };
        let quantum = DEFAULT_BLOCK_SIZE.saturating_mul(HYBRID_CHECKPOINT_BLOCKS);
        let Some(end) = self
            .system_preamble_end(prompt_tokens)
            .map(|end| end / quantum * quantum)
        else {
            return Ok(());
        };
        let body_end = exact_generation_body(prompt_tokens, generation_suffix)
            .map_or(0, |body| hybrid_checkpoint_boundary(body.len()));
        if end < PREAMBLE_CHECKPOINT_MIN_TOKENS || end <= reused || end >= body_end {
            return Ok(());
        }
        let (preamble, rest) = prepared.actual_prompt_tokens.split_at(end - reused);
        match drafter.as_mut() {
            Some((drafter, draft_cache, tap_layers)) => {
                let (_, taps) = self.dflash_prefill_with_taps(
                    &mut prepared.model,
                    &mut prepared.cache,
                    drafter,
                    draft_cache,
                    preamble,
                    tap_layers,
                )?;
                if !taps.is_empty() {
                    drafter
                        .prime_taps(&taps, draft_cache)
                        .map_err(EngineError::Mlx)?;
                }
            }
            None => {
                let n = i32::try_from(preamble.len())
                    .map_err(|_| EngineError::Generation("preamble overflows i32".to_owned()))?;
                prepared
                    .model
                    .forward_chunked(
                        &Array::from_slice(preamble, &[1, n]),
                        &mut prepared.cache,
                        self.tuning.chunked_prefill_chunk_size(),
                    )
                    .map_err(EngineError::Mlx)?;
            }
        }
        // `deep_clone` evaluates the cache and copies the in-place KV buffers.
        let snapshot = prepared.cache.deep_clone();
        let key = prompt_tokens.get(..end).unwrap_or_default();
        {
            let mut pc = self
                .prefix_cache
                .lock()
                .map_err(|e| EngineError::Generation(format!("Cache lock poisoned: {e}")))?;
            pc.store(key, &snapshot, checkpoint_id);
        }
        tracing::info!(
            preamble_tokens = end,
            reused_tokens = reused,
            "Stored shared-preamble checkpoint"
        );
        let rest = rest.to_vec();
        prepared.prompt_array = Array::from(rest.as_slice()).index(NewAxis);
        prepared.actual_prompt_tokens = rest;
        Ok(())
    }

    /// Evaluate the prefill forward pass without sampling. Stores the
    /// post-prefill KV state back into the prefix cache (skipped for multimodal).
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_evaluation(
        &self,
        prompt_tokens: &[u32],
        generation_suffix: &[u32],
        prepared: &mut PreparedGeneration<'_>,
        constraint: Option<&crate::constrained::ConstrainedGenerator>,
        capture_hidden: bool,
        store_prefix_cache: bool,
        checkpoint_id: Option<&str>,
        compressed_prefill: Option<&SurvivalPlan>,
        // When Some, the single-pass capture_hidden prefill ALSO collects tap
        // hiddens for these layers (session DFlash drafter context). Chunked
        // and two-phase prefills skip taps — callers must tolerate None.
        prefill_tap_layers: Option<&[usize]>,
        prefill_taps_out: Option<&mut Vec<Array>>,
    ) -> Result<(Array, Option<Array>), EngineError> {
        // DIAGNOSTIC (HIGGS_DIAG_WARM_DRIFT=1): when reuse is active (the
        // prepared cache is a reused clone with offset > 0), forward the FULL
        // prompt on a fresh cache and compare the reused clone's KV to the fresh
        // full forward's prefix KV. Localizes whether the warm incremental reuse
        // path drifts from a cold full forward.
        if Self::probe_warm_drift_enabled(prompt_tokens, prepared.cache.resident_len()) {
            self.probe_warm_drift(prompt_tokens, prepared);
        }
        let sparse_compressed_prefill =
            compressed_prefill.filter(|_| prepared.model.supports_pflash_sparse_prefill());
        if let Some(plan) =
            compressed_prefill.filter(|_| !prepared.model.supports_pflash_sparse_prefill())
        {
            tracing::warn!(
                source_tokens = plan.source_token_count,
                kept_tokens = plan.token_ids.len(),
                target_model = any_model_variant_name(&prepared.model),
                "PFlash target sparse prefill unsupported; using compressed survivor-domain prefill"
            );
        }
        let mut prefill_hidden = None;
        let logits = if let Some(plan) = sparse_compressed_prefill {
            let target_plan = plan.target_sparse_prefill_plan().map_err(|error| {
                EngineError::Generation(format!("PFlash sparse prefill plan invalid: {error}"))
            })?;
            let output = prepared
                .model
                .pflash_prefill_sparse(target_plan)
                .map_err(EngineError::Mlx)?;
            let resident_len = output.state.resident_len();
            let logical_next_pos = output.state.next_position();
            prepared.cache = AnyCache::Hybrid(output.state.into_cache());
            let actual_keep_ratio = if plan.source_token_count == 0 {
                1.0
            } else {
                resident_len as f64 / plan.source_token_count as f64
            };
            tracing::info!(
                source_tokens = plan.source_token_count,
                resident_tokens = resident_len,
                logical_next_pos,
                actual_keep_ratio,
                metadata_keep_ratio = plan.metadata.keep_ratio,
                score_mode = ?plan.metadata.score_mode,
                "PFlash sparse prefill executed"
            );
            higgs_models::progress::report_prefill_progress(logical_next_pos, logical_next_pos)?;
            output.logits
        } else if let Some(ref batch) = prepared.image_batch {
            // Multimodal path: full forward (VLMs need all tokens for vision)
            prepared
                .model
                .forward_multimodal(&prepared.prompt_array, batch, &mut prepared.cache)
                .map_err(EngineError::Mlx)?
        } else {
            // Text-only prefill: use chunked prefill for long sequences to bound
            // peak memory, otherwise single-pass with last-token-only LM head.
            if store_prefix_cache && !capture_hidden && prefill_tap_layers.is_none() {
                self.store_preamble_checkpoint(
                    prompt_tokens,
                    generation_suffix,
                    prepared,
                    checkpoint_id,
                    &mut None,
                )?;
            }
            let seq_len = prepared.prompt_array.shape().get(1).copied().unwrap_or(0);
            let chunked_threshold = self.tuning.chunked_prefill_threshold();
            let chunked_size = self.tuning.chunked_prefill_chunk_size();

            // Hybrid (GDN/SSM) two-phase split. A hybrid cache can't be trimmed
            // after prefill, so the only way to store a clone that excludes the
            // non-recurring generation-prompt suffix (which diverges cross-turn
            // once the assistant's real reply is in history) is to snapshot the
            // cache BEFORE the suffix is prefilled. Forward the conversation body,
            // snapshot, then forward the suffix to obtain the generation logits.
            // Bit-identical to a single-pass prefill: chunked prefill already
            // advances the cache token-by-token, so body-then-suffix == full.
            let is_hybrid = matches!(prepared.cache, AnyCache::Hybrid(_));
            // Floor to a coarse checkpoint quantum so the fixed-size GDN
            // snapshot is not duplicated for every ordinary block. The
            // prefix cache restores this checkpoint and the normal prefill
            // path replays the remaining tail. A short body has no checkpoint
            // and therefore remains on the existing non-stored hybrid path.
            let split_at = if store_prefix_cache && matches!(prepared.cache, AnyCache::Qwen4(_)) {
                exact_generation_body(&prepared.actual_prompt_tokens, generation_suffix)
                    .map_or(0, <[u32]>::len)
            } else if store_prefix_cache && is_hybrid {
                exact_generation_body(&prepared.actual_prompt_tokens, generation_suffix)
                    .map_or(0, |body| hybrid_checkpoint_boundary(body.len()))
            } else {
                0
            };
            tracing::debug!(target: "higgs_mem", seq_len, split_at, capture_hidden, chunked_threshold, chunked_size, "prefill plan");
            trace_mlx_memory("prefill_start", usize::try_from(seq_len).unwrap_or(0));

            if split_at > 0 {
                // Phase 1: advance the cache over the conversation body. When the
                // caller wants hidden states (MTP priming), capture the body's
                // hidden here so the full-prompt hidden can be reconstructed by
                // concatenation after Phase 2 (the MTP head needs every prompt
                // token's hidden, not just the suffix's).
                // `split_at` came from a successful exact `strip_suffix`, so the
                // body slice is structurally within the prompt.
                let body_ids = prepared
                    .actual_prompt_tokens
                    .get(..split_at)
                    .unwrap_or_default();
                let body_array = Array::from(body_ids).index(NewAxis);
                let chunked_threshold_len =
                    usize::try_from(chunked_threshold).unwrap_or(usize::MAX);
                let body_hidden = if capture_hidden {
                    let (hidden, _logits) = prepared
                        .model
                        .forward_with_hidden_last_token_logits(
                            &body_array,
                            None,
                            &mut prepared.cache,
                        )
                        .map_err(EngineError::Mlx)?;
                    Some(hidden)
                } else if body_ids.len() > chunked_threshold_len {
                    prepared
                        .model
                        .forward_chunked(&body_array, &mut prepared.cache, chunked_size)
                        .map_err(EngineError::Mlx)?;
                    None
                } else {
                    prepared
                        .model
                        .forward_last_token(&body_array, None, &mut prepared.cache)
                        .map_err(EngineError::Mlx)?;
                    None
                };
                // Snapshot at the clean conversation boundary. KV layers update
                // in place (append to the same buffer), so a shallow `clone()`
                // would share that buffer and Phase 2's suffix forward below would
                // append the gen-suffix KV into the snapshot, corrupting it (silent
                // decode divergence on reuse, ~token 10). `deep_clone()` evals and
                // deep-copies the in-place KV buffers into independent storage
                // (GDN/SSM layers are functional and stay cheap-shallow), freezing
                // the snapshot independent of Phase 2.
                prepared.stored_clone = Some(prepared.cache.deep_clone());
                trace_mlx_memory("hybrid_body_snapshot", split_at);
                // DIAGNOSTIC (env HIGGS_DIAG_STORE_DRIFT=1): throwaway cold
                // forward over the FULL prompt on a second fresh cache, compare
                // its [..split_at] KV to the two-phase stored_clone. If they
                // differ, the body snapshot's KV drifts from a cold single-pass
                // forward at a different seq_len — the store-side drift Route A
                // targets. Runs once per process when the body is large enough
                // (>= HIGGS_DIAG_STORE_DRIFT_MIN_LEN, default 0) to also probe
                // the large-body regime where the secondary divergence appears.
                if Self::probe_store_drift_enabled(split_at) {
                    self.probe_store_drift(prepared, split_at);
                }
                // Phase 2: forward the gen-suffix to obtain the final logits.
                let suffix_ids = prepared
                    .actual_prompt_tokens
                    .get(split_at..)
                    .unwrap_or_default();
                let suffix_array = Array::from(suffix_ids).index(NewAxis);
                if capture_hidden {
                    let (suffix_hidden, logits) = prepared
                        .model
                        .forward_with_hidden_last_token_logits(
                            &suffix_array,
                            None,
                            &mut prepared.cache,
                        )
                        .map_err(EngineError::Mlx)?;
                    // Reconstruct the full-prompt hidden for the MTP head.
                    prefill_hidden = match body_hidden {
                        Some(bh) => Some(
                            mlx_rs::ops::concatenate_axis(&[&bh, &suffix_hidden], 1)
                                .map_err(EngineError::Mlx)?,
                        ),
                        None => Some(suffix_hidden),
                    };
                    logits
                } else if suffix_ids.len() > chunked_threshold_len {
                    prepared
                        .model
                        .forward_chunked(&suffix_array, &mut prepared.cache, chunked_size)
                        .map_err(EngineError::Mlx)?
                } else {
                    prepared
                        .model
                        .forward_last_token(&suffix_array, None, &mut prepared.cache)
                        .map_err(EngineError::Mlx)?
                }
            } else if capture_hidden && seq_len <= chunked_threshold {
                let (hidden, logits) = match prefill_tap_layers {
                    Some(layers) if !layers.is_empty() => {
                        let (hidden, logits, taps) = prepared
                            .model
                            .forward_with_hidden_taps(
                                &prepared.prompt_array,
                                None,
                                &mut prepared.cache,
                                layers,
                            )
                            .map_err(EngineError::Mlx)?;
                        if let Some(out) = prefill_taps_out {
                            *out = taps;
                        }
                        (hidden, logits)
                    }
                    _ => prepared
                        .model
                        .forward_with_hidden_last_token_logits(
                            &prepared.prompt_array,
                            None,
                            &mut prepared.cache,
                        )
                        .map_err(EngineError::Mlx)?,
                };
                prefill_hidden = Some(hidden);
                logits
            } else if seq_len > chunked_threshold {
                prepared
                    .model
                    .forward_chunked(&prepared.prompt_array, &mut prepared.cache, chunked_size)
                    .map_err(EngineError::Mlx)?
            } else {
                prepared
                    .model
                    .forward_last_token(&prepared.prompt_array, None, &mut prepared.cache)
                    .map_err(EngineError::Mlx)?
            }
        };
        let last_logits = logits.index((.., -1, ..));

        let constrained_logits = if let Some(cg) = constraint {
            cg.apply_mask(&last_logits)?
        } else {
            last_logits
        };

        {
            let mut eval_targets: Vec<&Array> = vec![&constrained_logits];
            if let Some(ref hidden) = prefill_hidden {
                eval_targets.push(hidden);
            }
            eval(eval_targets).map_err(EngineError::Mlx)?;
        }
        trace_mlx_memory("prefill_logits", prompt_tokens.len());

        // Skip prefix cache for multimodal (image-specific KV states)
        if store_prefix_cache && prepared.image_batch.is_none() {
            self.store_prefix_cache_after_prefill(
                prompt_tokens,
                generation_suffix,
                prepared,
                checkpoint_id,
            )?;
        }
        trace_mlx_memory("prefix_store", prompt_tokens.len());
        maybe_clear_mlx_cache(
            self.tuning.clear_cache_after_prefill(),
            "simple_post_prefill",
        );

        Ok((constrained_logits, prefill_hidden))
    }

    /// Evaluate prompt KV, then sample the first generation token.
    #[allow(clippy::too_many_arguments)]
    fn run_prefill(
        &self,
        prompt_tokens: &[u32],
        generation_suffix: &[u32],
        prepared: &mut PreparedGeneration<'_>,
        params: &SamplingParams,
        logprob_top_n: Option<u32>,
        constraint: Option<&crate::constrained::ConstrainedGenerator>,
        capture_hidden: bool,
        store_prefix_cache: bool,
        checkpoint_id: Option<&str>,
        compressed_prefill: Option<&SurvivalPlan>,
        prefill_tap_layers: Option<&[usize]>,
        prefill_taps_out: Option<&mut Vec<Array>>,
    ) -> Result<(Array, Option<LogprobArrays>, Option<Array>), EngineError> {
        let (constrained_logits, prefill_hidden) = self.run_prefill_evaluation(
            prompt_tokens,
            generation_suffix,
            prepared,
            constraint,
            capture_hidden,
            store_prefix_cache,
            checkpoint_id,
            compressed_prefill,
            prefill_tap_layers,
            prefill_taps_out,
        )?;
        let current_token = sample_prefill_logits(&constrained_logits, params)?;
        let logprob_data = if let Some(top_n) = logprob_top_n {
            let scaled = if params.temperature <= f32::EPSILON {
                constrained_logits
            } else {
                constrained_logits
                    .multiply(Array::from_f32(1.0 / params.temperature))
                    .map_err(EngineError::Mlx)?
            };
            Some(
                LogprobArrays::compute(&scaled, &current_token, Some(top_n))
                    .map_err(EngineError::Mlx)?,
            )
        } else {
            None
        };

        let mut eval_targets: Vec<&Array> = vec![&current_token];
        if let Some(ref lp) = logprob_data {
            eval_targets.extend(lp.eval_targets());
        }
        eval(eval_targets).map_err(EngineError::Mlx)?;
        prepared._mlx_gate.begin_decode();
        Ok((current_token, logprob_data, prefill_hidden))
    }

    /// Env-gated, runs-once flag for the store-drift diagnostic probe. Only
    /// fires once the body length reaches `HIGGS_DIAG_STORE_DRIFT_MIN_LEN`
    /// (default 0), so it can target the large-body regime.
    fn probe_store_drift_enabled(split_at: usize) -> bool {
        static FIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let on = std::env::var("HIGGS_DIAG_STORE_DRIFT")
            .ok()
            .as_deref()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let min_len = std::env::var("HIGGS_DIAG_STORE_DRIFT_MIN_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        on && split_at >= min_len && !FIRED.swap(true, Ordering::Relaxed)
    }

    /// Env-gated flag for the warm-path drift probe. Fires on EVERY turn where
    /// reuse is active (prepared cache offset > 0) and the full prompt reaches
    /// `HIGGS_DIAG_WARM_DRIFT_MIN_LEN` (default 400) — to track per-turn
    /// accumulation.
    fn probe_warm_drift_enabled(prompt_tokens: &[u32], resident: i32) -> bool {
        let on = std::env::var("HIGGS_DIAG_WARM_DRIFT")
            .ok()
            .as_deref()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let min_len = std::env::var("HIGGS_DIAG_WARM_DRIFT_MIN_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(400);
        on && resident > 0 && prompt_tokens.len() >= min_len
    }

    /// Warm-path drift diagnostic: forward the FULL prompt on a fresh cache and
    /// compare the reused clone's KV (prepared.cache[..offset]) to the fresh full
    /// forward's prefix KV. If they differ, the warm incremental reuse path
    /// (clone built over many turns) drifts from a cold full forward.
    // Diagnostic-only probe (env-gated, runs once): stderr reporting and direct
    // indexing over probe-owned buffers are the point, not a hazard.
    #[allow(
        clippy::print_stderr,
        clippy::indexing_slicing,
        clippy::as_conversions,
        clippy::shadow_unrelated,
        clippy::shadow_reuse
    )]
    fn probe_warm_drift(&self, prompt_tokens: &[u32], prepared: &mut PreparedGeneration<'_>) {
        use higgs_models::LayerCache;
        let resident = prepared.cache.resident_len();
        let mut fresh = match prepared
            .model
            .make_cache_with_config(self.kv_cache_config)
            .map_err(EngineError::Mlx)
        {
            Ok(c) => c,
            Err(e) => {
                eprintln!("DIAG warm-drift: make_cache err {e:?}");
                return;
            }
        };
        let full_array = Array::from(prompt_tokens).index(NewAxis);
        // Fresh-vs-fresh control: forward the body and the full prompt on TWO
        // independent fresh caches and compare. (Both caches must be genuinely
        // fresh — forwarding `fresh` twice would pollute its conv_state and
        // confound the comparison.)
        let mut fresh_body = match prepared
            .model
            .make_cache_with_config(self.kv_cache_config)
            .map_err(EngineError::Mlx)
        {
            Ok(c) => c,
            Err(_) => {
                eprintln!("DIAG warm-drift: make_cache(fresh_body) err");
                return;
            }
        };
        let body_tokens = &prompt_tokens[..(resident as usize).min(prompt_tokens.len())];
        let body_array = Array::from(body_tokens).index(NewAxis);
        higgs_models::diag_request_hidden_capture();
        higgs_models::diag_request_gdn_capture();
        let _ = prepared
            .model
            .forward_with_hidden(&body_array, None, &mut fresh_body);
        let body_h = higgs_models::diag_take_hidden_capture();
        let body_gdn = higgs_models::diag_take_gdn_capture();
        higgs_models::diag_request_hidden_capture();
        higgs_models::diag_request_gdn_capture();
        let _ = prepared
            .model
            .forward_with_hidden(&full_array, None, &mut fresh);
        let full_h = higgs_models::diag_take_hidden_capture();
        let full_gdn = higgs_models::diag_take_gdn_capture();
        if let (Some(bh), Some(fh)) = (body_h.as_ref(), full_h.as_ref()) {
            higgs_models::diag_report_hidden_diff("WARM-FRESH body-vs-full", bh, fh);
        }
        if let (Some(bg), Some(fg)) = (body_gdn.as_ref(), full_gdn.as_ref()) {
            higgs_models::diag_report_gdn_diff("WARM-FRESH body-vs-full", bg, fg);
        }
        let resident_i = resident;
        if resident_i <= 0 {
            return;
        }
        let cmp = |a: Option<&Array>, b: Option<&Array>| -> (f32, usize, Vec<f32>) {
            let (Some(a), Some(b)) = (a, b) else {
                return (f32::INFINITY, 0, vec![]);
            };
            let af = match a.as_dtype(Dtype::Float32) {
                Ok(v) => v,
                Err(_) => return (f32::INFINITY, 0, vec![]),
            };
            let bf = match b.as_dtype(Dtype::Float32) {
                Ok(v) => v,
                Err(_) => return (f32::INFINITY, 0, vec![]),
            };
            let pa = af.index((.., .., 0..resident_i, ..));
            let pb = bf.index((.., .., 0..resident_i, ..));
            if eval([&pa, &pb]).is_err() {
                return (f32::INFINITY, 0, vec![]);
            }
            let sa = pa.as_slice::<f32>();
            let sb = pb.as_slice::<f32>();
            let d = (*af.shape().get(3).unwrap_or(&1)).max(1) as usize;
            let per_pos = resident_i as usize;
            let mut per_pos_max = vec![0.0f32; per_pos];
            let mut max_abs = 0.0f32;
            let mut diffs = 0usize;
            for (i, (x, y)) in sa.iter().zip(sb.iter()).enumerate() {
                let diff = (x - y).abs();
                let pos = (i / d) % per_pos;
                if diff > per_pos_max[pos] {
                    per_pos_max[pos] = diff;
                }
                if diff > max_abs {
                    max_abs = diff;
                }
                if x.to_bits() != y.to_bits() {
                    diffs += 1;
                }
            }
            (max_abs, diffs, per_pos_max)
        };
        let (AnyCache::Hybrid(reused_layers), AnyCache::Hybrid(fresh_layers)) =
            (&prepared.cache, &fresh)
        else {
            eprintln!("DIAG warm-drift: not Hybrid");
            return;
        };
        eprintln!(
            "DIAG warm-drift: comparing reused clone[..{resident_i}] vs fresh full({}) forward",
            prompt_tokens.len()
        );
        let mut global_max = 0.0f32;
        let mut all_per_pos: Vec<f32> = Vec::new();
        for (i, (rl, fl)) in reused_layers.iter().zip(fresh_layers.iter()).enumerate() {
            let (Some(LayerCache::KV(rk)), Some(LayerCache::KV(fk))) = (rl, fl) else {
                continue;
            };
            let (kmax, _kdiff, kpos) = cmp(rk.keys(), fk.keys());
            let (vmax, _vdiff, _vpos) = cmp(rk.values(), fk.values());
            global_max = global_max.max(kmax).max(vmax);
            if i == 3 {
                // Capture the first FA layer's per-position pattern (layer 3).
                all_per_pos = kpos;
            }
        }
        // Characterize the huge-tiny-huge band: count positions in tiny (<0.1)
        // vs huge (>1.0) buckets, and report the longest contiguous tiny run.
        let tiny = all_per_pos.iter().filter(|m| **m < 0.1).count();
        let huge = all_per_pos.iter().filter(|m| **m > 1.0).count();
        let mut best_run = 0usize;
        let mut cur = 0usize;
        let mut best_start = 0usize;
        let mut cur_start = 0usize;
        for (p, m) in all_per_pos.iter().enumerate() {
            if *m < 0.1 {
                if cur == 0 {
                    cur_start = p;
                }
                cur += 1;
                if cur > best_run {
                    best_run = cur;
                    best_start = cur_start;
                }
            } else {
                cur = 0;
            }
        }
        eprintln!(
            "DIAG warm-drift SUMMARY: global_max={global_max:.3e} resident={resident_i} tiny(<0.1)={tiny}/{} huge(>1)={huge} longest_tiny_run=p{best_start}..{}",
            all_per_pos.len(),
            best_start + best_run
        );
        // Fresh-vs-fresh control: fresh_body(=forward body) vs fresh_full[..resident].
        let mut ff_max = 0.0f32;
        if let (AnyCache::Hybrid(bl), AnyCache::Hybrid(fl)) = (&fresh_body, &fresh) {
            for (bl, fl) in bl.iter().zip(fl.iter()) {
                let (Some(LayerCache::KV(bk)), Some(LayerCache::KV(fk))) = (bl, fl) else {
                    continue;
                };
                let (km, _, _) = cmp(bk.keys(), fk.keys());
                let (vm, _, _) = cmp(bk.values(), fk.values());
                ff_max = ff_max.max(km).max(vm);
            }
        }
        eprintln!(
            "DIAG warm-drift FRESH-vs-FRESH (forward(body) vs forward(full)[..body]): max={ff_max:.3e} — clean=>store corrupts clone; dirty=>forward length-dependent at this size"
        );
    }

    /// Store-side drift diagnostic (see [`Self::probe_store_drift_enabled`]).
    /// Forwards the full prompt on a second fresh cache (mirroring a cold
    /// single-pass) and compares `[..split_at]` KV to the stored body snapshot.
    // Diagnostic-only probe — see `probe_warm_drift`.
    #[allow(
        clippy::print_stderr,
        clippy::indexing_slicing,
        clippy::as_conversions,
        clippy::shadow_unrelated,
        clippy::shadow_reuse
    )]
    fn probe_store_drift(&self, prepared: &mut PreparedGeneration<'_>, split_at: usize) {
        use higgs_models::LayerCache;

        // Capture per-layer hidden states for the FULL forward (cold-like).
        higgs_models::diag_request_hidden_capture();
        higgs_models::diag_request_attn_capture();
        let mut fresh = match prepared
            .model
            .make_cache_with_config(self.kv_cache_config)
            .map_err(EngineError::Mlx)
        {
            Ok(c) => c,
            Err(e) => {
                eprintln!("DIAG store-drift: make_cache err {e:?}");
                return;
            }
        };
        let chunk_body = std::env::var("HIGGS_DIAG_CHUNK_BODY").is_ok_and(|v| v == "1");
        let chunk_sz = std::env::var("HIGGS_DIAG_CHUNK_SZ")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(self.tuning.chunked_prefill_chunk_size());
        let fwd_diag = |model: &mut AnyModel, inputs: &Array, cache: &mut AnyCache| -> bool {
            if chunk_body {
                model.forward_chunked(inputs, cache, chunk_sz).is_ok()
            } else {
                model.forward_with_hidden(inputs, None, cache).is_ok()
            }
        };
        if !fwd_diag(&mut prepared.model, &prepared.prompt_array, &mut fresh) {
            eprintln!("DIAG store-drift: forward(full) failed");
            return;
        }
        let full_hidden = higgs_models::diag_take_hidden_capture();
        let full_attn = higgs_models::diag_take_attn_capture();
        // deep_clone `fresh` IMMEDIATELY after its forward, mirroring how
        // production `snap` is captured. The cache stores LAZY slice_update
        // nodes; reading `fresh` later (after other forwards) would let MLX
        // recycle its temporaries and corrupt the comparison. This clone gives a
        // concrete, independent snapshot to compare against `snap`.
        let fresh_snapshot = fresh.deep_clone();
        let Some(snap) = prepared.stored_clone.as_ref() else {
            return;
        };
        let split_i = i32::try_from(split_at).unwrap_or(i32::MAX);
        // CONTROL A (determinism): forward the BODY twice on two fresh caches.
        // If their KV differs, the drift is Metal run-to-run nondeterminism,
        // NOT a seq-len effect — and Route A cannot fix nondeterminism.
        let body_arr = Array::from(&prepared.actual_prompt_tokens[..split_at]).index(NewAxis);
        let mut body_a = match prepared
            .model
            .make_cache_with_config(self.kv_cache_config)
            .map_err(EngineError::Mlx)
        {
            Ok(c) => c,
            Err(e) => {
                eprintln!("DIAG controlA: make_cache err {e:?}");
                return;
            }
        };
        let mut body_b = match prepared
            .model
            .make_cache_with_config(self.kv_cache_config)
            .map_err(EngineError::Mlx)
        {
            Ok(c) => c,
            Err(e) => {
                eprintln!("DIAG controlA: make_cache err {e:?}");
                return;
            }
        };
        // Capture per-layer hidden states for the BODY forward (store-like).
        higgs_models::diag_request_hidden_capture();
        higgs_models::diag_request_attn_capture();
        let _ = fwd_diag(&mut prepared.model, &body_arr, &mut body_a);
        let body_hidden = higgs_models::diag_take_hidden_capture();
        let body_attn = higgs_models::diag_take_attn_capture();
        let _ = prepared
            .model
            .forward_with_hidden(&body_arr, None, &mut body_b);
        // Direct per-layer hidden-state diff: forward(body=90) vs forward(full=95),
        // the exact pair that the KV store-drift measures. Localizes the layer
        // where the body's hidden state first diverges.
        if let (Some(bh), Some(fh)) = (body_hidden.as_ref(), full_hidden.as_ref()) {
            higgs_models::diag_report_hidden_diff("BODY-vs-FULL", bh, fh);
        }
        // Direct first-FA-layer keys diff: pre-write (k_proj+rope) and post-write
        // (cache-stored). If PRE-WRITE differs, h differs (or k_proj/rope is
        // length-dependent). If PRE-WRITE is identical but POST-WRITE differs,
        // the cache write path (update_and_view / mlx_slice_update) corrupts.
        if let (Some(ba), Some(fa)) = (body_attn.as_ref(), full_attn.as_ref()) {
            higgs_models::diag_report_attn_diff("BODY-vs-FULL", ba, fa);
        }
        // DECISIVE: for the FULL forward, compare PRE-write keys (k_proj+rope,
        // eval'd directly) vs POST-write keys (the slice_update result) of the
        // SAME forward. If they differ, `slice_update` corrupts the
        // non-contiguous keys when materializing — the cache write is the bug.
        if let Some((_, Some(pre), Some(post), _, _, _)) = full_attn.as_ref() {
            let a = &pre.0;
            let b = &post.0;
            let d = (*pre.1.get(3).unwrap_or(&1)).max(1) as usize;
            let per_pos = split_at;
            let elems = per_pos * d;
            let mut max_abs = 0.0f32;
            let mut diffs = 0usize;
            let mut per_pos_max = vec![0.0f32; per_pos];
            for i in 0..elems.min(a.len()).min(b.len()) {
                let diff = (a[i] - b[i]).abs();
                let pos = i / d;
                if diff > per_pos_max[pos] {
                    per_pos_max[pos] = diff;
                }
                if diff > max_abs {
                    max_abs = diff;
                }
                if a[i].to_bits() != b[i].to_bits() {
                    diffs += 1;
                }
            }
            let nz: Vec<String> = per_pos_max
                .iter()
                .enumerate()
                .filter(|(_, m)| **m > 0.0)
                .map(|(p, m)| format!("p{p}:{m:.1e}"))
                .collect();
            eprintln!(
                "DIAG PRE-vs-POST same-forward(full): max_abs={max_abs:.3e} diffs={diffs}/{elems} nonzero[{}]",
                nz.join(" ")
            );
        }
        // DECISIVE: does `fresh`'s first-FA cache change between immediate
        // post-write (full_attn capture, mid-forward) and post-forward
        // (fresh_snapshot, deep_clone after the forward)? If yes, the cache is
        // corrupted during the rest of the forward. Compare full_attn.POST-WRITE
        // (Vec) vs fresh_snapshot's first-FA-layer keys read now.
        if let Some((_, _, Some((imm_v, imm_shape)), _, _, _)) = full_attn.as_ref() {
            let AnyCache::Hybrid(fresh_layers) = &fresh_snapshot else {
                eprintln!("DIAG SELF: fresh_snapshot not Hybrid");
                return;
            };
            for fl in fresh_layers.iter() {
                let Some(higgs_models::LayerCache::KV(fk)) = fl else {
                    continue;
                };
                let Some(fka) = fk.keys() else { break };
                let Ok(fkaf) = fka.as_dtype(Dtype::Float32) else {
                    break;
                };
                let pa = fkaf.index((.., .., 0..split_i, ..));
                let _ = eval([&pa]);
                let now_v = pa.as_slice::<f32>().to_vec();
                let d = (*imm_shape.get(3).unwrap_or(&1)).max(1) as usize;
                let per_pos = split_at;
                let elems = per_pos * d;
                let mut max_abs = 0.0f32;
                let mut diffs = 0usize;
                let mut nz: Vec<String> = Vec::new();
                let mut per_pos_max = vec![0.0f32; per_pos];
                for i in 0..elems.min(imm_v.len()).min(now_v.len()) {
                    let diff = (imm_v[i] - now_v[i]).abs();
                    let pos = i / d;
                    if diff > per_pos_max[pos] {
                        per_pos_max[pos] = diff;
                    }
                    if diff > max_abs {
                        max_abs = diff;
                    }
                    if imm_v[i].to_bits() != now_v[i].to_bits() {
                        diffs += 1;
                    }
                }
                for (p, m) in per_pos_max.iter().enumerate() {
                    if *m > 0.0 {
                        nz.push(format!("p{p}:{m:.1e}"));
                    }
                }
                eprintln!(
                    "DIAG SELF fresh first-FA: immediate-vs-postforward max_abs={max_abs:.3e} diffs={diffs}/{elems} nonzero[{}]",
                    nz.join(" ")
                );
                break;
            }
        }
        let cmp = |label: &str, a: Option<&Array>, b: Option<&Array>| -> (bool, f32, usize) {
            let (Some(a), Some(b)) = (a, b) else {
                eprintln!("DIAG {label}: missing array");
                return (false, 0.0, 0);
            };
            // Cast to f32 (lossless for bf16->f32; no-op for f32). Comparing
            // the cast bits is still bit-exact: equal bf16 -> equal f32.
            let a = match a.as_dtype(Dtype::Float32) {
                Ok(v) => v,
                Err(_) => {
                    eprintln!("DIAG {label}: as_dtype f32 failed");
                    return (false, 0.0, 0);
                }
            };
            let b = match b.as_dtype(Dtype::Float32) {
                Ok(v) => v,
                Err(_) => {
                    eprintln!("DIAG {label}: as_dtype f32 failed");
                    return (false, 0.0, 0);
                }
            };
            let pa = a.index((.., .., 0..split_i, ..));
            let pb = b.index((.., .., 0..split_i, ..));
            if eval([&pa, &pb]).is_err() {
                eprintln!("DIAG {label}: eval failed");
                return (false, 0.0, 0);
            }
            let sa = pa.as_slice::<f32>();
            let sb = pb.as_slice::<f32>();
            if sa.len() != sb.len() {
                eprintln!(
                    "DIAG {label}: shape mismatch {} vs {} (split={split_i})",
                    sa.len(),
                    sb.len()
                );
                return (false, f32::INFINITY, sa.len().max(sb.len()));
            }
            let mut exact = true;
            let mut max_abs = 0.0f32;
            let mut diffs = 0usize;
            for (x, y) in sa.iter().zip(sb.iter()) {
                if x.to_bits() != y.to_bits() {
                    exact = false;
                    diffs += 1;
                }
                let d = (x - y).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
            eprintln!(
                "DIAG {label}: bit_exact={exact} max_abs={max_abs:.3e} diff_elems={diffs}/{}",
                sa.len()
            );
            (exact, max_abs, diffs)
        };
        let (AnyCache::Hybrid(fresh_layers), AnyCache::Hybrid(snap_layers)) =
            (&fresh_snapshot, snap)
        else {
            eprintln!("DIAG store-drift: cache not Hybrid, skipping");
            return;
        };
        // Dump raw values: first-FA-layer keys, position 0, head 0, first 4 elems
        // for fresh_snapshot vs snap vs full_attn.POST (X). Rules out comparison
        // artifacts and shows whose data is actually wrong.
        for (fl, sl) in fresh_layers.iter().zip(snap_layers.iter()) {
            let (Some(LayerCache::KV(fk)), Some(LayerCache::KV(sk))) = (fl, sl) else {
                continue;
            };
            let dump = |label: &str, a: Option<&Array>| -> String {
                let Some(a) = a else {
                    return format!("{label}: none");
                };
                let Ok(af) = a.as_dtype(Dtype::Float32) else {
                    return format!("{label}: dtype err");
                };
                let p = af.index((.., .., 0..1, ..));
                let _ = eval([&p]);
                let s = p.as_slice::<f32>();
                format!(
                    "{label} offset={} [{}]",
                    a.shape()[2],
                    s.iter()
                        .take(4)
                        .map(|v| format!("{v:.3}"))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            };
            eprintln!(
                "DIAG VALS first-FA p0: {} | {}",
                dump("fresh", fk.keys()),
                dump("snap", sk.keys())
            );
            break;
        }
        // Localize the diff per position (axis 2) for the FIRST KV layer keys,
        // collapsing across heads/head-dim, to see if it concentrates at the
        // body tail (windowing/offset leak) vs spread (tiling) vs misaligned.
        for (fl, sl) in fresh_layers.iter().zip(snap_layers.iter()) {
            let (Some(LayerCache::KV(fk)), Some(LayerCache::KV(sk))) = (fl, sl) else {
                continue;
            };
            let (Some(ak), Some(bk)) = (fk.keys(), sk.keys()) else {
                break;
            };
            let (Ok(af), Ok(bf)) = (ak.as_dtype(Dtype::Float32), bk.as_dtype(Dtype::Float32))
            else {
                break;
            };
            let pa = af.index((.., .., 0..split_i, ..));
            let pb = bf.index((.., .., 0..split_i, ..));
            let _ = eval([&pa, &pb]);
            let shape = pa.shape();
            let h = *shape.get(1).unwrap_or(&1);
            let split = *shape.get(2).unwrap_or(&1);
            let d = *shape.get(3).unwrap_or(&1).max(&1);
            let sa = pa.as_slice::<f32>();
            let sb = pb.as_slice::<f32>();
            let mut per_pos_max = vec![0.0f32; split as usize];
            let mut per_pos_diffs = vec![0u32; split as usize];
            for (i, (x, y)) in sa.iter().zip(sb.iter()).enumerate() {
                let pos = ((i as i32 / d) % split) as usize;
                let dd = (x - y).abs();
                if dd > per_pos_max[pos] {
                    per_pos_max[pos] = dd;
                }
                if x.to_bits() != y.to_bits() {
                    per_pos_diffs[pos] += 1;
                }
            }
            eprintln!(
                "DIAG LOC first-KV-keys: H={h} split={split} D={d} fresh.offset={} snap.offset={}",
                fresh_snapshot.resident_len(),
                snap.resident_len()
            );
            // Print compact per-position summary: only positions with nonzero diff.
            let nz: Vec<String> = per_pos_max
                .iter()
                .enumerate()
                .filter(|&(_, &m)| m > 0.0)
                .map(|(p, &m)| format!("pos{p}:{m:.2e}/{}", per_pos_diffs[p]))
                .collect();
            eprintln!(
                "DIAG LOC nonzero positions (pos:max_abs/diffs): {}",
                nz.join(" ")
            );
            break;
        }
        let mut all_exact = true;
        let mut global_max = 0.0f32;
        for (i, (fl, sl)) in fresh_layers.iter().zip(snap_layers.iter()).enumerate() {
            let (Some(LayerCache::KV(fk)), Some(LayerCache::KV(sk))) = (fl, sl) else {
                continue;
            };
            let (ke, km, _) = cmp(&format!("L{i:02}_keys"), fk.keys(), sk.keys());
            let (ve, vm, _) = cmp(&format!("L{i:02}_vals"), fk.values(), sk.values());
            all_exact &= ke & ve;
            global_max = global_max.max(km).max(vm);
        }
        eprintln!(
            "DIAG store-drift SUMMARY: all_bit_exact={all_exact} global_max_abs={global_max:.3e} (split_at={split_at}, full_len={})",
            prepared.actual_prompt_tokens.len()
        );
        // CONTROL A report: body-vs-body (run-to-run determinism). If this is
        // NOT bit_exact, the engine's forward is nondeterministic and the
        // store-drift above is partly/wholly nondeterminism, not a seq-len effect.
        let (AnyCache::Hybrid(ba), AnyCache::Hybrid(bb)) = (&body_a, &body_b) else {
            return;
        };
        let mut ctrl_exact = true;
        let mut ctrl_max = 0.0f32;
        let mut ctrl_diffs = 0usize;
        for (la, lb) in ba.iter().zip(bb.iter()) {
            let (Some(LayerCache::KV(ka)), Some(LayerCache::KV(kb))) = (la, lb) else {
                continue;
            };
            let (ke, km, kd) = cmp("CTRL", ka.keys(), kb.keys());
            let (ve, vm, vd) = cmp("CTRL", ka.values(), kb.values());
            ctrl_exact &= ke & ve;
            ctrl_max = ctrl_max.max(km).max(vm);
            ctrl_diffs += kd + vd;
        }
        eprintln!(
            "DIAG CONTROL-A (body-vs-body determinism): bit_exact={ctrl_exact} max_abs={ctrl_max:.3e} total_diffs={ctrl_diffs}"
        );
        // CONTROL-B (prepared.cache cleanliness): compare snap (body forward on
        // prepared.cache) vs body_a (body forward on a truly fresh cache). If
        // they differ, prepared.cache was NOT empty before the body forward —
        // residual tokens shifted the KV layout, and the "store drift" is an
        // unclean-cache artifact, not a seq-len tiling effect.
        let (AnyCache::Hybrid(snap_layers), AnyCache::Hybrid(ba_layers)) = (snap, &body_a) else {
            return;
        };
        let mut cb_exact = true;
        let mut cb_max = 0.0f32;
        let mut cb_diffs = 0usize;
        for (ls, la) in snap_layers.iter().zip(ba_layers.iter()) {
            let (Some(LayerCache::KV(ks)), Some(LayerCache::KV(ka))) = (ls, la) else {
                continue;
            };
            let (ke, km, kd) = cmp("CTRLB-K", ks.keys(), ka.keys());
            let (ve, vm, vd) = cmp("CTRLB-V", ks.values(), ka.values());
            cb_exact &= ke & ve;
            cb_max = cb_max.max(km).max(vm);
            cb_diffs += kd + vd;
        }
        eprintln!(
            "DIAG CONTROL-B (snap-vs-freshbody, prepared.cache clean?): bit_exact={cb_exact} max_abs={cb_max:.3e} total_diffs={cb_diffs}"
        );
        // VARY-SUFFIX SWEEP: forward body+K for K in {2,5,10} on fresh caches,
        // compare [..split_at] KV to body_a. If appending K tokens changes the
        // FIRST K body positions, the model has a structural non-causal op
        // (Route A chunking cannot fix that). If it changes the LAST ~K (near
        // the boundary) or spreads as tiny FP tiling, it's a tiling effect.
        let total = prepared.actual_prompt_tokens.len();
        for k in [2usize, 5, 10] {
            let end = (split_at + k).min(total);
            if end <= split_at {
                continue;
            }
            let arr = Array::from(&prepared.actual_prompt_tokens[..end]).index(NewAxis);
            let mut c = match prepared
                .model
                .make_cache_with_config(self.kv_cache_config)
                .map_err(EngineError::Mlx)
            {
                Ok(c) => c,
                Err(_) => continue,
            };
            let _ = prepared.model.forward_with_hidden(&arr, None, &mut c);
            let (AnyCache::Hybrid(cl), AnyCache::Hybrid(bl)) = (&c, &body_a) else {
                continue;
            };
            // Localize on the first KV layer keys.
            for (cf, bf) in cl.iter().zip(bl.iter()) {
                let (Some(LayerCache::KV(ck)), Some(LayerCache::KV(bk))) = (cf, bf) else {
                    continue;
                };
                let (Some(ak), Some(bk2)) = (ck.keys(), bk.keys()) else {
                    break;
                };
                let (Ok(af), Ok(bf2)) = (ak.as_dtype(Dtype::Float32), bk2.as_dtype(Dtype::Float32))
                else {
                    break;
                };
                let pa = af.index((.., .., 0..split_i, ..));
                let pb = bf2.index((.., .., 0..split_i, ..));
                let _ = eval([&pa, &pb]);
                let shape = pa.shape();
                let d = *shape.get(3).unwrap_or(&1).max(&1);
                let split = *shape.get(2).unwrap_or(&1);
                let sa = pa.as_slice::<f32>();
                let sb = pb.as_slice::<f32>();
                let mut per_pos_max = vec![0.0f32; split as usize];
                for (i, (x, y)) in sa.iter().zip(sb.iter()).enumerate() {
                    let pos = ((i as i32 / d) % split) as usize;
                    let dd = (x - y).abs();
                    if dd > per_pos_max[pos] {
                        per_pos_max[pos] = dd;
                    }
                }
                let nz: Vec<String> = per_pos_max
                    .iter()
                    .enumerate()
                    .filter(|&(_, &m)| m > 0.0)
                    .map(|(p, &m)| format!("pos{p}:{m:.1e}"))
                    .collect();
                eprintln!(
                    "DIAG SWEEP body+{k} (len={end}) vs body: first-KV-keys nonzero positions: {}",
                    nz.join(" ")
                );
                break;
            }
        }
    }

    /// Decode a single step: forward pass on the current token, apply penalties
    /// and optional constraint mask, then sample. Returns `(next_token, Option<LogprobArrays>)`.
    fn decode_step(
        current_token: &Array,
        model: &mut AnyModel,
        cache: &mut AnyCache,
        params: &SamplingParams,
        generated_tokens: &[u32],
        logprob_top_n: Option<u32>,
        constraint: Option<&crate::constrained::ConstrainedGenerator>,
    ) -> Result<(Array, Option<LogprobArrays>), EngineError> {
        let decode_input = current_token.index((.., NewAxis));
        let logits = model
            .forward(&decode_input, None, cache)
            .map_err(EngineError::Mlx)?;
        let sliced = logits.index((.., -1, ..));

        let penalized =
            apply_penalties(&sliced, generated_tokens, params).map_err(EngineError::Mlx)?;

        // Apply constraint mask if structured output is requested
        let constrained = if let Some(cg) = constraint {
            cg.apply_mask(&penalized)?
        } else {
            penalized
        };

        let next_token = sample(&constrained, params).map_err(EngineError::Mlx)?;

        let logprob_data = if let Some(top_n) = logprob_top_n {
            // Compute logprobs from the same distribution we sampled from.
            // Temperature is already accounted for inside `sample`, so we
            // replicate the scaling here for the logprob computation.
            let scaled = if params.temperature <= f32::EPSILON {
                constrained
            } else {
                constrained
                    .multiply(mlx_rs::array!(1.0 / params.temperature))
                    .map_err(EngineError::Mlx)?
            };
            Some(
                LogprobArrays::compute(&scaled, &next_token, Some(top_n))
                    .map_err(EngineError::Mlx)?,
            )
        } else {
            None
        };

        Ok((next_token, logprob_data))
    }

    /// Cache-resident multi-turn generation: keep the conversation's KV cache
    /// alive across tool hops and prefill ONLY the new suffix on the next turn
    /// (no re-prefill of history). Opt-in per conversation via `session_id`. On
    /// the first turn — or a conversation that diverged from the retained cache —
    /// it falls back to a clean full prefill (the non-destructive continuation
    /// fork guard) and retains the resulting cache; on a continuation it forks
    /// the retained cache and keeps the prior boundary published until a valid
    /// successor replaces it.
    /// Greedy decode with MTP speculation when the model ships a head (the
    /// stop-aware cycle keeps the retained cache 1:1 with the stashed tokens);
    /// plain sequential decode otherwise.
    ///
    /// # Retained precision policy
    ///
    /// Below both the session-token cap and TurboQuant activation boundary,
    /// retained KV remains dense and the continuation path preserves the same
    /// numerical primitives as cold dense prefill. Beyond either boundary,
    /// retention uses TurboQuant and becomes a best-effort latency optimization.
    /// In both cases the continuation prompt is reconciled in text space
    /// (decode the retained tokens, strip `<think>` blocks, re-match the prefix),
    /// which can diverge from a cleanly-rendered stateless prompt.
    ///
    /// For dense KV models, the normal radix prefix cache reconstructs cached KV
    /// exactly. For Hybrid models, both radix and session continuation are
    /// latency optimizations with bounded deterministic drift versus a cold
    /// one-shot full prefill; the session path is the right option when the user
    /// experience depends on avoiding repeated long-context prefill.
    ///
    pub fn generate_continued(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
    ) -> Result<SessionGeneration, EngineError> {
        self.generate_continued_with_thinking(
            session_id,
            prompt_tokens,
            max_tokens,
            params,
            self.enable_thinking,
        )
    }

    /// Cache-resident generation with request-scoped thinking control.
    ///
    /// The same flag must be used to render `prompt_tokens` and to select the
    /// decode path. In particular, an explicit no-thinking request may enter
    /// the exact paired dSpark domain even when the engine's legacy default is
    /// thinking-enabled.
    pub fn generate_continued_with_thinking(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        enable_thinking: bool,
    ) -> Result<SessionGeneration, EngineError> {
        self.generate_continued_impl(
            session_id,
            prompt_tokens,
            max_tokens,
            params,
            enable_thinking,
            None,
        )
    }

    /// Cache-resident generation that streams each decoded token to `sender`
    /// as it is produced, instead of buffering the whole completion and
    /// returning it in one shot at the end.
    ///
    /// This is the session-continuation counterpart of
    /// [`Self::generate_streaming_with_thinking`]: same wire contract
    /// (`StreamingOutput` per step, `finish_reason` set on the terminal
    /// chunk), but decoding from the retained per-session KV cache. The
    /// DFlash speculation route has no incremental decode loop today, so it
    /// falls back to the existing buffered path internally and emits the
    /// whole completion as a single chunk — every other route (MTP-family
    /// and plain autoregressive, which cover the overwhelming majority of
    /// cache-resident turns) streams token-by-token.
    pub fn generate_continued_streaming_with_thinking(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
    ) -> Result<(), EngineError> {
        self.generate_continued_impl(
            session_id,
            prompt_tokens,
            max_tokens,
            params,
            enable_thinking,
            Some(sender),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_session_routed_with_thinking(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        max_tokens: u32,
        params: &SamplingParams,
        enable_thinking: bool,
        tool_payload: SessionPromptTracePayloadStats,
        pflash_policy: &PFlashPromptPolicy,
        continuation_policy: SessionContinuationPolicy,
        assumed_retained_prefix_tokens: u64,
    ) -> Result<SessionGeneration, EngineError> {
        let timing = std::env::var("HIGGS_DIAG_SESSION_TIMING").is_ok_and(|v| v == "1");
        let total_start = std::time::Instant::now();
        let session_lock = self.session_lock_for(session_id);
        let _session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let retained_tokens = self.retained_session_tokens(session_id);
        // Worker-acceptance revalidation of the admission fact: capacity
        // charged only the uncached suffix measured before admission. If the
        // retained prefix shrank since (lease eviction, drop), the remaining
        // prefill would exceed the reservation — fail as a typed continuation
        // miss so the client retries against freshly measured capacity.
        let actual_prefix = retained_tokens
            .as_deref()
            .map(|retained| {
                retained
                    .iter()
                    .zip(prompt_tokens)
                    .take_while(|(retained, prompt)| retained == prompt)
                    .count()
            })
            .unwrap_or(0);
        let actual_prefix = u64::try_from(actual_prefix).unwrap_or(u64::MAX);
        if assumed_retained_prefix_tokens > actual_prefix {
            return Err(EngineError::RetainedSessionUnavailable(session_id));
        }
        let run_mode = if max_tokens == 0 {
            SessionRunMode::PrefillOnly
        } else {
            SessionRunMode::Generation
        };
        let continued_prompt = self.continued_prompt_tokens_from_retained(
            session_id,
            retained_tokens.as_deref(),
            prompt_tokens,
            messages,
            tools,
            enable_thinking,
        );
        if !successor_fits_retention_token_cap(
            continued_prompt.len(),
            max_tokens,
            self.kv_cache_config.max_session_tokens,
        ) {
            return Err(EngineError::RetainedSessionUnavailable(session_id));
        }
        self.reject_diverged_retained_session(
            session_id,
            retained_tokens.as_deref(),
            &continued_prompt,
            run_mode,
        )?;
        let strategy = session_prefill_strategy(
            session_id,
            retained_tokens.as_deref(),
            &continued_prompt,
            self.session_max_suffix_prefill_tokens,
            self.pflash_can_run_stateless_for_prompt(&continued_prompt),
        );
        let exact_retained_prefix = retained_tokens.as_deref().is_some_and(|retained| {
            retained_continuation_prior_len(retained, &continued_prompt, run_mode).is_some()
        });
        if continuation_policy == SessionContinuationPolicy::RequireContinuation
            && (!matches!(strategy, SessionPrefillStrategy::Continue { .. })
                || !exact_retained_prefix)
        {
            return Err(self.required_continuation_miss(
                session_id,
                strategy,
                retained_tokens.as_deref(),
                continued_prompt.len(),
            ));
        }

        #[cfg(test)]
        if continuation_policy == SessionContinuationPolicy::RequireContinuation {
            self.inject_post_admission_hard_eviction_for_test(session_id);
        }

        match strategy {
            SessionPrefillStrategy::Continue { session_id } => {
                self.record_and_log_session_prompt_trace(
                    session_id,
                    retained_tokens.as_deref(),
                    prompt_tokens,
                    &continued_prompt,
                    tool_payload,
                    SessionPromptTraceOutcome::Continued,
                );
                self.generate_continued_impl_locked(
                    session_id,
                    &continued_prompt,
                    max_tokens,
                    params,
                    enable_thinking,
                    None,
                    continuation_policy,
                    None,
                    timing,
                    total_start,
                )
            }
            SessionPrefillStrategy::BootstrapExact { session_id, reason } => {
                self.record_and_log_session_prompt_trace(
                    session_id,
                    retained_tokens.as_deref(),
                    prompt_tokens,
                    &continued_prompt,
                    tool_payload,
                    SessionPromptTraceOutcome::ExactBootstrap,
                );
                self.handle_session_exact_bootstrap(session_id, reason);
                self.generate_continued_impl_locked(
                    session_id,
                    &continued_prompt,
                    max_tokens,
                    params,
                    enable_thinking,
                    None,
                    continuation_policy,
                    None,
                    timing,
                    total_start,
                )
            }
            SessionPrefillStrategy::BootstrapPFlash { session_id } => {
                self.record_and_log_session_prompt_trace(
                    session_id,
                    retained_tokens.as_deref(),
                    prompt_tokens,
                    &continued_prompt,
                    tool_payload,
                    SessionPromptTraceOutcome::PFlashBootstrap,
                );
                self.handle_session_pflash_bootstrap(session_id);
                self.generate_session_pflash_bootstrap(
                    &continued_prompt,
                    max_tokens,
                    params,
                    enable_thinking,
                    pflash_policy,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_session_routed_streaming_with_thinking(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        max_tokens: u32,
        params: &SamplingParams,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
        tool_payload: SessionPromptTracePayloadStats,
        pflash_policy: &PFlashPromptPolicy,
        continuation_policy: SessionContinuationPolicy,
        mut acceptance: Option<SessionStreamAcceptance>,
        assumed_retained_prefix_tokens: u64,
    ) -> Result<(), EngineError> {
        let timing = std::env::var("HIGGS_DIAG_SESSION_TIMING").is_ok_and(|v| v == "1");
        let total_start = std::time::Instant::now();
        let session_lock = self.session_lock_for(session_id);
        let _session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let retained_tokens = self.retained_session_tokens(session_id);
        // Worker-acceptance revalidation of the admission fact: capacity
        // charged only the uncached suffix measured before admission. If the
        // retained prefix shrank since (lease eviction, drop), the remaining
        // prefill would exceed the reservation — fail as a typed continuation
        // miss so the client retries against freshly measured capacity.
        let actual_prefix = retained_tokens
            .as_deref()
            .map(|retained| {
                retained
                    .iter()
                    .zip(prompt_tokens)
                    .take_while(|(retained, prompt)| retained == prompt)
                    .count()
            })
            .unwrap_or(0);
        let actual_prefix = u64::try_from(actual_prefix).unwrap_or(u64::MAX);
        if assumed_retained_prefix_tokens > actual_prefix {
            if let Some(acceptance) = acceptance.take() {
                let _ = acceptance.send(Err(session_id));
            }
            return Err(EngineError::RetainedSessionUnavailable(session_id));
        }
        let run_mode = if max_tokens == 0 {
            SessionRunMode::PrefillOnly
        } else {
            SessionRunMode::Generation
        };
        let continued_prompt = self.continued_prompt_tokens_from_retained(
            session_id,
            retained_tokens.as_deref(),
            prompt_tokens,
            messages,
            tools,
            enable_thinking,
        );
        if !successor_fits_retention_token_cap(
            continued_prompt.len(),
            max_tokens,
            self.kv_cache_config.max_session_tokens,
        ) {
            if let Some(acceptance) = acceptance.take() {
                let _ = acceptance.send(Err(session_id));
            }
            return Err(EngineError::RetainedSessionUnavailable(session_id));
        }
        if let Err(error) = self.reject_diverged_retained_session(
            session_id,
            retained_tokens.as_deref(),
            &continued_prompt,
            run_mode,
        ) {
            if let Some(acceptance) = acceptance.take() {
                let _ = acceptance.send(Err(session_id));
            }
            return Err(error);
        }
        let strategy = session_prefill_strategy(
            session_id,
            retained_tokens.as_deref(),
            &continued_prompt,
            self.session_max_suffix_prefill_tokens,
            self.pflash_can_run_stateless_for_prompt(&continued_prompt),
        );
        let exact_retained_prefix = retained_tokens.as_deref().is_some_and(|retained| {
            retained_continuation_prior_len(retained, &continued_prompt, run_mode).is_some()
        });
        if continuation_policy == SessionContinuationPolicy::RequireContinuation
            && (!matches!(strategy, SessionPrefillStrategy::Continue { .. })
                || !exact_retained_prefix)
        {
            if let Some(acceptance) = acceptance.take() {
                let _ = acceptance.send(Err(session_id));
            }
            return Err(self.required_continuation_miss(
                session_id,
                strategy,
                retained_tokens.as_deref(),
                continued_prompt.len(),
            ));
        }

        match strategy {
            SessionPrefillStrategy::Continue { session_id } => {
                self.record_and_log_session_prompt_trace(
                    session_id,
                    retained_tokens.as_deref(),
                    prompt_tokens,
                    &continued_prompt,
                    tool_payload,
                    SessionPromptTraceOutcome::Continued,
                );
                self.generate_continued_impl_locked(
                    session_id,
                    &continued_prompt,
                    max_tokens,
                    params,
                    enable_thinking,
                    Some(sender),
                    continuation_policy,
                    acceptance,
                    timing,
                    total_start,
                )?;
                Ok(())
            }
            SessionPrefillStrategy::BootstrapExact { session_id, reason } => {
                self.record_and_log_session_prompt_trace(
                    session_id,
                    retained_tokens.as_deref(),
                    prompt_tokens,
                    &continued_prompt,
                    tool_payload,
                    SessionPromptTraceOutcome::ExactBootstrap,
                );
                self.handle_session_exact_bootstrap(session_id, reason);
                self.generate_continued_impl_locked(
                    session_id,
                    &continued_prompt,
                    max_tokens,
                    params,
                    enable_thinking,
                    Some(sender),
                    continuation_policy,
                    None,
                    timing,
                    total_start,
                )?;
                Ok(())
            }
            SessionPrefillStrategy::BootstrapPFlash { session_id } => {
                self.record_and_log_session_prompt_trace(
                    session_id,
                    retained_tokens.as_deref(),
                    prompt_tokens,
                    &continued_prompt,
                    tool_payload,
                    SessionPromptTraceOutcome::PFlashBootstrap,
                );
                self.handle_session_pflash_bootstrap(session_id);
                self.generate_session_pflash_bootstrap_streaming(
                    &continued_prompt,
                    max_tokens,
                    params,
                    sender,
                    enable_thinking,
                    pflash_policy,
                )
            }
        }
    }

    #[allow(clippy::print_stderr)]
    fn continued_prompt_tokens_from_retained(
        &self,
        session_id: u64,
        retained_tokens: Option<&[u32]>,
        prompt_tokens: &[u32],
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        thinking_enabled: bool,
    ) -> Vec<u32> {
        let diag = std::env::var("HIGGS_DIAG_SESSION_TIMING").is_ok_and(|v| v == "1");
        let Some(retained) = retained_tokens else {
            if diag {
                eprintln!(
                    "DIAG session-continue-fallback: reason=no_retained_cache session_id={session_id} prompt_tokens={}",
                    prompt_tokens.len()
                );
            }
            return prompt_tokens.to_vec();
        };
        let source = self.retained_prompt_source_for_tokens(session_id, retained);
        if let Some(canonical) = select_continuation_candidate(source, prompt_tokens) {
            if diag {
                eprintln!(
                    "DIAG session-continue: canonical-prefill session_id={session_id} retained_tokens={} full_prompt_tokens={}",
                    retained.len(),
                    canonical.len()
                );
            }
            return canonical;
        }
        // The route's tokenization is authoritative. When it already extends
        // the retained cache exactly, keep it byte-for-byte: detokenizing and
        // re-tokenizing a message-boundary delta can otherwise omit the one
        // deliberately unprefilled token or change BPE boundaries. Text-space
        // reconciliation remains only for generated-assistant replay, where
        // the canonical message render is not itself a token-prefix.
        if let Some(canonical) = canonical_prompt_extension(retained, prompt_tokens) {
            if diag {
                eprintln!(
                    "DIAG session-continue: exact-token-prefix session_id={session_id} retained_tokens={} full_prompt_tokens={}",
                    retained.len(),
                    canonical.len()
                );
            }
            return canonical.to_vec();
        }
        // Same escaped text space as the fresh render below, so quoted chat
        // markers in content cannot be mistaken for message boundaries.
        let decoded = match &self.template {
            Some(renderer) => renderer.decode_prompt(&self.tokenizer, retained),
            None => self
                .tokenizer
                .decode(retained, false)
                .map_err(|e| EngineError::Tokenization(e.to_string())),
        };
        let retained_text = match decoded {
            Ok(text) => text,
            Err(error) => {
                if diag {
                    eprintln!(
                        "DIAG session-continue-fallback: reason=decode_retained_failed session_id={session_id} retained_tokens={} error={error}",
                        retained.len()
                    );
                }
                return prompt_tokens.to_vec();
            }
        };
        let full_text = match self.render_chat_prompt_with_thinking(
            messages,
            tools,
            thinking_enabled,
        ) {
            Ok(text) => text,
            Err(error) => {
                if diag {
                    eprintln!(
                        "DIAG session-continue-fallback: reason=render_full_failed session_id={session_id} retained_tokens={} prompt_tokens={} error={error}",
                        retained.len(),
                        prompt_tokens.len()
                    );
                }
                return prompt_tokens.to_vec();
            }
        };
        let Some(delta_text) = message_boundary_delta(&retained_text, &full_text) else {
            if diag {
                let common = common_prefix_bytes(&retained_text, &full_text);
                eprintln!(
                    "DIAG session-continue-fallback: reason=boundary_splice_failed session_id={session_id} retained_tokens={} prompt_tokens={} retained_bytes={} full_bytes={} retained_msgs={} full_msgs={} common_bytes={} retained_tail={:?} full_at_mismatch={:?}",
                    retained.len(),
                    prompt_tokens.len(),
                    retained_text.len(),
                    full_text.len(),
                    retained_text.matches(IM_START).count(),
                    full_text.matches(IM_START).count(),
                    common,
                    preview_around(&retained_text, common),
                    preview_around(&full_text, common)
                );
            }
            return prompt_tokens.to_vec();
        };
        let Ok(delta_ids) = self.encode_rendered_prompt(delta_text) else {
            if diag {
                eprintln!(
                    "DIAG session-continue-fallback: reason=encode_delta_failed session_id={session_id} delta_bytes={}",
                    delta_text.len()
                );
            }
            return prompt_tokens.to_vec();
        };
        if diag {
            eprintln!(
                "DIAG session-continue: matched session_id={session_id} retained_tokens={} delta_tokens={} full_prompt_tokens={}",
                retained.len(),
                delta_ids.len(),
                prompt_tokens.len()
            );
        }
        let mut combined = retained.to_vec();
        combined.extend_from_slice(&delta_ids);
        combined
    }

    fn record_and_log_session_prompt_trace(
        &self,
        session_id: u64,
        retained_tokens: Option<&[u32]>,
        prompt_tokens: &[u32],
        candidate_tokens: &[u32],
        tool_payload: SessionPromptTracePayloadStats,
        outcome: SessionPromptTraceOutcome,
    ) {
        let trace = session_prompt_trace_metrics(
            retained_tokens,
            prompt_tokens,
            candidate_tokens,
            tool_payload,
            outcome,
        );
        if let (Some(retained), Some(divergence_token)) = (retained_tokens, trace.divergence_token)
        {
            let diagnostic =
                token_divergence_diagnostic(retained, candidate_tokens, divergence_token, 8);
            tracing::warn!(
                session_id,
                model = %self.model_name,
                engine_version = env!("CARGO_PKG_VERSION"),
                divergence_token,
                retained_sha256 = %diagnostic.retained_sha256,
                candidate_prefix_sha256 = %diagnostic.candidate_prefix_sha256,
                window_start = diagnostic.window_start,
                window_end = diagnostic.window_end,
                retained_token_ids = ?diagnostic.retained_window,
                candidate_token_ids = ?diagnostic.candidate_window,
                "retained session token divergence"
            );
        }
        tracing::info!(
            session_id,
            prompt_tokens = trace.prompt_tokens,
            retained_tokens = trace.retained_tokens,
            candidate_tokens = trace.candidate_tokens,
            suffix_tokens = trace.suffix_tokens,
            common_prefix_tokens = trace.common_prefix_tokens,
            divergence_token = ?trace.divergence_token,
            boundary_splice = trace.boundary_splice,
            tool_result_messages = trace.tool_result_messages,
            tool_result_bytes = trace.tool_result_bytes,
            tool_result_largest_bytes = trace.tool_result_largest_bytes,
            ?outcome,
            "session prompt/cache trace"
        );
        self.record_session_prompt_trace(trace);
    }

    fn handle_session_exact_bootstrap(&self, session_id: u64, reason: SessionBootstrapReason) {
        tracing::info!(
            session_id,
            ?reason,
            "session continuation bootstrapping exact retained prefill path"
        );
    }

    fn handle_session_pflash_bootstrap(&self, session_id: u64) {
        tracing::info!(
            session_id,
            "session continuation bootstrapping degraded stateless PFlash prefill path"
        );
    }

    fn generate_session_pflash_bootstrap(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        enable_thinking: bool,
        pflash_policy: &PFlashPromptPolicy,
    ) -> Result<SessionGeneration, EngineError> {
        let output = self.generate_with_thinking_and_pflash_policy(
            prompt_tokens,
            max_tokens,
            params,
            &[],
            false,
            None,
            enable_thinking,
            None,
            None,
            None,
            pflash_policy,
        )?;
        Ok(SessionGeneration {
            text: output.text,
            completion_tokens: output.completion_tokens,
            finish_reason: output.finish_reason,
            prompt_tokens: output.prompt_tokens,
            prefilled_tokens: output.prompt_tokens,
            outcome: SessionOutcome::PFlashBootstrap,
            continued: false,
        })
    }

    fn generate_session_pflash_bootstrap_streaming(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
        pflash_policy: &PFlashPromptPolicy,
    ) -> Result<(), EngineError> {
        self.generate_streaming_with_thinking_and_pflash_policy(
            prompt_tokens,
            max_tokens,
            params,
            &[],
            false,
            None,
            sender,
            enable_thinking,
            false,
            None,
            None,
            None,
            pflash_policy,
        )
    }

    fn generate_continued_impl(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        enable_thinking: bool,
        sender: Option<&tokio::sync::mpsc::Sender<StreamingOutput>>,
    ) -> Result<SessionGeneration, EngineError> {
        let timing = std::env::var("HIGGS_DIAG_SESSION_TIMING").is_ok_and(|v| v == "1");
        let total_start = std::time::Instant::now();
        // Serialize all work for this conversation: hold the per-session lock for
        // the entire call so a second concurrent request for the same session_id
        // queues here and only proceeds once this one has stashed its result
        // (it then continues from that result, or full-prefills if it diverged).
        // Acquired BEFORE the model lock — the global order is session -> model,
        // so this can never deadlock. The map lock itself is released immediately;
        // only the per-session lock is held across the body.
        let session_lock = self.session_lock_for(session_id);
        let _session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.generate_continued_impl_locked(
            session_id,
            prompt_tokens,
            max_tokens,
            params,
            enable_thinking,
            sender,
            SessionContinuationPolicy::BestEffort,
            None,
            timing,
            total_start,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_continued_impl_locked(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        enable_thinking: bool,
        sender: Option<&tokio::sync::mpsc::Sender<StreamingOutput>>,
        continuation_policy: SessionContinuationPolicy,
        mut acceptance: Option<SessionStreamAcceptance>,
        timing: bool,
        total_start: std::time::Instant,
    ) -> Result<SessionGeneration, EngineError> {
        let params = self.with_pack_penalties(params);
        let params = &*params;
        // Opportunistic idle eviction: free retained caches abandoned longer than
        // the configured TTL. Cheap (bounded by max_retained_sessions) and runs
        // on each cache-resident request, so memory is reclaimed without a
        // background task. 0 = disabled.
        let idle_secs = self.kv_cache_config.retained_idle_secs;
        if idle_secs > 0 {
            self.evict_idle_retained(std::time::Duration::from_secs(idle_secs));
        }

        let total = u32::try_from(prompt_tokens.len())
            .map_err(|_| EngineError::Generation("prompt too long".to_owned()))?;
        let run_mode = if max_tokens == 0 {
            SessionRunMode::PrefillOnly
        } else {
            SessionRunMode::Generation
        };
        let prefill_publication_source = match run_mode {
            SessionRunMode::PrefillOnly => self.prefill_publication_source(session_id),
            SessionRunMode::Generation => RetainedPromptSource::GeneratedAssistantReplay,
        };
        let run_prompt = match run_mode {
            SessionRunMode::Generation => prompt_tokens,
            SessionRunMode::PrefillOnly => prompt_tokens
                .get(..prompt_tokens.len().saturating_sub(1))
                .unwrap_or_default(),
        };
        let run_total = u32::try_from(run_prompt.len())
            .map_err(|_| EngineError::Generation("run prompt too long".to_owned()))?;
        if run_prompt.is_empty() {
            let mut continued = false;
            if run_mode == SessionRunMode::PrefillOnly {
                let model = self
                    .model
                    .lock()
                    .map_err(|e| EngineError::Generation(format!("Model lock poisoned: {e}")))?;
                let mlx_gate = RequestMlxExecution::acquire();
                let cache = if continuation_policy == SessionContinuationPolicy::RequireContinuation
                {
                    match self.fork_target_continuable(session_id, run_prompt, run_mode, &mlx_gate)
                    {
                        Ok(Some((cache, _))) => {
                            continued = true;
                            cache
                        }
                        Ok(None) | Err(_) => {
                            if let Some(acceptance) = acceptance.take() {
                                let _ = acceptance.send(Err(session_id));
                            }
                            self.cache_metrics
                                .required_continuation_misses
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(EngineError::RetainedSessionUnavailable(session_id));
                        }
                    }
                } else {
                    model
                        .make_cache_with_config(self.kv_cache_config)
                        .map_err(EngineError::Mlx)?
                };
                let retained_state = RetainedState::target_only(cache, Vec::new(), &mlx_gate)
                    .map_err(session_pair_error)?;
                if let Some(acceptance) = acceptance.take() {
                    let _ = acceptance.send(Ok(()));
                }
                drop(model);
                drop(mlx_gate);
                self.stash_retained_with_source(
                    session_id,
                    retained_state,
                    false,
                    prefill_publication_source,
                );
                if continued {
                    self.cache_metrics
                        .continuations
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.cache_metrics
                    .prefill_only_requests
                    .fetch_add(1, Ordering::Relaxed);
            }
            if let Some(sender) = sender {
                send_session_stream_output(
                    sender,
                    StreamingOutput {
                        new_text: String::new(),
                        finished: true,
                        finish_reason: Some("length".to_owned()),
                        prompt_tokens: total,
                        completion_tokens: 0,
                        token_logprob: None,
                        prefill_progress: None,
                    },
                )?;
            }
            record_request_execution(
                if continued {
                    RequestExecutionPath::RetainedSuffix
                } else {
                    RequestExecutionPath::Cold
                },
                u64::from(total),
                0,
            );
            return Ok(SessionGeneration {
                text: String::new(),
                completion_tokens: 0,
                finish_reason: "length".to_owned(),
                prompt_tokens: total,
                prefilled_tokens: 0,
                outcome: if continued {
                    SessionOutcome::Continued
                } else {
                    SessionOutcome::ExactBootstrap
                },
                continued,
            });
        }
        let has_mtp = {
            let model = self
                .model
                .lock()
                .map_err(|e| EngineError::Generation(format!("Model lock poisoned: {e}")))?;
            model.has_mtp()
        };
        let speculation_route = resolve_speculation_route(
            params.speculation,
            self.dflash.is_some() && paired_dflash_exact_domain(params, enable_thinking),
            has_mtp,
            // Retained-session integration of block diffusion is deferred;
            // self-speculation has its own session path below.
            false,
        );
        if run_mode == SessionRunMode::Generation
            && params.speculation == Speculation::SelfSpec
            && self.diffusion_eligible(false, false, false)
            && self_spec_greedy(params)
        {
            return self.generate_continued_self_spec_locked(
                session_id,
                prompt_tokens,
                max_tokens,
                enable_thinking,
                self.clover_spec_penalties(params, enable_thinking),
                sender,
                continuation_policy,
                acceptance,
                timing,
                total_start,
            );
        }
        if run_mode == SessionRunMode::Generation && speculation_route == SpeculationRoute::DFlash {
            let prefill_sink = sender.map(install_retained_prefill_cancellation_sink);
            let output = self
                .generate_continued_dflash_locked(
                    session_id,
                    prompt_tokens,
                    max_tokens,
                    params,
                    timing,
                    total_start,
                    sender,
                    continuation_policy,
                    acceptance,
                )
                .map_err(|error| {
                    let stop = crate::stop::generation_stop();
                    map_streaming_prefill_error(error, stop.as_ref())
                })?;
            drop(prefill_sink);
            if let Some(sender) = sender {
                let cached = if output.continued {
                    output.prompt_tokens.saturating_sub(output.prefilled_tokens)
                } else {
                    0
                };
                send_session_stream_output(
                    sender,
                    StreamingOutput {
                        new_text: String::new(),
                        finished: false,
                        finish_reason: None,
                        prompt_tokens: output.prompt_tokens,
                        completion_tokens: 0,
                        token_logprob: None,
                        prefill_progress: Some(crate::engine::PrefillProgress {
                            processed: cached,
                            cached,
                            total: output.prompt_tokens,
                        }),
                    },
                )?;
            }
            return Ok(output);
        }

        let (mut prepared, prefilled, continued) = {
            let model = self
                .model
                .lock()
                .map_err(|e| EngineError::Generation(format!("Model lock poisoned: {e}")))?;
            let mlx_gate = RequestMlxExecution::acquire();

            let forked =
                match self.fork_target_continuable(session_id, run_prompt, run_mode, &mlx_gate) {
                    Ok(forked) => forked,
                    Err(error) => {
                        tracing::warn!(
                            session_id,
                            error = %error,
                            "retained target session could not be forked; cold-prefilling"
                        );
                        None
                    }
                };

            // A required request is accepted only after its retained
            // cache has been forked into request-local state. From this point,
            // deletion or eviction of the published session cannot force a
            // cold prefill or invalidate the in-flight generation.
            if continuation_policy == SessionContinuationPolicy::RequireContinuation
                && forked.is_none()
            {
                if let Some(acceptance) = acceptance.take() {
                    let _ = acceptance.send(Err(session_id));
                }
                self.cache_metrics
                    .required_continuation_misses
                    .fetch_add(1, Ordering::Relaxed);
                return Err(EngineError::RetainedSessionUnavailable(session_id));
            }

            if let Some((cache, prior)) = forked {
                debug_assert!(
                    prior <= run_prompt.len(),
                    "continuation prior {prior} exceeds prompt length {}",
                    run_prompt.len()
                );
                let suffix: Vec<u32> = run_prompt.get(prior..).unwrap_or_default().to_vec();
                let prefilled = u32::try_from(suffix.len()).unwrap_or(u32::MAX);
                let prompt_array = Array::from(suffix.as_slice()).index(NewAxis);
                // Same single sanctioned MLX-gate acquisition as prepare_generation —
                // the continuation path builds PreparedGeneration by hand, so it must
                // take the gate too or its eval would fire the off-gate assert.
                let prepared = PreparedGeneration {
                    model,
                    cache,
                    actual_prompt_tokens: suffix,
                    prompt_array,
                    prompt_len: run_total,
                    image_batch: None,
                    // Retained-session reuse: `prior` tokens came from the forked
                    // session cache, the rest is the suffix we prefill now.
                    reused_prefix_tokens: u32::try_from(prior).unwrap_or(u32::MAX),
                    stored_clone: None,
                    _mlx_gate: mlx_gate,
                };
                (prepared, prefilled, true)
            } else {
                drop(model);
                drop(mlx_gate);
                let prepared = self.prepare_generation(run_prompt, None, None, true)?;
                let prefilled =
                    u32::try_from(prepared.actual_prompt_tokens.len()).unwrap_or(u32::MAX);
                (prepared, prefilled, false)
            }
        };
        record_request_execution(
            if continued {
                RequestExecutionPath::RetainedSuffix
            } else if prepared.actual_prompt_tokens.len() < run_prompt.len() {
                RequestExecutionPath::RadixHit
            } else {
                RequestExecutionPath::Cold
            },
            u64::from(run_total),
            u64::from(prefilled),
        );

        if let Some(acceptance) = acceptance.take() {
            let _ = acceptance.send(Ok(()));
        }

        if continued {
            self.cache_metrics
                .continuations
                .fetch_add(1, Ordering::Relaxed);
            self.cache_metrics.prefill_saved_tokens.fetch_add(
                u64::from(run_total.saturating_sub(prefilled)),
                Ordering::Relaxed,
            );
        }

        // Surface the reused prefix to the streaming route before prefill runs:
        // the route folds `prefill_progress.cached` into the final usage block's
        // `prompt_tokens_details.cached_tokens` (and forwards it as a
        // `prompt_progress` chunk when the client opted in).
        if let Some(sender) = sender {
            let cached = if continued {
                run_total.saturating_sub(prefilled)
            } else {
                0
            };
            send_session_stream_output(
                sender,
                StreamingOutput {
                    new_text: String::new(),
                    finished: false,
                    finish_reason: None,
                    prompt_tokens: run_total,
                    completion_tokens: 0,
                    token_logprob: None,
                    prefill_progress: Some(crate::engine::PrefillProgress {
                        processed: cached,
                        cached,
                        total: run_total,
                    }),
                },
            )?;
        }

        let prefill_start = std::time::Instant::now();
        // capture_hidden: the MTP head primes from the prefilled tokens'
        // hidden states (unprimed acceptance measured ~75% vs 85-97% primed).
        // Chunked long prefills return no hidden — priming is then skipped.
        let want_mtp = speculation_route == SpeculationRoute::MtpFamily
            && prepared.model.has_mtp()
            && max_tokens > 1;
        // dSpark sessions returned through the paired-cache path above. The
        // remaining selectors are deliberately sidecar-free MTP or AR. Session
        // prefix-cache storage stays disabled because hybrid reconstruction is
        // not safe on this path (see `run_prefill_evaluation`).
        // Retained streaming shares the stateless path's cooperative prefill
        // boundary: a stop or disconnected client interrupts before the next
        // chunk allocates. The request-local fork is dropped on error, leaving
        // the previously published retained session valid.
        let prefill_sink = sender.map(install_retained_prefill_cancellation_sink);
        let sampled_prefill = match run_mode {
            SessionRunMode::PrefillOnly if prepared.actual_prompt_tokens.is_empty() => Ok(None),
            SessionRunMode::PrefillOnly => prepared
                .model
                .forward_chunked(
                    &prepared.prompt_array,
                    &mut prepared.cache,
                    self.tuning.chunked_prefill_chunk_size(),
                )
                .map_err(EngineError::Mlx)
                .map(|_| {
                    maybe_clear_mlx_cache(
                        self.tuning.clear_cache_after_prefill(),
                        "simple_post_prefill",
                    );
                    None
                }),
            SessionRunMode::Generation => self
                .run_prefill(
                    run_prompt,
                    self.gen_prompt_suffixes.for_request(enable_thinking),
                    &mut prepared,
                    params,
                    None,
                    None,
                    want_mtp,
                    false,
                    None,
                    None,
                    None,
                    None,
                )
                .map(Some),
        }
        .map_err(|error| {
            let stop = crate::stop::generation_stop();
            map_streaming_prefill_error(error, stop.as_ref())
        })?;
        drop(prefill_sink);
        let prefill_elapsed = prefill_start.elapsed();

        if run_mode == SessionRunMode::PrefillOnly {
            let PreparedGeneration {
                mut cache,
                model,
                _mlx_gate: mlx_gate,
                ..
            } = prepared;
            let boundary = i32::try_from(run_prompt.len())
                .map_err(|_| EngineError::Generation("retained prompt too long".to_owned()))?;
            cache
                .validate_absolute_boundary(boundary)
                .map_err(EngineError::Mlx)?;
            let retained_storage = retained_kv_storage(self.kv_cache_config, run_prompt.len());
            let mut cap_exempt = false;
            if retained_storage != RetainedKvStorage::Dense {
                if cache
                    .quantize_for_retention(self.kv_cache_config)
                    .unwrap_or(0)
                    > 0
                {
                    cap_exempt = retained_storage == RetainedKvStorage::TurboQuantOverCap;
                }
            }
            let retained_state = RetainedState::target_only(cache, run_prompt.to_vec(), &mlx_gate)
                .map_err(session_pair_error)?;
            drop(model);
            drop(mlx_gate);
            self.stash_retained_with_source(
                session_id,
                retained_state,
                cap_exempt,
                prefill_publication_source,
            );
            self.cache_metrics
                .prefill_only_requests
                .fetch_add(1, Ordering::Relaxed);
            if let Some(sender) = sender {
                send_session_stream_output(
                    sender,
                    StreamingOutput {
                        new_text: String::new(),
                        finished: true,
                        finish_reason: Some("length".to_owned()),
                        prompt_tokens: total,
                        completion_tokens: 0,
                        token_logprob: None,
                        prefill_progress: None,
                    },
                )?;
            }
            return Ok(SessionGeneration {
                text: String::new(),
                completion_tokens: 0,
                finish_reason: "length".to_owned(),
                prompt_tokens: total,
                prefilled_tokens: prefilled,
                outcome: if continued {
                    SessionOutcome::Continued
                } else {
                    SessionOutcome::ExactBootstrap
                },
                continued,
            });
        }

        let (current_token, _, prefill_hidden) = sampled_prefill.ok_or_else(|| {
            EngineError::Generation("generation prefill did not sample a token".to_owned())
        })?;

        // A cold/bootstrap streaming turn can disconnect after prefill but
        // before a valid response/tool payload is delivered. Publish that exact
        // prompt boundary before decode mutates the live cache. Exact
        // continuations already left the prior retained entry published, so
        // skip this clone there and let cancellation fall back to that boundary.
        // A successful turn replaces any checkpoint with prompt+completion
        // retention at the normal publication point below.
        if sender.is_some() && !continued {
            match prepared.cache.try_deep_clone().map_err(|error| {
                PairedCacheError::TargetMaterialization {
                    details: error.to_string(),
                }
            }) {
                Ok(prompt_cache) => match RetainedState::target_only(
                    prompt_cache,
                    prompt_tokens.to_vec(),
                    &prepared._mlx_gate,
                ) {
                    Ok(state) => self.stash_retained_checkpoint(session_id, state),
                    Err(error) => tracing::warn!(
                        session_id,
                        error = %error,
                        "Failed to publish prompt checkpoint for cancellable session turn"
                    ),
                },
                Err(error) => tracing::warn!(
                    session_id,
                    error = %error,
                    "Failed to clone prompt cache for cancellable session checkpoint"
                ),
            }
        }

        let first_id: u32 = current_token.item();
        let mut generated: Vec<u32> = vec![first_id];
        let mut token_ledger = TokenLedger::new(prompt_tokens.len());
        token_ledger
            .emit_pending(first_id)
            .map_err(session_ledger_error)?;

        // Incremental detokenizer for the streaming path only (`None` when
        // this is the buffered `generate_continued_with_thinking` caller) —
        // mirrors `generate_streaming_inner`'s `IncrementalDetok` usage so
        // streamed text matches a full `decode_tokens` byte-for-byte.
        let mut stream_detok_elapsed = std::time::Duration::ZERO;
        let mut stream_send_elapsed = std::time::Duration::ZERO;
        let mut first_stream_detok_elapsed = std::time::Duration::ZERO;
        let mut first_stream_send_elapsed = std::time::Duration::ZERO;
        let mut stream_events = 0_u32;
        let mut detok = sender.map(|_| {
            IncrementalDetok::new(
                String::new(),
                0,
                std::sync::Arc::clone(&self.decode_skip_ids),
            )
        });
        if let (Some(sender), Some(detok)) = (sender, detok.as_mut()) {
            let is_eos = self.eos_token_ids.contains(&first_id);
            let is_max = 1 >= max_tokens;
            let detok_start = timing.then(std::time::Instant::now);
            let mut new_text = detok.append(&self.tokenizer, &generated)?;
            let step_finished = is_eos || is_max;
            if step_finished {
                new_text.push_str(&detok.flush(&self.tokenizer, &generated)?);
            }
            if let Some(start) = detok_start {
                first_stream_detok_elapsed = start.elapsed();
                stream_detok_elapsed += first_stream_detok_elapsed;
            }
            let finish_reason = if is_eos {
                Some("stop".to_owned())
            } else if is_max {
                Some("length".to_owned())
            } else {
                None
            };
            let send_start = timing.then(std::time::Instant::now);
            let send_result = send_session_stream_output(
                sender,
                StreamingOutput {
                    new_text,
                    finished: step_finished,
                    finish_reason,
                    prompt_tokens: total,
                    completion_tokens: 1,
                    token_logprob: None,
                    prefill_progress: None,
                },
            );
            if let Some(start) = send_start {
                first_stream_send_elapsed = start.elapsed();
                stream_send_elapsed += first_stream_send_elapsed;
                stream_events = stream_events.saturating_add(1);
            }
            send_result?;
        }

        let decode_start = std::time::Instant::now();
        // MTP speculative decode for the session path when the model ships a
        // head. Verify targets are sampled at the request temperature when it
        // is nonzero (`verify_targets`), so speculation preserves the output
        // distribution — drafts only decide how many positions commit per
        // cycle. The stop-aware cycle (`mtp_cycle_bounded`) never advances the
        // backbone past a stop token, so the retained cache stays 1:1 with the
        // stashed token list after the EOS pop below — the invariant
        // sequential decode provided for free. Falls back to sequential
        // decode for dense models without a head.
        let mtp_cache = (want_mtp && !self.eos_token_ids.contains(&first_id))
            .then(|| prepared.model.make_mtp_cache())
            .flatten();
        let sequential_ar = mtp_cache.is_none();
        let mut mtp_stats = crate::mtp::MtpStats::default();
        if let Some(mut session_mtp_cache) = mtp_cache {
            // Prime the head over the freshly-prefilled tokens, then mirror
            // the first emitted token — same warm-up `mtp_generate` does.
            if let Some(ref hidden) = prefill_hidden {
                crate::mtp::prime_mtp_cache(
                    &mut prepared.model,
                    &mut session_mtp_cache,
                    &prepared.actual_prompt_tokens,
                    hidden,
                )?;
            }
            // Bootstrap identical to `mtp_generate`: forward the already-
            // emitted first token, keep its hidden, sample the next confirmed
            // token (pending, NOT emitted — the first cycle emits it).
            let first_input = Array::from_slice(
                &[i32::try_from(first_id)
                    .map_err(|_| EngineError::Generation("first token overflow i32".to_owned()))?],
                &[1, 1],
            );
            let first_forward = token_ledger
                .begin_cache_only_forward()
                .map_err(session_ledger_error)?;
            let (hidden, logits) = prepared
                .model
                .forward_with_hidden(&first_input, None, &mut prepared.cache)
                .map_err(EngineError::Mlx)?;
            token_ledger
                .complete_cache_only_forward(first_forward)
                .map_err(session_ledger_error)?;
            if let Some(prev_hidden) = prefill_hidden
                .as_ref()
                .filter(|_| !prepared.actual_prompt_tokens.is_empty())
                .map(|prefill| {
                    Self::hidden_row_from_sequence(prefill, prepared.actual_prompt_tokens.len() - 1)
                })
                .transpose()?
            {
                crate::mtp::mirror_mtp_token(
                    &mut prepared.model,
                    &mut session_mtp_cache,
                    &prev_hidden,
                    first_id,
                )?;
            }
            let boot_logits = apply_penalties(&logits.index((.., -1, ..)), &generated, params)
                .map_err(EngineError::Mlx)?;
            let next_arr = sample(&boot_logits, params).map_err(EngineError::Mlx)?;
            let h = hidden.index((.., -1.., ..));
            eval([&next_arr, &h]).map_err(EngineError::Mlx)?;
            let mut current_hidden = h;
            let mut confirmed: u32 = next_arr.item();

            loop {
                let completion = u32::try_from(generated.len()).unwrap_or(u32::MAX);
                if completion >= max_tokens {
                    break; // pending token dropped, unforwarded — aligned.
                }
                if self.eos_token_ids.contains(&confirmed) {
                    // Pending stop token: emit without forwarding. The token
                    // ledger excludes it from the retained key below.
                    generated.push(confirmed);
                    token_ledger
                        .emit_pending(confirmed)
                        .map_err(session_ledger_error)?;
                    if let (Some(sender), Some(detok)) = (sender, detok.as_mut()) {
                        let completion_len = u32::try_from(generated.len()).unwrap_or(u32::MAX);
                        let mut new_text = detok.append(&self.tokenizer, &generated)?;
                        new_text.push_str(&detok.flush(&self.tokenizer, &generated)?);
                        send_session_stream_output(
                            sender,
                            StreamingOutput {
                                new_text,
                                finished: true,
                                finish_reason: Some("stop".to_owned()),
                                prompt_tokens: total,
                                completion_tokens: completion_len,
                                token_logprob: None,
                                prefill_progress: None,
                            },
                        )?;
                    }
                    break;
                }

                // The session selector is already resolved before prefill, so
                // this is the ordinary MTP cycle with no hidden dSpark sidecar.
                let remaining = usize::try_from(max_tokens.saturating_sub(completion))
                    .map_err(|_| EngineError::Generation("max_tokens overflow".to_owned()))?;
                let draft_depth = self
                    .tuning
                    .mtp_draft_n_max()
                    .min(remaining.saturating_sub(1).max(1));
                let result = crate::mtp::mtp_cycle_bounded(
                    &mut prepared.model,
                    &mut prepared.cache,
                    &mut session_mtp_cache,
                    &current_hidden,
                    confirmed,
                    draft_depth,
                    &self.eos_token_ids,
                    Some(params),
                    &generated,
                )?;
                mtp_stats.record_cycle(result.drafted, result.tokens.len(), result.accepted_drafts);
                token_ledger
                    .extend_forwarded(result.tokens.iter().copied())
                    .map_err(session_ledger_error)?;
                let batch_base = generated.len();
                generated.extend_from_slice(&result.tokens);
                if let (Some(sender), Some(detok)) = (sender, detok.as_mut()) {
                    let mut stop_after_batch = false;
                    for (i, tok) in result.tokens.iter().enumerate() {
                        let upto = batch_base + i + 1;
                        let window = &generated[..upto];
                        let is_eos = self.eos_token_ids.contains(tok);
                        let completion_len = u32::try_from(upto).unwrap_or(u32::MAX);
                        let is_max = completion_len >= max_tokens;
                        let mut new_text = detok.append(&self.tokenizer, window)?;
                        let step_finished = is_eos || is_max;
                        if step_finished {
                            new_text.push_str(&detok.flush(&self.tokenizer, window)?);
                        }
                        let finish_reason = if is_eos {
                            Some("stop".to_owned())
                        } else if is_max {
                            Some("length".to_owned())
                        } else {
                            None
                        };
                        send_session_stream_output(
                            sender,
                            StreamingOutput {
                                new_text,
                                finished: step_finished,
                                finish_reason,
                                prompt_tokens: total,
                                completion_tokens: completion_len,
                                token_logprob: None,
                                prefill_progress: None,
                            },
                        )?;
                        if step_finished {
                            stop_after_batch = true;
                            break;
                        }
                    }
                    if stop_after_batch {
                        break;
                    }
                }
                current_hidden = result.hidden;
                confirmed = result.next_token_id;
            }
        } else if !self.eos_token_ids.contains(&first_id) && max_tokens > 1 {
            let mut cur = current_token;
            while u32::try_from(generated.len()).unwrap_or(u32::MAX) < max_tokens {
                let forwarded = token_ledger
                    .begin_cache_only_forward()
                    .map_err(session_ledger_error)?;
                let (next, _) = Self::decode_step(
                    &cur,
                    &mut prepared.model,
                    &mut prepared.cache,
                    params,
                    &generated,
                    None,
                    None,
                )?;
                token_ledger
                    .complete_cache_only_forward(forwarded)
                    .map_err(session_ledger_error)?;
                let next_id: u32 = next.item();
                generated.push(next_id);
                token_ledger
                    .emit_pending(next_id)
                    .map_err(session_ledger_error)?;
                let is_eos = self.eos_token_ids.contains(&next_id);
                if let (Some(sender), Some(detok)) = (sender, detok.as_mut()) {
                    let completion_len = u32::try_from(generated.len()).unwrap_or(u32::MAX);
                    let is_max = completion_len >= max_tokens;
                    let detok_start = timing.then(std::time::Instant::now);
                    let mut new_text = detok.append(&self.tokenizer, &generated)?;
                    let step_finished = is_eos || is_max;
                    if step_finished {
                        new_text.push_str(&detok.flush(&self.tokenizer, &generated)?);
                    }
                    if let Some(start) = detok_start {
                        stream_detok_elapsed += start.elapsed();
                    }
                    let finish_reason = if is_eos {
                        Some("stop".to_owned())
                    } else if is_max {
                        Some("length".to_owned())
                    } else {
                        None
                    };
                    let send_start = timing.then(std::time::Instant::now);
                    let send_result = send_session_stream_output(
                        sender,
                        StreamingOutput {
                            new_text,
                            finished: step_finished,
                            finish_reason,
                            prompt_tokens: total,
                            completion_tokens: completion_len,
                            token_logprob: None,
                            prefill_progress: None,
                        },
                    );
                    if let Some(start) = send_start {
                        stream_send_elapsed += start.elapsed();
                        stream_events = stream_events.saturating_add(1);
                    }
                    send_result?;
                }
                if is_eos {
                    break;
                }
                cur = next;
            }
        }
        let decode_elapsed = decode_start.elapsed();
        if mtp_stats.cycles() > 0 {
            tracing::info!(
                session_id,
                cycles = mtp_stats.cycles(),
                drafted = mtp_stats.drafted(),
                accepted_drafts = mtp_stats.accepted_drafts(),
                emitted = mtp_stats.emitted(),
                accept_rate = format!("{:.1}%", mtp_stats.acceptance_rate_percent()),
                "session MTP decode"
            );
        }

        match token_ledger.retention_action(&self.eos_token_ids) {
            RetentionAction::Ready { .. } => {}
            RetentionAction::ExcludeEos { .. } => {
                token_ledger
                    .exclude_pending_eos(&self.eos_token_ids)
                    .map_err(session_ledger_error)?;
            }
            RetentionAction::CacheOnlyForward { token } => {
                let ticket = token_ledger
                    .begin_cache_only_forward()
                    .map_err(session_ledger_error)?;
                let token = i32::try_from(token).map_err(|_| {
                    EngineError::Generation("retained pending token overflow i32".to_owned())
                })?;
                let input = Array::from_slice(&[token], &[1, 1]);
                let _ = prepared
                    .model
                    .forward(&input, None, &mut prepared.cache)
                    .map_err(EngineError::Mlx)?;
                token_ledger
                    .complete_cache_only_forward(ticket)
                    .map_err(session_ledger_error)?;
            }
            RetentionAction::ForwardInFlight { token } => {
                return Err(EngineError::Generation(format!(
                    "session token {token} still has a cache-only forward in flight"
                )));
            }
        }
        debug_assert_eq!(token_ledger.emitted_tokens(), generated);
        let retained_generated = token_ledger
            .retainable_tokens()
            .map_err(session_ledger_error)?
            .to_vec();

        // Retain the live cache + the exact tokens it now holds (prompt +
        // generated) so the next hop continues from here.
        //
        // Evaluate the retained cache, and compress it only when the retention
        // policy selects TurboQuant, while the model lock is STILL HELD. MLX's
        // Metal command buffer is process-global and aborts on concurrent eval,
        // so every MLX/GPU operation remains serialized by the model mutex.
        let PreparedGeneration {
            mut cache,
            model,
            _mlx_gate: mlx_gate,
            ..
        } = prepared;
        let retain_start = std::time::Instant::now();
        // Dense retention is the exact path below both the configured session
        // cap and the execution-time TurboQuant activation boundary. At or
        // beyond either boundary, quantization provides the bounded-memory
        // fallback instead of dropping the session and forcing a full prefill.
        let total_turn_tokens = prompt_tokens.len().saturating_add(retained_generated.len());
        let boundary_valid = i32::try_from(total_turn_tokens).map_or_else(
            |_| {
                tracing::warn!(
                    session_id,
                    retained_tokens = total_turn_tokens,
                    "Retained session boundary exceeds i32; dropping session retention"
                );
                false
            },
            |expected| {
                cache.validate_absolute_boundary(expected).map_or_else(
                    |error| {
                        tracing::warn!(
                            session_id,
                            error = %error,
                            expected,
                            "Retained target cache is misaligned; dropping session retention"
                        );
                        false
                    },
                    |()| true,
                )
            },
        );
        let retained_storage = retained_kv_storage(self.kv_cache_config, total_turn_tokens);
        let over_dense_cap = retained_storage == RetainedKvStorage::TurboQuantOverCap;
        let mut cap_exempt = false;
        if boundary_valid && retained_storage != RetainedKvStorage::Dense {
            match cache.quantize_for_retention(self.kv_cache_config) {
                Ok(layers) if layers > 0 => {
                    cap_exempt = over_dense_cap;
                    tracing::debug!(
                        session_id,
                        compressed_layers = layers,
                        over_dense_cap,
                        "Compressed retained KV to TurboQuant for between-turn retention"
                    );
                }
                Ok(_) => {}
                // Leave the cache dense on failure — correctness over footprint.
                Err(e) => tracing::warn!(
                    session_id,
                    error = %e,
                    "Failed to TurboQuant-compress retained KV; retaining dense"
                ),
            }
        }
        let retained_state = if boundary_valid {
            let mut full = prompt_tokens.to_vec();
            full.extend_from_slice(&retained_generated);
            match RetainedState::target_only(cache, full, &mlx_gate) {
                Ok(state) => Some(state),
                Err(error) => {
                    tracing::warn!(
                        session_id,
                        error = %error,
                        "Failed to evaluate and key retained target state; dropping session retention"
                    );
                    None
                }
            }
        } else {
            drop(cache);
            None
        };
        let retain_elapsed = retain_start.elapsed();
        // Release model lock and MLX gate together, only after the last eval.
        drop(model);
        drop(mlx_gate);
        if let Some(state) = retained_state {
            self.stash_retained(session_id, state, cap_exempt);
        }
        let total_elapsed = total_start.elapsed();

        #[allow(clippy::print_stderr)] // env-gated diagnostic
        if timing {
            eprintln!(
                "DIAG session-timing: continued={continued} prompt={total} prefilled={prefilled} generated={} prefill={prefill_elapsed:.2?} decode={decode_elapsed:.2?} retain_eval={retain_elapsed:.2?} total={total_elapsed:.2?}",
                generated.len()
            );
            if sender.is_some() && sequential_ar {
                eprintln!(
                    "DIAG session-stream-timing: route=ar events={stream_events} detok_total={stream_detok_elapsed:.2?} blocking_send_total={stream_send_elapsed:.2?} first_detok={first_stream_detok_elapsed:.2?} first_blocking_send={first_stream_send_elapsed:.2?}"
                );
            }
        }

        tracing::info!(
            session_id,
            continued,
            prompt_tokens = total,
            prefilled_tokens = prefilled,
            prefill_saved = total.saturating_sub(prefilled),
            "cache-resident turn"
        );

        Ok(SessionGeneration {
            text: self.decode_tokens(&generated)?,
            completion_tokens: u32::try_from(generated.len()).unwrap_or(u32::MAX),
            finish_reason: if generated
                .last()
                .is_some_and(|token| self.eos_token_ids.contains(token))
            {
                "stop".to_owned()
            } else {
                "length".to_owned()
            },
            prompt_tokens: total,
            prefilled_tokens: prefilled,
            outcome: if continued {
                SessionOutcome::Continued
            } else {
                SessionOutcome::ExactBootstrap
            },
            continued,
        })
    }

    /// Convert one live session pair into its sole atomic publication.
    ///
    /// Deterministic tap ineligibility may demote to a validated target-only
    /// publication. Once effectful sealing begins, any error returns `None`.
    fn seal_session_dspark_publication(
        &self,
        session_id: u64,
        pair: LivePair,
        drafter: &mut DFlashDrafter,
        mlx_gate: &higgs_models::mlx_exec::MlxExecToken,
    ) -> Option<SessionDsparkPublication> {
        let retained_boundary = pair.token_len();
        match pair.seal_for_session(drafter, mlx_gate) {
            Ok(publication) => {
                if let Some(reason) = publication.demotion() {
                    tracing::warn!(
                        session_id,
                        ?reason,
                        expected = retained_boundary,
                        "dSpark retention is ineligible; publishing validated target only"
                    );
                }
                Some(publication)
            }
            Err(error) => {
                tracing::warn!(
                    session_id,
                    error = %error,
                    expected = retained_boundary,
                    "Failed to retain exact session dSpark state; publishing nothing"
                );
                None
            }
        }
    }

    /// Publish only a successfully sealed session outcome after all MLX/model
    /// guards have been released. An effectful seal failure is represented by
    /// `None`, so neither the target nor dSpark half can be reintroduced.
    fn publish_session_dspark_publication(
        &self,
        session_id: u64,
        publication: Option<SessionDsparkPublication>,
        cap_exempt: bool,
    ) {
        if let Some(publication) = publication {
            self.stash_retained(session_id, publication.into_state(), cap_exempt);
        }
    }

    /// Exact greedy/no-thinking dSpark session path.
    ///
    /// The caller owns the per-session lock for this entire method. A retained
    /// pair is fork-reused only when both private halves match the exact prior
    /// token prefix; target-only state stays published while this request cold
    /// prefills because it cannot reconstruct drafter continuity. Every
    /// successful turn publishes one sealed pair, or one explicit target-only
    /// downgrade when a deterministic tap precondition is unavailable. Once
    /// effectful sealing begins, any error publishes neither half, leaving the
    /// prior retained boundary intact unless the exact-token guard rejected it.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn generate_continued_dflash_locked(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        timing: bool,
        total_start: std::time::Instant,
        sender: Option<&tokio::sync::mpsc::Sender<StreamingOutput>>,
        continuation_policy: SessionContinuationPolicy,
        mut acceptance: Option<SessionStreamAcceptance>,
    ) -> Result<SessionGeneration, EngineError> {
        let dflash = self
            .dflash
            .as_ref()
            .ok_or_else(|| EngineError::Generation("DFlash state missing".to_owned()))?;
        if prompt_tokens.is_empty() {
            return Err(EngineError::Generation(
                "session DFlash requires a non-empty prompt".to_owned(),
            ));
        }
        let total = Self::prompt_len(prompt_tokens)?;

        if let Ok(mut values) = self.last_dflash_accepts.lock() {
            values.clear();
        }
        if let Ok(mut values) = self.last_dflash_draft_matches.lock() {
            values.clear();
        }
        if let Ok(mut values) = self.last_dflash_draft_counts.lock() {
            values.clear();
        }
        if let Ok(mut value) = self.last_dflash_timing.lock() {
            *value = None;
        }

        let mut model = self
            .model
            .lock()
            .map_err(|e| EngineError::Generation(format!("Model lock poisoned: {e}")))?;
        let mut mlx_gate = RequestMlxExecution::acquire();
        let mut drafter = lock_or_recover(&dflash.drafter);

        let expected_taps = dflash.tap_layers.len();
        let resumed = match self.fork_paired_continuable(
            session_id,
            prompt_tokens,
            expected_taps,
            &mlx_gate,
        ) {
            Ok(resumed) => resumed,
            Err(error) => {
                tracing::warn!(
                    session_id,
                    error = %error,
                    "Retained paired session could not fork as one proven branch; cold-prefilling"
                );
                None
            }
        };
        if let Err(error) = acknowledge_required_dspark_resumption(
            continuation_policy,
            resumed.is_some(),
            session_id,
            &mut acceptance,
        ) {
            self.cache_metrics
                .required_continuation_misses
                .fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }

        // Cache-state divergence must never fail the request outright: if the
        // resumed (continued) attempt errors, retry ONCE from a cold prefill
        // within the same request. The retained pair remains published through
        // the resumed attempt; a cold retry may replace it with a target-only
        // prompt checkpoint at the newer boundary, and final success replaces
        // either with the sealed publication.
        let mut resumed = resumed;
        let mut retried_cold = false;
        let (generation, publication, cap_exempt, continuation_metrics) = loop {
            let mut stream_output_emitted = false;
            let (pair, prefill_from, continued) = if let Some((pair, prior)) = resumed.take() {
                (pair, prior, true)
            } else {
                let target = model
                    .make_cache_with_config(self.kv_cache_config)
                    .map_err(EngineError::Mlx)?;
                let pair = LivePair::cold(target, drafter.make_cache(), expected_taps)
                    .map_err(session_pair_error)?;
                (pair, 0, false)
            };
            if retried_cold {
                // The failed continued attempt may have recorded partial per-round
                // stats; the retry must report only its own rounds.
                if let Ok(mut values) = self.last_dflash_accepts.lock() {
                    values.clear();
                }
                if let Ok(mut values) = self.last_dflash_draft_matches.lock() {
                    values.clear();
                }
                if let Ok(mut values) = self.last_dflash_draft_counts.lock() {
                    values.clear();
                }
            }
            let attempt =
                (|| -> Result<(SessionGeneration, Option<SessionDsparkPublication>, bool, PendingContinuationMetrics), EngineError> {
                    let prefill_tokens = prompt_tokens.get(prefill_from..).ok_or_else(|| {
                        EngineError::Generation(
                            "session DFlash prefill boundary exceeds prompt".to_owned(),
                        )
                    })?;
                    if prefill_tokens.is_empty() {
                        return Err(EngineError::Generation(
                            "session DFlash continuation requires a non-empty suffix".to_owned(),
                        ));
                    }
                    let prefilled = u32::try_from(prefill_tokens.len()).unwrap_or(u32::MAX);
                    record_request_execution(
                        if continued {
                            RequestExecutionPath::RetainedSuffix
                        } else {
                            RequestExecutionPath::Cold
                        },
                        u64::from(total),
                        u64::from(prefilled),
                    );
                    let continuation_metrics =
                        PendingContinuationMetrics::new(continued, total, prefilled);

                    let prefill_start = std::time::Instant::now();
                    let (pair, prefill_logits) = pair
                        .prefill_known(prefill_tokens, |exact_suffix, target_cache, draft_cache| {
                            self.dflash_prefill_with_taps(
                                &mut model,
                                target_cache,
                                &mut drafter,
                                draft_cache,
                                exact_suffix,
                                &dflash.tap_layers,
                            )
                        })
                        .map_err(session_pair_error)?;
                    if sender.is_some() && !continued {
                        match pair.target_only_checkpoint_for_session(&mlx_gate) {
                            Ok(state) => self.stash_retained_checkpoint(session_id, state),
                            Err(error) => tracing::warn!(
                                session_id,
                                error = %error,
                                "Failed to publish dSpark prompt checkpoint for cancellable session turn"
                            ),
                        }
                    }
                    let first_token = sample(&prefill_logits.index((.., -1, ..)), params)
                        .map_err(EngineError::Mlx)?;
                    eval([&first_token]).map_err(EngineError::Mlx)?;
                    let prefill_elapsed = prefill_start.elapsed();
                    mlx_gate.begin_decode();

                    let first_id: u32 = first_token.item();
                    let mut decode = SessionDsparkDecodeState::begin(pair, first_id)?;
                    let max_tokens = usize::try_from(max_tokens).map_err(|_| {
                        EngineError::Generation("max_tokens overflow usize".to_owned())
                    })?;
                    let mut detok = sender.map(|_| {
                        IncrementalDetok::new(
                            String::new(),
                            0,
                            std::sync::Arc::clone(&self.decode_skip_ids),
                        )
                    });

                    if let (Some(sender), Some(detok)) = (sender, detok.as_mut()) {
                        let is_eos = self.eos_token_ids.contains(&first_id);
                        let is_max = decode.len() >= max_tokens;
                        let mut new_text = detok.append(&self.tokenizer, decode.tokens())?;
                        let finished = is_eos || is_max;
                        if finished {
                            new_text.push_str(&detok.flush(&self.tokenizer, decode.tokens())?);
                        }
                        let finish_reason = if is_eos {
                            Some("stop".to_owned())
                        } else if is_max {
                            Some("length".to_owned())
                        } else {
                            None
                        };
                        send_session_stream_output(sender, StreamingOutput {
                            new_text,
                            finished,
                            finish_reason,
                            prompt_tokens: total,
                            completion_tokens: u32::try_from(decode.len()).unwrap_or(u32::MAX),
                            token_logprob: None,
                            prefill_progress: None,
                        })?;
                        stream_output_emitted = true;
                    }

                    let decode_start = std::time::Instant::now();
                    // This loop owns only session delivery/termination. Ticket creation,
                    // exact history, target+dSpark advancement, lease validation, and
                    // ledger commit all run through the same canonical transaction driver
                    // used by stateless decoding.
                    while decode.len() < max_tokens {
                        let pending_anchor = decode.pending_token().ok_or_else(|| {
                            EngineError::Generation(
                                "session DFlash ledger lost its pending token".to_owned(),
                            )
                        })?;
                        if self.eos_token_ids.contains(&pending_anchor) {
                            break;
                        }
                        let remaining = max_tokens.saturating_sub(decode.len());
                        if remaining == 0 {
                            break;
                        }
                        let (next_decode, committed) = decode.run_round(
                            |target_cache,
                             draft_cache,
                             tap_frontier,
                             anchor_ticket,
                             history_before_anchor| {
                                let round = self.canonical_dflash_round(
                                    &mut model,
                                    target_cache,
                                    &mut drafter,
                                    draft_cache,
                                    tap_frontier,
                                    anchor_ticket,
                                    history_before_anchor,
                                    remaining,
                                    remaining,
                                    params,
                                    &[],
                                    None,
                                    dflash,
                                )?;
                                round.into_lease_parts()
                            },
                        )?;
                        decode = next_decode;

                        if let Ok(mut values) = self.last_dflash_accepts.lock() {
                            values.push(u32::try_from(committed.successors.len()).unwrap_or(0));
                        }
                        if let Ok(mut values) = self.last_dflash_draft_matches.lock() {
                            values.push(u32::try_from(committed.draft_matches).unwrap_or(0));
                        }
                        if let Ok(mut values) = self.last_dflash_draft_counts.lock() {
                            values.push(u32::try_from(committed.draft_tokens.len()).unwrap_or(0));
                        }
                        if let (Some(sender), Some(detok)) = (sender, detok.as_mut()) {
                            let pending = decode.pending_token();
                            let is_eos = pending.is_some_and(|id| self.eos_token_ids.contains(&id));
                            let is_max = decode.len() >= max_tokens;
                            let mut new_text = detok.append(&self.tokenizer, decode.tokens())?;
                            let finished = is_eos || is_max;
                            if finished {
                                new_text
                                    .push_str(&detok.flush(&self.tokenizer, decode.tokens())?);
                            }
                            let finish_reason = if is_eos {
                                Some("stop".to_owned())
                            } else if is_max {
                                Some("length".to_owned())
                            } else {
                                None
                            };
                            send_session_stream_output(sender, StreamingOutput {
                                new_text,
                                finished,
                                finish_reason,
                                prompt_tokens: total,
                                completion_tokens: u32::try_from(decode.len()).unwrap_or(u32::MAX),
                                token_logprob: None,
                                prefill_progress: None,
                            })?;
                            stream_output_emitted = true;
                        }
                    }
                    let decode_elapsed = decode_start.elapsed();
                    let retain_start = std::time::Instant::now();

                    // Align the final visible token with both caches. EOS remains visible
                    // but is intentionally absent from the retained key; a non-EOS length
                    // tail receives one target-only forward whose taps are consumed while
                    // sealing the drafter snapshot.
                    let (mut pair, generated) = decode.finish(
                        &self.eos_token_ids,
                        |target_cache, _draft_cache, tap_frontier, token| {
                            let input_token = i32::try_from(token).map_err(|_| {
                                EngineError::Generation(
                                    "session DFlash retained token overflow i32".to_owned(),
                                )
                            })?;
                            let input = Array::from_slice(&[input_token], &[1, 1]);
                            let (_hidden, taps) = model
                                .forward_raw_with_taps(
                                    &input,
                                    None,
                                    target_cache,
                                    &dflash.tap_layers,
                                )
                                .map_err(EngineError::Mlx)?;
                            let next_target_boundary = tap_frontier
                                .target_boundary()
                                .checked_add(1)
                                .ok_or_else(|| {
                                    EngineError::Generation(
                                        "session target boundary overflow".to_owned(),
                                    )
                                })?;
                            tap_frontier.append(next_target_boundary, taps)
                        },
                    )?;
                    let retained_boundary = pair.token_len();

                    let retained_storage =
                        retained_kv_storage(self.kv_cache_config, retained_boundary);
                    let over_dense_cap =
                        retained_storage == RetainedKvStorage::TurboQuantOverCap;
                    let mut cap_exempt = false;
                    if retained_storage != RetainedKvStorage::Dense {
                        match pair.quantize_target_for_retention(self.kv_cache_config, &mlx_gate) {
                            Ok(layers) if layers > 0 => {
                                cap_exempt = over_dense_cap;
                                tracing::debug!(
                                    session_id,
                                    compressed_layers = layers,
                                    over_dense_cap,
                                    "Compressed paired target KV for between-turn retention"
                                );
                            }
                            Ok(_) => {}
                            Err(error) => tracing::warn!(
                                session_id,
                                error = %error,
                                "Failed to TurboQuant-compress paired target KV; retaining dense"
                            ),
                        }
                    }

                    let publication = self.seal_session_dspark_publication(
                        session_id,
                        pair,
                        &mut drafter,
                        &mlx_gate,
                    );
                    let retain_elapsed = retain_start.elapsed();

                    let total_elapsed = total_start.elapsed();
                    if let Ok(mut value) = self.last_dflash_timing.lock() {
                        *value = Some(GenerationPhaseTiming {
                            prefill: prefill_elapsed,
                            decode: decode_elapsed,
                            request: total_elapsed,
                            decode_tokens: u32::try_from(generated.len().saturating_sub(1))
                                .unwrap_or(u32::MAX),
                        });
                    }
                    #[allow(clippy::print_stderr)]
                    if timing {
                        eprintln!(
                            "DIAG session-dspark-timing: continued={continued} prompt={total} prefilled={prefilled} generated={} prefill={prefill_elapsed:.2?} decode={decode_elapsed:.2?} retain_eval={retain_elapsed:.2?} total={total_elapsed:.2?}",
                            generated.len()
                        );
                    }
                    tracing::info!(
                        session_id,
                        continued,
                        prompt_tokens = total,
                        prefilled_tokens = prefilled,
                        prefill_saved = total.saturating_sub(prefilled),
                        "paired dSpark cache-resident turn"
                    );

                    Ok((
                        SessionGeneration {
                            text: self.decode_tokens(&generated)?,
                            completion_tokens: u32::try_from(generated.len()).unwrap_or(u32::MAX),
                            finish_reason: if generated
                                .last()
                                .is_some_and(|token| self.eos_token_ids.contains(token))
                            {
                                "stop".to_owned()
                            } else {
                                "length".to_owned()
                            },
                            prompt_tokens: total,
                            prefilled_tokens: prefilled,
                            outcome: if continued {
                                SessionOutcome::Continued
                            } else {
                                SessionOutcome::ExactBootstrap
                            },
                            continued,
                        },
                        publication,
                        cap_exempt,
                        continuation_metrics,
                    ))
                })();
            match attempt {
                Ok(parts) => break parts,
                Err(error) if is_streaming_prefill_cancellation(&error) => {
                    let stop = crate::stop::generation_stop();
                    return Err(map_streaming_prefill_error(error, stop.as_ref()));
                }
                Err(EngineError::Cancelled) => return Err(EngineError::Cancelled),
                Err(error)
                    if dspark_cold_retry_allowed_for_policy(
                        continuation_policy,
                        continued,
                        retried_cold,
                        stream_output_emitted,
                    ) =>
                {
                    retried_cold = true;
                    tracing::warn!(
                        session_id,
                        error = %error,
                        "continued dSpark turn failed; retrying this request from a cold prefill"
                    );
                }
                Err(error) => return Err(error),
            }
        };

        continuation_metrics.commit(&self.cache_metrics);
        drop(drafter);
        drop(model);
        drop(mlx_gate);
        self.publish_session_dspark_publication(session_id, publication, cap_exempt);
        Ok(generation)
    }

    /// Greedy decode with a token-age KV-prune policy applied after every step.
    ///
    /// This is the prune-rate sweep driver: a deliberately plain sequential loop
    /// (no MTP, prompt-lookup, constraints, or logprobs) so the only variable is
    /// the prune policy. Reuses the production `run_prefill` / `decode_step`, so
    /// sampling and detokenization match a normal request. `rope` carries the
    /// model's RoPE params (`base = rope_theta`, `dims = head_dim`, `scale = 1.0`,
    /// `traditional = false` for Qwen3).
    #[allow(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        clippy::doc_markdown
    )]
    pub fn generate_with_prune(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        policy: &crate::prune::PrunePolicy,
        rope: higgs_models::cache::RopeShift,
    ) -> Result<PrunedGeneration, EngineError> {
        let mut prepared = self.prepare_generation(prompt_tokens, None, None, true)?;
        let prompt_len = usize::try_from(prepared.prompt_len)
            .map_err(|_| EngineError::Generation("prompt_len overflow".to_owned()))?;
        let (current_token, _, _) = self.run_prefill(
            prompt_tokens,
            self.gen_prompt_suffixes.for_request(self.enable_thinking),
            &mut prepared,
            params,
            None,
            None,
            false,
            prefix_cache_enabled(),
            None,
            None,
            None,
            None,
        )?;

        let first_id: u32 = current_token.item();
        let mut tokens: Vec<u32> = vec![first_id];
        let mut peak_resident = prepared.cache.resident_len();

        if self.eos_token_ids.contains(&first_id) || max_tokens <= 1 {
            return Ok(PrunedGeneration {
                text: self.decode_tokens(&tokens)?,
                completion_tokens: 1,
                peak_resident_kv: u32::try_from(peak_resident).unwrap_or(0),
                decode_seconds: 0.0,
                pruned_steps: 0,
            });
        }

        // Structural policy: a per-resident-token "protected" mask (sinks +
        // fact-bearing tokens) kept in lockstep with the cache. Empty for the
        // age-based policy so its decode perf is unchanged.
        let protect = policy.protect_facts;
        let sink_usize = usize::try_from(policy.sink.max(0)).unwrap_or(0);
        let resident0 = usize::try_from(prepared.cache.resident_len()).unwrap_or(0);
        let mut protected: Vec<bool> = if protect {
            let apt = &prepared.actual_prompt_tokens;
            (0..resident0)
                .map(|i| i < sink_usize || apt.get(i).is_some_and(|&id| self.token_is_fact(id)))
                .collect()
        } else {
            Vec::new()
        };

        let mut cur = current_token;
        let mut cur_id = first_id;
        let mut pruned_steps = 0_u32;
        let start = std::time::Instant::now();
        while u32::try_from(tokens.len()).unwrap_or(u32::MAX) < max_tokens {
            let (next, _) = Self::decode_step(
                &cur,
                &mut prepared.model,
                &mut prepared.cache,
                params,
                &tokens,
                None,
                None,
            )?;
            // The token just forwarded (`cur`) is now resident; keep the mask aligned.
            if protect {
                protected.push(self.token_is_fact(cur_id));
            }
            // Logical length as if nothing were ever pruned: prompt + tokens
            // forwarded so far (the token just forwarded is the last in `tokens`).
            let full_len = i32::try_from(prompt_len + tokens.len()).unwrap_or(i32::MAX);
            let pruned_now = if protect {
                crate::prune::apply_structural_prune(
                    &mut prepared.cache,
                    &mut protected,
                    full_len,
                    policy,
                    rope,
                )? > 0
            } else {
                crate::prune::apply_prune(&mut prepared.cache, full_len, policy, rope)?
            };
            if pruned_now {
                pruned_steps += 1;
            }
            peak_resident = peak_resident.max(prepared.cache.resident_len());

            let next_id: u32 = next.item();
            tokens.push(next_id);
            if self.eos_token_ids.contains(&next_id) {
                break;
            }
            cur = next;
            cur_id = next_id;
        }
        let decode_seconds = start.elapsed().as_secs_f32();

        Ok(PrunedGeneration {
            text: self.decode_tokens(&tokens)?,
            completion_tokens: u32::try_from(tokens.len()).unwrap_or(u32::MAX),
            peak_resident_kv: u32::try_from(peak_resident).unwrap_or(0),
            decode_seconds,
            pruned_steps,
        })
    }

    /// Render a single user message to prompt tokens.
    fn render_user(&self, content: String, enable_thinking: bool) -> Result<Vec<u32>, EngineError> {
        let msg = ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content,
            tool_calls: None,
        };
        self.prepare_chat_prompt_with_thinking(std::slice::from_ref(&msg), None, enable_thinking)
    }

    /// Long-horizon generation with **model-driven context self-maintenance**.
    ///
    /// Instead of pruning KV, the model curates its own working context: each
    /// segment generates up to `seg_max_tokens`; if it runs out without finishing
    /// (no EOS), the model is asked to write a concise progress summary, and the
    /// next segment continues from `[task + summary]` with a fresh, bounded cache.
    /// Resident KV stays bounded by task + segment budget regardless of how long
    /// the reasoning runs — the win we measured against KV-pruning.
    ///
    /// This is the generic, engine-driven version (the caller does not pre-chunk
    /// the task): it relies on the model summarizing both its state and its
    /// position well enough to resume — verified in `self_maintained_engine`.
    #[allow(clippy::option_if_let_else)] // the match reads clearer than map_or_else
    pub fn generate_self_maintained(
        &self,
        task: &str,
        params: &SamplingParams,
        rope: higgs_models::cache::RopeShift,
        cfg: &SelfMaintainCfg,
    ) -> Result<SelfMaintainedOutput, EngineError> {
        let disabled = crate::prune::PrunePolicy::disabled();
        let mut carried: Option<String> = None;
        let mut peak = 0_u32;
        let mut total = 0_u32;
        let mut summaries = Vec::new();

        for seg in 0..cfg.max_segments.max(1) {
            let prompt = match &carried {
                None => format!(
                    "{task}\n\nSolve this step by step. When you reach the final result, end with a line 'Answer: <answer>'."
                ),
                Some(progress) => format!(
                    "{task}\n\nYou have already started and made progress. Progress so far:\n{progress}\n\nContinue from this exact state — do not restart. When you reach the final result, end with a line 'Answer: <answer>'."
                ),
            };
            let toks = self.render_user(prompt, cfg.enable_thinking)?;
            let out =
                self.generate_with_prune(&toks, cfg.seg_max_tokens, params, &disabled, rope)?;
            peak = peak.max(out.peak_resident_kv);
            total = total.saturating_add(out.completion_tokens);

            // A segment that stopped before its budget hit EOS → the model finished.
            if out.completion_tokens < cfg.seg_max_tokens {
                return Ok(SelfMaintainedOutput {
                    text: out.text,
                    segments: seg + 1,
                    peak_resident_kv: peak,
                    total_tokens: total,
                    summaries,
                });
            }

            // Truncated → checkpoint: have the model summarize its own progress.
            let sum_prompt = format!(
                "{task}\n\nWork in progress (possibly incomplete):\n{}\n\nWrite a concise progress note capturing exactly what you have completed so far and the current state needed to continue: which steps are done, the key running values, and what remains. Do NOT give the final answer yet.",
                out.text
            );
            let sum_toks = self.render_user(sum_prompt, cfg.enable_thinking)?;
            let summary = self.generate_with_prune(
                &sum_toks,
                cfg.summary_max_tokens,
                params,
                &disabled,
                rope,
            )?;
            peak = peak.max(summary.peak_resident_kv);
            total = total.saturating_add(summary.completion_tokens);
            summaries.push(summary.text.clone());
            carried = Some(summary.text);
        }

        // Exhausted the segment budget without an explicit finish.
        Ok(SelfMaintainedOutput {
            text: carried.unwrap_or_default(),
            segments: cfg.max_segments.max(1),
            peak_resident_kv: peak,
            total_tokens: total,
            summaries,
        })
    }

    /// Whether a token decodes to text containing a digit — a cheap, schema-free
    /// proxy for "fact-bearing" (conclusion) tokens in arithmetic reasoning. The
    /// structural prune policy protects these from eviction.
    fn token_is_fact(&self, id: u32) -> bool {
        self.tokenizer
            .decode(std::slice::from_ref(&id), false)
            .is_ok_and(|s| s.bytes().any(|b| b.is_ascii_digit()))
    }

    /// Decode the token buffer and return the text, mapping tokenizer errors.
    ///
    /// Decodes WITHOUT skipping special tokens so content-bearing markup
    /// survives — notably models (e.g. `MiniCPM5`) that encode their tool-call
    /// structure (`<function>`, `<param>`, …) as special tokens, which the
    /// tool parser needs to see. Control tokens (EOS) are filtered out first so
    /// they never leak into visible text. Plain text contains no special
    /// tokens and decodes identically either way, so normal responses are
    /// unaffected.
    fn decode_tokens(&self, tokens: &[u32]) -> Result<String, EngineError> {
        let decode = |ids: &[u32]| {
            self.tokenizer
                .decode(ids, false)
                .map_err(|e| EngineError::Tokenization(e.to_string()))
        };
        // Fast path: no control token present, decode the slice as-is.
        if !tokens.iter().any(|id| self.decode_skip_ids.contains(id)) {
            return decode(tokens);
        }
        let filtered: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|id| !self.decode_skip_ids.contains(id))
            .collect();
        decode(&filtered)
    }

    /// Split a completed token sequence into `(content, reasoning)` at the
    /// `</think>` boundary, excluding the boundary token from both ranges.
    ///
    /// This is the token-level analogue of the streaming reasoning tracker and
    /// the source of truth for the buffered (non-streaming) path: it guarantees
    /// the `</think>` delimiter never surfaces in either field, unlike the
    /// string-based `reasoning_parser::parse_reasoning` which can leak it when
    /// the model (or the thinking-budget fallback) emits the boundary token.
    fn split_thinking_output(
        &self,
        tokens: &[u32],
        enable_thinking: bool,
        think_close_token: Option<u32>,
        think_close_index: Option<usize>,
    ) -> Result<(String, Option<String>), EngineError> {
        Ok(match think_close_index {
            Some(idx) => (
                self.decode_tokens(&tokens[idx + 1..])?,
                Some(self.decode_tokens(&tokens[..idx])?),
            ),
            None => {
                if enable_thinking && think_close_token.is_some() {
                    // Thinking enabled, but the model never closed its think
                    // block within this turn: the whole sequence is reasoning
                    // and there is no visible answer yet.
                    (String::new(), Some(self.decode_tokens(tokens)?))
                } else {
                    (self.decode_tokens(tokens)?, None)
                }
            }
        })
    }

    /// The model's hidden dimension (embedding output size).
    pub fn hidden_size(&self) -> i32 {
        let model = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        model.hidden_size()
    }

    /// Compute embeddings for a sequence of token IDs.
    ///
    /// Runs a single forward pass through the model to get hidden states,
    /// mean-pools across the sequence dimension, and L2-normalizes.
    #[allow(clippy::significant_drop_tightening)]
    pub fn embed(&self, token_ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        if token_ids.is_empty() {
            return Err(EngineError::Generation("Input is empty".to_owned()));
        }

        with_new_default_stream(Stream::new(), || {
            let input = Array::from(token_ids).index(NewAxis);
            let mut model = self
                .model
                .lock()
                .map_err(|e| EngineError::Generation(format!("Model lock poisoned: {e}")))?;
            // Gate MLX eval for the embed forward (held until end of this block).
            let _mlx_gate = higgs_models::mlx_exec::acquire();
            let mut cache = model
                .make_cache_with_config(self.kv_cache_config)
                .map_err(EngineError::Mlx)?;

            // Forward pass to get hidden states [1, seq_len, hidden_size]
            let hidden = model
                .forward_hidden(&input, None, &mut cache)
                .map_err(EngineError::Mlx)?;

            // Mean-pool across seq_len (axis 1), producing [1, hidden_size]
            let pooled = hidden.mean_axes(&[1], false).map_err(EngineError::Mlx)?;

            // Cast to f32 before extracting values (model may use bfloat16)
            let pooled_f32 = pooled.as_dtype(Dtype::Float32).map_err(EngineError::Mlx)?;
            eval([&pooled_f32]).map_err(EngineError::Mlx)?;

            // L2-normalize on CPU
            let values = pooled_f32.as_slice::<f32>().to_vec();
            let norm = values.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                Ok(values.iter().map(|x| x / norm).collect())
            } else {
                Ok(values)
            }
        })
    }

    /// Convert a token count to u32, with an overflow error.
    fn completion_len(tokens: &[u32]) -> Result<u32, EngineError> {
        tokens
            .len()
            .try_into()
            .map_err(|_| EngineError::Generation("Too many tokens generated".to_owned()))
    }

    fn hidden_row_from_sequence(hidden: &Array, row_index: usize) -> Result<Array, EngineError> {
        let row_i32 = i32::try_from(row_index)
            .map_err(|_| EngineError::Generation("hidden row index too large".to_owned()))?;
        Ok(hidden.index((.., row_i32..row_i32 + 1, ..)))
    }

    // =========================================================================
    // Session Management (Batched Generation)
    // =========================================================================

    /// Create a new session for batched generation.
    ///
    /// Returns the session ID.
    pub fn create_session(
        &self,
        _prompt_tokens: &[u32],
        _max_tokens: usize,
    ) -> Result<u64, EngineError> {
        Err(EngineError::Generation(
            "session generation is not implemented for SimpleEngine yet".to_owned(),
        ))
    }

    /// Get session state.
    pub fn get_session(&self, session_id: u64) -> Option<Session> {
        let sessions = lock_or_recover(&self.sessions);
        sessions.get(&session_id).cloned()
    }

    /// Remove a session and free its resources.
    pub fn remove_session(&self, session_id: u64) -> Result<(), EngineError> {
        let mut scheduler = lock_or_recover(&self.scheduler);
        let mut sessions = lock_or_recover(&self.sessions);
        sessions.remove(&session_id);
        scheduler.remove(session_id);
        if let Some(paged_cache_mutex) = &self.paged_cache {
            let mut paged_cache = lock_or_recover(paged_cache_mutex);
            paged_cache
                .remove_session(session_id)
                .map_err(|e| EngineError::Generation(format!("Failed to remove session: {e}")))?;
        }

        Ok(())
    }

    /// Check if session is finished.
    pub fn is_session_finished(&self, session_id: u64) -> bool {
        let sessions = lock_or_recover(&self.sessions);
        sessions.get(&session_id).is_none_or(|s| s.finished)
    }

    /// Step one token for all active sessions (batched generation).
    ///
    /// Returns outputs for each session that produced a token.
    ///
    /// Note: Current implementation processes sessions sequentially.
    /// True batched generation (parallel decode across sessions) is TODO.
    pub fn step(
        &self,
        _params: &SamplingParams,
    ) -> Result<Vec<(u64, GenerationOutput)>, EngineError> {
        Err(EngineError::Generation(
            "session stepping is not implemented for SimpleEngine yet".to_owned(),
        ))
    }

    /// Generate a complete response for a session (batched mode).
    ///
    /// This is a helper for batched generation that generates all tokens
    /// for a session in one call, using the paged cache.
    pub fn generate_session(
        &self,
        session_id: u64,
        _params: &SamplingParams,
        _stop_sequences: &[String],
        _logprobs: bool,
        _top_logprobs: Option<u32>,
    ) -> Result<GenerationOutput, EngineError> {
        Err(EngineError::Generation(format!(
            "session generation is not implemented for SimpleEngine yet (session {session_id})"
        )))
    }

    /// Generate a complete response from a token prompt.
    ///
    /// For multimodal requests, pass `image_inputs` with the decoded images
    /// (in client order) and ensure `prompt_tokens` contains the family marker
    /// tokens at image positions; the engine preprocesses them into a
    /// family-native batch and expands the markers into sentinel runs.
    #[allow(clippy::significant_drop_tightening, clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
    ) -> Result<GenerationOutput, EngineError> {
        self.generate_with_thinking(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            logprobs,
            top_logprobs,
            self.enable_thinking,
            constraint,
            image_inputs,
            checkpoint_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_thinking(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        enable_thinking: bool,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
    ) -> Result<GenerationOutput, EngineError> {
        self.generate_with_thinking_and_pflash_policy(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            logprobs,
            top_logprobs,
            enable_thinking,
            constraint,
            image_inputs,
            checkpoint_id,
            &PFlashPromptPolicy::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_thinking_and_pflash_policy(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        enable_thinking: bool,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
        pflash_policy: &PFlashPromptPolicy,
    ) -> Result<GenerationOutput, EngineError> {
        self.generate_with_thinking_and_pflash_policy_with_cache(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            logprobs,
            top_logprobs,
            enable_thinking,
            constraint,
            image_inputs,
            checkpoint_id,
            pflash_policy,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_thinking_and_pflash_policy_with_cache(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        enable_thinking: bool,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
        pflash_policy: &PFlashPromptPolicy,
        allow_prefix_cache: bool,
    ) -> Result<GenerationOutput, EngineError> {
        if prompt_tokens.is_empty() {
            return Err(EngineError::Generation("Prompt is empty".to_owned()));
        }
        // Multimodal preprocessing happens here, under the model lock, so the
        // route has a single shape for both engines. `image_inputs` becomes a
        // family-native batch and the marker tokens expand into sentinels.
        let (resolved_tokens, image_batch) = self.resolve_images(prompt_tokens, image_inputs)?;
        if max_tokens == 0 {
            return Ok(GenerationOutput {
                text: String::new(),
                finish_reason: "length".to_owned(),
                prompt_tokens: Self::prompt_len(resolved_tokens.as_ref())?,
                completion_tokens: 0,
                token_logprobs: None,
                reasoning_content: None,
                // No prefill ran, so the prefix-cache hit is unknown here.
                cached_prompt_tokens: 0,
            });
        }

        // Set a task-local default stream so every MLX operation reuses it
        // instead of creating a new Stream (5 FFI calls) per operation.
        with_new_default_stream(Stream::new(), || {
            self.generate_inner(
                resolved_tokens.as_ref(),
                max_tokens,
                params,
                stop_sequences,
                logprobs,
                top_logprobs,
                enable_thinking,
                constraint,
                image_batch,
                checkpoint_id,
                pflash_policy,
                allow_prefix_cache,
            )
        })
    }

    #[allow(
        clippy::significant_drop_tightening,
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::unnecessary_wraps,
        clippy::float_cmp
    )]
    fn pflash_plan_cache_config(&self) -> PFlashPlanCacheConfig {
        PFlashPlanCacheConfig {
            version: PrefillPlanMetadata::VERSION,
            score_mode: self.prefill_score_mode,
            exit_layer: self.prefill_exit_layer,
            keep_floor_bits: self.prefill_keep_ratio.to_bits(),
            keep_ceiling_bits: self.prefill_keep_ratio_max.to_bits(),
            chunk: self.prefill_chunk,
            avgpool: self.prefill_avgpool,
            lookahead: self.prefill_lookahead,
        }
    }

    fn pflash_cached_prefix(
        &self,
        prompt_tokens: &[u32],
        config: PFlashPlanCacheConfig,
    ) -> Option<PFlashPlanCacheHit> {
        if !self.prefill_plan_cache {
            return None;
        }
        self.pflash_plan_cache
            .lock()
            .ok()
            .and_then(|mut cache| cache.find_longest_prefix(prompt_tokens, config))
    }

    fn pflash_store_plan(
        &self,
        prompt_tokens: &[u32],
        plan: &SurvivalPlan,
        config: PFlashPlanCacheConfig,
    ) {
        if !self.prefill_plan_cache {
            return;
        }
        if let Ok(mut cache) = self.pflash_plan_cache.lock() {
            cache.store(
                prompt_tokens,
                plan.clone(),
                config,
                self.prefill_plan_cache_entries,
            );
        }
    }

    fn pflash_score_tokens(
        &self,
        tokens: &[u32],
        hard_keep_spans: &[HardKeepSpan],
    ) -> Result<PFlashScoreOutcome, EngineError> {
        let max_full_score_tokens = pflash_full_score_max_tokens();
        if pflash_full_score_budget_exceeded(
            self.prefill_score_mode,
            tokens.len(),
            max_full_score_tokens,
        ) {
            tracing::warn!(
                source_tokens = tokens.len(),
                max_score_tokens = max_full_score_tokens,
                score_mode = ?self.prefill_score_mode,
                "PFlash Full scorer budget exceeded; using bounded recency survivor plan"
            );
            return self.pflash_recency_fallback_plan(tokens, hard_keep_spans);
        }

        let _mlx_gate = (!higgs_models::mlx_exec::held()).then(higgs_models::mlx_exec::acquire);
        let prefill_lock = self
            .prefill_drafter
            .as_ref()
            .ok_or_else(|| EngineError::Generation("prefill drafter missing".to_owned()))?;
        let mut drafter = lock_or_recover(prefill_lock);

        let prompt_len = i32::try_from(tokens.len()).map_err(|_| {
            EngineError::Generation("prompt too long for prefill compression".to_owned())
        })?;
        let inputs = Array::from_slice(tokens, &[1, prompt_len]);
        let num_layers = drafter.num_layers();
        let score_layers_start = num_layers.saturating_sub(8);
        let (score_layers, scorer_exit_layer): (Vec<usize>, Option<usize>) =
            match self.prefill_score_mode {
                PrefillScoreMode::Full => ((score_layers_start..num_layers).collect(), None),
                PrefillScoreMode::L7 => {
                    if self.prefill_exit_layer == 0 {
                        return Err(EngineError::Generation(
                            "PFlash-L7 requires prefill_exit_layer >= 1".to_owned(),
                        ));
                    }
                    let exit_layer = self.prefill_exit_layer.min(num_layers.saturating_sub(1));
                    (vec![exit_layer], Some(exit_layer))
                }
            };
        let score_start = std::time::Instant::now();
        let mut cache: Vec<Option<SteppingKeyValueCache>> = Vec::new();
        let raw_importance_scores = drafter.pflash_importance(
            &inputs,
            &score_layers,
            self.prefill_lookahead,
            &mut cache,
        )?;
        eval([&raw_importance_scores]).map_err(EngineError::Mlx)?;
        let score_ms = score_start.elapsed().as_secs_f64() * 1000.0;

        let select_start = std::time::Instant::now();
        let importance_scores_f32 = raw_importance_scores
            .as_dtype(Dtype::Float32)
            .map_err(EngineError::Mlx)?;
        let importance_scores = importance_scores_f32.as_slice::<f32>().to_vec();
        let keep_ceiling = self.prefill_keep_ratio_max;
        let effective_keep_ratio = adaptive_keep_ratio_from_importance(
            &importance_scores,
            self.prefill_keep_ratio,
            keep_ceiling,
        );
        let cfg = PrefillScoreConfig {
            keep_ratio: effective_keep_ratio,
            chunk: self.prefill_chunk,
            avgpool: self.prefill_avgpool,
            lookahead: self.prefill_lookahead,
        };
        let plan =
            select_survivors_with_hard_keep(tokens, &importance_scores, &cfg, hard_keep_spans)
                .map_err(|error| {
                    EngineError::Generation(format!("PFlash survivor selection failed: {error}"))
                })?;
        let select_ms = select_start.elapsed().as_secs_f64() * 1000.0;
        Ok(PFlashScoreOutcome {
            plan: plan.with_scorer(self.prefill_score_mode, scorer_exit_layer),
            score_ms,
            select_ms,
            effective_keep_ratio,
            score_budget_fallback: false,
        })
    }

    fn pflash_recency_fallback_plan(
        &self,
        tokens: &[u32],
        hard_keep_spans: &[HardKeepSpan],
    ) -> Result<PFlashScoreOutcome, EngineError> {
        let select_start = std::time::Instant::now();
        let source_len = tokens.len();
        let importance_scores: Vec<f32> = if source_len == 0 {
            Vec::new()
        } else {
            let denom = source_len.max(1) as f32;
            (0..source_len)
                .map(|index| (index + 1) as f32 / denom)
                .collect()
        };
        let effective_keep_ratio = self.prefill_keep_ratio;
        let cfg = PrefillScoreConfig {
            keep_ratio: effective_keep_ratio,
            chunk: self.prefill_chunk,
            avgpool: self.prefill_avgpool,
            lookahead: 0,
        };
        let plan =
            select_survivors_with_hard_keep(tokens, &importance_scores, &cfg, hard_keep_spans)
                .map_err(|error| {
                    EngineError::Generation(format!(
                        "PFlash recency survivor selection failed: {error}"
                    ))
                })?;
        let select_ms = select_start.elapsed().as_secs_f64() * 1000.0;
        let scorer_exit_layer = match self.prefill_score_mode {
            PrefillScoreMode::Full => None,
            PrefillScoreMode::L7 => Some(self.prefill_exit_layer),
        };
        Ok(PFlashScoreOutcome {
            plan: plan.with_scorer(self.prefill_score_mode, scorer_exit_layer),
            score_ms: 0.0,
            select_ms,
            effective_keep_ratio,
            score_budget_fallback: true,
        })
    }

    fn pflash_identity_plan(&self, tokens: &[u32]) -> Result<SurvivalPlan, EngineError> {
        let cfg = PrefillScoreConfig {
            keep_ratio: 0.95,
            chunk: self.prefill_chunk,
            avgpool: self.prefill_avgpool,
            lookahead: self.prefill_lookahead,
        };
        let metadata = PrefillPlanMetadata::from_config(&cfg);
        let exit_layer = match self.prefill_score_mode {
            PrefillScoreMode::Full => None,
            PrefillScoreMode::L7 => Some(self.prefill_exit_layer),
        };
        SurvivalPlan::identity(tokens, metadata)
            .map(|plan| plan.with_scorer(self.prefill_score_mode, exit_layer))
            .map_err(|error| {
                EngineError::Generation(format!("PFlash identity plan failed: {error}"))
            })
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn pflash_record_used(
        &self,
        source_tokens: usize,
        kept_tokens: usize,
        cache_prefix_tokens: usize,
        suffix_tokens: usize,
        request_tail_tokens: usize,
        score_ms: f64,
        select_ms: f64,
        total_ms: f64,
        effective_keep_ratio: f32,
    ) {
        self.cache_metrics
            .pflash_used
            .fetch_add(1, Ordering::Relaxed);
        self.cache_metrics.pflash_last_source_tokens.store(
            u64::try_from(source_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.pflash_last_kept_tokens.store(
            u64::try_from(kept_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.pflash_last_cache_prefix_tokens.store(
            u64::try_from(cache_prefix_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.pflash_last_suffix_tokens.store(
            u64::try_from(suffix_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics.pflash_last_request_tail_tokens.store(
            u64::try_from(request_tail_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cache_metrics
            .pflash_last_score_ms
            .store(score_ms.round().max(0.0) as u64, Ordering::Relaxed);
        self.cache_metrics
            .pflash_last_select_ms
            .store(select_ms.round().max(0.0) as u64, Ordering::Relaxed);
        self.cache_metrics
            .pflash_last_total_ms
            .store(total_ms.round().max(0.0) as u64, Ordering::Relaxed);
        let keep_ppm = (effective_keep_ratio.clamp(0.0, 1.0) * 1_000_000.0).round() as u64;
        self.cache_metrics
            .pflash_last_effective_keep_ratio_ppm
            .store(keep_ppm, Ordering::Relaxed);
    }

    fn pflash_unavailable(
        &self,
        reason: &'static str,
        required: bool,
    ) -> Result<Option<SurvivalPlan>, EngineError> {
        self.cache_metrics
            .pflash_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        if required {
            return Err(EngineError::Generation(format!(
                "PFlash required but unavailable: {reason}"
            )));
        }
        tracing::warn!(reason, "PFlash unavailable; using uncompressed prefill");
        Ok(None)
    }

    fn pflash_compress_if_eligible(
        &self,
        prompt_tokens: &[u32],
        generation_suffix: &[u32],
        pflash_policy: &PFlashPromptPolicy,
        _params: &SamplingParams,
        image_batch: Option<&ImageBatch>,
        constraint: Option<&crate::constrained::ConstrainedGenerator>,
        logprobs: bool,
        session_id: Option<&u64>,
    ) -> Result<Option<SurvivalPlan>, EngineError> {
        if self.prefill_compression == PrefillCompressionMode::Off {
            return Ok(None);
        }
        let pflash_required = self.prefill_compression == PrefillCompressionMode::Always;
        if self.prefill_drafter.is_none() {
            return self.pflash_unavailable("prefill drafter missing", pflash_required);
        }
        if self.prefill_compression == PrefillCompressionMode::Auto
            && prompt_tokens.len() < self.prefill_threshold
        {
            return Ok(None);
        }
        if image_batch.is_some() || constraint.is_some() || logprobs || session_id.is_some() {
            return self.pflash_unavailable("request is incompatible", pflash_required);
        }
        // Simple engine is single-request only; no batch mode call-path reaches here.
        self.cache_metrics
            .pflash_attempts
            .fetch_add(1, Ordering::Relaxed);

        let min_free_mb = prefill_min_free_memory_mb();
        let free_mb = match pflash_free_memory_mb() {
            Ok(free_mb) => free_mb,
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    min_free_mb,
                    "PFlash memory guard unavailable"
                );
                return self.pflash_unavailable("memory guard unavailable", pflash_required);
            }
        };
        if free_mb < min_free_mb {
            tracing::warn!(free_mb, min_free_mb, "Insufficient free memory for PFlash");
            return self.pflash_unavailable("insufficient free memory", pflash_required);
        }

        let total_start = std::time::Instant::now();
        let cache_config = self.pflash_plan_cache_config();
        let (body_tokens, generation_tail_tokens) =
            pflash_cache_source_and_request_tail_with_boundary(
                prompt_tokens,
                generation_suffix,
                pflash_policy.body_token_count,
            );
        let exact_body_tail_start = pflash_policy
            .hard_keep_ranges
            .iter()
            .filter(|range| range.start < body_tokens.len() && range.end >= body_tokens.len())
            .map(|range| range.start)
            .min()
            .unwrap_or(body_tokens.len());
        let cache_source_tokens = body_tokens
            .get(..exact_body_tail_start)
            .unwrap_or(body_tokens);
        let request_tail_tokens = prompt_tokens
            .get(exact_body_tail_start..)
            .unwrap_or(generation_tail_tokens);
        let cache_hard_keep_spans = clipped_hard_keep_spans(
            &pflash_policy.hard_keep_ranges,
            0,
            cache_source_tokens.len(),
        );
        let cached_prefix = self.pflash_cached_prefix(cache_source_tokens, cache_config);
        let suffix_identity_threshold = self.prefill_suffix_identity_threshold;
        let mut cache_prefix_tokens = 0usize;
        let mut suffix_tokens = cache_source_tokens.len();
        let mut suffix_identity = false;
        let mut score_ms = 0.0_f64;
        let mut select_ms = 0.0_f64;
        let mut effective_keep_ratio = self.prefill_keep_ratio;
        let mut score_budget_fallback = false;

        let body_plan = match (|| -> Result<SurvivalPlan, EngineError> {
            if let Some(hit) = cached_prefix {
                self.cache_metrics
                    .pflash_plan_cache_hits
                    .fetch_add(1, Ordering::Relaxed);
                cache_prefix_tokens = hit.source_len;
                suffix_tokens = cache_source_tokens.len().saturating_sub(hit.source_len);
                if suffix_tokens == 0 {
                    return Ok(hit.plan);
                }
                let suffix = cache_source_tokens
                    .get(hit.source_len..)
                    .unwrap_or_default();
                let suffix_hard_keep_spans = clipped_hard_keep_spans(
                    &pflash_policy.hard_keep_ranges,
                    hit.source_len,
                    cache_source_tokens.len(),
                );
                let suffix_plan = if suffix.len() <= suffix_identity_threshold {
                    suffix_identity = true;
                    self.pflash_identity_plan(suffix)?
                } else {
                    let outcome = self.pflash_score_tokens(suffix, &suffix_hard_keep_spans)?;
                    score_ms = outcome.score_ms;
                    select_ms = outcome.select_ms;
                    effective_keep_ratio = outcome.effective_keep_ratio;
                    score_budget_fallback = outcome.score_budget_fallback;
                    outcome.plan
                };
                return hit
                    .plan
                    .append_suffix(&suffix_plan, suffix_plan.metadata.clone())
                    .map_err(|error| {
                        EngineError::Generation(format!(
                            "PFlash cached-prefix append failed: {error}"
                        ))
                    });
            }

            if cache_source_tokens.is_empty() {
                return self.pflash_identity_plan(cache_source_tokens);
            }

            let outcome = self.pflash_score_tokens(cache_source_tokens, &cache_hard_keep_spans)?;
            score_ms = outcome.score_ms;
            select_ms = outcome.select_ms;
            effective_keep_ratio = outcome.effective_keep_ratio;
            score_budget_fallback = outcome.score_budget_fallback;
            Ok(outcome.plan)
        })() {
            Ok(plan) => {
                self.pflash_store_plan(cache_source_tokens, &plan, cache_config);
                plan
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "PFlash compression failed"
                );
                return self.pflash_unavailable("compression failed", pflash_required);
            }
        };
        let plan = if request_tail_tokens.is_empty() {
            body_plan
        } else {
            let tail_plan = self.pflash_identity_plan(request_tail_tokens)?;
            body_plan
                .append_suffix(&tail_plan, tail_plan.metadata.clone())
                .map_err(|error| {
                    EngineError::Generation(format!("PFlash request-tail append failed: {error}"))
                })?
        };
        let original_len = prompt_tokens.len();
        let kept_len = plan.len();
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let actual_keep_ratio = pflash_actual_keep_ratio(original_len, kept_len);
        if self.prefill_compression == PrefillCompressionMode::Auto
            && !pflash_auto_plan_worth_executing(
                original_len,
                kept_len,
                self.prefill_max_auto_prefill_ratio,
            )
        {
            self.cache_metrics
                .pflash_skipped_unprofitable
                .fetch_add(1, Ordering::Relaxed);
            tracing::info!(
                original = original_len,
                kept = kept_len,
                ratio = format_args!("{kept_len}/{original_len}"),
                actual_keep_ratio,
                max_auto_prefill_ratio = self.prefill_max_auto_prefill_ratio,
                mode = ?plan.metadata.score_mode,
                cache_prefix_tokens,
                suffix_tokens,
                suffix_identity,
                request_tail_tokens = request_tail_tokens.len(),
                exact_body_tail_tokens = body_tokens.len().saturating_sub(cache_source_tokens.len()),
                hard_keep_ranges = pflash_policy.hard_keep_ranges.len(),
                cache_hard_keep_tokens = cache_hard_keep_spans
                    .iter()
                    .map(|span| span.end.saturating_sub(span.start))
                    .sum::<usize>(),
                score_ms,
                select_ms,
                total_ms,
                keep_floor = self.prefill_keep_ratio,
                keep_ceiling = self.prefill_keep_ratio_max,
                effective_keep_ratio,
                exit_layer = ?plan.metadata.exit_layer,
                score_budget_fallback,
                "PFlash high-retention plan skipped; using exact prefill/cache path"
            );
            return Ok(None);
        }
        let target_plan = match plan.target_sparse_prefill_plan() {
            Ok(target_plan) => target_plan,
            Err(error) => {
                tracing::warn!(error, "PFlash built invalid sparse prefill plan");
                return self.pflash_unavailable("invalid sparse plan", pflash_required);
            }
        };
        self.pflash_record_used(
            original_len,
            kept_len,
            cache_prefix_tokens,
            suffix_tokens,
            request_tail_tokens.len(),
            score_ms,
            select_ms,
            total_ms,
            effective_keep_ratio,
        );
        tracing::info!(
            original = original_len,
            kept = kept_len,
            ratio = format_args!("{kept_len}/{original_len}"),
            actual_keep_ratio,
            positions = plan.original_positions.len(),
            source = plan.source_token_count,
            mode = ?plan.metadata.score_mode,
            cache_prefix_tokens,
            suffix_tokens,
            suffix_identity,
            request_tail_tokens = request_tail_tokens.len(),
            exact_body_tail_tokens = body_tokens.len().saturating_sub(cache_source_tokens.len()),
            hard_keep_ranges = pflash_policy.hard_keep_ranges.len(),
            cache_hard_keep_tokens = cache_hard_keep_spans
                .iter()
                .map(|span| span.end.saturating_sub(span.start))
                .sum::<usize>(),
            score_ms,
            select_ms,
            total_ms,
            keep_floor = self.prefill_keep_ratio,
            keep_ceiling = self.prefill_keep_ratio_max,
            effective_keep_ratio,
            exit_layer = ?plan.metadata.exit_layer,
            score_budget_fallback,
            "PFlash built compressed prefill plan"
        );
        tracing::info!(
            logical_next_pos = target_plan.logical_next_pos,
            contiguous_identity = plan.is_contiguous_identity(),
            "PFlash sparse prefill plan accepted"
        );
        Ok(Some(plan))
    }

    fn generate_inner(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        enable_thinking: bool,
        mut constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_batch: Option<ImageBatch>,
        checkpoint_id: Option<&str>,
        pflash_policy: &PFlashPromptPolicy,
        allow_prefix_cache: bool,
    ) -> Result<GenerationOutput, EngineError> {
        let params = self.with_pack_penalties(params);
        let params = &*params;
        if max_tokens > 0
            && self.inkling2_2dsd.is_some()
            && stateless_inkling2_2dsd_eligible(
                params,
                enable_thinking,
                constraint.is_some(),
                image_batch.is_some(),
                logprobs || top_logprobs.is_some(),
                self.prefill_compression != PrefillCompressionMode::Off,
            )
        {
            return self.generate_inkling2_2dsd(prompt_tokens, max_tokens, stop_sequences);
        }
        let thinking_budget = params
            .thinking_budget
            .unwrap_or_else(|| self.default_thinking_budget());
        let generation_suffix = self.gen_prompt_suffixes.for_request(enable_thinking);
        let compressed = self.pflash_compress_if_eligible(
            prompt_tokens,
            generation_suffix,
            pflash_policy,
            params,
            image_batch.as_ref(),
            constraint.as_ref(),
            logprobs,
            None,
        )?;
        let prepared_prompt_tokens: &[u32] = match &compressed {
            Some(plan) => plan.token_ids.as_slice(),
            None => prompt_tokens,
        };
        // DFlash speculative decoding: use the draft-verify loop when a drafter
        // is loaded, the request allows it (`speculation` = auto/dflash), no
        // constraints active, and no multimodal input.
        let sampled_dspark = self.sampled_dspark_requires_ar(params);
        if sampled_dspark {
            tracing::debug!(
                "sampled dSpark request uses ordinary AR to preserve the shared RNG transition"
            );
        }
        // PFlash non-contiguous plans can feed dSpark only when this request
        // will run the sparse target prefill with resident-row tap capture.
        let dflash_is_dspark = self.dflash.as_ref().is_some_and(|state| state.is_dspark);
        let model_supports_sparse_taps = self.model_supports_pflash_sparse_prefill();
        let sparse_taps_available = dflash_sparse_taps_available_for_pflash_plan(
            compressed.as_ref(),
            dflash_is_dspark,
            model_supports_sparse_taps,
        );
        let dflash_accepts_prefill_plan =
            dflash_accepts_pflash_plan(compressed.as_ref(), sparse_taps_available);
        if compressed.is_some() && !dflash_accepts_prefill_plan && self.dflash.is_some() {
            tracing::info!(
                "PFlash non-contiguous plan requires dSpark sparse target prefill; using AR decode"
            );
        }
        let speculation_route = resolve_speculation_route(
            params.speculation,
            self.dflash.is_some()
                && !sampled_dspark
                && dflash_accepts_prefill_plan
                && constraint.is_none()
                && image_batch.is_none()
                && !logprobs,
            stateless_mtp_family_eligible(params, constraint.is_some(), logprobs),
            self.diffusion_eligible(constraint.is_some(), image_batch.is_some(), logprobs),
        );
        if speculation_route == SpeculationRoute::SelfSpec && self_spec_greedy(params) {
            return self.self_spec_generate(
                prompt_tokens,
                max_tokens,
                stop_sequences,
                enable_thinking,
                self.clover_spec_penalties(params, enable_thinking),
                checkpoint_id,
                allow_prefix_cache,
                DflashBufferedSink::default(),
            );
        }
        if speculation_route == SpeculationRoute::Diffusion {
            return self.diffusion_decode(
                prompt_tokens,
                max_tokens,
                params,
                stop_sequences,
                DflashBufferedSink::default(),
            );
        }
        if allow_prefix_cache && speculation_route == SpeculationRoute::DFlash {
            return self.generate_dflash_inner(
                prepared_prompt_tokens,
                max_tokens,
                params,
                stop_sequences,
                enable_thinking,
                thinking_budget,
                compressed.as_ref(),
            );
        }

        let ar_request_t0 = std::time::Instant::now();
        if let Ok(mut timing) = self.last_ar_timing.lock() {
            *timing = None;
        }
        let logprob_top_n = logprobs.then(|| top_logprobs.unwrap_or(0));

        let mut prepared = self.prepare_generation(
            prepared_prompt_tokens,
            image_batch,
            checkpoint_id,
            allow_prefix_cache && compressed.is_none(),
        )?;
        if compressed.is_some() {
            prepared.prompt_len = Self::prompt_len(prompt_tokens)?;
        }
        let prompt_len = prepared.prompt_len;
        // Same prefix-cache-hit accounting the streaming route uses to fill
        // `PrefillProgress.cached` (see `generate_streaming_inner`'s
        // `prefill_sink`): tokens `prepare_generation` didn't have to
        // re-prefill because the radix cache already held them.
        let cached_prompt_tokens = prepared.reused_prefix_tokens;
        #[allow(clippy::float_cmp)]
        let capture_mtp_prefill = mtp_prefill_priming_enabled()
            && mtp_allowed(
                self.tuning.enable_mtp(),
                prepared.model.has_mtp(),
                prepared.image_batch.is_some(),
                constraint.is_some(),
                logprobs,
                params.temperature,
            );

        let (current_token, first_logprob_data, prefill_hidden) = self.run_prefill(
            prepared_prompt_tokens,
            self.gen_prompt_suffixes.for_request(enable_thinking),
            &mut prepared,
            params,
            logprob_top_n,
            constraint.as_ref(),
            capture_mtp_prefill,
            cache_policy_allows_prefix_cache(allow_prefix_cache) && compressed.is_none(),
            checkpoint_id,
            compressed.as_ref(),
            None,
            None,
        )?;

        // Capture T1 (already eval'd inside run_prefill).
        let first_token_id: u32 = current_token.item();
        let ar_prefill_elapsed = ar_request_t0.elapsed();
        let mut tokens: Vec<u32> = vec![first_token_id];
        let mut all_logprobs: Option<Vec<higgs_models::TokenLogprobInfo>> = logprobs.then(Vec::new);
        if let (Some(all_lp), Some(lp_data)) = (&mut all_logprobs, &first_logprob_data) {
            all_lp.push(lp_data.materialize(first_token_id));
        }
        // Advance the constraint past the first sampled token before decode.
        // A one-token grammar (e.g. regex `a`) is already final here: finish
        // successfully without scheduling decode #2, because a final state has
        // no legal successor to mask.
        if let Some(ref mut cg) = constraint {
            cg.advance_checked(first_token_id)?;
            if cg.is_finished() {
                self.record_ar_generation_timing(
                    ar_prefill_elapsed,
                    std::time::Duration::ZERO,
                    ar_request_t0.elapsed(),
                    1,
                    "stop",
                );
                return Ok(GenerationOutput {
                    text: self.decode_tokens(&tokens)?,
                    finish_reason: "stop".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: 1,
                    token_logprobs: all_logprobs,
                    reasoning_content: None,
                    cached_prompt_tokens,
                });
            }
        }
        let has_stop_sequences = !stop_sequences.is_empty();

        // Handle T1 termination before entering the pipeline.
        if self.eos_token_ids.contains(&first_token_id) {
            self.record_ar_generation_timing(
                ar_prefill_elapsed,
                std::time::Duration::ZERO,
                ar_request_t0.elapsed(),
                1,
                "stop",
            );
            return Ok(GenerationOutput {
                text: self.decode_tokens(&tokens)?,
                finish_reason: "stop".to_owned(),
                prompt_tokens: prompt_len,
                completion_tokens: 1,
                token_logprobs: all_logprobs,
                reasoning_content: None,
                cached_prompt_tokens,
            });
        }
        if has_stop_sequences {
            let text = self.decode_tokens(&tokens)?;
            if let Some(truncated) = check_stop_sequences(&text, stop_sequences) {
                self.record_ar_generation_timing(
                    ar_prefill_elapsed,
                    std::time::Duration::ZERO,
                    ar_request_t0.elapsed(),
                    1,
                    "stop",
                );
                return Ok(GenerationOutput {
                    text: truncated,
                    finish_reason: "stop".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: 1,
                    token_logprobs: all_logprobs,
                    reasoning_content: None,
                    cached_prompt_tokens,
                });
            }
        }
        if max_tokens <= 1 {
            self.record_ar_generation_timing(
                ar_prefill_elapsed,
                std::time::Duration::ZERO,
                ar_request_t0.elapsed(),
                1,
                "length",
            );
            return Ok(GenerationOutput {
                text: self.decode_tokens(&tokens)?,
                finish_reason: "length".to_owned(),
                prompt_tokens: prompt_len,
                completion_tokens: 1,
                token_logprobs: all_logprobs,
                reasoning_content: None,
                cached_prompt_tokens,
            });
        }

        // Architecture-neutral speculative decode: prompt-lookup drafting plus
        // batched verifier logits. Explicitly opt-in while benchmark data is
        // collected because the normal path has a pipelined single-token loop.
        // Never for image requests: the verifier would run against KV states
        // holding image embeddings, and draft logits are meaningless there.
        #[allow(clippy::float_cmp)]
        if prompt_lookup_enabled()
            && !matches!(&*prepared.model, AnyModel::Qwen4(_))
            && speculation_route == SpeculationRoute::MtpFamily
            && prepared.image_batch.is_none()
            && constraint.is_none()
            && !logprobs
            && params.temperature == 0.0
        {
            return self.prompt_lookup_generate(
                &mut prepared.model,
                &mut prepared.cache,
                first_token_id,
                max_tokens,
                prompt_len,
                &mut tokens,
                stop_sequences,
                enable_thinking,
                thinking_budget,
                cached_prompt_tokens,
            );
        }

        // MTP speculative decode: enabled by the resolved MLX runtime tuning.
        // Only for greedy (temperature == 0), no constraints, no logprobs,
        // and never for image requests (draft logits at image positions are
        // meaningless — see `mtp_allowed`).
        if speculation_route == SpeculationRoute::MtpFamily
            && mtp_allowed(
                self.tuning.enable_mtp(),
                prepared.model.has_mtp(),
                prepared.image_batch.is_some(),
                constraint.is_some(),
                logprobs,
                params.temperature,
            )
        {
            let actual_prompt_tokens = prepared.actual_prompt_tokens.clone();
            return self.mtp_generate(
                &mut prepared.model,
                &mut prepared.cache,
                &actual_prompt_tokens,
                prefill_hidden.as_ref(),
                first_token_id,
                max_tokens,
                prompt_len,
                &mut tokens,
                stop_sequences,
                enable_thinking,
                thinking_budget,
                cached_prompt_tokens,
            );
        }

        // Pipelined decode: build step N+2's graph while GPU computes step N+1.
        // When constrained generation is active, pipelining would apply the FSM mask
        // one step behind (since we need the sampled token value to advance the FSM
        // before constraining the next step). Fall back to sequential decode instead.
        let ar_decode_t0 = std::time::Instant::now();
        let (mut next_token, mut next_logprob_data) = Self::decode_step(
            &current_token,
            &mut prepared.model,
            &mut prepared.cache,
            params,
            &tokens,
            logprob_top_n,
            constraint.as_ref(),
        )?;
        {
            let mut eval_targets: Vec<&Array> = vec![&next_token];
            if let Some(ref lp) = next_logprob_data {
                eval_targets.extend(lp.eval_targets());
            }
            if constraint.is_some() {
                eval(eval_targets).map_err(EngineError::Mlx)?;
            } else {
                async_eval(eval_targets).map_err(EngineError::Mlx)?;
            }
        }

        let mut total_forward_ns: u128 = 0;
        let mut total_eval_ns: u128 = 0;
        let mut total_item_ns: u128 = 0;
        let mut total_other_ns: u128 = 0;
        let mut step_count: u32 = 0;

        // Thinking budget: force </think> after N tokens if model hasn't closed it.
        let think_close_token = if enable_thinking {
            self.think_close_token
        } else {
            None
        };
        // Seed thinking state from the first token (already emitted above).
        let mut thinking_tokens: u32 = u32::from(think_close_token.is_some());
        let mut seen_think_close =
            think_close_token.is_some_and(|close_id| first_token_id == close_id);
        // Index of the `</think>` boundary token in `tokens` once seen, so the
        // reasoning/answer split can be done at the token level (the boundary
        // token is then excluded from both decoded ranges). `None` means the
        // model never closed its think block within this turn.
        let mut think_close_index: Option<usize> = None;

        loop {
            let t0 = std::time::Instant::now();
            // The currently queued token is guaranteed to terminate a
            // length-bounded request when adding it reaches `max_tokens`.
            // Do not launch the pipelined successor in that case: it can never
            // be observed, and an async final forward would otherwise spill
            // GPU work past the request's wall-clock boundary into the next
            // benchmark sample.
            let will_finish_by_length =
                Self::completion_len(&tokens)?.saturating_add(1) >= max_tokens;

            // When constrained, extract the sampled token, advance the FSM,
            // and probe for grammar completion before building the next step,
            // so the mask is always applied at the correct FSM state and no
            // successor decode is ever scheduled past a final state (it would
            // have no legal continuation to mask).
            let mut constraint_done = false;
            let constrained_token_id: Option<u32> = match constraint.as_mut() {
                Some(cg) => {
                    let id: u32 = next_token.item();
                    cg.advance_checked(id)?;
                    constraint_done = cg.is_finished();
                    Some(id)
                }
                None => None,
            };

            let following = if will_finish_by_length || constraint_done {
                None
            } else {
                Some(Self::decode_step(
                    &next_token,
                    &mut prepared.model,
                    &mut prepared.cache,
                    params,
                    &tokens,
                    logprob_top_n,
                    constraint.as_ref(),
                )?)
            };
            let t1 = std::time::Instant::now();
            if let Some((following_token, following_logprob_data)) = &following {
                let mut eval_targets: Vec<&Array> = vec![following_token];
                if let Some(lp) = following_logprob_data {
                    eval_targets.extend(lp.eval_targets());
                }
                if constraint.is_some() {
                    eval(eval_targets).map_err(EngineError::Mlx)?;
                } else {
                    async_eval(eval_targets).map_err(EngineError::Mlx)?;
                }
            }
            let t2 = std::time::Instant::now();

            // In the unconstrained pipeline, extract the token here (after building following).
            let mut token_id: u32 = constrained_token_id.unwrap_or_else(|| next_token.item());

            // Thinking budget: force </think> after N tokens if model hasn't closed it.
            // NOTE: when the budget fires, token_id is overwritten but the KV cache
            // already reflects the originally-sampled token.  The next forward pass
            // feeds close_id as input while the cache holds a different token at this
            // position — a one-entry discontinuity.  Re-running forward to fix the
            // cache is expensive for negligible quality impact after 256+ tokens.
            if let Some(close_id) = think_close_token {
                if !seen_think_close {
                    if token_id == close_id {
                        think_close_index = Some(tokens.len());
                        seen_think_close = true;
                    } else {
                        thinking_tokens += 1;
                        if thinking_tokens >= thinking_budget {
                            token_id = close_id;
                            think_close_index = Some(tokens.len());
                            seen_think_close = true;
                            tracing::info!(
                                budget = thinking_budget,
                                "Thinking budget reached, forcing </think>"
                            );
                        }
                    }
                }
            }

            // Materialize logprobs for the token we just extracted
            if let (Some(all_lp), Some(lp_data)) = (&mut all_logprobs, &next_logprob_data) {
                all_lp.push(lp_data.materialize(token_id));
            }

            let t3 = std::time::Instant::now();

            tokens.push(token_id);
            let completion_len = Self::completion_len(&tokens)?;
            let t4 = std::time::Instant::now();

            total_forward_ns += (t1 - t0).as_nanos();
            total_eval_ns += (t2 - t1).as_nanos();
            total_item_ns += (t3 - t2).as_nanos();
            total_other_ns += (t4 - t3).as_nanos();
            step_count += 1;
            let record_ar_finish = |finish_reason: &str| {
                let decode_elapsed = ar_decode_t0.elapsed();
                let request_elapsed = ar_request_t0.elapsed();
                self.record_ar_generation_timing(
                    ar_prefill_elapsed,
                    decode_elapsed,
                    request_elapsed,
                    completion_len,
                    finish_reason,
                );
            };

            // Check if constraint is in final state (probed right after the
            // checked advance above — no successor was scheduled in that case).
            if constraint_done {
                record_ar_finish("stop");
                Self::log_decode_timing(
                    step_count,
                    total_forward_ns,
                    total_eval_ns,
                    total_item_ns,
                    total_other_ns,
                );
                let (split_text, reasoning_content) = self.split_thinking_output(
                    &tokens,
                    enable_thinking,
                    think_close_token,
                    think_close_index,
                )?;
                return Ok(GenerationOutput {
                    text: split_text,
                    finish_reason: "stop".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: completion_len,
                    token_logprobs: all_logprobs,
                    reasoning_content,
                    cached_prompt_tokens,
                });
            }

            if self.eos_token_ids.contains(&token_id) {
                record_ar_finish("stop");
                Self::log_decode_timing(
                    step_count,
                    total_forward_ns,
                    total_eval_ns,
                    total_item_ns,
                    total_other_ns,
                );
                let (split_text, reasoning_content) = self.split_thinking_output(
                    &tokens,
                    enable_thinking,
                    think_close_token,
                    think_close_index,
                )?;
                return Ok(GenerationOutput {
                    text: split_text,
                    finish_reason: "stop".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: completion_len,
                    token_logprobs: all_logprobs,
                    reasoning_content,
                    cached_prompt_tokens,
                });
            }

            if has_stop_sequences {
                let text = self.decode_tokens(&tokens)?;
                if let Some(truncated) = check_stop_sequences(&text, stop_sequences) {
                    record_ar_finish("stop");
                    Self::log_decode_timing(
                        step_count,
                        total_forward_ns,
                        total_eval_ns,
                        total_item_ns,
                        total_other_ns,
                    );
                    let (_, reasoning_content) = self.split_thinking_output(
                        &tokens,
                        enable_thinking,
                        think_close_token,
                        think_close_index,
                    )?;
                    return Ok(GenerationOutput {
                        text: truncated,
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: prompt_len,
                        completion_tokens: completion_len,
                        token_logprobs: all_logprobs,
                        reasoning_content,
                        cached_prompt_tokens,
                    });
                }
            }

            if completion_len >= max_tokens {
                record_ar_finish("length");
                Self::log_decode_timing(
                    step_count,
                    total_forward_ns,
                    total_eval_ns,
                    total_item_ns,
                    total_other_ns,
                );
                let (split_text, reasoning_content) = self.split_thinking_output(
                    &tokens,
                    enable_thinking,
                    think_close_token,
                    think_close_index,
                )?;
                return Ok(GenerationOutput {
                    text: split_text,
                    finish_reason: "length".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: completion_len,
                    token_logprobs: all_logprobs,
                    reasoning_content,
                    cached_prompt_tokens,
                });
            }

            let Some((following_token, following_logprob_data)) = following else {
                return Err(EngineError::Generation(
                    "length-final AR token did not terminate generation".to_owned(),
                ));
            };
            // If thinking budget was just reached, override the pipelined token
            // so the next decode step gets </think> as input.
            if seen_think_close && thinking_tokens == thinking_budget {
                if let Some(close_id) = think_close_token {
                    next_token = Array::from_slice(&[close_id], &[1]);
                }
                thinking_tokens += 1; // prevent re-triggering
            } else {
                next_token = following_token;
            }
            next_logprob_data = following_logprob_data;
        }
    }

    /// Append per-layer tap hiddens (`[1, T, H]` each) to the drafter's
    /// unconsumed backlog along the sequence axis. Used by the MTP floor to
    /// keep the drafter's context contiguous across floored stretches; the
    /// next spec round's drafter forward ingests the whole backlog at once.
    fn append_taps(
        current: &mut Vec<Array>,
        new: &[Array],
    ) -> Result<(), mlx_rs::error::Exception> {
        if current.is_empty() {
            *current = new.to_vec();
            return Ok(());
        }
        if current.len() != new.len() {
            return Err(mlx_rs::error::Exception::custom(format!(
                "tap layer count mismatch: backlog {} vs step {}",
                current.len(),
                new.len()
            )));
        }
        for (cur, add) in current.iter_mut().zip(new) {
            *cur = mlx_rs::ops::concatenate_axis(&[&*cur, add], 1)?;
        }
        Ok(())
    }

    /// Prefill the target and dSpark context with bounded tap residency.
    ///
    /// Completed target chunks are projected into the drafter's per-layer
    /// context cache immediately, then materialized and dropped. Only the last
    /// chunk's taps survive for the first draft query. The target vocabulary
    /// head likewise runs only on the final hidden row, matching ordinary
    /// prefill instead of allocating `[prompt, vocab]` logits.
    #[allow(clippy::too_many_arguments)]
    fn dflash_prefill_raw_with_taps(
        &self,
        model: &mut AnyModel,
        cache: &mut AnyCache,
        drafter: &mut DFlashDrafter,
        draft_cache: &mut DFlashCache,
        prompt_tokens: &[u32],
        tap_layers: &[usize],
    ) -> Result<(Array, Vec<Array>), EngineError> {
        if prompt_tokens.is_empty() {
            return Err(EngineError::Generation(
                "DFlash prefill requires at least one token".to_owned(),
            ));
        }
        let prompt = Array::from(prompt_tokens).index(NewAxis);
        let seq_len =
            prompt.shape().get(1).copied().ok_or_else(|| {
                EngineError::Generation("DFlash prompt has no token axis".to_owned())
            })?;
        let chunk_size = self.tuning.chunked_prefill_chunk_size();
        let chunked = seq_len > self.tuning.chunked_prefill_threshold()
            && chunk_size > 0
            && chunk_size < seq_len;
        let mut offset = 0_i32;

        while chunked && offset + chunk_size < seq_len {
            let chunk = prompt.index((.., offset..offset + chunk_size));
            let (hidden, taps) = model
                .forward_raw_with_taps(&chunk, None, cache, tap_layers)
                .map_err(EngineError::Mlx)?;
            if taps.len() != tap_layers.len()
                || taps
                    .iter()
                    .any(|tap| tap.shape().get(1).copied() != Some(chunk_size))
            {
                return Err(EngineError::Generation(format!(
                    "DFlash prefill chunk returned {} taps for {} configured layers",
                    taps.len(),
                    tap_layers.len()
                )));
            }
            cache.eval().map_err(EngineError::Mlx)?;
            let mut targets = Vec::with_capacity(taps.len() + 1);
            targets.push(&hidden);
            targets.extend(taps.iter());
            eval(targets).map_err(EngineError::Mlx)?;
            drafter
                .prime_taps(&taps, draft_cache)
                .map_err(EngineError::Mlx)?;
            offset += chunk_size;
            higgs_models::progress::report_prefill_progress(offset, seq_len)?;
        }

        let final_chunk = prompt.index((.., offset..));
        let final_rows = seq_len - offset;
        let (hidden, taps) = model
            .forward_raw_with_taps(&final_chunk, None, cache, tap_layers)
            .map_err(EngineError::Mlx)?;
        if taps.len() != tap_layers.len()
            || taps
                .iter()
                .any(|tap| tap.shape().get(1).copied() != Some(final_rows))
        {
            return Err(EngineError::Generation(format!(
                "DFlash final prefill returned {} taps for {} configured layers",
                taps.len(),
                tap_layers.len()
            )));
        }
        cache.eval().map_err(EngineError::Mlx)?;
        higgs_models::progress::report_prefill_progress(seq_len, seq_len)?;
        Ok((hidden, taps))
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_advance_with_taps(
        &self,
        model: &mut AnyModel,
        cache: &mut AnyCache,
        drafter: &mut DFlashDrafter,
        draft_cache: &mut DFlashCache,
        prompt_tokens: &[u32],
        tap_layers: &[usize],
    ) -> Result<Vec<Array>, EngineError> {
        let (hidden, taps) = self.dflash_prefill_raw_with_taps(
            model,
            cache,
            drafter,
            draft_cache,
            prompt_tokens,
            tap_layers,
        )?;
        let mut targets = Vec::with_capacity(taps.len() + 1);
        targets.push(&hidden);
        targets.extend(taps.iter());
        eval(targets).map_err(EngineError::Mlx)?;
        Ok(taps)
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_prefill_with_taps(
        &self,
        model: &mut AnyModel,
        cache: &mut AnyCache,
        drafter: &mut DFlashDrafter,
        draft_cache: &mut DFlashCache,
        prompt_tokens: &[u32],
        tap_layers: &[usize],
    ) -> Result<(Array, Vec<Array>), EngineError> {
        let (hidden, taps) = self.dflash_prefill_raw_with_taps(
            model,
            cache,
            drafter,
            draft_cache,
            prompt_tokens,
            tap_layers,
        )?;
        let logits = model
            .project_raw_hidden_last(&hidden)
            .map_err(EngineError::Mlx)?;
        let mut targets = Vec::with_capacity(taps.len() + 2);
        targets.push(&hidden);
        targets.push(&logits);
        targets.extend(taps.iter());
        eval(targets).map_err(EngineError::Mlx)?;
        Ok((logits, taps))
    }

    fn dflash_cold_prefill(
        &self,
        model: &mut AnyModel,
        drafter: &mut DFlashDrafter,
        prompt_tokens: &[u32],
        dflash: &DFlashState,
        compressed_prefill: Option<&SurvivalPlan>,
    ) -> Result<DflashPrefillOutcome, EngineError> {
        if dflash.is_dspark
            && let Some(plan) = compressed_prefill.filter(|plan| !plan.is_contiguous_identity())
        {
            return self.dflash_cold_sparse_prefill(model, drafter, prompt_tokens, dflash, plan);
        }

        let cache = model
            .make_cache_with_config(self.kv_cache_config)
            .map_err(EngineError::Mlx)?;
        let draft_cache = drafter.make_cache();
        if dflash.is_dspark {
            let pair = LivePair::cold(cache, draft_cache, dflash.tap_layers.len())
                .map_err(radix_pair_error)?;
            let (pair, logits) = pair
                .prefill_known(prompt_tokens, |exact_suffix, target_cache, draft_cache| {
                    self.dflash_prefill_with_taps(
                        model,
                        target_cache,
                        drafter,
                        draft_cache,
                        exact_suffix,
                        &dflash.tap_layers,
                    )
                })
                .map_err(radix_pair_error)?;
            let parts = pair.into_stateless_parts().map_err(radix_pair_error)?;
            let expected = parts.frontier.target_boundary();
            return DflashPrefillOutcome::validated(
                parts.target,
                parts.dflash,
                logits,
                parts.frontier.taps,
                0,
                expected,
                dflash.tap_layers.len(),
            );
        }

        let mut cache = cache;
        let mut draft_cache = draft_cache;
        let expected = i32::try_from(prompt_tokens.len()).map_err(|_| {
            EngineError::Generation("DFlash prompt boundary overflow i32".to_owned())
        })?;
        let (logits, taps) = self.dflash_prefill_with_taps(
            model,
            &mut cache,
            drafter,
            &mut draft_cache,
            prompt_tokens,
            &dflash.tap_layers,
        )?;
        DflashPrefillOutcome::validated(
            cache,
            draft_cache,
            logits,
            taps,
            0,
            expected,
            dflash.tap_layers.len(),
        )
    }

    fn dflash_cold_sparse_prefill(
        &self,
        model: &mut AnyModel,
        drafter: &mut DFlashDrafter,
        prompt_tokens: &[u32],
        dflash: &DFlashState,
        plan: &SurvivalPlan,
    ) -> Result<DflashPrefillOutcome, EngineError> {
        if prompt_tokens != plan.token_ids.as_slice() {
            return Err(EngineError::Generation(
                "PFlash dSpark sparse prefill received tokens that differ from the survival plan"
                    .to_owned(),
            ));
        }
        let target_plan = plan.target_sparse_prefill_plan().map_err(|error| {
            EngineError::Generation(format!("PFlash sparse prefill plan invalid: {error}"))
        })?;
        let output = model
            .pflash_prefill_sparse_with_taps(target_plan, &dflash.tap_layers)
            .map_err(EngineError::Mlx)?;
        let resident_len = output.state.resident_len();
        let logical_next_pos = output.state.next_position();
        if output.taps.len() != dflash.tap_layers.len()
            || output
                .taps
                .iter()
                .any(|tap| tap.shape().get(1).copied() != Some(resident_len))
        {
            return Err(EngineError::Generation(format!(
                "PFlash sparse dSpark prefill returned {} taps for {} configured layers at resident_len={resident_len}",
                output.taps.len(),
                dflash.tap_layers.len()
            )));
        }
        let cache = AnyCache::Hybrid(output.state.into_cache());
        let actual_keep_ratio = if plan.source_token_count == 0 {
            1.0
        } else {
            f64::from(resident_len) / plan.source_token_count as f64
        };
        tracing::info!(
            source_tokens = plan.source_token_count,
            resident_tokens = resident_len,
            logical_next_pos,
            actual_keep_ratio,
            metadata_keep_ratio = plan.metadata.keep_ratio,
            score_mode = ?plan.metadata.score_mode,
            "PFlash sparse dSpark prefill executed"
        );
        higgs_models::progress::report_prefill_progress(logical_next_pos, logical_next_pos)?;
        DflashPrefillOutcome::validated(
            cache,
            drafter.make_cache(),
            output.logits,
            output.taps,
            0,
            resident_len,
            dflash.tap_layers.len(),
        )
    }

    /// Materialize or build one exact paired conversation-body prefix, then
    /// prefill the request-specific generation tail into its live branch.
    ///
    /// `paired_plan` was selected while the prefix mutex was held, but owns all
    /// resources needed here after that mutex is released. Pair preparation,
    /// target cloning, dSpark sealing and snapshot forking happen under the MLX
    /// gate; the prefix mutex is reacquired only for CPU-only publication.
    #[allow(clippy::too_many_arguments)]
    fn dflash_prepare_prefill(
        &self,
        model: &mut AnyModel,
        drafter: &mut DFlashDrafter,
        mlx_gate: &higgs_models::mlx_exec::MlxExecToken,
        prompt_tokens: &[u32],
        partition: Option<DflashPromptPartition<'_>>,
        paired_plan: Option<DflashPairedPrefixPlan>,
        deferred_touch: &mut DeferredPairedTouch<'_>,
        dflash: &DFlashState,
        compressed_prefill: Option<&SurvivalPlan>,
    ) -> Result<DflashPrefillOutcome, EngineError> {
        let (Some(partition), Some(paired_plan)) = (partition, paired_plan) else {
            return self.dflash_cold_prefill(
                model,
                drafter,
                prompt_tokens,
                dflash,
                compressed_prefill,
            );
        };

        let DflashPairedPrefixPlan {
            lookup,
            publication_ticket,
        } = paired_plan;
        let expected_taps = dflash.tap_layers.len();
        let reusable = lookup.and_then(|plan| match plan.materialize(expected_taps) {
            Ok(matched) => {
                let (pair, touch) = matched.into_pair_and_touch();
                let prefix_len = pair.token_len();
                deferred_touch.arm(touch);
                Some((pair, prefix_len))
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "Failed to materialize paired dSpark radix state; cold-prefilling"
                );
                None
            }
        });
        let (mut pair, reused_prefix_len) = if let Some((pair, prefix_len)) = reusable {
            (pair, prefix_len)
        } else {
            let target = model
                .make_cache_with_config(self.kv_cache_config)
                .map_err(EngineError::Mlx)?;
            let pair = LivePair::cold(target, drafter.make_cache(), expected_taps)
                .map_err(radix_pair_error)?;
            (pair, 0)
        };

        let publish_boundary =
            publication_ticket.store_boundary(partition.body_end, pair.target_is_hybrid());
        if publish_boundary == 0 || reused_prefix_len > publish_boundary {
            drop(pair);
            return self.dflash_cold_prefill(
                model,
                drafter,
                prompt_tokens,
                dflash,
                compressed_prefill,
            );
        }

        if reused_prefix_len < publish_boundary {
            let body_delta = partition
                .prompt
                .get(reused_prefix_len..publish_boundary)
                .ok_or_else(|| {
                    EngineError::Generation("paired dSpark body boundary exceeds prompt".to_owned())
                })?;
            pair = pair
                .prefill_known(body_delta, |exact_suffix, target_cache, draft_cache| {
                    let body_taps = self.dflash_advance_with_taps(
                        model,
                        target_cache,
                        drafter,
                        draft_cache,
                        exact_suffix,
                        &dflash.tap_layers,
                    )?;
                    Ok::<_, EngineError>(((), body_taps))
                })
                .map_err(radix_pair_error)?
                .0;

            let checkpoint = pair.checkpoint_for_radix(drafter, mlx_gate, |checkpoint| {
                DiskPrefixCache::prepare_memory_paired_prefix(publication_ticket, checkpoint)
            });
            let (continued, prepared) = match checkpoint {
                Ok(result) => result,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        expected = publish_boundary,
                        "Failed to checkpoint a paired radix dSpark boundary; cold-prefilling"
                    );
                    return self.dflash_cold_prefill(
                        model,
                        drafter,
                        prompt_tokens,
                        dflash,
                        compressed_prefill,
                    );
                }
            };
            pair = continued;
            match prepared {
                Ok(prepared) => {
                    let publish =
                        lock_or_recover(&self.prefix_cache).commit_memory_paired_prefix(prepared);
                    if let Err(error) = publish {
                        tracing::warn!(
                            error = %error,
                            "Failed to publish prepared paired dSpark radix state"
                        );
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        "Failed to freeze paired dSpark radix state; continuing with the validated live pair"
                    );
                }
            }
        }

        let tail = partition
            .from_boundary(publish_boundary)
            .filter(|tokens| !tokens.is_empty())
            .ok_or_else(|| {
                EngineError::Generation(
                    "paired dSpark full hit has no cached logits or generation suffix".to_owned(),
                )
            })?;
        let (pair, logits) = pair
            .prefill_known(tail, |exact_suffix, target_cache, draft_cache| {
                self.dflash_prefill_with_taps(
                    model,
                    target_cache,
                    drafter,
                    draft_cache,
                    exact_suffix,
                    &dflash.tap_layers,
                )
            })
            .map_err(radix_pair_error)?;
        let parts = pair.into_stateless_parts().map_err(radix_pair_error)?;
        let expected = parts.frontier.target_boundary();
        DflashPrefillOutcome::validated(
            parts.target,
            parts.dflash,
            logits,
            parts.frontier.taps,
            reused_prefix_len,
            expected,
            expected_taps,
        )
    }

    /// Return the shortest candidate prefix that completes a textual stop.
    ///
    /// `DFlash` commits multiple tokens per round, so stop detection belongs in
    /// the verification transaction rather than only in the streaming sink.
    /// Capping the prefix before cache commit keeps output length, taps, and
    /// target state at the same token boundary.
    fn dflash_stop_prefix_len(
        &self,
        existing: &[u32],
        candidates: &[u32],
        stop_sequences: &[String],
    ) -> Result<Option<usize>, EngineError> {
        dflash_new_stop_prefix_len(existing, candidates, stop_sequences, |tokens| {
            self.decode_tokens(tokens)
        })
    }

    /// One target-authoritative S=1 DFlash/dSpark round shared by stateless and
    /// retained-session decoding.
    ///
    /// The move-only anchor ticket identifies the visible token absent from
    /// target KV. This method forwards it, then forwards each matching draft one
    /// at a time. The returned final successor is therefore the sole
    /// unforwarded token. The old tap frontier is consumed into the drafter and
    /// replaced with a new boundary-tagged frontier for exactly the target rows
    /// advanced here.
    #[allow(clippy::too_many_arguments)]
    fn canonical_dflash_round(
        &self,
        model: &mut AnyModel,
        target_cache: &mut AnyCache,
        drafter: &mut DFlashDrafter,
        draft_cache: &mut DFlashCache,
        tap_frontier: DflashTapFrontier,
        anchor_ticket: SpeculativeTicket,
        history_before_anchor: &[u32],
        hard_output_limit: usize,
        canonical_step_limit: usize,
        params: &SamplingParams,
        stop_sequences: &[String],
        terminal_token: Option<u32>,
        dflash: &DFlashState,
    ) -> Result<CanonicalDflashRound, EngineError> {
        if hard_output_limit == 0 || canonical_step_limit == 0 {
            return Err(EngineError::Generation(
                "canonical DFlash round requires output capacity".to_owned(),
            ));
        }
        tap_frontier.validate_live_draft(draft_cache)?;
        let expected_target_boundary = tap_frontier.target_boundary();
        target_cache
            .validate_absolute_boundary(expected_target_boundary)
            .map_err(EngineError::Mlx)?;

        let pending_anchor = anchor_ticket.token();
        if self.eos_token_ids.contains(&pending_anchor) {
            return Err(EngineError::Generation(
                "canonical DFlash round cannot forward a pending EOS token".to_owned(),
            ));
        }
        let anchor = i32::try_from(pending_anchor)
            .map_err(|_| EngineError::Generation("DFlash anchor overflow i32".to_owned()))?;
        let block_size = dflash.block_size;
        let block_size_us = usize::try_from(block_size)
            .map_err(|_| EngineError::Generation("block_size overflow for usize".to_owned()))?;
        let mut block_tokens = vec![dflash.mask_token_id; block_size_us];
        if let Some(slot) = block_tokens.first_mut() {
            *slot = anchor;
        }
        let block_ids = Array::from_slice(&block_tokens, &[1, block_size]);
        let noise_embedding = model
            .embed_token_ids(&block_ids)
            .map_err(EngineError::Mlx)?;
        let draft_transaction = drafter
            .stage_forward(&noise_embedding, &tap_frontier.taps, draft_cache)
            .map_err(EngineError::Mlx)?;
        let staged_position = draft_transaction.position().map_err(EngineError::Mlx)?;
        if staged_position != expected_target_boundary {
            return Err(EngineError::Generation(format!(
                "dSpark context transaction diverged: drafter={staged_position} target={expected_target_boundary}"
            )));
        }

        let round_draft_cap =
            dflash_tail_draft_cap(dflash.draft_cap, hard_output_limit, dflash.is_dspark);
        let proposal = dflash_propose_tokens(
            model,
            drafter,
            draft_transaction.hidden(),
            anchor,
            round_draft_cap,
            dflash.dspark_target_head,
        )?;
        let draft_tokens = proposal.host_tokens()?;
        let draft_inputs = draft_tokens
            .iter()
            .map(|&token| i32::try_from(token))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                EngineError::Generation("draft token overflow for sequential verify".to_owned())
            })?;

        let step_limit = hard_output_limit.min(canonical_step_limit);
        let mut target_tokens = Vec::with_capacity(step_limit);
        let mut committed_taps: Vec<Array> = Vec::new();
        let mut chain_history =
            Vec::with_capacity(history_before_anchor.len().saturating_add(step_limit + 1));
        chain_history.extend_from_slice(history_before_anchor);
        chain_history.push(pending_anchor);
        let stop_context = chain_history.clone();

        for (position, input_token) in std::iter::once(anchor).chain(draft_inputs).enumerate() {
            if target_tokens.len() >= step_limit {
                break;
            }
            let single = Array::from_slice(&[input_token], &[1, 1]);
            let (step_logits, step_taps) = model
                .forward_with_taps(&single, None, target_cache, &dflash.tap_layers)
                .map_err(EngineError::Mlx)?;
            let target =
                *crate::mtp::verify_targets(&step_logits, Some(params), Some(&chain_history))?
                    .first()
                    .ok_or_else(|| {
                        EngineError::Generation(
                            "canonical DFlash verifier produced no target".to_owned(),
                        )
                    })?;
            Self::append_taps(&mut committed_taps, &step_taps).map_err(EngineError::Mlx)?;
            target_tokens.push(target);
            chain_history.push(target);

            let textual_stop = self
                .dflash_stop_prefix_len(&stop_context, &target_tokens, stop_sequences)?
                .is_some();
            if dflash_canonical_target_is_terminal(
                position,
                target,
                &draft_tokens,
                &self.eos_token_ids,
                textual_stop,
                terminal_token,
            ) {
                break;
            }
        }

        let draft_matches = draft_tokens
            .iter()
            .zip(&target_tokens)
            .take_while(|(draft, target)| *draft == *target)
            .count();
        let verify =
            DFlashVerifyRound::committed(target_tokens, committed_taps, dflash.tap_layers.len());
        let advanced_rows = verify.validate_output_boundary()?;
        let expected_after = expected_target_boundary
            .checked_add(advanced_rows)
            .ok_or_else(|| EngineError::Generation("target boundary overflow".to_owned()))?;
        target_cache
            .validate_absolute_boundary(expected_after)
            .map_err(EngineError::Mlx)?;
        let (successors, round_taps) = verify.commit_target_state(model, target_cache)?;
        let next_frontier = DflashTapFrontier::new(
            expected_target_boundary,
            expected_after,
            round_taps,
            dflash.tap_layers.len(),
        )?;
        draft_transaction
            .commit(draft_cache)
            .map_err(EngineError::Mlx)?;
        if draft_cache.position() != expected_target_boundary {
            return Err(EngineError::Generation(format!(
                "canonical DFlash committed drafter boundary {}, expected {expected_target_boundary}",
                draft_cache.position()
            )));
        }

        Ok(CanonicalDflashRound {
            anchor_ticket,
            successors,
            tap_frontier: next_frontier,
            draft_tokens,
            draft_matches,
        })
    }

    /// Select owned paired-radix handles under a short, isolated prefix lock.
    fn select_dflash_paired_prefix(
        &self,
        partition: DflashPromptPartition<'_>,
    ) -> DflashPairedPrefixPlan {
        debug_assert!(
            !higgs_models::mlx_exec::held(),
            "paired dSpark radix selection must precede the MLX execution gate"
        );
        self.cache_metrics
            .radix_lookups
            .fetch_add(1, Ordering::Relaxed);
        self.cache_metrics
            .paired_radix_lookups
            .fetch_add(1, Ordering::Relaxed);

        // Keeping the mutex guard local to this helper makes it structurally
        // impossible for dflash_decode to retain the prefix lock while it
        // later acquires the model lock or process-wide MLX gate.
        let mut prefix_cache = lock_or_recover(&self.prefix_cache);
        let lookup = match prefix_cache.plan_memory_paired_prefix(partition.body()) {
            Ok(plan) => plan,
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "Paired dSpark radix selection failed; cold-prefilling"
                );
                None
            }
        };
        let publication_ticket = prefix_cache.paired_prepare_ticket();
        DflashPairedPrefixPlan {
            lookup,
            publication_ticket,
        }
    }

    /// `DFlash` block-diffusion speculative decode loop.
    ///
    /// Each round: drafter proposes a `block_size` block from the target's tap
    /// hidden states, the target verifies the block in a single tape-recording
    /// forward, `accept_prefix` takes the longest greedy-matching prefix, and a
    /// GDN tape replay rolls partial-accept state back bit-exactly. Headline
    /// metric for tuning is `accept_len` (mean accepted tokens per round).
    ///
    /// The gate/EMA/thermal logic is written once here; the [`DflashSink`]
    /// decides how produced tokens are delivered — buffered into a
    /// [`GenerationOutput`] ([`DflashBufferedSink`]) or streamed
    /// chunk-by-chunk ([`DflashStreamSink`]). Token production is identical
    /// across sinks, so a streamed response is byte-for-byte equal to the
    /// buffered one (asserted by `dflash_streaming_matches_nonstreaming`).
    #[allow(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        clippy::float_cmp,
        clippy::too_many_lines
    )]
    fn dflash_decode<S: DflashSink>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        enable_thinking: bool,
        thinking_budget: u32,
        compressed_prefill: Option<&SurvivalPlan>,
        mut sink: S,
    ) -> Result<S::Output, EngineError> {
        let request_t0 = std::time::Instant::now();
        let dflash = self
            .dflash
            .as_ref()
            .ok_or_else(|| EngineError::Generation("DFlash state missing".to_owned()))?;
        let resident_prompt_len = Self::prompt_len(prompt_tokens)?;
        let prompt_len = compressed_prefill.map_or(Ok(resident_prompt_len), |plan| {
            u32::try_from(plan.source_token_count).map_err(|_| {
                EngineError::Generation("PFlash source prompt length overflow u32".to_owned())
            })
        })?;
        if let Ok(mut v) = self.last_dflash_accepts.lock() {
            v.clear();
        }
        if let Ok(mut v) = self.last_dflash_draft_matches.lock() {
            v.clear();
        }
        if let Ok(mut v) = self.last_dflash_draft_counts.lock() {
            v.clear();
        }
        if let Ok(mut timing) = self.last_dflash_timing.lock() {
            *timing = None;
        }

        let lossy_compressed_prefill =
            compressed_prefill.is_some_and(|plan| !plan.is_contiguous_identity());
        let partition = (dflash.is_dspark && prefix_cache_enabled() && !lossy_compressed_prefill)
            .then(|| {
                DflashPromptPartition::new(
                    prompt_tokens,
                    self.gen_prompt_suffixes.for_request(enable_thinking),
                )
            })
            .flatten();

        // Selection returns only owned handles. The helper's local prefix guard
        // is gone before this function can acquire model/MLX state.
        let paired_plan = partition.map(|partition| self.select_dflash_paired_prefix(partition));
        // Declared before model/MLX/drafter guards so Drop runs after them on
        // every success and error path.
        let mut deferred_touch = DeferredPairedTouch::new(&self.prefix_cache);

        let mut model = lock_or_recover(&self.model);
        // `generate_inner` dispatches DFlash before `prepare_generation`, whose
        // `PreparedGeneration` normally owns this token for plain AR. Acquire
        // the same process-global MLX gate here and retain it across shared
        // prefill, draft, verify, rollback, and sink finalization. Without it,
        // the first sanctioned eval panics in debug and concurrent release
        // requests can race MLX's process-global Metal command buffer.
        let mut mlx_gate = RequestMlxExecution::acquire();
        debug_assert!(higgs_models::mlx_exec::held());
        let mut drafter = lock_or_recover(&dflash.drafter);
        let is_dspark = drafter.config.is_dspark();

        let prefill = self.dflash_prepare_prefill(
            &mut model,
            &mut drafter,
            &mlx_gate,
            prompt_tokens,
            partition,
            paired_plan,
            &mut deferred_touch,
            dflash,
            compressed_prefill,
        )?;
        let DflashPrefillOutcome {
            mut cache,
            mut draft_cache,
            logits: prefill_logits,
            taps,
            reused_prefix_len,
        } = prefill;
        if reused_prefix_len > 0 {
            let reused = u64::try_from(reused_prefix_len).unwrap_or(u64::MAX);
            self.cache_metrics
                .radix_hits
                .fetch_add(1, Ordering::Relaxed);
            self.cache_metrics
                .paired_radix_hits
                .fetch_add(1, Ordering::Relaxed);
            self.cache_metrics
                .prefill_saved_tokens
                .fetch_add(reused, Ordering::Relaxed);
            tracing::debug!(
                reused_prefix_len,
                prompt_len = prompt_tokens.len(),
                "Paired dSpark radix hit"
            );
        }
        record_request_execution(
            if reused_prefix_len > 0 {
                RequestExecutionPath::RadixHit
            } else {
                RequestExecutionPath::Cold
            },
            u64::from(prompt_len),
            u64::try_from(prompt_tokens.len().saturating_sub(reused_prefix_len))
                .unwrap_or(u64::MAX),
        );

        // Sample first token.
        let last_logits = prefill_logits.index((.., -1, ..));
        let first_token = sample(&last_logits, params).map_err(EngineError::Mlx)?;
        eval([&first_token]).map_err(EngineError::Mlx)?;

        let first_token_id: u32 = first_token.item();
        let prefill_elapsed = request_t0.elapsed();
        mlx_gate.begin_decode();
        let mut tokens: Vec<u32> = vec![first_token_id];
        let think_close_token = if enable_thinking {
            self.think_close_token
        } else {
            None
        };
        let mut thinking_tokens = u32::from(think_close_token.is_some());
        let mut seen_think_close =
            think_close_token.is_some_and(|close_id| first_token_id == close_id);

        // Deliver the first token, then terminate early if it is EOS or the
        // request asked for a single token.
        let first_completion = Self::completion_len(&tokens)?;
        let first_forced = if self.eos_token_ids.contains(&first_token_id) {
            Some("stop")
        } else if max_tokens <= 1 {
            Some("length")
        } else {
            None
        };
        let first_stop = sink.emit(
            self,
            &tokens,
            stop_sequences,
            prompt_len,
            first_completion,
            first_forced,
        )?;
        if first_forced.is_some() || first_stop {
            if let Ok(mut timing) = self.last_dflash_timing.lock() {
                *timing = Some(GenerationPhaseTiming {
                    prefill: prefill_elapsed,
                    decode: std::time::Duration::ZERO,
                    request: request_t0.elapsed(),
                    decode_tokens: 0,
                });
            }
            return sink.finish(
                self,
                &tokens,
                first_forced.unwrap_or("stop"),
                prompt_len,
                first_completion,
            );
        }

        let mut last_token = i32::try_from(first_token_id)
            .map_err(|_| EngineError::Generation("first_token_id overflow for i32".to_owned()))?;
        let mut start = i32::try_from(resident_prompt_len)
            .map_err(|_| EngineError::Generation("prompt_len overflow for i32".to_owned()))?;
        let (mut current_taps, mut dspark_frontier) = if is_dspark {
            (
                Vec::new(),
                Some(DflashTapFrontier::new(
                    draft_cache.position(),
                    start,
                    taps,
                    dflash.tap_layers.len(),
                )?),
            )
        } else {
            (taps, None)
        };
        let mut dspark_ledger = if is_dspark {
            let prompt_boundary = usize::try_from(resident_prompt_len)
                .map_err(|_| EngineError::Generation("prompt boundary overflow".to_owned()))?;
            let mut ledger = TokenLedger::new(prompt_boundary);
            ledger
                .emit_pending(first_token_id)
                .map_err(session_ledger_error)?;
            Some(ledger)
        } else {
            None
        };
        // Adaptive (entropy-gated) block size. Acceptance length is the entropy
        // proxy: predictable/low-entropy regions accept long blocks (big win,
        // byte-exact), uncertain/high-entropy regions reject them. So grow the
        // block toward `block_max` when a block is fully accepted and shrink
        // toward `block_min` (≈ plain decode) when drafts are rejected, which
        // avoids paying for wide target blocks that cannot amortize their
        // work. Disable with HIGGS_DFLASH_ADAPTIVE=0; floor via
        // HIGGS_DFLASH_MIN_BLOCK.
        let block_max = dflash.block_size;
        let raw_block_min = std::env::var("HIGGS_DFLASH_MIN_BLOCK").ok();
        let block_min = resolve_dflash_min_block_override(raw_block_min.as_deref())
            .map_or(2, |v| v.min(block_max));
        // dSpark's bidirectional trunk and log-SNR schedule are trained for a
        // fixed block. Its output/verify work may be capped independently, but
        // resizing the trunk changes the trained distribution and shape-fails
        // the fixed conditioning tensor.
        // Batched dSpark currently has a greedy, no-thinking proof boundary.
        // Sampling would consume RNG for discarded verifier rows, penalties
        // would need a transactional history, and forced thinking tokens would
        // replace a target after its successor had already advanced the cache.
        // Fail closed to the commit-only S=1 oracle for those requests even if
        // block mode was explicitly selected for profiling.
        let request_verify_mode =
            dflash
                .verify_mode
                .for_request(is_dspark, params, think_close_token.is_some());
        let canonical_verify = request_verify_mode == DFlashVerifyMode::CanonicalS1;
        if is_dspark && dflash.verify_mode == DFlashVerifyMode::BatchedTape && canonical_verify {
            tracing::info!(
                sampled = params.temperature != 0.0,
                penalized = params.has_penalties(),
                thinking = think_close_token.is_some(),
                "dSpark block verifier is outside its exact policy boundary; using canonical S=1"
            );
        }
        let adaptive =
            !is_dspark && std::env::var("HIGGS_DFLASH_ADAPTIVE").map_or(true, |v| v != "0");
        let mut block_size = block_max;
        // Smoothed utilization: a single hard token inside otherwise-predictable
        // text (code dip ~0.38 ≈ prose plateau ~0.36) shouldn't collapse the
        // block — only a *persistently* low utilization should. EMA separates
        // "occasional dip" from "sustained high entropy".
        let mut ema_util = 1.0_f64;
        let mask_id = dflash.mask_token_id;
        let t_start = std::time::Instant::now();
        // Acceptance-length aggregation: mean accepted tokens per round is the
        // headline metric for DFlash tuning (see P5).
        let mut total_accepted: u64 = 0;
        let mut rounds: u64 = 0;

        // Realized-speedup gate (auto-calibrated, no per-model knob). Measure
        // T_ar (wall per AR token) live; each spec round compute the realized
        // speedup ratio = n_accepted * T_ar / step_wall. If the EMA of that
        // ratio falls below 1.0, spec is actually slower than plain AR for this
        // text (MoE's fast AR raises the bar; a fixed entropy threshold can't
        // see that), so floor to AR and re-probe periodically. Start in AR for
        // one step to calibrate T_ar, then enter spec. Disable:
        // HIGGS_DFLASH_GATE=0.
        // Thinking-budget token replacement is incompatible with the speed
        // gate's pending-token convention; no-thinking dSpark can use the same
        // realized-speed floor as Modal DFlash now that every AR-floor tap is
        // accumulated into a contiguous drafter-context backlog below.
        let gate = think_close_token.is_none()
            && std::env::var("HIGGS_DFLASH_GATE").map_or(true, |v| v != "0");
        let mut t_ar_ema: Option<f64> = None;
        let mut ratio_ema = 2.0_f64;
        let mut in_ar = true;
        let mut ar_run: u32 = 0;
        // Re-probe spec sparsely with exponential backoff. In a sustained
        // high-entropy region every probe is a wasted slow spec round (~4
        // decode-units for ~1-2 tokens), so a fixed cadence taxed the floor by
        // ~probe_cost/cadence (≈11% at 32 — the measured 0.89× prose gap; the
        // per-step taps were measured free, ~0% — they are lazy clones).
        // Each losing probe doubles the interval (amortizing the cost toward 0 on
        // sustained prose); a winning probe resets to base so a regime shift back
        // to spec-friendly text is caught within `AR_PROBE_BASE` tokens.
        const AR_PROBE_BASE: u32 = 32;
        // ponytail: cap the backoff at 512 — residual probe tax <1% (≈0.99×),
        // and recovery never lags a regime change by more than ~512 tokens.
        const AR_PROBE_MAX: u32 = 512;
        let mut probe_every = AR_PROBE_BASE;

        // The first decode after prefill is kernel-cold on Metal (~8× steady
        // state: measured t_ar=187ms vs ~23ms warm). Seeding the gate's AR
        // reference from it froze t_ar high, so the realized-speedup ratio was
        // always >1 and the gate NEVER floored — a dead no-op. Fix: spend a short
        // warm-up window in AR, discard the cold sample, seed t_ar from the warm
        // steps, then hand off to spec. These are real greedy tokens, not waste.
        // ponytail: no periodic re-calibration — t_ar only updates on floored
        // steps, so during a spec-winning streak it holds its last warm value
        // (can't drift high to mask a loss); a real degradation re-floors and
        // refreshes it. Add periodic recal only if AR-baseline thermal drift
        // during long spec streaks ever proves to matter.
        const T_AR_CALIB: u32 = 3;
        let mut calibrated = false;

        // Spec-side cold-start grace (symmetric to T_AR_CALIB). The first spec
        // rounds after every (re-)entry are cold on two axes the warm t_ar is
        // not: the verify/drafter/lm_head Metal kernels are kernel-cold
        // (step_wall ~2x inflated until they JIT-warm) and the drafter KV cache
        // is empty (accept length climbs from ~3 to its steady ~6 as it fills).
        // Judging those rounds floored winning workloads (9B code: 1.53x->0.83x)
        // and then death-spiralled (floored -> spec re-cools -> re-probe also
        // looks bad). So don't update ratio_ema or floor until the burst warms.
        const SPEC_WARMUP: u32 = 3;
        let mut spec_warmup_left: u32 = 0;

        // Periodic t_ar re-calibration. t_ar is only measured during AR steps, so
        // a long spec-winning streak never refreshes it — and t_ar drifts with
        // thermal (measured 25ms cool vs 101ms throttled on the same model). A
        // stale t_ar skews `ratio = n_acc*t_ar/step_wall` and the gate can miss a
        // regime where spec started losing. So every RECAL_EVERY judged winning
        // rounds, force ONE AR step to refresh t_ar at the current thermal state.
        // ~1 AR token per ~240 generated (<0.5% overhead); unlike a probe it does
        // not re-arm the warm-up grace or reset ratio_ema (1 AR step barely cools
        // the drafter, and we want to keep the winning EMA).
        const T_AR_RECAL_EVERY: u32 = 48;
        let mut spec_since_recal: u32 = 0;
        let mut recal = false;

        // MTP floor. When the target ships a native MTP head (Qwen3.6-A3B) and
        // decoding is greedy, floored rounds run MTP speculative cycles instead
        // of plain AR steps. Plain AR is the wrong floor on such models: MTP
        // decodes ~1.5x faster than AR on Qwen3.6-35B-A3B (measured 48 vs 34
        // tok/s), so gating DFlash against AR keeps DFlash active in regions
        // where MTP would win (measured: DFlash 39 tok/s on thinking prose).
        // With the MTP floor, t_ar_ema measures the MTP per-token rate, so the
        // gate floors DFlash to MTP unless DFlash genuinely beats it. The head
        // hidden/cache are re-seeded at each floor entry — the backbone
        // advances during spec rounds, so a prior window's state is stale.
        // The current MTP floor cycle is greedy-only and has no penalty-history
        // input. Do not let a performance floor change request semantics: hot
        // sampling and penalized greedy requests use the ordinary AR floor.
        // dSpark's exact proof boundary is the ordinary S=1 target transition.
        // A native MTP sidecar has its own S>1 verify/rollback schedule and
        // cannot be introduced as a performance floor until it satisfies the
        // same transaction gates.
        let mtp_floor = gate
            && !is_dspark
            && model.has_mtp()
            && params.temperature == 0.0
            && !params.has_penalties();
        let mut mtp_floor_hidden: Option<Array> = None;
        let mut mtp_floor_cache: Option<higgs_models::MtpCache> = None;
        let mut spec_entered_once = false;
        // MTP-cycle convention: `last_token` is sampled but NOT yet emitted
        // (the next cycle emits it as its confirmed token). The dflash AR/spec
        // convention is the opposite (`last_token` already emitted, pending a
        // forward). This flag tracks which convention `last_token` is in;
        // leaving the cycle chain flushes the pending token exactly once.
        // Getting this wrong duplicates a token at floor entry and drops one
        // at floor exit (measured: "1,, 2" / "4 55" on deterministic output).
        let mut mtp_pending = false;

        loop {
            let round_t0 = std::time::Instant::now();
            if gate && in_ar {
                // AR floor: plain S=1 decode (byte-exact). Measures T_ar live.
                //
                // Taps are only consumed by the drafter when we re-enter spec next
                // round, i.e. on the step that hands control back ("leaving"): the
                // end of the initial calibration window, or a probe cooldown. Use
                // the optimized tap-less `forward` for every other floored step.
                // The two paths share `forward_raw_hidden` (identical layer loop,
                // mask, and KV/GDN cache mutation) and the same `project_logits`,
                // so logits + cache are byte-identical; the only thing dropped is a
                // tap clone the next floored step would overwrite unused.
                let calibrating = !calibrated;
                // recal: a short window to refresh a stale t_ar mid-streak. With
                // the MTP floor it must span entry+cycle+leaving (3 steps) so it
                // actually measures an MTP cycle — a 1-step window is
                // leaving-only plain AR, which would recalibrate the floor to
                // the AR rate and let a losing spec streak keep running.
                let window = if recal {
                    if mtp_floor { 3 } else { 1 }
                } else if calibrating {
                    // MTP-floor calibration needs 2 extra steps: the entry step
                    // seeds the hidden (no cycle yet) and the first cycle is
                    // kernel-cold on the batched verify path — neither is a
                    // valid floor sample.
                    if mtp_floor {
                        T_AR_CALIB + 2
                    } else {
                        T_AR_CALIB
                    }
                } else {
                    probe_every
                };
                let leaving = ar_run + 1 >= window;
                let need_taps = leaving;
                // Tokens emitted by this floored step (MTP cycles emit several);
                // t_ar_ema below is per-token, so it stays comparable across
                // plain-AR and MTP-floor steps.
                let mut floor_tokens: u32 = 1;
                let mut was_mtp_cycle = false;
                if let (false, Some(hidden)) = (need_taps, mtp_floor_hidden.take()) {
                    was_mtp_cycle = true;
                    // MTP-floor cycle: draft with the native head, batch-verify,
                    // rollback rejected drafts. Head KV was (re)built at this
                    // floor entry; `hidden` is the backbone hidden of the token
                    // preceding `last_token` from the previous entry step/cycle.
                    let mtp_cache = match mtp_floor_cache.as_mut() {
                        Some(c) => c,
                        None => {
                            mtp_floor_cache.insert(model.make_mtp_cache().ok_or_else(|| {
                                EngineError::Generation("MTP cache creation failed".to_owned())
                            })?)
                        }
                    };
                    let confirmed = u32::try_from(last_token).map_err(|_| {
                        EngineError::Generation("confirmed token overflow u32".to_owned())
                    })?;
                    // Tapped cycle: collect the emitted positions' tap hiddens
                    // and append them to the drafter's backlog, keeping its
                    // context cache contiguous across the floored stretch. A
                    // context hole blinds the drafter at the next probe (it
                    // cannot continue "…, 87, 88," without the recent tokens)
                    // — measured accept collapse ~6 → ~1.2 on deterministic
                    // text, which made every probe a false negative.
                    let (result, cycle_taps) = crate::mtp::mtp_cycle_tapped(
                        &mut model,
                        &mut cache,
                        mtp_cache,
                        &hidden,
                        confirmed,
                        self.tuning.mtp_draft_n_max(),
                        &dflash.tap_layers,
                    )?;
                    Self::append_taps(&mut current_taps, &cycle_taps).map_err(EngineError::Mlx)?;
                    // `result.tokens` begins with the (previously unemitted)
                    // pending confirmed token — the cycle emits it.
                    floor_tokens = 0;
                    for &tok in &result.tokens {
                        tokens.push(tok);
                        floor_tokens += 1;
                        if self.eos_token_ids.contains(&tok) {
                            break;
                        }
                    }
                    // The backbone cache advanced by the full accepted batch
                    // regardless of EOS truncation above.
                    start += i32::try_from(result.tokens.len())
                        .map_err(|_| EngineError::Generation("cycle len overflow".to_owned()))?;
                    last_token = i32::try_from(result.next_token_id).map_err(|_| {
                        EngineError::Generation("mtp next token overflow i32".to_owned())
                    })?;
                    mtp_pending = true;
                    mtp_floor_hidden = Some(result.hidden);
                    if std::env::var("HIGGS_DFLASH_TRACE").is_ok() {
                        tracing::info!(
                            drafted = result.drafted,
                            accepted = result.accepted_drafts,
                            emitted = floor_tokens,
                            dt_ms = format!("{:.1}", round_t0.elapsed().as_secs_f64() * 1e3),
                            "MTP-floor cycle"
                        );
                    }
                } else {
                    // Leaving the cycle chain: flush the pending confirmed token
                    // (cycles sample it but never emit it — see `mtp_pending`).
                    // It is emitted BEFORE this step forwards it, keeping text
                    // order; if it is EOS, skip the forward and let the loop
                    // bottom finish (a forward would sample a post-EOS token).
                    let mut pending_was_eos = false;
                    if mtp_pending {
                        let pend = u32::try_from(last_token).map_err(|_| {
                            EngineError::Generation("pending token overflow u32".to_owned())
                        })?;
                        tokens.push(pend);
                        mtp_pending = false;
                        pending_was_eos = self.eos_token_ids.contains(&pend);
                    }
                    if pending_was_eos {
                        floor_tokens = 1;
                    } else {
                        let dspark_forward = dspark_ledger
                            .as_mut()
                            .map(|ledger| {
                                ledger
                                    .begin_cache_only_forward()
                                    .map_err(session_ledger_error)
                            })
                            .transpose()?;
                        let single = Array::from_slice(&[last_token], &[1, 1]);
                        let ar_logits = if need_taps && mtp_floor {
                            // MTP-floor leaving step: APPEND this position's taps to
                            // the drafter backlog (the drafter has not consumed the
                            // floored stretch yet), unlike the plain-AR leaving step
                            // which replaces already-consumed taps.
                            let (logits, ar_taps) = model
                                .forward_with_taps(&single, None, &mut cache, &dflash.tap_layers)
                                .map_err(EngineError::Mlx)?;
                            Self::append_taps(&mut current_taps, &ar_taps)
                                .map_err(EngineError::Mlx)?;
                            logits
                        } else if need_taps || is_dspark {
                            let (logits, ar_taps) = model
                                .forward_with_taps(&single, None, &mut cache, &dflash.tap_layers)
                                .map_err(EngineError::Mlx)?;
                            if is_dspark {
                                // dSpark's cross-attention cache must see every
                                // target position skipped while speculation is
                                // floored. These lazy tap clones are appended to
                                // the pending verify taps and consumed together
                                // on the next probe, so cache length and `start`
                                // remain contiguous across AR↔spec transitions.
                                let next_boundary = start.checked_add(1).ok_or_else(|| {
                                    EngineError::Generation(
                                        "dSpark AR target boundary overflow".to_owned(),
                                    )
                                })?;
                                let frontier = dspark_frontier.take().ok_or_else(|| {
                                    EngineError::Generation(
                                        "dSpark AR floor lost its tap frontier".to_owned(),
                                    )
                                })?;
                                dspark_frontier = Some(frontier.append(next_boundary, ar_taps)?);
                            } else {
                                // Append, never replace: the backlog may still
                                // hold un-consumed taps (the chunked-prefill
                                // tail plus every floored AR step below). A
                                // replace here pinned the drafter cache at the
                                // last chunk boundary and every sampled request
                                // with a >1-chunk prompt died at its first spec
                                // probe with "DFlash context transaction
                                // diverged: drafter=<chunk+1>".
                                Self::append_taps(&mut current_taps, &ar_taps)
                                    .map_err(EngineError::Mlx)?;
                            }
                            logits
                        } else if mtp_floor {
                            // MTP-floor entry step: a plain AR step that also keeps
                            // the backbone hidden (so the next floored step can run
                            // an MTP cycle — mirrors `mtp_generate`'s bootstrap) and
                            // this position's taps for the drafter backlog.
                            let (hidden, logits, step_taps) = model
                                .forward_with_hidden_taps(
                                    &single,
                                    None,
                                    &mut cache,
                                    &dflash.tap_layers,
                                )
                                .map_err(EngineError::Mlx)?;
                            mtp_floor_hidden = Some(hidden.index((.., -1.., ..)));
                            Self::append_taps(&mut current_taps, &step_taps)
                                .map_err(EngineError::Mlx)?;
                            logits
                        } else {
                            // Plain-AR floor step: collect this position's tap
                            // like the MTP floor does. A context hole blinds
                            // the drafter at the next probe and breaks the
                            // `drafter position + backlog == start` transaction
                            // invariant. The cost is one lazy tap clone per
                            // floored step.
                            let (logits, ar_taps) = model
                                .forward_with_taps(&single, None, &mut cache, &dflash.tap_layers)
                                .map_err(EngineError::Mlx)?;
                            Self::append_taps(&mut current_taps, &ar_taps)
                                .map_err(EngineError::Mlx)?;
                            logits
                        };
                        if let Some(ticket) = dspark_forward {
                            dspark_ledger
                                .as_mut()
                                .ok_or_else(|| {
                                    EngineError::Generation(
                                        "dSpark AR floor lost its token ledger".to_owned(),
                                    )
                                })?
                                .complete_cache_only_forward(ticket)
                                .map_err(session_ledger_error)?;
                        }
                        let ar_row =
                            apply_penalties(&ar_logits.index((.., -1, ..)), &tokens, params)
                                .map_err(EngineError::Mlx)?;
                        let ar_next = sample(&ar_row, params).map_err(EngineError::Mlx)?;
                        eval([&ar_next]).map_err(EngineError::Mlx)?;
                        let ar_id: u32 = ar_next.item();
                        if mtp_floor && !need_taps {
                            // MTP-floor entry step: the sampled token becomes the
                            // pending confirmed for the next cycle — NOT emitted
                            // here (the cycle emits it; pushing it here duplicates
                            // it in the output).
                            last_token = i32::try_from(ar_id).map_err(|_| {
                                EngineError::Generation("ar token overflow".to_owned())
                            })?;
                            mtp_pending = true;
                            floor_tokens = 0;
                        } else {
                            tokens.push(ar_id);
                            if let Some(ledger) = dspark_ledger.as_mut() {
                                ledger.emit_pending(ar_id).map_err(session_ledger_error)?;
                            }
                            last_token = i32::try_from(ar_id).map_err(|_| {
                                EngineError::Generation("ar token overflow".to_owned())
                            })?;
                        }
                        start += 1;
                    }
                }
                let dt = round_t0.elapsed().as_secs_f64();
                // Floor-rate sample validity. Plain floor: skip only the
                // kernel-cold first decode of the initial calibration window.
                // MTP floor: the floor rate is the MTP-cycle rate, so sample
                // ONLY cycles (entry/leaving are 1-token AR steps ~1.5x slower
                // — blending them in overestimates the floor and lets a losing
                // spec streak survive the gate), and skip the first-ever cycle
                // (kernel-cold batched verify, measured ~2x steady state).
                let update_ema = if mtp_floor {
                    was_mtp_cycle && !(calibrating && ar_run <= 1)
                } else {
                    !(calibrating && ar_run == 0)
                };
                if update_ema {
                    let dt_tok = dt / f64::from(floor_tokens.max(1));
                    t_ar_ema = Some(t_ar_ema.map_or(dt_tok, |e| 0.7f64.mul_add(e, 0.3 * dt_tok)));
                }
                ar_run += 1;
                // Hand back to spec once the warm calibration window completes, or
                // after a probe cooldown re-tests whether spec is worthwhile again.
                //
                // Exception — start floored on MTP-floor targets: the floor is
                // the strong default there (~1.5x AR on Qwen3.6-A3B), so spec
                // must prove itself at the first probe instead of getting the
                // benefit of the doubt. This drops the front-loaded spec grace +
                // losing probes on floor-winning workloads (measured ~20% of a
                // short code run); a spec-winning workload engages at the first
                // probe, ~probe_every floored steps in. The head cache/hidden
                // stay valid across this handoff: the whole calibration window
                // ran through the floor, so backbone and MTP head are aligned.
                let start_floored = mtp_floor && calibrating;
                if leaving && start_floored {
                    ar_run = 0;
                    calibrated = true;
                } else if leaving {
                    in_ar = false;
                    ar_run = 0;
                    calibrated = true;
                    // The spec rounds advance the backbone without the MTP head,
                    // so the head KV is stale for the next floor window; the
                    // hidden was already drained by the leaving step's take().
                    mtp_floor_cache = None;
                    if recal {
                        // Just refreshed t_ar mid-streak: resume spec with the
                        // winning EMA intact and no warm-up (the drafter barely
                        // cooled over one AR step). need_taps was true, so
                        // current_taps is fresh for the next draft.
                        recal = false;
                    } else {
                        // Grant the fresh spec burst its cold-start grace and
                        // re-seed the EMA to the optimistic prior. Re-seeding (not
                        // blending) is load-bearing: otherwise a re-probe inherits
                        // the stale sub-1.0 ratio_ema and re-floors in one warm
                        // round, undoing the grace. Mirrors the t_ar_ema map_or seed.
                        //
                        // With the MTP floor the cost asymmetry flips: flooring a
                        // winning workload briefly costs little (the floor is MTP,
                        // ~1.5x AR), while each unjudged warm-up round on a losing
                        // workload costs a full spec round (~150-200ms for ~2
                        // tokens) per probe. So re-probes get a 1-round grace; the
                        // full grace applies only to the first spec entry (and
                        // always on plain-AR floors, where mis-flooring is costly).
                        spec_warmup_left = if mtp_floor && spec_entered_once {
                            1
                        } else {
                            SPEC_WARMUP
                        };
                        spec_entered_once = true;
                        ratio_ema = 2.0;
                    }
                }
            } else {
                let completion_len = Self::completion_len(&tokens)?;
                let remaining = usize::try_from(max_tokens.saturating_sub(completion_len))
                    .map_err(|_| EngineError::Generation("remaining tokens overflow".to_owned()))?;
                let exact_sequential = canonical_verify || (is_dspark && remaining == 1);
                let n_accepted = if exact_sequential {
                    let sequential_limit = think_close_token.map_or(remaining, |_| {
                        if seen_think_close {
                            remaining
                        } else {
                            let until_forced =
                                thinking_budget.saturating_sub(thinking_tokens).max(1);
                            remaining.min(usize::try_from(until_forced).unwrap_or(usize::MAX))
                        }
                    });
                    let ledger = dspark_ledger.as_mut().ok_or_else(|| {
                        EngineError::Generation(
                            "canonical dSpark decode lost its token ledger".to_owned(),
                        )
                    })?;
                    if ledger.emitted_tokens() != tokens.as_slice() {
                        return Err(EngineError::Generation(
                            "canonical dSpark ledger/output sequence diverged before round"
                                .to_owned(),
                        ));
                    }
                    let mut committed_frontier = None;
                    let committed = drive_canonical_dspark_round(
                        ledger,
                        |anchor_ticket, history_before_anchor| {
                            let frontier = dspark_frontier.take().ok_or_else(|| {
                                EngineError::Generation(
                                    "canonical dSpark decode lost its tap frontier".to_owned(),
                                )
                            })?;
                            let mut round = self.canonical_dflash_round(
                                &mut model,
                                &mut cache,
                                &mut drafter,
                                &mut draft_cache,
                                frontier,
                                anchor_ticket,
                                history_before_anchor,
                                remaining,
                                sequential_limit,
                                params,
                                stop_sequences,
                                think_close_token,
                                dflash,
                            )?;

                            if let Some(close_id) = think_close_token
                                && !seen_think_close
                            {
                                let mut force_pending_at = None;
                                for (index, &token) in round.successors.iter().enumerate() {
                                    if token == close_id {
                                        seen_think_close = true;
                                        break;
                                    }
                                    thinking_tokens = thinking_tokens.saturating_add(1);
                                    if thinking_tokens >= thinking_budget {
                                        seen_think_close = true;
                                        force_pending_at = Some(index);
                                        tracing::info!(
                                            budget = thinking_budget,
                                            "Thinking budget reached, forcing </think>"
                                        );
                                        break;
                                    }
                                }
                                if let Some(index) = force_pending_at {
                                    if index + 1 != round.successors.len() {
                                        return Err(EngineError::Generation(format!(
                                            "thinking policy selected canonical successor {index}, but {} successors were committed",
                                            round.successors.len()
                                        )));
                                    }
                                    round.replace_pending_successor(close_id)?;
                                }
                            }

                            let (frontier, commit) = round.into_lease_parts()?;
                            committed_frontier = Some(frontier);
                            Ok(commit)
                        },
                    )?;
                    tokens.extend_from_slice(&committed.successors);
                    if ledger.emitted_tokens() != tokens.as_slice() {
                        return Err(EngineError::Generation(
                            "canonical dSpark ledger/output sequence diverged after round commit"
                                .to_owned(),
                        ));
                    }
                    let committed_frontier = committed_frontier.ok_or_else(|| {
                        EngineError::Generation(
                            "canonical dSpark round completed without its replacement frontier"
                                .to_owned(),
                        )
                    })?;
                    let accepted_count = committed.successors.len();
                    let accepted_rows = i32::try_from(accepted_count).map_err(|_| {
                        EngineError::Generation(
                            "canonical dSpark accepted count overflow".to_owned(),
                        )
                    })?;
                    if let Ok(mut values) = self.last_dflash_accepts.lock() {
                        values.push(u32::try_from(accepted_count).unwrap_or(0));
                    }
                    if let Ok(mut values) = self.last_dflash_draft_matches.lock() {
                        values.push(u32::try_from(committed.draft_matches).unwrap_or(0));
                    }
                    if let Ok(mut values) = self.last_dflash_draft_counts.lock() {
                        values.push(u32::try_from(committed.draft_tokens.len()).unwrap_or(0));
                    }
                    rounds += 1;
                    total_accepted += accepted_count as u64;
                    if std::env::var("HIGGS_DFLASH_TRACE").is_ok()
                        && (tokens.len() <= 32 || std::env::var("HIGGS_DFLASH_TRACE_ALL").is_ok())
                    {
                        tracing::info!(
                            drafts = ?committed.draft_tokens,
                            verify_argmax = ?committed.successors,
                            n_accepted = accepted_rows,
                            accepted = ?committed.successors,
                            "canonical DFlash iter trace"
                        );
                    }
                    last_token = i32::try_from(*committed.successors.last().ok_or_else(|| {
                        EngineError::Generation(
                            "canonical dSpark round returned no successor".to_owned(),
                        )
                    })?)
                    .map_err(|_| {
                        EngineError::Generation("accepted token overflow i32".to_owned())
                    })?;
                    start = committed_frontier.target_boundary();
                    dspark_frontier = Some(committed_frontier);
                    accepted_rows
                } else {
                    // Experimental S>1 throughput path. It remains isolated
                    // behind the explicit block verifier policy; the default
                    // dSpark path above is the shared S=1 transaction.
                    // The noise block is FIXED at the drafter's trained block
                    // size — validate_noise rejects any other shape (observed
                    // 500: "drafter noise must be [1, 16, ...], got [1, 8, ...]"
                    // after the adaptive gate shrank the block). Adaptivity is
                    // applied to the PROPOSAL cap below instead, which is where
                    // the target-verify savings actually come from.
                    let block_size_us = usize::try_from(dflash.block_size).map_err(|_| {
                        EngineError::Generation("block_size overflow for usize".to_owned())
                    })?;
                    let mut block_tokens = vec![mask_id; block_size_us];
                    if let Some(slot) = block_tokens.get_mut(0) {
                        *slot = last_token;
                    }
                    let block_ids = Array::from_slice(&block_tokens, &[1, dflash.block_size]);
                    let noise_embedding = model
                        .embed_token_ids(&block_ids)
                        .map_err(EngineError::Mlx)?;
                    let dspark_phase_trace =
                        std::env::var("HIGGS_DSPARK_PHASE_TRACE").is_ok_and(|v| v == "1");
                    let mut dspark_phase_ckpt = if dspark_phase_trace {
                        higgs_models::mlx_exec::eval([&noise_embedding])
                            .map_err(EngineError::Mlx)?;
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    let draft_transaction = if let Some(frontier) = dspark_frontier.as_ref() {
                        frontier.validate_live_draft(&draft_cache)?;
                        drafter.stage_forward(&noise_embedding, &frontier.taps, &draft_cache)
                    } else {
                        drafter.stage_forward(&noise_embedding, &current_taps, &draft_cache)
                    }
                    .map_err(EngineError::Mlx)?;
                    let mut dspark_stage_ms = 0.0;
                    let mut dspark_propose_ms = 0.0;
                    let mut dspark_verify_ms = 0.0;
                    let mut dspark_resolve_ms = 0.0;
                    let mut dspark_commit_ms = 0.0;
                    let mut dspark_target_commit_ms = 0.0;
                    if let Some(ckpt) = dspark_phase_ckpt.as_mut() {
                        higgs_models::mlx_exec::eval([draft_transaction.hidden()])
                            .map_err(EngineError::Mlx)?;
                        let now = std::time::Instant::now();
                        dspark_stage_ms = now.duration_since(*ckpt).as_secs_f64() * 1000.0;
                        *ckpt = now;
                    }
                    let staged_position = draft_transaction.position().map_err(EngineError::Mlx)?;
                    if staged_position != start {
                        return Err(EngineError::Generation(format!(
                            "DFlash context transaction diverged: drafter={staged_position} target={start}"
                        )));
                    }
                    let round_draft_cap =
                        dflash_tail_draft_cap(dflash.draft_cap, remaining, is_dspark)
                            .min(block_size.max(1));
                    let proposal = dflash_propose_tokens(
                        &model,
                        &drafter,
                        draft_transaction.hidden(),
                        last_token,
                        round_draft_cap,
                        dflash.dspark_target_head,
                    )?;
                    if let Some(ckpt) = dspark_phase_ckpt.as_mut() {
                        proposal.host_tokens()?;
                        let now = std::time::Instant::now();
                        dspark_propose_ms = now.duration_since(*ckpt).as_secs_f64() * 1000.0;
                        *ckpt = now;
                    }
                    let dspark_anchor_ticket = dspark_ledger
                        .as_mut()
                        .map(|ledger| {
                            ledger
                                .begin_speculative_round()
                                .map_err(session_ledger_error)
                        })
                        .transpose()?;
                    // Verify [anchor, draft_0, ...] in one target forward and
                    // use the GDN tape to select the committed prefix.
                    let verify_input = dflash_verify_input(last_token, &proposal)?;
                    let verify_len = *verify_input.shape().get(1).ok_or_else(|| {
                        EngineError::Generation("verify input missing T axis".to_owned())
                    })?;
                    // A verifier transaction must advance every model layer.
                    // The former early-exit experiment could not distinguish a
                    // skipped attention layer from an advanced layer with no
                    // GDN tape, so partial commit could trim retained history.
                    let early_exit = None;
                    let dspark_native_verify = is_dspark
                        && std::env::var("HIGGS_DSPARK_NATIVE_VERIFY").is_ok_and(|v| v == "1");
                    let row_schedule = if is_dspark && !dspark_native_verify {
                        higgs_models::qwen3_next::DFlashRowSchedule::CanonicalS1
                    } else {
                        higgs_models::qwen3_next::DFlashRowSchedule::NativeBatch
                    };
                    let (verify_logits, verify_taps, layer_tapes) = model
                        .forward_with_taps_tape_scheduled(
                            &verify_input,
                            None,
                            &mut cache,
                            &dflash.tap_layers,
                            early_exit,
                            row_schedule,
                        )
                        .map_err(EngineError::Mlx)?;
                    if let Some(ckpt) = dspark_phase_ckpt.as_mut() {
                        higgs_models::mlx_exec::eval([&verify_logits]).map_err(EngineError::Mlx)?;
                        let now = std::time::Instant::now();
                        dspark_verify_ms = now.duration_since(*ckpt).as_secs_f64() * 1000.0;
                        *ckpt = now;
                    }
                    // Keep draft tokens device-resident until the target verify
                    // graph reaches its single logits barrier. Pulling them
                    // earlier serializes proposal and verification and can add
                    // a full GPU/host synchronization to every round.
                    let (verify_flat, draft_u32) = dflash_resolve_target_then_draft(
                        || {
                            if verify_logits.ndim() == 2 && verify_logits.dtype() == Dtype::Uint32 {
                                higgs_models::mlx_exec::eval([&verify_logits])
                                    .map_err(EngineError::Mlx)?;
                                Ok(verify_logits.as_slice::<u32>().to_vec())
                            } else {
                                crate::mtp::verify_targets(
                                    &verify_logits,
                                    Some(params),
                                    Some(&tokens),
                                )
                            }
                        },
                        || proposal.host_tokens(),
                    )?;
                    if let Some(ckpt) = dspark_phase_ckpt.as_mut() {
                        let now = std::time::Instant::now();
                        dspark_resolve_ms = now.duration_since(*ckpt).as_secs_f64() * 1000.0;
                        *ckpt = now;
                    }
                    let mut accepted = accept_prefix(&draft_u32, &verify_flat);
                    let draft_matches = accepted.len().saturating_sub(1);
                    // The cache convention retains one verify-input token
                    // per emitted token, so the same truncation drives tape
                    // rollback below.
                    accepted.truncate(remaining);
                    if let Some(eos_at) = accepted
                        .iter()
                        .position(|token| self.eos_token_ids.contains(token))
                    {
                        accepted.truncate(eos_at + 1);
                    }
                    if let Some(stop_len) =
                        self.dflash_stop_prefix_len(&tokens, &accepted, stop_sequences)?
                    {
                        accepted.truncate(stop_len);
                    }
                    let (mut verify_round, draft_u32, draft_matches) = (
                        DFlashVerifyRound::TentativeTape {
                            target_rows: verify_len,
                            target_tokens: verify_flat,
                            output_tokens: accepted,
                            taps: verify_taps,
                            layer_tapes,
                            pending_replaced: false,
                            expected_taps: dflash.tap_layers.len(),
                        },
                        draft_u32,
                        draft_matches,
                    );

                    draft_transaction
                        .commit(&mut draft_cache)
                        .map_err(EngineError::Mlx)?;
                    if let Some(ckpt) = dspark_phase_ckpt.as_mut() {
                        let now = std::time::Instant::now();
                        dspark_commit_ms = now.duration_since(*ckpt).as_secs_f64() * 1000.0;
                        *ckpt = now;
                    }
                    if is_dspark && draft_cache.position() != start {
                        return Err(EngineError::Generation(format!(
                            "batched dSpark committed drafter boundary {}, expected {start}",
                            draft_cache.position()
                        )));
                    }

                    if let Some(close_id) = think_close_token {
                        let mut forced_index = None;
                        if !seen_think_close {
                            for (index, &token) in verify_round.output_tokens().iter().enumerate() {
                                if token == close_id {
                                    seen_think_close = true;
                                    break;
                                }
                                thinking_tokens = thinking_tokens.saturating_add(1);
                                if thinking_tokens >= thinking_budget {
                                    seen_think_close = true;
                                    forced_index = Some(index);
                                    tracing::info!(
                                        budget = thinking_budget,
                                        "Thinking budget reached, forcing </think>"
                                    );
                                    break;
                                }
                            }
                        }
                        if let Some(index) = forced_index {
                            // The forced close becomes the pending token. Later
                            // verifier rows were conditioned on the replaced target
                            // and must not be committed.
                            verify_round.replace_pending_output(index, close_id)?;
                        }
                    }
                    if let Ok(mut v) = self.last_dflash_accepts.lock() {
                        v.push(u32::try_from(verify_round.output_tokens().len()).unwrap_or(0));
                    }
                    if let Ok(mut v) = self.last_dflash_draft_matches.lock() {
                        v.push(u32::try_from(draft_matches).unwrap_or(0));
                    }
                    if let Ok(mut v) = self.last_dflash_draft_counts.lock() {
                        v.push(u32::try_from(draft_u32.len()).unwrap_or(0));
                    }
                    let n_accepted = verify_round.validate_output_boundary()?;
                    rounds += 1;
                    total_accepted += verify_round.output_tokens().len() as u64;

                    if std::env::var("HIGGS_DFLASH_TRACE").is_ok()
                        && (tokens.len() <= 32 || std::env::var("HIGGS_DFLASH_TRACE_ALL").is_ok())
                    {
                        tracing::info!(
                            drafts = ?draft_u32,
                            verify_argmax = ?verify_round.target_tokens(),
                            n_accepted,
                            accepted = ?verify_round.output_tokens(),
                            "DFlash iter trace"
                        );
                    }

                    // h. Partial accept — GDN-only replay from tape. The verify
                    //    advanced state for ALL positions; on partial rejection we
                    //    restore each GDN layer's snapshot, replay the SSM kernel for
                    //    the n_accepted positions, and trim KV layers by the rejected
                    //    count. Issued lazily (no eval) so it folds into the next
                    //    verify's host barrier.
                    // `verify_len`, not `block_size`: with confidence truncation the
                    // chain can be shorter than the block, and a fully-accepted
                    // truncated chain needs no rollback.
                    let (accepted, verify_taps) =
                        verify_round.commit_target_state(&model, &mut cache)?;
                    if let Some(ckpt) = dspark_phase_ckpt.as_mut() {
                        let now = std::time::Instant::now();
                        dspark_target_commit_ms = now.duration_since(*ckpt).as_secs_f64() * 1000.0;
                    }
                    let kept_taps: Vec<Array> = verify_taps
                        .into_iter()
                        .map(|tap| tap.index((.., ..n_accepted, ..)))
                        .collect();

                    // i. Update state.
                    if let Some(ticket) = dspark_anchor_ticket {
                        let expected_after = start.checked_add(n_accepted).ok_or_else(|| {
                            EngineError::Generation(
                                "batched dSpark target boundary overflow".to_owned(),
                            )
                        })?;
                        let old_frontier = dspark_frontier.take().ok_or_else(|| {
                            EngineError::Generation(
                                "batched dSpark lost its tap frontier".to_owned(),
                            )
                        })?;
                        if old_frontier.target_boundary() != start {
                            return Err(EngineError::Generation(format!(
                                "batched dSpark frontier ends at {}, target starts at {start}",
                                old_frontier.target_boundary()
                            )));
                        }
                        let next_frontier = DflashTapFrontier::new(
                            start,
                            expected_after,
                            kept_taps,
                            dflash.tap_layers.len(),
                        )?;
                        let ledger = dspark_ledger.as_mut().ok_or_else(|| {
                            EngineError::Generation(
                                "batched dSpark lost its token ledger".to_owned(),
                            )
                        })?;
                        ledger
                            .complete_speculative_round(ticket, &accepted)
                            .map_err(session_ledger_error)?;
                        tokens.extend_from_slice(&accepted);
                        if ledger.emitted_tokens() != tokens.as_slice() {
                            return Err(EngineError::Generation(
                                "batched dSpark ledger/output sequence diverged".to_owned(),
                            ));
                        }
                        dspark_frontier = Some(next_frontier);
                    } else {
                        current_taps = kept_taps;
                        tokens.extend_from_slice(&accepted);
                    }
                    last_token = i32::try_from(*accepted.last().ok_or_else(|| {
                        EngineError::Generation("accept_prefix returned empty vec".to_owned())
                    })?)
                    .map_err(|_| {
                        EngineError::Generation("accepted token overflow i32".to_owned())
                    })?;
                    start = start.checked_add(n_accepted).ok_or_else(|| {
                        EngineError::Generation("DFlash target boundary overflow".to_owned())
                    })?;
                    if dspark_phase_trace {
                        tracing::info!(
                            round = rounds,
                            accepted = n_accepted,
                            draft_cap = round_draft_cap,
                            verify_len,
                            stage_ms = format!("{dspark_stage_ms:.1}"),
                            propose_ms = format!("{dspark_propose_ms:.1}"),
                            verify_ms = format!("{dspark_verify_ms:.1}"),
                            resolve_ms = format!("{dspark_resolve_ms:.1}"),
                            draft_commit_ms = format!("{dspark_commit_ms:.1}"),
                            target_commit_ms = format!("{dspark_target_commit_ms:.1}"),
                            total_ms = format!("{:.1}", round_t0.elapsed().as_secs_f64() * 1000.0),
                            "dSpark phase timing"
                        );
                    }
                    n_accepted
                };

                // Adapt the next round's block size by block UTILIZATION
                // (n_accepted / block_size) — the entropy proxy. On low-entropy text
                // acceptance scales with the block (util stays high → grow toward
                // block_max for the biggest win); on high-entropy text acceptance
                // plateaus (util drops → shrink so the verify isn't wasted, and the
                // S>1 verify stays off near-ties). Gating on util, not raw accept,
                // keeps big blocks where they pay off. (all block_size uses above.)
                if adaptive {
                    let util = f64::from(n_accepted) / f64::from(block_size);
                    ema_util = 0.5f64.mul_add(ema_util, 0.5 * util);
                    block_size = if ema_util >= 0.75 {
                        (block_size * 2).min(block_max) // sustained high → grow
                    } else if ema_util <= 0.5 {
                        (block_size / 2).max(block_min) // sustained low → shrink
                    } else {
                        block_size
                    };
                }

                // Realized-speedup gate: floor to AR next round if spec has become
                // slower than plain AR (or to calibrate T_ar if we have no sample).
                if gate {
                    let step_wall = round_t0.elapsed().as_secs_f64().max(1e-9);
                    if spec_warmup_left > 0 {
                        // Cold spec warm-up: stay in spec, don't judge or floor,
                        // don't poison ratio_ema with the cold step_wall / low
                        // cold-cache accept. The kernels warm and the drafter
                        // cache fills over these rounds.
                        spec_warmup_left -= 1;
                    } else if let Some(t_ar) = t_ar_ema {
                        let ratio = f64::from(n_accepted) * t_ar / step_wall;
                        ratio_ema = 0.6f64.mul_add(ratio_ema, 0.4 * ratio);
                        if std::env::var("HIGGS_DFLASH_TRACE").is_ok() && rounds <= 8 {
                            tracing::info!(
                                round = rounds,
                                n_accepted,
                                t_ar_ms = format!("{:.1}", t_ar * 1e3),
                                step_wall_ms = format!("{:.1}", step_wall * 1e3),
                                ratio = format!("{ratio:.2}"),
                                ratio_ema = format!("{ratio_ema:.2}"),
                                "GATE"
                            );
                        }
                        if ratio_ema < 1.0 {
                            // Losing probe: floor and back off so the next probe
                            // amortizes over a longer AR run (sustained prose).
                            in_ar = true;
                            ar_run = 0;
                            probe_every = probe_every.saturating_mul(2).min(AR_PROBE_MAX);
                        } else {
                            // Winning: stay in spec, but reset the cadence so a
                            // later degradation is re-probed promptly, not lazily.
                            probe_every = AR_PROBE_BASE;
                            // Refresh t_ar periodically so a long winning streak
                            // can't run on a thermally-stale AR reference.
                            spec_since_recal += 1;
                            if spec_since_recal >= T_AR_RECAL_EVERY {
                                in_ar = true;
                                ar_run = 0;
                                recal = true;
                                spec_since_recal = 0;
                            }
                        }
                    } else {
                        // No T_ar sample yet (initial calibration) — floor at base
                        // cadence; this isn't a losing probe, so don't back off.
                        in_ar = true;
                        ar_run = 0;
                        probe_every = AR_PROBE_BASE;
                    }
                }
            } // end spec-round branch

            // j. Deliver this round's tokens and check termination via the sink.
            let completion_len = Self::completion_len(&tokens)?;
            let eos = tokens.iter().any(|t| self.eos_token_ids.contains(t));
            let forced = if eos {
                Some("stop")
            } else if completion_len >= max_tokens {
                Some("length")
            } else {
                None
            };
            let stop_hit = sink.emit(
                self,
                &tokens,
                stop_sequences,
                prompt_len,
                completion_len,
                forced,
            )?;
            if forced.is_some() || stop_hit {
                let accept_len = if rounds > 0 {
                    total_accepted as f64 / rounds as f64
                } else {
                    0.0
                };
                let decode_elapsed = t_start.elapsed();
                let request_elapsed = request_t0.elapsed();
                let secs = decode_elapsed.as_secs_f64();
                let tok_per_sec = if secs > 0.0 {
                    total_accepted as f64 / secs
                } else {
                    0.0
                };
                // `stop_hit` without a forced reason means a stop sequence fired.
                let finish_reason = forced.unwrap_or("stop");
                let decode_tokens = u32::try_from(total_accepted).unwrap_or(u32::MAX);
                if let Ok(mut timing) = self.last_dflash_timing.lock() {
                    *timing = Some(GenerationPhaseTiming {
                        prefill: prefill_elapsed,
                        decode: decode_elapsed,
                        request: request_elapsed,
                        decode_tokens,
                    });
                }
                tracing::info!(
                    tokens = tokens.len(),
                    accept_len = format!("{accept_len:.2}"),
                    spec_rounds = rounds,
                    probe_every = probe_every,
                    decode_tokens = total_accepted,
                    tok_per_sec = format!("{tok_per_sec:.1}"),
                    prefill_ms = format!("{:.1}", prefill_elapsed.as_secs_f64() * 1e3),
                    decode_ms = format!("{:.1}", secs * 1e3),
                    request_ms = format!("{:.1}", request_elapsed.as_secs_f64() * 1e3),
                    finish_reason,
                    "DFlash generation complete"
                );
                return sink.finish(self, &tokens, finish_reason, prompt_len, completion_len);
            }
        }
    }

    #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
    fn log_decode_timing(
        steps: u32,
        forward_ns: u128,
        eval_ns: u128,
        item_ns: u128,
        other_ns: u128,
    ) {
        if steps > 0 {
            let s = f64::from(steps);
            tracing::info!(
                steps,
                forward_ms = format!("{:.2}", forward_ns as f64 / s / 1e6),
                eval_ms = format!("{:.2}", eval_ns as f64 / s / 1e6),
                item_ms = format!("{:.2}", item_ns as f64 / s / 1e6),
                other_ms = format!("{:.2}", other_ns as f64 / s / 1e6),
                total_ms = format!(
                    "{:.2}",
                    (forward_ns + eval_ns + item_ns + other_ns) as f64 / s / 1e6
                ),
                "Decode loop timing (per step avg)"
            );
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn record_ar_generation_timing(
        &self,
        prefill: std::time::Duration,
        decode: std::time::Duration,
        request: std::time::Duration,
        completion_tokens: u32,
        finish_reason: &str,
    ) {
        let decode_tokens = completion_tokens.saturating_sub(1);
        let tok_per_sec = if decode.is_zero() {
            0.0
        } else {
            f64::from(decode_tokens) / decode.as_secs_f64()
        };
        if let Ok(mut timing) = self.last_ar_timing.lock() {
            *timing = Some(GenerationPhaseTiming {
                prefill,
                decode,
                request,
                decode_tokens,
            });
        }
        tracing::info!(
            completion_tokens,
            decode_tokens,
            tok_per_sec = format!("{tok_per_sec:.1}"),
            prefill_ms = format!("{:.1}", prefill.as_secs_f64() * 1e3),
            decode_ms = format!("{:.1}", decode.as_secs_f64() * 1e3),
            request_ms = format!("{:.1}", request.as_secs_f64() * 1e3),
            finish_reason,
            "AR generation complete"
        );
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_mtp_decode_stats(
        stats: &crate::mtp::MtpStats,
        elapsed: std::time::Duration,
        reason: &str,
    ) {
        tracing::info!(
            reason,
            cycles = stats.cycles(),
            drafted = stats.drafted(),
            accepted_drafts = stats.accepted_drafts(),
            emitted = stats.emitted(),
            accept_rate = format!("{:.1}%", stats.acceptance_rate_percent()),
            tok_per_s = format!("{:.1}", f64::from(stats.emitted()) / elapsed.as_secs_f64()),
            "MTP decode complete"
        );
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_prompt_lookup_decode_stats(
        stats: &crate::mtp::MtpStats,
        elapsed: std::time::Duration,
        reason: &str,
    ) {
        tracing::info!(
            reason,
            cycles = stats.cycles(),
            drafted = stats.drafted(),
            accepted_drafts = stats.accepted_drafts(),
            emitted = stats.emitted(),
            accept_rate = format!("{:.1}%", stats.acceptance_rate_percent()),
            tok_per_s = format!("{:.1}", f64::from(stats.emitted()) / elapsed.as_secs_f64()),
            "Prompt-lookup decode complete"
        );
    }

    /// Architecture-neutral prompt-lookup speculative decode loop.
    ///
    /// The draft provider copies likely next tokens from repeated prompt/history
    /// spans, then verifies the whole candidate window in one model pass.
    #[allow(
        clippy::too_many_arguments,
        clippy::as_conversions,
        clippy::cast_precision_loss
    )]
    fn prompt_lookup_generate(
        &self,
        model: &mut higgs_models::AnyModel,
        cache: &mut higgs_models::AnyCache,
        first_token_id: u32,
        max_tokens: u32,
        prompt_len: u32,
        tokens: &mut Vec<u32>,
        stop_sequences: &[String],
        enable_thinking: bool,
        thinking_budget: u32,
        cached_prompt_tokens: u32,
    ) -> Result<GenerationOutput, EngineError> {
        let has_stop_sequences = !stop_sequences.is_empty();
        let unchecked_lookup = unchecked_prompt_lookup_enabled();
        let first_token_i32 = i32::try_from(first_token_id)
            .map_err(|_| EngineError::Generation("token id exceeds i32 range".to_owned()))?;
        let first_input = Array::from_slice(&[first_token_i32], &[1, 1]);
        let logits = model
            .forward_all_logits(&first_input, None, cache)
            .map_err(EngineError::Mlx)?;
        let next_arr = mlx_rs::ops::indexing::argmax_axis(logits.index((.., -1, ..)), -1, None)
            .map_err(EngineError::Mlx)?;
        eval([&next_arr]).map_err(EngineError::Mlx)?;

        let mut confirmed_token_id: u32 = next_arr.item();
        let base_config = prompt_lookup_config();
        let mut stats = crate::mtp::MtpStats::default();
        let t_start = std::time::Instant::now();

        let think_close_token = if enable_thinking {
            self.think_close_token
        } else {
            None
        };
        let mut thinking_tokens: u32 = u32::from(think_close_token.is_some());
        let mut seen_think_close =
            think_close_token.is_some_and(|close_id| first_token_id == close_id);

        loop {
            let completion_len = Self::completion_len(tokens)?;
            if completion_len >= max_tokens {
                let elapsed = t_start.elapsed();
                Self::log_prompt_lookup_decode_stats(&stats, elapsed, "length");
                return Ok(GenerationOutput {
                    text: self.decode_tokens(tokens)?,
                    finish_reason: "length".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: completion_len,
                    token_logprobs: None,
                    reasoning_content: None,
                    cached_prompt_tokens,
                });
            }

            let remaining = usize::try_from(max_tokens.saturating_sub(completion_len))
                .map_err(|_| EngineError::Generation("max_tokens overflow".to_owned()))?;
            let config = crate::mtp::PromptLookupConfig {
                max_drafts: base_config.max_drafts.min(remaining.saturating_sub(1)),
                ..base_config
            };

            let result = if unchecked_lookup {
                crate::mtp::unchecked_prompt_lookup_cycle(
                    model,
                    cache,
                    tokens,
                    confirmed_token_id,
                    config,
                )?
            } else {
                crate::mtp::prompt_lookup_cycle(model, cache, tokens, confirmed_token_id, config)?
            };
            stats.record_cycle(result.drafted, result.tokens.len(), result.accepted_drafts);

            for &tok in &result.tokens {
                if let Some(close_id) = think_close_token {
                    if !seen_think_close {
                        if tok == close_id {
                            seen_think_close = true;
                        } else {
                            thinking_tokens += 1;
                            if thinking_tokens >= thinking_budget {
                                tokens.push(close_id);
                                seen_think_close = true;
                                tracing::info!(
                                    budget = thinking_budget,
                                    "Prompt lookup: thinking budget reached, forcing </think>"
                                );
                                if self.eos_token_ids.contains(&close_id) {
                                    let elapsed = t_start.elapsed();
                                    Self::log_prompt_lookup_decode_stats(&stats, elapsed, "stop");
                                    return Ok(GenerationOutput {
                                        text: self.decode_tokens(tokens)?,
                                        finish_reason: "stop".to_owned(),
                                        prompt_tokens: prompt_len,
                                        completion_tokens: Self::completion_len(tokens)?,
                                        token_logprobs: None,
                                        reasoning_content: None,
                                        cached_prompt_tokens,
                                    });
                                }

                                if has_stop_sequences {
                                    let text = self.decode_tokens(tokens)?;
                                    if let Some(truncated) =
                                        check_stop_sequences(&text, stop_sequences)
                                    {
                                        let elapsed = t_start.elapsed();
                                        Self::log_prompt_lookup_decode_stats(
                                            &stats, elapsed, "stop",
                                        );
                                        return Ok(GenerationOutput {
                                            text: truncated,
                                            finish_reason: "stop".to_owned(),
                                            prompt_tokens: prompt_len,
                                            completion_tokens: Self::completion_len(tokens)?,
                                            token_logprobs: None,
                                            reasoning_content: None,
                                            cached_prompt_tokens,
                                        });
                                    }
                                }

                                let forced_completion_len = Self::completion_len(tokens)?;
                                if forced_completion_len >= max_tokens {
                                    let elapsed = t_start.elapsed();
                                    Self::log_prompt_lookup_decode_stats(&stats, elapsed, "length");
                                    return Ok(GenerationOutput {
                                        text: self.decode_tokens(tokens)?,
                                        finish_reason: "length".to_owned(),
                                        prompt_tokens: prompt_len,
                                        completion_tokens: forced_completion_len,
                                        token_logprobs: None,
                                        reasoning_content: None,
                                        cached_prompt_tokens,
                                    });
                                }
                                break;
                            }
                        }
                    }
                }

                tokens.push(tok);

                if self.eos_token_ids.contains(&tok) {
                    let elapsed = t_start.elapsed();
                    Self::log_prompt_lookup_decode_stats(&stats, elapsed, "stop");
                    return Ok(GenerationOutput {
                        text: self.decode_tokens(tokens)?,
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: prompt_len,
                        completion_tokens: Self::completion_len(tokens)?,
                        token_logprobs: None,
                        reasoning_content: None,
                        cached_prompt_tokens,
                    });
                }
            }

            if has_stop_sequences {
                let text = self.decode_tokens(tokens)?;
                if let Some(truncated) = check_stop_sequences(&text, stop_sequences) {
                    let elapsed = t_start.elapsed();
                    Self::log_prompt_lookup_decode_stats(&stats, elapsed, "stop");
                    return Ok(GenerationOutput {
                        text: truncated,
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: prompt_len,
                        completion_tokens: Self::completion_len(tokens)?,
                        token_logprobs: None,
                        reasoning_content: None,
                        cached_prompt_tokens,
                    });
                }
            }

            let final_completion_len = Self::completion_len(tokens)?;
            if final_completion_len >= max_tokens {
                let elapsed = t_start.elapsed();
                Self::log_prompt_lookup_decode_stats(&stats, elapsed, "length");
                return Ok(GenerationOutput {
                    text: self.decode_tokens(tokens)?,
                    finish_reason: "length".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: final_completion_len,
                    token_logprobs: None,
                    reasoning_content: None,
                    cached_prompt_tokens,
                });
            }

            confirmed_token_id = result.next_token_id;
        }
    }

    /// MTP speculative decode loop.
    ///
    /// Runs the backbone to get the initial hidden state, then loops calling
    /// `mtp_cycle()` which drafts multiple tokens per cycle for speculative speedup.
    #[allow(
        clippy::too_many_arguments,
        clippy::as_conversions,
        clippy::cast_precision_loss
    )]
    fn mtp_generate(
        &self,
        model: &mut higgs_models::AnyModel,
        cache: &mut higgs_models::AnyCache,
        actual_prompt_tokens: &[u32],
        prefill_hidden: Option<&Array>,
        first_token_id: u32,
        max_tokens: u32,
        prompt_len: u32,
        tokens: &mut Vec<u32>,
        stop_sequences: &[String],
        enable_thinking: bool,
        thinking_budget: u32,
        cached_prompt_tokens: u32,
    ) -> Result<GenerationOutput, EngineError> {
        let has_stop_sequences = !stop_sequences.is_empty();

        // Create MTP cache for the MTP head's attention layer(s).
        let mut mtp_cache = model
            .make_mtp_cache()
            .ok_or_else(|| EngineError::Generation("MTP cache creation failed".into()))?;
        if let Some(hidden) = prefill_hidden {
            crate::mtp::prime_mtp_cache(model, &mut mtp_cache, actual_prompt_tokens, hidden)?;
        }

        let first_input = Array::from_slice(&[first_token_id as i32], &[1, 1]);
        let (hidden, logits) = model
            .forward_with_hidden(&first_input, None, cache)
            .map_err(EngineError::Mlx)?;
        let next_arr = mlx_rs::ops::indexing::argmax_axis(logits.index((.., -1, ..)), -1, None)
            .map_err(EngineError::Mlx)?;
        let h = hidden.index((.., -1.., ..));
        if let Some(previous_hidden) = prefill_hidden
            .filter(|_| !actual_prompt_tokens.is_empty())
            .map(|prefill| Self::hidden_row_from_sequence(prefill, actual_prompt_tokens.len() - 1))
            .transpose()?
        {
            crate::mtp::mirror_mtp_token(model, &mut mtp_cache, &previous_hidden, first_token_id)?;
        }
        eval([&next_arr, &h]).map_err(EngineError::Mlx)?;

        let mut current_hidden = h;
        let mut confirmed_token_id: u32 = next_arr.item();
        let mut mtp_stats = crate::mtp::MtpStats::default();
        let mut adaptive_depth = mtp_adaptive_draft_enabled()
            .then(|| adaptive_draft_depth_for_cap(self.tuning.mtp_draft_n_max()));
        let hybrid_prompt_lookup = mtp_prompt_lookup_enabled();
        let hybrid_prompt_lookup_config = prompt_lookup_config();
        let t_start = std::time::Instant::now();

        // Thinking budget: force </think> after N tokens if model hasn't closed it.
        let think_close_token = if enable_thinking {
            self.think_close_token
        } else {
            None
        };
        // Seed thinking state from the first token (already emitted by caller).
        let mut thinking_tokens: u32 = u32::from(think_close_token.is_some());
        let mut seen_think_close =
            think_close_token.is_some_and(|close_id| first_token_id == close_id);

        loop {
            let cycle_completion_len = Self::completion_len(tokens)?;
            let remaining = usize::try_from(max_tokens.saturating_sub(cycle_completion_len))
                .map_err(|_| EngineError::Generation("max_tokens overflow".to_owned()))?;
            let draft_depth = adaptive_depth
                .as_ref()
                .map_or_else(
                    || self.tuning.mtp_draft_n_max(),
                    crate::mtp::AdaptiveDraftDepth::current,
                )
                .min(remaining.saturating_sub(1).max(1));
            let prompt_config = crate::mtp::PromptLookupConfig {
                max_drafts: hybrid_prompt_lookup_config
                    .max_drafts
                    .min(remaining.saturating_sub(1)),
                ..hybrid_prompt_lookup_config
            };
            let result = if hybrid_prompt_lookup && prompt_config.max_drafts > 0 {
                crate::mtp::mtp_prompt_lookup_cycle(
                    model,
                    cache,
                    &mut mtp_cache,
                    &current_hidden,
                    tokens,
                    confirmed_token_id,
                    prompt_config,
                )?
                .map_or_else(
                    || {
                        crate::mtp::mtp_cycle(
                            model,
                            cache,
                            &mut mtp_cache,
                            &current_hidden,
                            confirmed_token_id,
                            draft_depth,
                        )
                    },
                    Ok,
                )?
            } else {
                crate::mtp::mtp_cycle(
                    model,
                    cache,
                    &mut mtp_cache,
                    &current_hidden,
                    confirmed_token_id,
                    draft_depth,
                )?
            };

            mtp_stats.record_cycle(result.drafted, result.tokens.len(), result.accepted_drafts);
            if let Some(depth) = &mut adaptive_depth {
                depth.observe(result.accepted_drafts, result.drafted);
            }

            for &tok in &result.tokens {
                // Thinking budget enforcement
                if let Some(close_id) = think_close_token {
                    if !seen_think_close {
                        if tok == close_id {
                            seen_think_close = true;
                        } else {
                            thinking_tokens += 1;
                            if thinking_tokens >= thinking_budget {
                                tokens.push(close_id);
                                seen_think_close = true;
                                tracing::info!(
                                    budget = thinking_budget,
                                    "MTP: thinking budget reached, forcing </think>"
                                );
                                if self.eos_token_ids.contains(&close_id) {
                                    let elapsed = t_start.elapsed();
                                    Self::log_mtp_decode_stats(&mtp_stats, elapsed, "stop");
                                    return Ok(GenerationOutput {
                                        text: self.decode_tokens(tokens)?,
                                        finish_reason: "stop".to_owned(),
                                        prompt_tokens: prompt_len,
                                        completion_tokens: Self::completion_len(tokens)?,
                                        token_logprobs: None,
                                        reasoning_content: None,
                                        cached_prompt_tokens,
                                    });
                                }

                                if has_stop_sequences {
                                    let text = self.decode_tokens(tokens)?;
                                    if let Some(truncated) =
                                        check_stop_sequences(&text, stop_sequences)
                                    {
                                        let elapsed = t_start.elapsed();
                                        Self::log_mtp_decode_stats(&mtp_stats, elapsed, "stop");
                                        return Ok(GenerationOutput {
                                            text: truncated,
                                            finish_reason: "stop".to_owned(),
                                            prompt_tokens: prompt_len,
                                            completion_tokens: Self::completion_len(tokens)?,
                                            token_logprobs: None,
                                            reasoning_content: None,
                                            cached_prompt_tokens,
                                        });
                                    }
                                }

                                let completion_len = Self::completion_len(tokens)?;
                                if completion_len >= max_tokens {
                                    let elapsed = t_start.elapsed();
                                    Self::log_mtp_decode_stats(&mtp_stats, elapsed, "length");
                                    return Ok(GenerationOutput {
                                        text: self.decode_tokens(tokens)?,
                                        finish_reason: "length".to_owned(),
                                        prompt_tokens: prompt_len,
                                        completion_tokens: completion_len,
                                        token_logprobs: None,
                                        reasoning_content: None,
                                        cached_prompt_tokens,
                                    });
                                }

                                // Skip remaining tokens from this cycle
                                break;
                            }
                        }
                    }
                }

                tokens.push(tok);

                if self.eos_token_ids.contains(&tok) {
                    let elapsed = t_start.elapsed();
                    Self::log_mtp_decode_stats(&mtp_stats, elapsed, "stop");
                    return Ok(GenerationOutput {
                        text: self.decode_tokens(tokens)?,
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: prompt_len,
                        completion_tokens: Self::completion_len(tokens)?,
                        token_logprobs: None,
                        reasoning_content: None,
                        cached_prompt_tokens,
                    });
                }
            }

            if has_stop_sequences {
                let text = self.decode_tokens(tokens)?;
                if let Some(truncated) = check_stop_sequences(&text, stop_sequences) {
                    let elapsed = t_start.elapsed();
                    Self::log_mtp_decode_stats(&mtp_stats, elapsed, "stop");
                    return Ok(GenerationOutput {
                        text: truncated,
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: prompt_len,
                        completion_tokens: Self::completion_len(tokens)?,
                        token_logprobs: None,
                        reasoning_content: None,
                        cached_prompt_tokens,
                    });
                }
            }

            let completion_len = Self::completion_len(tokens)?;
            if completion_len >= max_tokens {
                let elapsed = t_start.elapsed();
                Self::log_mtp_decode_stats(&mtp_stats, elapsed, "length");
                return Ok(GenerationOutput {
                    text: self.decode_tokens(tokens)?,
                    finish_reason: "length".to_owned(),
                    prompt_tokens: prompt_len,
                    completion_tokens: completion_len,
                    token_logprobs: None,
                    reasoning_content: None,
                    cached_prompt_tokens,
                });
            }

            current_hidden = result.hidden;
            confirmed_token_id = result.next_token_id;
        }
    }

    /// MTP speculative decode loop — streaming variant.
    ///
    /// Same logic as `mtp_generate`, but sends each accepted token (or pair)
    /// via the streaming channel instead of accumulating into a buffer.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::as_conversions,
        clippy::cast_precision_loss
    )]
    fn mtp_generate_streaming(
        &self,
        model: &mut higgs_models::AnyModel,
        cache: &mut higgs_models::AnyCache,
        actual_prompt_tokens: &[u32],
        prefill_hidden: Option<&Array>,
        first_token_id: u32,
        max_tokens: u32,
        prompt_len: u32,
        tokens: &mut Vec<u32>,
        stop_sequences: &[String],
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        mut detok: IncrementalDetok,
        enable_thinking: bool,
        thinking_budget: u32,
    ) -> Result<(), EngineError> {
        let has_stop_sequences = !stop_sequences.is_empty();

        let mut mtp_cache = model
            .make_mtp_cache()
            .ok_or_else(|| EngineError::Generation("MTP cache creation failed".into()))?;
        if let Some(hidden) = prefill_hidden {
            crate::mtp::prime_mtp_cache(model, &mut mtp_cache, actual_prompt_tokens, hidden)?;
        }

        let first_input = Array::from_slice(&[first_token_id as i32], &[1, 1]);
        let (hidden, logits) = model
            .forward_with_hidden(&first_input, None, cache)
            .map_err(EngineError::Mlx)?;
        let next_arr = mlx_rs::ops::indexing::argmax_axis(logits.index((.., -1, ..)), -1, None)
            .map_err(EngineError::Mlx)?;
        let h = hidden.index((.., -1.., ..));
        if let Some(previous_hidden) = prefill_hidden
            .filter(|_| !actual_prompt_tokens.is_empty())
            .map(|prefill| Self::hidden_row_from_sequence(prefill, actual_prompt_tokens.len() - 1))
            .transpose()?
        {
            crate::mtp::mirror_mtp_token(model, &mut mtp_cache, &previous_hidden, first_token_id)?;
        }
        eval([&next_arr, &h]).map_err(EngineError::Mlx)?;

        let mut current_hidden = h;
        let mut confirmed_token_id: u32 = next_arr.item();
        let mut mtp_stats = crate::mtp::MtpStats::default();
        let mut adaptive_depth = mtp_adaptive_draft_enabled()
            .then(|| adaptive_draft_depth_for_cap(self.tuning.mtp_draft_n_max()));
        let hybrid_prompt_lookup = mtp_prompt_lookup_enabled();
        let hybrid_prompt_lookup_config = prompt_lookup_config();
        let t_start = std::time::Instant::now();

        let think_close_token = if enable_thinking {
            self.think_close_token
        } else {
            None
        };
        let mut thinking_tokens: u32 = u32::from(think_close_token.is_some());
        let mut seen_think_close =
            think_close_token.is_some_and(|close_id| first_token_id == close_id);

        loop {
            let cycle_completion_len = Self::completion_len(tokens)?;
            let remaining = usize::try_from(max_tokens.saturating_sub(cycle_completion_len))
                .map_err(|_| EngineError::Generation("max_tokens overflow".to_owned()))?;
            let draft_depth = adaptive_depth
                .as_ref()
                .map_or_else(
                    || self.tuning.mtp_draft_n_max(),
                    crate::mtp::AdaptiveDraftDepth::current,
                )
                .min(remaining.saturating_sub(1).max(1));
            let prompt_config = crate::mtp::PromptLookupConfig {
                max_drafts: hybrid_prompt_lookup_config
                    .max_drafts
                    .min(remaining.saturating_sub(1)),
                ..hybrid_prompt_lookup_config
            };
            let result = if hybrid_prompt_lookup && prompt_config.max_drafts > 0 {
                crate::mtp::mtp_prompt_lookup_cycle(
                    model,
                    cache,
                    &mut mtp_cache,
                    &current_hidden,
                    tokens,
                    confirmed_token_id,
                    prompt_config,
                )?
                .map_or_else(
                    || {
                        crate::mtp::mtp_cycle(
                            model,
                            cache,
                            &mut mtp_cache,
                            &current_hidden,
                            confirmed_token_id,
                            draft_depth,
                        )
                    },
                    Ok,
                )?
            } else {
                crate::mtp::mtp_cycle(
                    model,
                    cache,
                    &mut mtp_cache,
                    &current_hidden,
                    confirmed_token_id,
                    draft_depth,
                )?
            };

            mtp_stats.record_cycle(result.drafted, result.tokens.len(), result.accepted_drafts);
            if let Some(depth) = &mut adaptive_depth {
                depth.observe(result.accepted_drafts, result.drafted);
            }

            for &tok in &result.tokens {
                // Thinking budget enforcement
                if let Some(close_id) = think_close_token {
                    if !seen_think_close {
                        if tok == close_id {
                            seen_think_close = true;
                        } else {
                            thinking_tokens += 1;
                            if thinking_tokens >= thinking_budget {
                                tokens.push(close_id);
                                seen_think_close = true;
                                tracing::info!(
                                    budget = thinking_budget,
                                    "MTP streaming: thinking budget reached, forcing </think>"
                                );

                                let is_eos = self.eos_token_ids.contains(&close_id);
                                let completion_len = Self::completion_len(tokens)?;
                                let is_max = completion_len >= max_tokens;

                                let new_text = detok.append(&self.tokenizer, tokens)?;
                                let emitted_before = detok.text.len() - new_text.len();
                                let (mut final_new_text, hit_stop_seq) = if has_stop_sequences {
                                    find_stop_in_tail(&detok.text, new_text.len(), stop_sequences)
                                        .map_or((new_text, false), |pos| {
                                            let emit = detok
                                                .text
                                                .get(emitted_before..pos)
                                                .unwrap_or_default()
                                                .to_owned();
                                            (emit, true)
                                        })
                                } else {
                                    (new_text, false)
                                };
                                let step_finished = is_eos || is_max || hit_stop_seq;
                                if step_finished && !hit_stop_seq {
                                    final_new_text.push_str(&detok.flush(&self.tokenizer, tokens)?);
                                }
                                let finish_reason = if is_eos || hit_stop_seq {
                                    Some("stop".to_owned())
                                } else if is_max {
                                    Some("length".to_owned())
                                } else {
                                    None
                                };

                                if step_finished {
                                    let elapsed = t_start.elapsed();
                                    Self::log_mtp_decode_stats(
                                        &mtp_stats,
                                        elapsed,
                                        finish_reason.as_deref().unwrap_or("client"),
                                    );
                                }

                                if sender
                                    .blocking_send(StreamingOutput {
                                        new_text: final_new_text,
                                        finished: step_finished,
                                        finish_reason,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: completion_len,
                                        token_logprob: None,
                                        prefill_progress: None,
                                    })
                                    .is_err()
                                {
                                    return Ok(());
                                }

                                if step_finished {
                                    return Ok(());
                                }

                                break;
                            }
                        }
                    }
                }

                tokens.push(tok);

                let is_eos = self.eos_token_ids.contains(&tok);
                let completion_len = Self::completion_len(tokens)?;
                let is_max = completion_len >= max_tokens;

                let new_text = detok.append(&self.tokenizer, tokens)?;
                let emitted_before = detok.text.len() - new_text.len();

                let (mut final_new_text, hit_stop_seq) = if has_stop_sequences {
                    find_stop_in_tail(&detok.text, new_text.len(), stop_sequences).map_or(
                        (new_text, false),
                        |pos| {
                            let emit = detok
                                .text
                                .get(emitted_before..pos)
                                .unwrap_or_default()
                                .to_owned();
                            (emit, true)
                        },
                    )
                } else {
                    (new_text, false)
                };

                let step_finished = is_eos || is_max || hit_stop_seq;
                if step_finished && !hit_stop_seq {
                    final_new_text.push_str(&detok.flush(&self.tokenizer, tokens)?);
                }
                let finish_reason = if is_eos || hit_stop_seq {
                    Some("stop".to_owned())
                } else if is_max {
                    Some("length".to_owned())
                } else {
                    None
                };

                if step_finished {
                    let elapsed = t_start.elapsed();
                    Self::log_mtp_decode_stats(
                        &mtp_stats,
                        elapsed,
                        finish_reason.as_deref().unwrap_or("client"),
                    );
                }

                if sender
                    .blocking_send(StreamingOutput {
                        new_text: final_new_text,
                        finished: step_finished,
                        finish_reason,
                        prompt_tokens: prompt_len,
                        completion_tokens: completion_len,
                        token_logprob: None,
                        prefill_progress: None,
                    })
                    .is_err()
                {
                    return Ok(());
                }

                if step_finished {
                    return Ok(());
                }
            }

            current_hidden = result.hidden;
            confirmed_token_id = result.next_token_id;
        }
    }

    /// Generate tokens one at a time, sending each via the provided channel.
    ///
    /// If the receiver is dropped (client disconnected), generation stops early.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::significant_drop_tightening
    )]
    pub fn generate_streaming(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
    ) -> Result<(), EngineError> {
        self.generate_streaming_with_thinking(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            logprobs,
            top_logprobs,
            sender,
            self.enable_thinking,
            // Non-thinking convenience entry (used by /v1/completions) never
            // streams prefill progress.
            false,
            constraint,
            image_inputs,
            checkpoint_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_thinking(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
        return_progress: bool,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
    ) -> Result<(), EngineError> {
        self.generate_streaming_with_thinking_and_pflash_policy(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            logprobs,
            top_logprobs,
            sender,
            enable_thinking,
            return_progress,
            constraint,
            image_inputs,
            checkpoint_id,
            &PFlashPromptPolicy::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_thinking_and_pflash_policy(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
        return_progress: bool,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
        pflash_policy: &PFlashPromptPolicy,
    ) -> Result<(), EngineError> {
        self.generate_streaming_with_thinking_and_pflash_policy_with_cache(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            logprobs,
            top_logprobs,
            sender,
            enable_thinking,
            return_progress,
            constraint,
            image_inputs,
            checkpoint_id,
            pflash_policy,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_thinking_and_pflash_policy_with_cache(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
        return_progress: bool,
        constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_inputs: Option<Vec<ImageInput>>,
        checkpoint_id: Option<&str>,
        pflash_policy: &PFlashPromptPolicy,
        allow_prefix_cache: bool,
    ) -> Result<(), EngineError> {
        if prompt_tokens.is_empty() {
            return Err(EngineError::Generation("Prompt is empty".to_owned()));
        }
        // Multimodal preprocessing happens here, under the model lock (see
        // [`Self::generate_with_thinking`]).
        let (resolved_tokens, image_batch) = self.resolve_images(prompt_tokens, image_inputs)?;
        if max_tokens == 0 {
            let prompt_len = Self::prompt_len(resolved_tokens.as_ref())?;
            let _ = sender.blocking_send(StreamingOutput {
                new_text: String::new(),
                finished: true,
                finish_reason: Some("length".to_owned()),
                prompt_tokens: prompt_len,
                completion_tokens: 0,
                token_logprob: None,
                prefill_progress: None,
            });
            return Ok(());
        }

        with_new_default_stream(Stream::new(), || {
            self.generate_streaming_inner(
                resolved_tokens.as_ref(),
                max_tokens,
                params,
                stop_sequences,
                logprobs,
                top_logprobs,
                sender,
                enable_thinking,
                return_progress,
                constraint,
                image_batch,
                checkpoint_id,
                pflash_policy,
                allow_prefix_cache,
            )
        })
    }

    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::significant_drop_tightening
    )]
    fn generate_streaming_inner(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        logprobs: bool,
        top_logprobs: Option<u32>,
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
        return_progress: bool,
        mut constraint: Option<crate::constrained::ConstrainedGenerator>,
        image_batch: Option<ImageBatch>,
        checkpoint_id: Option<&str>,
        pflash_policy: &PFlashPromptPolicy,
        allow_prefix_cache: bool,
    ) -> Result<(), EngineError> {
        let params = self.with_pack_penalties(params);
        let params = &*params;
        let thinking_budget = params
            .thinking_budget
            .unwrap_or_else(|| self.default_thinking_budget());
        let generation_suffix = self.gen_prompt_suffixes.for_request(enable_thinking);
        let compressed = self.pflash_compress_if_eligible(
            prompt_tokens,
            generation_suffix,
            pflash_policy,
            params,
            image_batch.as_ref(),
            constraint.as_ref(),
            logprobs,
            None,
        )?;
        let prepared_prompt_tokens: &[u32] = match &compressed {
            Some(plan) => plan.token_ids.as_slice(),
            None => prompt_tokens,
        };
        // DFlash streaming: branch BEFORE the normal prefill — the DFlash loop
        // runs its own tap-prefill, so dispatching here (mirroring the
        // non-streaming site) avoids a double prefill. Logprobs requests fall
        // through to the MTP/AR path, which produces per-token logprobs.
        // PFlash: plan construction is centralized above. dSpark/DFlash sees
        // the compressed survivor sequence and can use its existing paired
        // prefix cache; the AR path below uses target sparse prefill.
        let sampled_dspark = self.sampled_dspark_requires_ar(params);
        if sampled_dspark {
            tracing::debug!(
                "sampled streaming dSpark request uses ordinary AR to preserve the shared RNG transition"
            );
        }
        // Mirror the non-streaming dispatch: lossy PFlash can feed dSpark only
        // when this request will run sparse target prefill with resident-row
        // tap capture.
        let dflash_is_dspark = self.dflash.as_ref().is_some_and(|state| state.is_dspark);
        let model_supports_sparse_taps = self.model_supports_pflash_sparse_prefill();
        let sparse_taps_available = dflash_sparse_taps_available_for_pflash_plan(
            compressed.as_ref(),
            dflash_is_dspark,
            model_supports_sparse_taps,
        );
        let dflash_accepts_prefill_plan =
            dflash_accepts_pflash_plan(compressed.as_ref(), sparse_taps_available);
        if compressed.is_some() && !dflash_accepts_prefill_plan && self.dflash.is_some() {
            tracing::info!(
                "PFlash non-contiguous plan requires dSpark sparse target prefill; using AR streaming decode"
            );
        }
        let speculation_route = resolve_speculation_route(
            params.speculation,
            self.dflash.is_some()
                && !sampled_dspark
                && dflash_accepts_prefill_plan
                && constraint.is_none()
                && image_batch.is_none()
                && !logprobs,
            stateless_mtp_family_eligible(params, constraint.is_some(), logprobs),
            self.diffusion_eligible(constraint.is_some(), image_batch.is_some(), logprobs),
        );
        if speculation_route == SpeculationRoute::SelfSpec && self_spec_greedy(params) {
            let detok = IncrementalDetok::new(
                String::new(),
                0,
                std::sync::Arc::clone(&self.decode_skip_ids),
            );
            return self.self_spec_generate(
                prompt_tokens,
                max_tokens,
                stop_sequences,
                enable_thinking,
                self.clover_spec_penalties(params, enable_thinking),
                checkpoint_id,
                allow_prefix_cache,
                DflashStreamSink { sender, detok },
            );
        }
        if speculation_route == SpeculationRoute::Diffusion {
            let detok = IncrementalDetok::new(
                String::new(),
                0,
                std::sync::Arc::clone(&self.decode_skip_ids),
            );
            return self.diffusion_decode(
                prompt_tokens,
                max_tokens,
                params,
                stop_sequences,
                DflashStreamSink { sender, detok },
            );
        }
        if allow_prefix_cache && speculation_route == SpeculationRoute::DFlash {
            return self.generate_dflash_streaming(
                prepared_prompt_tokens,
                max_tokens,
                params,
                stop_sequences,
                sender,
                enable_thinking,
                thinking_budget,
                compressed.as_ref(),
            );
        }

        let logprob_top_n = logprobs.then(|| top_logprobs.unwrap_or(0));

        let mut prepared = self.prepare_generation(
            prepared_prompt_tokens,
            image_batch,
            checkpoint_id,
            allow_prefix_cache && compressed.is_none(),
        )?;
        if compressed.is_some() {
            prepared.prompt_len = Self::prompt_len(prompt_tokens)?;
        }
        let prompt_len = prepared.prompt_len;
        let capture_mtp_prefill = mtp_prefill_priming_enabled()
            && mtp_allowed(
                self.tuning.enable_mtp(),
                prepared.model.has_mtp(),
                prepared.image_batch.is_some(),
                constraint.is_some(),
                logprobs,
                params.temperature,
            );

        // Stream prefill progress only when the caller opted in (OpenAI
        // `return_progress: true`). Direct higgs-engine callers and BatchEngine
        // keep the progress-free streaming contract: no extra events. A sink
        // is still installed — progress-free — whenever the worker installed
        // a generation stop, because the chunk boundary between prefill
        // chunks is the cancellation observation point.
        //
        // The chunked-prefill loops report suffix-relative completions through a
        // thread-local sink; map them to absolute prompt position by adding the
        // prefix-cache hit. Events ride the normal streaming channel as
        // progress-only outputs. try_send: never stall prefill on a slow
        // consumer — dropped progress events are harmless. The returned guard is
        // held for the prefill's duration and uninstalls the sink on drop.
        let prefill_sink =
            (return_progress || crate::stop::generation_stop().is_some()).then(|| {
                let cached = prepared.reused_prefix_tokens;
                let make_progress_output = move |suffix_done: u32| StreamingOutput {
                    new_text: String::new(),
                    finished: false,
                    finish_reason: None,
                    prompt_tokens: prompt_len,
                    completion_tokens: 0,
                    token_logprob: None,
                    prefill_progress: Some(crate::engine::PrefillProgress {
                        processed: (cached + suffix_done).min(prompt_len),
                        cached,
                        total: prompt_len,
                    }),
                };
                // Initial event: tells the client the total (and cache hit) before
                // the first ~1024-token chunk completes.
                if return_progress {
                    let _ = sender.try_send(make_progress_output(0));
                }
                let progress_sender = sender.clone();
                higgs_models::progress::install_prefill_progress_sink(Box::new(
                    move |done, _total| {
                        // Cancellation boundary between prefill chunks: a recorded
                        // stop reason (pressure/drain/watchdog) or a disconnected
                        // client aborts before the next chunk allocates. The
                        // stream entry maps ModelError::PrefillCancelled back to
                        // the recorded reason.
                        let stop = crate::stop::generation_stop();
                        observe_streaming_prefill_boundary(
                            stop.as_ref(),
                            progress_sender.is_closed(),
                        )?;
                        if return_progress {
                            let _ = progress_sender.try_send(make_progress_output(
                                u32::try_from(done.max(0)).unwrap_or(0),
                            ));
                        }
                        Ok(())
                    },
                ))
            });

        let (current_token, first_logprob_data, prefill_hidden) = self
            .run_prefill(
                prepared_prompt_tokens,
                self.gen_prompt_suffixes.for_request(enable_thinking),
                &mut prepared,
                params,
                logprob_top_n,
                constraint.as_ref(),
                capture_mtp_prefill,
                cache_policy_allows_prefix_cache(allow_prefix_cache) && compressed.is_none(),
                checkpoint_id,
                compressed.as_ref(),
                None,
                None,
            )
            .map_err(|error| {
                let stop = crate::stop::generation_stop();
                map_streaming_prefill_error(error, stop.as_ref())
            })?;
        // Prefill done — decode must not report progress. Dropping the Option
        // uninstalls the sink when present; a no-op when progress was off.
        drop(prefill_sink);

        let mut all_tokens: Vec<u32> = Vec::new();
        let first_token_id: u32 = current_token.item();
        // Advance the constraint past the first sampled token before decode.
        // A one-token grammar (e.g. regex `a`) is already final here: finish
        // successfully without scheduling decode #2, because a final state has
        // no legal successor to mask.
        let mut first_constraint_done = false;
        if let Some(ref mut cg) = constraint {
            cg.advance_checked(first_token_id)?;
            first_constraint_done = cg.is_finished();
        }
        all_tokens.push(first_token_id);

        let mut detok = IncrementalDetok::new(
            String::new(),
            0,
            std::sync::Arc::clone(&self.decode_skip_ids),
        );
        let first_new_text = detok.append(&self.tokenizer, &all_tokens)?;
        let first_emitted_before = detok.text.len() - first_new_text.len();
        let (mut first_text, first_hit_stop) = if stop_sequences.is_empty() {
            (first_new_text, false)
        } else {
            find_stop_in_tail(&detok.text, first_new_text.len(), stop_sequences).map_or(
                (first_new_text, false),
                |pos| {
                    let emit = detok
                        .text
                        .get(first_emitted_before..pos)
                        .unwrap_or_default()
                        .to_owned();
                    (emit, true)
                },
            )
        };

        let first_is_eos = self.eos_token_ids.contains(&first_token_id);
        let finished = first_is_eos || first_hit_stop || first_constraint_done || 1 >= max_tokens;

        if finished && !first_hit_stop {
            first_text.push_str(&detok.flush(&self.tokenizer, &all_tokens)?);
        }

        let first_logprob = first_logprob_data
            .as_ref()
            .map(|lp| lp.materialize(first_token_id));

        if sender
            .blocking_send(StreamingOutput {
                new_text: first_text,
                finished,
                finish_reason: if first_is_eos || first_hit_stop || first_constraint_done {
                    Some("stop".to_owned())
                } else if 1 >= max_tokens {
                    Some("length".to_owned())
                } else {
                    None
                },
                prompt_tokens: prompt_len,
                completion_tokens: 1,
                token_logprob: first_logprob,
                prefill_progress: None,
            })
            .is_err()
        {
            return Ok(());
        }

        if finished {
            return Ok(());
        }

        // MTP speculative decode (streaming): greedy, no constraints, no
        // logprobs, and never for image requests (see `mtp_allowed`).
        if speculation_route == SpeculationRoute::MtpFamily
            && mtp_allowed(
                self.tuning.enable_mtp(),
                prepared.model.has_mtp(),
                prepared.image_batch.is_some(),
                constraint.is_some(),
                logprobs,
                params.temperature,
            )
        {
            let actual_prompt_tokens = prepared.actual_prompt_tokens.clone();
            return self.mtp_generate_streaming(
                &mut prepared.model,
                &mut prepared.cache,
                &actual_prompt_tokens,
                prefill_hidden.as_ref(),
                first_token_id,
                max_tokens,
                prompt_len,
                &mut all_tokens,
                stop_sequences,
                sender,
                detok,
                enable_thinking,
                thinking_budget,
            );
        }

        // Thinking budget (streaming): force </think> after N tokens.
        let think_close_token = if enable_thinking {
            self.think_close_token
        } else {
            None
        };
        // Seed thinking state from the first token (already emitted above).
        let mut thinking_tokens: u32 = u32::from(think_close_token.is_some());
        let mut seen_think_close =
            think_close_token.is_some_and(|close_id| first_token_id == close_id);

        // Pipelined decode loop: build step N+2 while GPU computes step N+1
        let (mut next_token, mut next_logprob_data) = Self::decode_step(
            &current_token,
            &mut prepared.model,
            &mut prepared.cache,
            params,
            &all_tokens,
            logprob_top_n,
            constraint.as_ref(),
        )?;
        {
            let mut eval_targets: Vec<&Array> = vec![&next_token];
            if let Some(ref lp) = next_logprob_data {
                eval_targets.extend(lp.eval_targets());
            }
            async_eval(eval_targets).map_err(EngineError::Mlx)?;
        }

        loop {
            // Decode-step cancellation boundary: a recorded stop reason
            // (disconnect observed elsewhere, critical pressure, drain, or
            // the no-progress watchdog) ends allocation before the next
            // forward. Each emitted token counts as progress.
            if let Some(reason) = crate::stop::generation_stop_check() {
                return Err(EngineError::from_stop_reason(&reason));
            }
            if let Some(stop) = crate::stop::generation_stop() {
                stop.note_progress();
            }
            // When constrained, extract the sampled token, advance the FSM,
            // and probe for grammar completion before decode_step, so the mask
            // is always applied at the correct FSM state (mirrors the
            // non-streaming pattern in generate_inner) and no successor decode
            // is ever scheduled past a final state (it would have no legal
            // continuation to mask).
            let mut constraint_done = false;
            let constrained_token_id: Option<u32> = match constraint.as_mut() {
                Some(cg) => {
                    let id: u32 = next_token.item();
                    cg.advance_checked(id)?;
                    constraint_done = cg.is_finished();
                    Some(id)
                }
                None => None,
            };

            let following = if constraint_done {
                None
            } else {
                let (following, following_logprob_data) = Self::decode_step(
                    &next_token,
                    &mut prepared.model,
                    &mut prepared.cache,
                    params,
                    &all_tokens,
                    logprob_top_n,
                    constraint.as_ref(),
                )?;
                {
                    let mut eval_targets: Vec<&Array> = vec![&following];
                    if let Some(ref lp) = following_logprob_data {
                        eval_targets.extend(lp.eval_targets());
                    }
                    if constraint.is_some() {
                        eval(eval_targets).map_err(EngineError::Mlx)?;
                    } else {
                        async_eval(eval_targets).map_err(EngineError::Mlx)?;
                    }
                }
                Some((following, following_logprob_data))
            };

            let mut token_id: u32 = constrained_token_id.unwrap_or_else(|| next_token.item());

            // Thinking budget: force </think> after N tokens if model hasn't closed it.
            // NOTE: same KV-cache discontinuity caveat as the non-streaming path.
            if let Some(close_id) = think_close_token {
                if !seen_think_close {
                    if token_id == close_id {
                        seen_think_close = true;
                    } else {
                        thinking_tokens += 1;
                        if thinking_tokens >= thinking_budget {
                            token_id = close_id;
                            seen_think_close = true;
                            tracing::info!(
                                budget = thinking_budget,
                                "Thinking budget reached, forcing </think>"
                            );
                        }
                    }
                }
            }

            let token_logprob = next_logprob_data
                .as_ref()
                .map(|lp_data| lp_data.materialize(token_id));

            all_tokens.push(token_id);

            let completion_len = Self::completion_len(&all_tokens)?;

            let new_text = detok.append(&self.tokenizer, &all_tokens)?;
            let emitted_before = detok.text.len() - new_text.len();

            let (mut final_new_text, hit_stop_seq) = if stop_sequences.is_empty() {
                (new_text, false)
            } else {
                find_stop_in_tail(&detok.text, new_text.len(), stop_sequences).map_or(
                    (new_text, false),
                    |pos| {
                        let emit = detok
                            .text
                            .get(emitted_before..pos)
                            .unwrap_or_default()
                            .to_owned();
                        (emit, true)
                    },
                )
            };

            let is_eos = self.eos_token_ids.contains(&token_id);
            let is_max = completion_len >= max_tokens;
            // Probed right after the checked advance above; no successor was
            // scheduled in that case.
            let step_finished = is_eos || is_max || hit_stop_seq || constraint_done;

            if step_finished && !hit_stop_seq {
                final_new_text.push_str(&detok.flush(&self.tokenizer, &all_tokens)?);
            }

            let finish_reason = if is_eos || hit_stop_seq || constraint_done {
                Some("stop".to_owned())
            } else if is_max {
                Some("length".to_owned())
            } else {
                None
            };

            if sender
                .blocking_send(StreamingOutput {
                    new_text: final_new_text,
                    finished: step_finished,
                    finish_reason,
                    prompt_tokens: prompt_len,
                    completion_tokens: completion_len,
                    token_logprob,
                    prefill_progress: None,
                })
                .is_err()
            {
                return Ok(());
            }

            if step_finished {
                break;
            }

            // If thinking budget was just reached, override the pipelined token
            // so the next decode step gets </think> as input.
            if seen_think_close && thinking_tokens == thinking_budget {
                if let Some(close_id) = think_close_token {
                    next_token = Array::from_slice(&[close_id], &[1]);
                }
                thinking_tokens += 1; // prevent re-triggering
            } else if let Some((following, following_logprob_data)) = following {
                next_token = following;
                next_logprob_data = following_logprob_data;
            }
        }

        Ok(())
    }
}

/// Cap on the trailing token window re-decoded per streaming step.
/// Generous for any multi-token UTF-8 sequence; prevents a stream of
/// undecodable tokens from growing the window without bound.
const MAX_DETOK_WINDOW: usize = 64;

/// Incremental streaming detokenizer.
///
/// Re-decoding the full completion on every generated token is O(n^2) in
/// completion length. Instead, decode only `tokens[prefix_offset..]` and emit
/// the difference against `tokens[prefix_offset..read_offset]`; both windows
/// start at the same token, so tokenizer boundary effects cancel out. Text
/// ending in an incomplete UTF-8 sequence (trailing replacement char) is held
/// back until a later token completes it.
/// Token IDs that must never surface in decoded output text.
///
/// Seeded with the model's EOS ids, plus every added *control* special token:
/// the `<|…|>` chat-control delimiters and the classic `<s>`/`</s>`/`<pad>`/
/// `<unk>`/`<mask>` sentinels. Content-bearing special tokens (`<think>`,
/// `<tool_call>`, `MiniCPM`'s `<function>`/`<param>`) deliberately do NOT match,
/// nor do `<|…|>` tokens the tokenizer marks non-special (LFM2's
/// `<|tool_call_start|>`/`<|tool_call_end|>`), so they survive decoding and
/// reach the tool-call / reasoning parsers. Shared
/// by the non-streaming decode path ([`SimpleEngine::decode_tokens`]) and the
/// streaming detokenizer ([`IncrementalDetok`]) so the two strip identically.
pub(crate) fn content_preserving_skip_ids(
    tokenizer: &Tokenizer,
    eos_token_ids: &[u32],
) -> std::collections::HashSet<u32> {
    let mut ids: std::collections::HashSet<u32> = eos_token_ids.iter().copied().collect();
    for (id, added) in tokenizer.get_added_tokens_decoder() {
        let content = added.content.as_str();
        let is_control = (added.special && content.starts_with("<|") && content.ends_with("|>"))
            || matches!(content, "<s>" | "</s>" | "<pad>" | "<unk>" | "<mask>");
        if is_control {
            ids.insert(id);
        }
    }
    ids
}

pub(crate) struct IncrementalDetok {
    /// Start of the decode window; advanced whenever text is emitted.
    prefix_offset: usize,
    /// Number of leading tokens already represented in `text`.
    read_offset: usize,
    /// All text decoded so far (streamed to the client incrementally).
    pub(crate) text: String,
    /// Control-token IDs filtered out before decoding so content-bearing
    /// special tokens (tool-call markup) survive streaming. See
    /// [`content_preserving_skip_ids`].
    skip_ids: std::sync::Arc<std::collections::HashSet<u32>>,
}

impl IncrementalDetok {
    /// Start from text already decoded for the first `token_count` tokens.
    pub(crate) const fn new(
        text: String,
        token_count: usize,
        skip_ids: std::sync::Arc<std::collections::HashSet<u32>>,
    ) -> Self {
        Self {
            prefix_offset: 0,
            read_offset: token_count,
            text,
            skip_ids,
        }
    }

    /// Decode `tokens`, dropping only the control tokens in `skip_ids` while
    /// preserving content-bearing special tokens. Mirrors
    /// [`SimpleEngine::decode_tokens`] so streamed and non-streamed text match.
    fn decode(&self, tokenizer: &Tokenizer, tokens: &[u32]) -> Result<String, EngineError> {
        let run = |ids: &[u32]| {
            tokenizer
                .decode(ids, false)
                .map_err(|e| EngineError::Tokenization(e.to_string()))
        };
        if !tokens.iter().any(|id| self.skip_ids.contains(id)) {
            return run(tokens);
        }
        let filtered: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|id| !self.skip_ids.contains(id))
            .collect();
        run(&filtered)
    }

    /// Decode the trailing window of `tokens`, appending newly stable text to
    /// `self.text` and returning it.
    pub(crate) fn append(
        &mut self,
        tokenizer: &Tokenizer,
        tokens: &[u32],
    ) -> Result<String, EngineError> {
        let prefix_tokens = tokens
            .get(self.prefix_offset..self.read_offset)
            .unwrap_or_default();
        let window_tokens = tokens.get(self.prefix_offset..).unwrap_or_default();
        let prefix_text = self.decode(tokenizer, prefix_tokens)?;
        let window_text = self.decode(tokenizer, window_tokens)?;

        let over_window = window_tokens.len() > MAX_DETOK_WINDOW;
        if window_text.len() > prefix_text.len()
            && (!window_text.ends_with('\u{FFFD}') || over_window)
        {
            let new_text = window_text
                .get(prefix_text.len()..)
                .unwrap_or_default()
                .to_owned();
            self.prefix_offset = self.read_offset;
            self.read_offset = tokens.len();
            self.text.push_str(&new_text);
            return Ok(new_text);
        }
        if over_window && window_text.len() == prefix_text.len() {
            // The pending tokens decode to nothing (e.g. skipped special
            // tokens); drop them so the window stays bounded.
            self.prefix_offset = tokens.len();
            self.read_offset = tokens.len();
        }
        Ok(String::new())
    }

    /// Emit any text still held back by `append` (a trailing incomplete UTF-8
    /// sequence). Called when generation finishes so the total streamed text
    /// matches a full decode of the token buffer.
    pub(crate) fn flush(
        &mut self,
        tokenizer: &Tokenizer,
        tokens: &[u32],
    ) -> Result<String, EngineError> {
        if self.read_offset >= tokens.len() {
            return Ok(String::new());
        }
        let prefix_tokens = tokens
            .get(self.prefix_offset..self.read_offset)
            .unwrap_or_default();
        let window_tokens = tokens.get(self.prefix_offset..).unwrap_or_default();
        let prefix_text = self.decode(tokenizer, prefix_tokens)?;
        let window_text = self.decode(tokenizer, window_tokens)?;
        let new_text = window_text
            .get(prefix_text.len()..)
            .unwrap_or_default()
            .to_owned();
        self.prefix_offset = self.read_offset;
        self.read_offset = tokens.len();
        self.text.push_str(&new_text);
        Ok(new_text)
    }
}

/// Find the earliest stop-sequence occurrence that could involve the newly appended text.
///
/// Scans only the tail of `text` rather than the whole buffer.
/// Returns the absolute byte position where the match starts.
pub(crate) fn find_stop_in_tail(
    text: &str,
    new_len: usize,
    stop_sequences: &[String],
) -> Option<usize> {
    let max_stop = stop_sequences.iter().map(String::len).max().unwrap_or(0);
    if max_stop == 0 {
        return None;
    }
    let mut start = text.len().saturating_sub(new_len + max_stop - 1);
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let tail = text.get(start..)?;
    let mut earliest: Option<usize> = None;
    for seq in stop_sequences {
        if let Some(pos) = tail.find(seq.as_str()) {
            earliest = Some(earliest.map_or(pos, |prev| prev.min(pos)));
        }
    }
    earliest.map(|pos| start + pos)
}

/// Check if any stop sequence appears in the generated text.
/// Returns `Some(truncated_text)` if a stop sequence was found, None otherwise.
fn check_stop_sequences(text: &str, stop_sequences: &[String]) -> Option<String> {
    let mut earliest: Option<usize> = None;
    for seq in stop_sequences {
        if let Some(pos) = text.find(seq.as_str()) {
            earliest = Some(earliest.map_or(pos, |prev| prev.min(pos)));
        }
    }
    earliest.map(|pos| text.get(..pos).unwrap_or_default().to_owned())
}

/// Derive a human-readable model name from a directory path.
///
/// Detects `HuggingFace` cache paths (`models--<org>--<name>/snapshots/<hash>`)
/// and extracts `<org>/<name>` instead of using the hash as the name.
/// Falls back to the directory's file name.
pub(crate) fn derive_model_name(model_dir: &Path) -> String {
    // HuggingFace cache: .../models--<org>--<name>/snapshots/<hash>
    if let (Some(leaf), Some(parent)) = (model_dir.file_name(), model_dir.parent()) {
        let leaf_str = leaf.to_string_lossy();
        if let (Some(snapshots), Some(grandparent)) = (parent.file_name(), parent.parent()) {
            if snapshots.to_string_lossy() == "snapshots" {
                let gp_name = grandparent
                    .file_name()
                    .map(|n| n.to_string_lossy())
                    .unwrap_or_default();
                if let Some(rest) = gp_name.strip_prefix("models--") {
                    // "org--model-name" -> "org/model-name"
                    if let Some(sep) = rest.find("--") {
                        let org = &rest[..sep];
                        let model = &rest[sep + 2..];
                        return format!("{org}/{model}");
                    }
                    return rest.to_owned();
                }
            }
        }
        // Not an HF cache path -- use the leaf directory name
        if !leaf_str.is_empty() {
            return leaf_str.to_string();
        }
    }
    "unknown".to_owned()
}

/// Canonical externally visible name for a resolved local or Hugging Face
/// snapshot path. Server catalogs and loaded engines must use this same rule.
#[must_use]
pub fn exposed_model_name(model_dir: &Path) -> String {
    derive_model_name(model_dir)
}

/// Extract EOS token IDs from config.json.
/// Resolve a special token (e.g. `<|im_end|>`) to its single vocab id via the
/// tokenizer, or `None` if it does not encode to exactly one token.
fn single_special_token_id(tokenizer: &Tokenizer, token: &str) -> Option<u32> {
    tokenizer
        .encode(token, false)
        .ok()
        .and_then(|enc| match enc.get_ids() {
            [single] => Some(*single),
            _ => None,
        })
}

/// Merge the chat turn terminator (`<|im_end|>`) into the config-derived EOS set,
/// deduped. Qwen checkpoints that already list it are unaffected; non-Qwen models
/// (`terminator == None`) pass through unchanged.
fn with_chat_terminator(mut eos: Vec<u32>, terminator: Option<u32>) -> Vec<u32> {
    if let Some(id) = terminator {
        if !eos.contains(&id) {
            eos.push(id);
        }
    }
    eos
}

pub(crate) fn extract_eos_tokens(model_dir: &Path) -> Vec<u32> {
    let config_path = model_dir.join("config.json");
    let config_str = match std::fs::read_to_string(&config_path) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(path = %config_path.display(), error = %e, "Could not read config.json for EOS tokens");
            return vec![];
        }
    };

    let config: serde_json::Value = match serde_json::from_str(&config_str) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(error = %e, "Could not parse config.json for EOS tokens");
            return vec![];
        }
    };

    // Check top-level first, then text_config (VLM/Qwen3.5 nested config).
    // Filter null so explicit `"eos_token_id": null` falls through to text_config.
    let eos_value = config
        .get("eos_token_id")
        .filter(|v| !v.is_null())
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|tc| tc.get("eos_token_id"))
        });

    let mut ids = eos_ids_from_value(eos_value);

    // Union eos_token_id from generation_config.json — HF applies it at inference
    // and it often lists turn-end tokens the base config.json omits.
    if let Ok(gen_str) = std::fs::read_to_string(model_dir.join("generation_config.json"))
        && let Ok(gen_cfg) = serde_json::from_str::<serde_json::Value>(&gen_str)
    {
        for id in eos_ids_from_value(gen_cfg.get("eos_token_id")) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }

    // Gemma chat models end assistant turns with <end_of_turn>, which their
    // config.json typically leaves out of eos_token_id. Without it generation runs
    // past the answer into filler. Add it for the Gemma family.
    let model_type = config
        .get("model_type")
        .and_then(|v| v.as_str())
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .and_then(|v| v.as_str())
        });
    if model_type.is_some_and(|t| t.starts_with("gemma"))
        && let Some(id) = special_token_id(model_dir, "<end_of_turn>")
        && !ids.contains(&id)
    {
        ids.push(id);
    }

    if ids.is_empty() {
        ids = eos_from_tokenizer_config(model_dir);
    }
    if ids.is_empty() {
        tracing::warn!(
            "No eos_token_id found in config.json or tokenizer_config.json, generation will rely on max_tokens"
        );
    }
    ids
}

/// Harvest EOS token IDs from `tokenizer_config.json` when model configs omit
/// `eos_token_id`. A model that never signals EOS forces generation to run to
/// `max_tokens` (a very large default), pegging the GPU indefinitely. We read
/// the standard `eos_token` field first, then fall back to scanning the added
/// special tokens for a known end-of-sequence signature.
///
/// Returns empty if nothing is found, preserving the caller's warn-and-rely-on
/// `max_tokens` path. Callers only invoke this when config-derived ids are empty,
/// so a real `eos_token_id` is never overridden.
fn eos_from_tokenizer_config(model_dir: &Path) -> Vec<u32> {
    let Ok(text) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) else {
        return vec![];
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&text) else {
        return vec![];
    };

    // Primary: the standard `eos_token` field (string or {"content": ...}),
    // resolved via the existing decoder lookup.
    if let Some(content) = eos_token_field_content(&config) {
        if let Some(id) = special_token_id(model_dir, &content) {
            return vec![id];
        }
    }

    // Fallback: scan added special tokens for an end-of-sequence signature.
    config
        .get("added_tokens_decoder")
        .and_then(serde_json::Value::as_object)
        .map(|decoder| {
            decoder
                .iter()
                .filter_map(|(id, info)| {
                    let content = info.get("content").and_then(serde_json::Value::as_str)?;
                    is_eos_signature(content)
                        .then(|| id.parse::<u32>().ok())
                        .flatten()
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Extract the token-content string named by `tokenizer_config.json`'s
/// `eos_token` field, which may be a bare string or an object with `content`.
fn eos_token_field_content(config: &serde_json::Value) -> Option<String> {
    match config.get("eos_token")? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(o) => o
            .get("content")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        _ => None,
    }
}

/// A special-token content string is an end-of-sequence marker if it carries a
/// known EOS signature and is not a begin/pad/unknown/mask marker (which would
/// otherwise be mistaken for a stop).
fn is_eos_signature(content: &str) -> bool {
    let c = content.to_ascii_lowercase();
    (c.contains("end_of_text")
        || c.contains("eot")
        || c.contains("end_of_turn")
        || c.contains("im_end")
        || c == "</s>"
        || c.contains("eos"))
        && !(c.contains("bos") || c.contains("pad") || c.contains("unk") || c.contains("mask"))
}

/// Parse an `eos_token_id` JSON value (a single number or an array of numbers).
fn eos_ids_from_value(value: Option<&serde_json::Value>) -> Vec<u32> {
    match value {
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map_or_else(Vec::new, |id| vec![id]),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|val| u32::try_from(val).ok()))
            .collect(),
        _ => vec![],
    }
}

/// Resolve the id of an added special token by its `content` string, reading
/// `tokenizer_config.json`'s `added_tokens_decoder` map.
fn special_token_id(model_dir: &Path, content: &str) -> Option<u32> {
    let text = std::fs::read_to_string(model_dir.join("tokenizer_config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&text).ok()?;
    let decoder = config.get("added_tokens_decoder")?.as_object()?;
    decoder.iter().find_map(|(id, info)| {
        (info.get("content").and_then(serde_json::Value::as_str) == Some(content))
            .then(|| id.parse::<u32>().ok())
            .flatten()
    })
}

/// Detect whether a model supports thinking mode based on `model_type`.
/// Whether the model *supports* a thinking toggle (capability, not default).
///
/// The per-request default — e.g. Qwen3.6 reasons off unless asked — is decided
/// separately by `model_defaults_to_non_thinking` in the router; this only
/// answers "can it think at all".
///
/// Signals, in order:
/// 1. the chat template exposes an `enable_thinking` switch — the model
///    author's own marker, which covers Qwen3.5/3.6, `MiniCPM5`, and future
///    reasoning models without hardcoding model types; or
/// 2. a known reasoning `model_type`.
///
/// The caller additionally requires a single-token `</think>`, so a stray
/// mention can't enable thinking for a model that wasn't trained for it.
fn detect_thinking_support(model_dir: &Path) -> bool {
    if chat_template_mentions_enable_thinking(model_dir) {
        return true;
    }
    let Ok(config_str) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&config_str) else {
        return false;
    };
    // Check both top-level and nested text_config (VLM wrappers).
    let model_type = config
        .get("model_type")
        .and_then(|v| v.as_str())
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .and_then(|v| v.as_str())
        });
    matches!(
        model_type.map(higgs_models::registry::runtime_family),
        Some("qwen3_5" | "qwen3_5_moe")
    )
}

/// Whether the model's chat template references the `enable_thinking` toggle,
/// read from `chat_template.jinja` or `tokenizer_config.json`'s `chat_template`
/// (a string, or a `{name, template}` array).
fn chat_template_mentions_enable_thinking(model_dir: &Path) -> bool {
    const MARKER: &str = "enable_thinking";
    if let Ok(jinja) = std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
        return jinja.contains(MARKER);
    }
    let Ok(cfg_str) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) else {
        return false;
    };
    let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&cfg_str) else {
        return false;
    };
    let template = cfg.get("chat_template");
    if let Some(s) = template.and_then(|v| v.as_str()) {
        return s.contains(MARKER);
    }
    if let Some(arr) = template.and_then(|v| v.as_array()) {
        return arr.iter().any(|entry| {
            entry
                .get("template")
                .and_then(|t| t.as_str())
                .is_some_and(|t| t.contains(MARKER))
        });
    }
    false
}

/// Delivery target for tokens produced by [`SimpleEngine::dflash_decode`].
///
/// The draft-verify loop is written once; this trait lets the same loop feed a
/// buffered response ([`DflashBufferedSink`]) or a streaming channel
/// ([`DflashStreamSink`]) without duplicating the gate/EMA logic. Token
/// production is identical for both, so a streamed response is byte-for-byte
/// equal to the buffered one.
trait DflashSink {
    type Output;

    /// Deliver the round's tokens. `tokens` is the full sequence so far;
    /// `forced` is `Some(reason)` when the loop already knows generation ends
    /// this round (EOS / length). Returns `true` if generation should also stop
    /// because a stop sequence fired (or a streaming client disconnected).
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        engine: &SimpleEngine,
        tokens: &[u32],
        stop_sequences: &[String],
        prompt_len: u32,
        completion_len: u32,
        forced: Option<&'static str>,
    ) -> Result<bool, EngineError>;

    /// Produce the final result once the loop terminates.
    fn finish(
        self,
        engine: &SimpleEngine,
        tokens: &[u32],
        finish_reason: &str,
        prompt_len: u32,
        completion_len: u32,
    ) -> Result<Self::Output, EngineError>;

    /// Prefill done: `cached` of the `prompt_len` tokens came from the
    /// prefix cache (reported as `cached_tokens`). Paths that do not track
    /// reuse never call it and report 0.
    fn prefilled(&mut self, prompt_len: u32, cached: u32) -> Result<(), EngineError>;
}

/// Buffered sink: accumulates the full output and returns a [`GenerationOutput`].
/// Mirrors the original non-streaming `DFlash` behavior exactly.
#[derive(Default)]
struct DflashBufferedSink {
    /// Set when a stop sequence truncated the output, so `finish` returns the
    /// truncated text rather than the full decode.
    truncated: Option<String>,
    /// Prefix-cache tokens reused by the prefill (see [`DflashSink::prefilled`]).
    cached: u32,
}

impl DflashSink for DflashBufferedSink {
    type Output = GenerationOutput;

    fn emit(
        &mut self,
        engine: &SimpleEngine,
        tokens: &[u32],
        stop_sequences: &[String],
        _prompt_len: u32,
        _completion_len: u32,
        _forced: Option<&'static str>,
    ) -> Result<bool, EngineError> {
        if stop_sequences.is_empty() {
            return Ok(false);
        }
        let text = engine.decode_tokens(tokens)?;
        if let Some(truncated) = check_stop_sequences(&text, stop_sequences) {
            self.truncated = Some(truncated);
            return Ok(true);
        }
        Ok(false)
    }

    fn finish(
        self,
        engine: &SimpleEngine,
        tokens: &[u32],
        finish_reason: &str,
        prompt_len: u32,
        completion_len: u32,
    ) -> Result<GenerationOutput, EngineError> {
        let text = match self.truncated {
            Some(t) => t,
            None => engine.decode_tokens(tokens)?,
        };
        Ok(GenerationOutput {
            text,
            finish_reason: finish_reason.to_owned(),
            prompt_tokens: prompt_len,
            completion_tokens: completion_len,
            token_logprobs: None,
            reasoning_content: None,
            cached_prompt_tokens: self.cached,
        })
    }

    fn prefilled(&mut self, _prompt_len: u32, cached: u32) -> Result<(), EngineError> {
        self.cached = cached;
        Ok(())
    }
}

/// Streaming sink: emits one [`StreamingOutput`] chunk per round over the
/// channel, mirroring the MTP streaming contract (incremental text, stop-tail
/// truncation, a final `finished: true` chunk).
struct DflashStreamSink<'a> {
    sender: &'a tokio::sync::mpsc::Sender<StreamingOutput>,
    detok: IncrementalDetok,
}

impl DflashSink for DflashStreamSink<'_> {
    type Output = ();

    fn emit(
        &mut self,
        engine: &SimpleEngine,
        tokens: &[u32],
        stop_sequences: &[String],
        prompt_len: u32,
        completion_len: u32,
        forced: Option<&'static str>,
    ) -> Result<bool, EngineError> {
        let new_text = self.detok.append(&engine.tokenizer, tokens)?;
        let emitted_before = self.detok.text.len() - new_text.len();
        let (mut final_new_text, hit_stop_seq) = if stop_sequences.is_empty() {
            (new_text, false)
        } else {
            find_stop_in_tail(&self.detok.text, new_text.len(), stop_sequences).map_or(
                (new_text, false),
                |pos| {
                    let emit = self
                        .detok
                        .text
                        .get(emitted_before..pos)
                        .unwrap_or_default()
                        .to_owned();
                    (emit, true)
                },
            )
        };
        let finished = forced.is_some() || hit_stop_seq;
        // EOS / length terminate without a stop sequence: flush any buffered
        // partial bytes. A stop sequence already emitted only up to the cut.
        if finished && !hit_stop_seq {
            final_new_text.push_str(&self.detok.flush(&engine.tokenizer, tokens)?);
        }
        let finish_reason = finished.then(|| forced.unwrap_or("stop").to_owned());
        if self
            .sender
            .blocking_send(StreamingOutput {
                new_text: final_new_text,
                finished,
                finish_reason,
                prompt_tokens: prompt_len,
                completion_tokens: completion_len,
                token_logprob: None,
                prefill_progress: None,
            })
            .is_err()
        {
            // Receiver dropped (client disconnected) — stop generating.
            return Ok(true);
        }
        Ok(hit_stop_seq)
    }

    fn finish(
        self,
        _engine: &SimpleEngine,
        _tokens: &[u32],
        _finish_reason: &str,
        _prompt_len: u32,
        _completion_len: u32,
    ) -> Result<(), EngineError> {
        // The terminal `finished: true` chunk was already sent by `emit`.
        Ok(())
    }

    /// One prefill-progress event, as the AR stream sends at prefill end.
    fn prefilled(&mut self, prompt_len: u32, cached: u32) -> Result<(), EngineError> {
        // A dropped receiver is noticed by the next `emit`.
        let _ = self.sender.blocking_send(StreamingOutput {
            new_text: String::new(),
            finished: false,
            finish_reason: None,
            prompt_tokens: prompt_len,
            completion_tokens: 0,
            token_logprob: None,
            prefill_progress: Some(crate::engine::PrefillProgress {
                processed: prompt_len,
                cached,
                total: prompt_len,
            }),
        });
        Ok(())
    }
}

/// Clover `LowConfidence` block-diffusion settings resolved at load.
#[derive(Debug, Clone)]
struct CloverDiffusion {
    block_size: usize,
    trained_block_size: usize,
    threshold: f32,
    mask_token_id: u32,
    pad_token_id: Option<u32>,
    /// Pack `generation_config.json` penalties: the diffusion-mode defaults.
    penalties: higgs_models::clover::CloverPenalties,
}

fn read_pad_token_id(model_dir: &Path) -> Option<u32> {
    let text = std::fs::read_to_string(model_dir.join("generation_config.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    u32::try_from(value.get("pad_token_id")?.as_u64()?).ok()
}

/// Host-side timing of the three self-speculation phases. `sync_draft`
/// (`HIGGS_CLOVER_SPEC_TRACE=1`) evaluates each draft before the verify so the
/// drafter's own cost is visible; it costs the draft/verify overlap, so it is
/// a diagnostic, not the production schedule.
struct TimedSpec<M> {
    inner: M,
    sync_draft: bool,
    /// Draft, verify, keep.
    phases: [std::time::Duration; 3],
}

impl<M> TimedSpec<M> {
    const fn new(inner: M, sync_draft: bool) -> Self {
        Self {
            inner,
            sync_draft,
            phases: [std::time::Duration::ZERO; 3],
        }
    }

    fn phases_ms(&self) -> [f64; 3] {
        self.phases.map(|d| d.as_secs_f64() * 1e3)
    }
}

impl<M: higgs_models::clover::SpecModel> higgs_models::clover::SpecModel for TimedSpec<M> {
    fn draft(&mut self, pending: u32, max: usize) -> Result<Array, mlx_rs::error::Exception> {
        let t = std::time::Instant::now();
        let drafts = self.inner.draft(pending, max)?;
        if self.sync_draft {
            eval([&drafts])?;
        }
        self.phases[0] += t.elapsed();
        Ok(drafts)
    }

    fn verify(
        &mut self,
        tokens: &Array,
        penalize: &higgs_models::clover::Penalize<'_>,
    ) -> Result<Vec<u32>, mlx_rs::error::Exception> {
        let t = std::time::Instant::now();
        let next = self.inner.verify(tokens, penalize)?;
        self.phases[1] += t.elapsed();
        Ok(next)
    }

    fn keep(&mut self, n: usize) -> Result<(), mlx_rs::error::Exception> {
        let t = std::time::Instant::now();
        self.inner.keep(n)?;
        self.phases[2] += t.elapsed();
        Ok(())
    }
}

impl SimpleEngine {
    /// Override the Clover diffusion block size / threshold (per-model config
    /// `clover_block_size` / `clover_threshold`). No-op for other models.
    ///
    /// # Errors
    /// Returns an error when the block size does not divide the trained block
    /// size or the threshold is outside `[0, 1]`.
    pub fn set_clover_overrides(
        &mut self,
        block_size: Option<usize>,
        threshold: Option<f32>,
    ) -> Result<(), EngineError> {
        let Some(clover) = self.clover.as_mut() else {
            return Ok(());
        };
        if let Some(block) = block_size {
            if block == 0 || clover.trained_block_size % block != 0 {
                return Err(EngineError::Generation(format!(
                    "clover_block_size {block} must divide the trained block size {}",
                    clover.trained_block_size
                )));
            }
            clover.block_size = block;
        }
        if let Some(value) = threshold {
            if !(0.0..=1.0).contains(&value) {
                return Err(EngineError::Generation(format!(
                    "clover_threshold {value} must be in [0, 1]"
                )));
            }
            clover.threshold = value;
        }
        Ok(())
    }

    /// Block diffusion runs only on Clover checkpoints, for plain text
    /// requests without constraints or logprobs.
    const fn diffusion_eligible(&self, constrained: bool, images: bool, logprobs: bool) -> bool {
        self.clover.is_some() && !constrained && !images && !logprobs
    }

    /// Clover `LowConfidence` block diffusion (`speculation = "diffusion"`).
    ///
    /// Cold prefill (states only), then [`higgs_models::clover::block_decode`]
    /// with block-level delivery through `sink`. Response penalties default to
    /// the pack's `generation_config.json`; request `presence_penalty`,
    /// `frequency_penalty` and `repetition_penalty` override them. The prefix
    /// cache, `PFlash` and thinking budgets are not applied in this mode.
    #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
    fn diffusion_decode<S: DflashSink>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        mut sink: S,
    ) -> Result<S::Output, EngineError> {
        let request_t0 = std::time::Instant::now();
        let clover = self
            .clover
            .as_ref()
            .ok_or_else(|| EngineError::Generation("Clover diffusion state missing".to_owned()))?;
        let prompt_len = Self::prompt_len(prompt_tokens)?;
        let mut penalties = clover.penalties.clone();
        if let Some(p) = params.presence_penalty {
            penalties.presence = p;
        }
        if let Some(p) = params.frequency_penalty {
            penalties.frequency = p;
        }
        if let Some(p) = params.repetition_penalty {
            penalties.repetition = p;
        }
        let cfg = higgs_models::clover::BlockDecodeConfig {
            block_size: clover.block_size,
            threshold: clover.threshold,
            mask_token_id: clover.mask_token_id,
            max_new_tokens: usize::try_from(max_tokens).unwrap_or(usize::MAX),
            eos_token_ids: self.eos_token_ids.clone(),
            pad_token_id: clover.pad_token_id,
            penalties,
            sampling: params.clone(),
        };

        let mut model = lock_or_recover(&self.model);
        let mut mlx_gate = RequestMlxExecution::acquire();
        let mut cache = model
            .make_cache_with_config(self.kv_cache_config)
            .map_err(EngineError::Mlx)?;
        let n = i32::try_from(prompt_tokens.len())
            .map_err(|_| EngineError::Generation("prompt length overflows i32".to_owned()))?;
        let prompt = Array::from_slice(prompt_tokens, &[1, n]);
        let logits = model
            .forward_chunked(
                &prompt,
                &mut cache,
                self.tuning.chunked_prefill_chunk_size(),
            )
            .map_err(EngineError::Mlx)?;
        let mut targets = vec![&logits];
        targets.extend(cache.eval_targets());
        eval(targets).map_err(EngineError::Mlx)?;
        let vocab = logits.shape().last().copied().unwrap_or(0);
        let prefill_elapsed = request_t0.elapsed();
        mlx_gate.begin_decode();
        let mut tokens: Vec<u32> = Vec::new();
        let mut sink_error = None;
        let mut emit = |emitted: &[u32]| {
            tokens.extend_from_slice(emitted);
            let forced = if emitted
                .last()
                .is_some_and(|t| self.eos_token_ids.contains(t))
            {
                Some("stop")
            } else if tokens.len() >= cfg.max_new_tokens {
                Some("length")
            } else {
                None
            };
            let completion = Self::completion_len(&tokens).unwrap_or(u32::MAX);
            match sink.emit(
                self,
                &tokens,
                stop_sequences,
                prompt_len,
                completion,
                forced,
            ) {
                Ok(stop) => stop,
                Err(error) => {
                    sink_error = Some(error);
                    true
                }
            }
        };
        let mut blocks = higgs_models::clover::AnyModelBlocks {
            model: &mut model,
            cache: &mut cache,
        };
        let out = higgs_models::clover::block_decode(&cfg, vocab, &mut blocks, &mut emit)
            .map_err(EngineError::Mlx)?;
        if let Some(error) = sink_error {
            return Err(error);
        }
        let decode_elapsed = request_t0.elapsed().saturating_sub(prefill_elapsed);
        let passes: usize = out.passes_per_block.iter().sum();
        let decode_s = decode_elapsed.as_secs_f64();
        tracing::info!(
            completion_tokens = out.tokens.len(),
            blocks = out.passes_per_block.len(),
            passes,
            tokens_per_pass = format!("{:.2}", out.tokens.len() as f64 / passes.max(1) as f64),
            passes_per_block = ?out.passes_per_block,
            tok_per_sec = format!("{:.1}", out.tokens.len() as f64 / decode_s.max(1e-9)),
            prefill_ms = format!("{:.1}", prefill_elapsed.as_secs_f64() * 1e3),
            decode_ms = format!("{:.1}", decode_s * 1e3),
            block_size = cfg.block_size,
            threshold = cfg.threshold,
            "Diffusion generation complete"
        );
        let finish_reason = if out.hit_eos || out.stopped_by_caller {
            "stop"
        } else {
            "length"
        };
        let completion = Self::completion_len(&out.tokens)?;
        sink.finish(self, &out.tokens, finish_reason, prompt_len, completion)
    }
}

/// A loaded `DFlash` drafter with the request-local context it is primed into
/// and the target layers it taps.
type SelfSpecDrafter<'a> = (&'a mut DFlashDrafter, &'a mut DFlashCache, &'a [usize]);

impl SimpleEngine {
    /// Clover's pack penalties (`generation_config.json`) as the request
    /// defaults, so every decode path runs the model card's controls; request
    /// values override them. Other models pass through.
    fn with_pack_penalties<'a>(&self, params: &'a SamplingParams) -> Cow<'a, SamplingParams> {
        let Some(clover) = &self.clover else {
            return Cow::Borrowed(params);
        };
        let pack = &clover.penalties;
        let mut params = params.clone();
        params.presence_penalty.get_or_insert(pack.presence);
        params.frequency_penalty.get_or_insert(pack.frequency);
        params.repetition_penalty.get_or_insert(pack.repetition);
        Cow::Owned(params)
    }

    /// Self-speculation penalties: the pack's ramps with the request's
    /// presence / frequency / repetition. The think-end ramp needs an open
    /// `<think>`: without thinking the template already closed it.
    fn clover_spec_penalties(
        &self,
        params: &SamplingParams,
        enable_thinking: bool,
    ) -> higgs_models::clover::CloverPenalties {
        let mut p = self
            .clover
            .as_ref()
            .map(|c| c.penalties.clone())
            .unwrap_or_default();
        if let Some(v) = params.presence_penalty {
            p.presence = v;
        }
        if let Some(v) = params.frequency_penalty {
            p.frequency = v;
        }
        if let Some(v) = params.repetition_penalty {
            p.repetition = v;
        }
        if !enable_thinking {
            p.think_end_bias = 0.0;
        }
        p
    }

    /// Self-speculation drafts with the loaded `DFlash` drafter when there is
    /// one (`HIGGS_CLOVER_SPEC_DRAFTER=preview` keeps the block preview).
    fn self_spec_dflash(&self) -> Option<&DFlashState> {
        self.dflash.as_ref().filter(|d| {
            !d.is_dspark
                && std::env::var("HIGGS_CLOVER_SPEC_DRAFTER")
                    .ok()
                    .is_none_or(|v| v != "preview")
        })
    }

    /// One stock forward of `tokens`: with a drafter, the chunked tap prefill
    /// that primes its context and returns the last chunk's taps; otherwise
    /// the plain chunked prefill. Returns the logits of the last position.
    fn self_spec_forward(
        &self,
        model: &mut AnyModel,
        cache: &mut AnyCache,
        tokens: &[u32],
        drafter: &mut Option<SelfSpecDrafter<'_>>,
    ) -> Result<(Array, Vec<Array>), EngineError> {
        match drafter.as_mut() {
            Some((drafter, draft_cache, tap_layers)) => self.dflash_prefill_with_taps(
                model,
                cache,
                drafter,
                draft_cache,
                tokens,
                tap_layers,
            ),
            None => {
                let n = i32::try_from(tokens.len()).map_err(|_| {
                    EngineError::Generation("prompt length overflows i32".to_owned())
                })?;
                let logits = model
                    .forward_chunked(
                        &Array::from_slice(tokens, &[1, n]),
                        cache,
                        self.tuning.chunked_prefill_chunk_size(),
                    )
                    .map_err(EngineError::Mlx)?;
                let mut targets = vec![&logits];
                targets.extend(cache.eval_targets());
                eval(targets).map_err(EngineError::Mlx)?;
                Ok((logits, Vec::new()))
            }
        }
    }

    /// Stock (non-fast-rows) prefill of `prepared.actual_prompt_tokens` onto
    /// `prepared.cache`: the request-local copy of a reused prefix, or a
    /// fresh cache. With `store`, a hybrid cache is snapshotted into
    /// `prepared.stored_clone` at the same block-aligned conversation
    /// boundary as `run_prefill_evaluation`, so the radix entry holds stock
    /// rows only. The drafter, when present, is primed with every tap row
    /// except the last chunk's, which are returned pending for its first
    /// draft.
    fn self_spec_stock_prefill(
        &self,
        prompt_tokens: &[u32],
        prepared: &mut PreparedGeneration<'_>,
        generation_suffix: &[u32],
        store: bool,
        checkpoint_id: Option<&str>,
        mut drafter: Option<SelfSpecDrafter<'_>>,
    ) -> Result<(Array, Vec<Array>), EngineError> {
        if store {
            self.store_preamble_checkpoint(
                prompt_tokens,
                generation_suffix,
                prepared,
                checkpoint_id,
                &mut drafter,
            )?;
        }
        let is_hybrid = matches!(prepared.cache, AnyCache::Hybrid(_));
        let split_at = if store && is_hybrid {
            exact_generation_body(&prepared.actual_prompt_tokens, generation_suffix)
                .map_or(0, |body| hybrid_checkpoint_boundary(body.len()))
        } else {
            0
        };
        let (body, tail) = prepared.actual_prompt_tokens.split_at(split_at);
        if !body.is_empty() {
            let (_, taps) = self.self_spec_forward(
                &mut prepared.model,
                &mut prepared.cache,
                body,
                &mut drafter,
            )?;
            if let Some((drafter, draft_cache, _)) = drafter.as_mut()
                && !taps.is_empty()
            {
                drafter
                    .prime_taps(&taps, draft_cache)
                    .map_err(EngineError::Mlx)?;
            }
            // Snapshot before the generation suffix: the stored entry must end
            // at the recurring conversation boundary (see `run_prefill_evaluation`).
            prepared.stored_clone = Some(prepared.cache.deep_clone());
        }
        self.self_spec_forward(&mut prepared.model, &mut prepared.cache, tail, &mut drafter)
    }

    /// Self-speculative decode on a prefilled request-local state. `logits`
    /// are the prefill's last-position logits and `taps` the drafter's
    /// pending tap rows (empty without a drafter). Verified tokens go to
    /// `sink` as they are kept; the caller finishes the sink.
    #[allow(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    fn self_spec_run<S: DflashSink>(
        &self,
        model: &mut AnyModel,
        cache: &mut AnyCache,
        drafter: Option<(&mut DFlashDrafter, DFlashCache)>,
        taps: Vec<Array>,
        logits: &Array,
        penalties: higgs_models::clover::CloverPenalties,
        max_tokens: u32,
        stop_sequences: &[String],
        prompt_len: u32,
        cached_prompt_tokens: u32,
        prefill_elapsed: std::time::Duration,
        sink: &mut S,
    ) -> Result<(higgs_models::clover::SelfSpecOutput, &'static str), EngineError> {
        let decode_t0 = std::time::Instant::now();
        let clover = self
            .clover
            .as_ref()
            .ok_or_else(|| EngineError::Generation("Clover diffusion state missing".to_owned()))?;
        let with_drafter = drafter.is_some();
        let vocab = logits.shape().last().copied().unwrap_or(0);
        let first = mlx_rs::ops::indexing::argmax_axis(&logits.reshape(&[-1, vocab])?, -1, None)
            .and_then(|a| a.as_dtype(mlx_rs::Dtype::Uint32))
            .map_err(EngineError::Mlx)?;
        eval([&first]).map_err(EngineError::Mlx)?;
        let first = *first
            .as_slice::<u32>()
            .last()
            .ok_or_else(|| EngineError::Generation("empty prefill logits".to_owned()))?;
        let max_new_tokens = usize::try_from(max_tokens).unwrap_or(usize::MAX);
        let spec_cfg = higgs_models::clover::SelfSpecConfig {
            max_new_tokens,
            eos_token_ids: self.eos_token_ids.clone(),
            // ponytail: A/B knob fixes the block; adaptive otherwise. A
            // preview block must divide the trained block; a drafter block
            // need not.
            rows: std::env::var("HIGGS_CLOVER_SPEC_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&r: &usize| r >= 2 && (with_drafter || clover.trained_block_size % r == 0))
                .map_or_else(
                    || {
                        if with_drafter {
                            higgs_models::clover::DFLASH_ROWS.to_vec()
                        } else {
                            higgs_models::clover::PREVIEW_ROWS.to_vec()
                        }
                    },
                    |r| vec![r],
                ),
            cycle_base_rows: if with_drafter {
                higgs_models::clover::DFLASH_CYCLE_BASE_ROWS
            } else {
                higgs_models::clover::PREVIEW_CYCLE_BASE_ROWS
            },
            penalties,
            vocab,
            pad_token_id: clover.pad_token_id,
        };
        let trace = std::env::var("HIGGS_CLOVER_SPEC_TRACE").is_ok_and(|v| v == "1");

        let mut tokens: Vec<u32> = Vec::new();
        let mut sink_error = None;
        let mut emit = |emitted: &[u32]| {
            tokens.extend_from_slice(emitted);
            let forced = if emitted
                .last()
                .is_some_and(|t| self.eos_token_ids.contains(t))
            {
                Some("stop")
            } else if tokens.len() >= max_new_tokens {
                Some("length")
            } else {
                None
            };
            let completion = Self::completion_len(&tokens).unwrap_or(u32::MAX);
            match sink.emit(
                self,
                &tokens,
                stop_sequences,
                prompt_len,
                completion,
                forced,
            ) {
                Ok(stop) => stop,
                Err(error) => {
                    sink_error = Some(error);
                    true
                }
            }
        };
        let (out, phases) = match drafter {
            Some((drafter, draft_cache)) => {
                let mask = self
                    .dflash
                    .as_ref()
                    .and_then(|d| u32::try_from(d.mask_token_id).ok())
                    .ok_or_else(|| {
                        EngineError::Generation("drafter mask token id overflow".to_owned())
                    })?;
                let spec = higgs_models::clover::DFlashSpec::new(
                    model,
                    cache,
                    drafter,
                    draft_cache,
                    taps,
                    mask,
                )
                .map_err(EngineError::Mlx)?;
                let mut timed = TimedSpec::new(spec, trace);
                let out =
                    higgs_models::clover::self_spec_decode(&spec_cfg, first, &mut timed, &mut emit)
                        .map_err(EngineError::Mlx)?;
                (out, timed.phases_ms())
            }
            None => {
                let spec =
                    higgs_models::clover::AnyModelSpec::new(model, cache, clover.mask_token_id);
                let mut timed = TimedSpec::new(spec, trace);
                let out =
                    higgs_models::clover::self_spec_decode(&spec_cfg, first, &mut timed, &mut emit)
                        .map_err(EngineError::Mlx)?;
                (out, timed.phases_ms())
            }
        };
        if let Some(error) = sink_error {
            return Err(error);
        }
        let decode_s = decode_t0.elapsed().as_secs_f64();
        let per_cycle = |ms: f64| format!("{:.2}", ms / out.cycles.max(1) as f64);
        tracing::info!(
            drafter = if with_drafter { "dflash" } else { "preview" },
            completion_tokens = out.tokens.len(),
            cycles = out.cycles,
            wide_cycles = out.wide_cycles,
            tokens_per_cycle = format!(
                "{:.2}",
                out.tokens.len().saturating_sub(1) as f64 / out.cycles.max(1) as f64
            ),
            tok_per_sec = format!("{:.1}", out.tokens.len() as f64 / decode_s.max(1e-9)),
            prompt_tokens = prompt_len,
            cached_prompt_tokens,
            prefill_ms = format!("{:.1}", prefill_elapsed.as_secs_f64() * 1e3),
            decode_ms = format!("{:.1}", decode_s * 1e3),
            draft_ms_per_cycle = per_cycle(phases[0]),
            verify_ms_per_cycle = per_cycle(phases[1]),
            keep_ms_per_cycle = per_cycle(phases[2]),
            "Self-spec generation complete"
        );
        let finish_reason = if out.hit_eos || out.stopped_by_caller {
            "stop"
        } else {
            "length"
        };
        Ok((out, finish_reason))
    }

    /// Clover self-speculation (`speculation = "self_spec"`, greedy).
    ///
    /// The AR path's radix prefix lookup materializes a request-local copy of
    /// the longest stock prefix; the remaining suffix is stock-prefilled (with
    /// drafter taps when the `DFlash` drafter drafts) and the entry is stored
    /// exactly as the AR path stores it, before the first verify. Decode then
    /// runs [`higgs_models::clover::self_spec_decode`] on the local copy: its
    /// fast-rows verify rows are not append-stable and never reach the shared
    /// cache. `PFlash` and thinking budgets are not applied in this mode; the pack's
    /// think-end ramp bounds thinking instead.
    #[allow(clippy::too_many_arguments)]
    fn self_spec_generate<S: DflashSink>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        stop_sequences: &[String],
        enable_thinking: bool,
        penalties: higgs_models::clover::CloverPenalties,
        checkpoint_id: Option<&str>,
        allow_prefix_cache: bool,
        mut sink: S,
    ) -> Result<S::Output, EngineError> {
        let request_t0 = std::time::Instant::now();
        let prompt_len = Self::prompt_len(prompt_tokens)?;
        let generation_suffix = self.gen_prompt_suffixes.for_request(enable_thinking);
        let store = cache_policy_allows_prefix_cache(allow_prefix_cache);
        let mut prepared =
            self.prepare_generation(prompt_tokens, None, checkpoint_id, allow_prefix_cache)?;
        let dflash = self.self_spec_dflash();
        let mut drafter = dflash.map(|d| lock_or_recover(&d.drafter));
        let mut draft_cache = drafter.as_ref().map(|d| d.make_cache());
        let prefill_drafter = match (dflash, drafter.as_deref_mut(), draft_cache.as_mut()) {
            (Some(dflash), Some(drafter), Some(draft_cache)) => {
                Some((drafter, draft_cache, dflash.tap_layers.as_slice()))
            }
            _ => None,
        };
        let (logits, taps) = self.self_spec_stock_prefill(
            prompt_tokens,
            &mut prepared,
            generation_suffix,
            store,
            checkpoint_id,
            prefill_drafter,
        )?;
        if store {
            self.store_prefix_cache_after_prefill(
                prompt_tokens,
                generation_suffix,
                &prepared,
                checkpoint_id,
            )?;
        }
        maybe_clear_mlx_cache(
            self.tuning.clear_cache_after_prefill(),
            "simple_post_prefill",
        );
        let prefill_elapsed = request_t0.elapsed();
        prepared._mlx_gate.begin_decode();
        let decode_drafter = match (drafter.as_deref_mut(), draft_cache) {
            (Some(drafter), Some(draft_cache)) => Some((drafter, draft_cache)),
            _ => None,
        };
        sink.prefilled(prompt_len, prepared.reused_prefix_tokens)?;
        let (out, finish_reason) = self.self_spec_run(
            &mut prepared.model,
            &mut prepared.cache,
            decode_drafter,
            taps,
            &logits,
            penalties,
            max_tokens,
            stop_sequences,
            prompt_len,
            prepared.reused_prefix_tokens,
            prefill_elapsed,
            &mut sink,
        )?;
        let completion = Self::completion_len(&out.tokens)?;
        sink.finish(self, &out.tokens, finish_reason, prompt_len, completion)
    }

    /// Retain the stock prompt boundary of a self-spec session turn: a deep
    /// clone of the prefilled cache taken before the live cache receives
    /// fast-rows verify rows, compressed per the retention policy and keyed by
    /// the full prompt. The completion is not retained; the next turn
    /// stock-prefills it as part of its suffix.
    fn retain_self_spec_prompt_state(
        &self,
        session_id: u64,
        prepared: &PreparedGeneration<'_>,
        prompt_tokens: &[u32],
    ) {
        let Ok(boundary) = i32::try_from(prompt_tokens.len()) else {
            tracing::warn!(
                session_id,
                "Retained session boundary exceeds i32; dropping session retention"
            );
            return;
        };
        let mut cache = match prepared.cache.try_deep_clone() {
            Ok(cache) => cache,
            Err(error) => {
                tracing::warn!(session_id, error = %error, "Failed to clone self-spec prompt state");
                return;
            }
        };
        if let Err(error) = cache.validate_absolute_boundary(boundary) {
            tracing::warn!(
                session_id,
                error = %error,
                expected = boundary,
                "Self-spec prompt cache is misaligned; dropping session retention"
            );
            return;
        }
        let retained_storage = retained_kv_storage(self.kv_cache_config, prompt_tokens.len());
        let mut cap_exempt = false;
        if retained_storage != RetainedKvStorage::Dense {
            match cache.quantize_for_retention(self.kv_cache_config) {
                Ok(layers) if layers > 0 => {
                    cap_exempt = retained_storage == RetainedKvStorage::TurboQuantOverCap;
                }
                Ok(_) => {}
                Err(error) => tracing::warn!(
                    session_id,
                    error = %error,
                    "Failed to TurboQuant-compress retained KV; retaining dense"
                ),
            }
        }
        match RetainedState::target_only(cache, prompt_tokens.to_vec(), &prepared._mlx_gate) {
            Ok(state) => self.stash_retained(session_id, state, cap_exempt),
            Err(error) => tracing::warn!(
                session_id,
                error = %error,
                "Failed to evaluate and key retained self-spec prompt state"
            ),
        }
    }

    /// Retained-session turn decoded self-speculatively.
    ///
    /// Forks the session's stock state (falling back to the radix lookup like
    /// the AR path), stock-prefills the suffix, publishes the prompt boundary
    /// (stock rows only) as the session's new state, then self-spec decodes on
    /// the request-local copy. Session prompts are retained whole, so the
    /// previous reply is re-prefilled by the next turn.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn generate_continued_self_spec_locked(
        &self,
        session_id: u64,
        prompt_tokens: &[u32],
        max_tokens: u32,
        enable_thinking: bool,
        penalties: higgs_models::clover::CloverPenalties,
        sender: Option<&tokio::sync::mpsc::Sender<StreamingOutput>>,
        continuation_policy: SessionContinuationPolicy,
        mut acceptance: Option<SessionStreamAcceptance>,
        timing: bool,
        total_start: std::time::Instant,
    ) -> Result<SessionGeneration, EngineError> {
        let total = u32::try_from(prompt_tokens.len())
            .map_err(|_| EngineError::Generation("prompt too long".to_owned()))?;
        let (mut prepared, prefilled, continued) = {
            let model = self
                .model
                .lock()
                .map_err(|e| EngineError::Generation(format!("Model lock poisoned: {e}")))?;
            let mlx_gate = RequestMlxExecution::acquire();
            let forked = match self.fork_target_continuable(
                session_id,
                prompt_tokens,
                SessionRunMode::Generation,
                &mlx_gate,
            ) {
                Ok(forked) => forked,
                Err(error) => {
                    tracing::warn!(
                        session_id,
                        error = %error,
                        "retained target session could not be forked; cold-prefilling"
                    );
                    None
                }
            };
            if continuation_policy == SessionContinuationPolicy::RequireContinuation
                && forked.is_none()
            {
                if let Some(acceptance) = acceptance.take() {
                    let _ = acceptance.send(Err(session_id));
                }
                self.cache_metrics
                    .required_continuation_misses
                    .fetch_add(1, Ordering::Relaxed);
                return Err(EngineError::RetainedSessionUnavailable(session_id));
            }
            if let Some((cache, prior)) = forked {
                let suffix: Vec<u32> = prompt_tokens.get(prior..).unwrap_or_default().to_vec();
                let prefilled = u32::try_from(suffix.len()).unwrap_or(u32::MAX);
                let prompt_array = Array::from(suffix.as_slice()).index(NewAxis);
                let prepared = PreparedGeneration {
                    model,
                    cache,
                    actual_prompt_tokens: suffix,
                    prompt_array,
                    prompt_len: total,
                    image_batch: None,
                    reused_prefix_tokens: u32::try_from(prior).unwrap_or(u32::MAX),
                    stored_clone: None,
                    _mlx_gate: mlx_gate,
                };
                (prepared, prefilled, true)
            } else {
                drop(model);
                drop(mlx_gate);
                let prepared = self.prepare_generation(prompt_tokens, None, None, true)?;
                let prefilled =
                    u32::try_from(prepared.actual_prompt_tokens.len()).unwrap_or(u32::MAX);
                (prepared, prefilled, false)
            }
        };
        record_request_execution(
            if continued {
                RequestExecutionPath::RetainedSuffix
            } else if prepared.actual_prompt_tokens.len() < prompt_tokens.len() {
                RequestExecutionPath::RadixHit
            } else {
                RequestExecutionPath::Cold
            },
            u64::from(total),
            u64::from(prefilled),
        );
        if let Some(acceptance) = acceptance.take() {
            let _ = acceptance.send(Ok(()));
        }
        if continued {
            self.cache_metrics
                .continuations
                .fetch_add(1, Ordering::Relaxed);
            self.cache_metrics.prefill_saved_tokens.fetch_add(
                u64::from(total.saturating_sub(prefilled)),
                Ordering::Relaxed,
            );
        }
        if let Some(sender) = sender {
            let cached = if continued {
                total.saturating_sub(prefilled)
            } else {
                0
            };
            send_session_stream_output(
                sender,
                StreamingOutput {
                    new_text: String::new(),
                    finished: false,
                    finish_reason: None,
                    prompt_tokens: total,
                    completion_tokens: 0,
                    token_logprob: None,
                    prefill_progress: Some(crate::engine::PrefillProgress {
                        processed: cached,
                        cached,
                        total,
                    }),
                },
            )?;
        }

        let prefill_start = std::time::Instant::now();
        let dflash = self.self_spec_dflash();
        let mut drafter = dflash.map(|d| lock_or_recover(&d.drafter));
        let mut draft_cache = drafter.as_ref().map(|d| d.make_cache());
        let prefill_drafter = match (dflash, drafter.as_deref_mut(), draft_cache.as_mut()) {
            (Some(dflash), Some(drafter), Some(draft_cache)) => {
                Some((drafter, draft_cache, dflash.tap_layers.as_slice()))
            }
            _ => None,
        };
        // Same cooperative prefill boundary as the AR session path: a stop or
        // a disconnected client aborts between chunks, leaving the previously
        // published session intact.
        let prefill_sink = sender.map(install_retained_prefill_cancellation_sink);
        let (logits, taps) = self
            .self_spec_stock_prefill(
                prompt_tokens,
                &mut prepared,
                self.gen_prompt_suffixes.for_request(enable_thinking),
                false,
                None,
                prefill_drafter,
            )
            .map_err(|error| {
                let stop = crate::stop::generation_stop();
                map_streaming_prefill_error(error, stop.as_ref())
            })?;
        drop(prefill_sink);
        maybe_clear_mlx_cache(
            self.tuning.clear_cache_after_prefill(),
            "simple_post_prefill",
        );
        let prefill_elapsed = prefill_start.elapsed();
        // Publish before decode: the live cache is about to receive fast-rows
        // verify rows, and a cancelled turn still leaves this stock boundary.
        let retain_start = std::time::Instant::now();
        self.retain_self_spec_prompt_state(session_id, &prepared, prompt_tokens);
        let retain_elapsed = retain_start.elapsed();

        prepared._mlx_gate.begin_decode();
        let decode_drafter = match (drafter.as_deref_mut(), draft_cache) {
            (Some(drafter), Some(draft_cache)) => Some((drafter, draft_cache)),
            _ => None,
        };
        let decode_start = std::time::Instant::now();
        let (out, finish_reason) = match sender {
            Some(sender) => {
                let mut sink = DflashStreamSink {
                    sender,
                    detok: IncrementalDetok::new(
                        String::new(),
                        0,
                        std::sync::Arc::clone(&self.decode_skip_ids),
                    ),
                };
                let run = self.self_spec_run(
                    &mut prepared.model,
                    &mut prepared.cache,
                    decode_drafter,
                    taps,
                    &logits,
                    penalties,
                    max_tokens,
                    &[],
                    total,
                    prepared.reused_prefix_tokens,
                    prefill_elapsed,
                    &mut sink,
                )?;
                let completion = Self::completion_len(&run.0.tokens)?;
                sink.finish(self, &run.0.tokens, run.1, total, completion)?;
                run
            }
            None => self.self_spec_run(
                &mut prepared.model,
                &mut prepared.cache,
                decode_drafter,
                taps,
                &logits,
                penalties,
                max_tokens,
                &[],
                total,
                prepared.reused_prefix_tokens,
                prefill_elapsed,
                &mut DflashBufferedSink::default(),
            )?,
        };
        let decode_elapsed = decode_start.elapsed();
        drop(drafter);
        drop(prepared);

        #[allow(clippy::print_stderr)] // env-gated diagnostic
        if timing {
            eprintln!(
                "DIAG session-timing: route=self_spec continued={continued} prompt={total} prefilled={prefilled} generated={} prefill={prefill_elapsed:.2?} decode={decode_elapsed:.2?} retain_eval={retain_elapsed:.2?} total={:.2?}",
                out.tokens.len(),
                total_start.elapsed()
            );
        }
        tracing::info!(
            session_id,
            continued,
            prompt_tokens = total,
            prefilled_tokens = prefilled,
            prefill_saved = total.saturating_sub(prefilled),
            "cache-resident turn"
        );
        Ok(SessionGeneration {
            text: self.decode_tokens(&out.tokens)?,
            completion_tokens: u32::try_from(out.tokens.len()).unwrap_or(u32::MAX),
            finish_reason: finish_reason.to_owned(),
            prompt_tokens: total,
            prefilled_tokens: prefilled,
            outcome: if continued {
                SessionOutcome::Continued
            } else {
                SessionOutcome::ExactBootstrap
            },
            continued,
        })
    }
}

impl SimpleEngine {
    /// Buffered native VarLoop 2DSD generation. The decoder verifies each
    /// target transition canonically, so emitted greedy tokens remain exactly
    /// target-authoritative while grouped verification parity is still pending.
    fn generate_inkling2_2dsd(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        stop_sequences: &[String],
    ) -> Result<GenerationOutput, EngineError> {
        const DRAFT_CAP: usize = 3;

        let prompt_len = Self::prompt_len(prompt_tokens)?;
        let state = self
            .inkling2_2dsd
            .as_ref()
            .ok_or_else(|| EngineError::Generation("Inkling 2DSD state missing".to_owned()))?;
        let mut model = lock_or_recover(&self.model);
        let AnyModel::Inkling2(target) = &mut *model else {
            return Err(EngineError::Generation(
                "Inkling 2DSD target is not Inkling2".to_owned(),
            ));
        };
        let _mlx_gate = RequestMlxExecution::acquire();
        let mut drafter = lock_or_recover(&state.drafter);
        let chunk_size = usize::try_from(self.tuning.chunked_prefill_chunk_size())
            .map_err(|_| EngineError::Generation("invalid Inkling prefill chunk size".to_owned()))?;
        let (mut decode, first) = Inkling2DsdDecode::prefill(
            target,
            &mut drafter,
            prompt_tokens,
            chunk_size,
        )
        .map_err(EngineError::Mlx)?;
        let limit = usize::try_from(max_tokens).unwrap_or(usize::MAX);
        let mut tokens = Vec::new();
        let mut batch = vec![first];
        let mut truncated = None;
        let mut finish_reason = "length";
        let (mut rounds, mut proposed, mut accepted) = (0usize, 0usize, 0usize);

        'generate: loop {
            for token in batch.drain(..) {
                tokens.push(token);
                if self.eos_token_ids.contains(&token) {
                    finish_reason = "stop";
                    break 'generate;
                }
                if !stop_sequences.is_empty()
                    && let Some(text) = check_stop_sequences(&self.decode_tokens(&tokens)?, stop_sequences)
                {
                    truncated = Some(text);
                    finish_reason = "stop";
                    break 'generate;
                }
                if tokens.len() >= limit {
                    break 'generate;
                }
            }
            let pending = tokens.last().copied().ok_or_else(|| {
                EngineError::Generation("Inkling 2DSD emitted no token".to_owned())
            })?;
            // One emitted token is always the verifier's successor.
            let cap = DRAFT_CAP.min(limit.saturating_sub(tokens.len() + 1));
            let round = decode.step(target, &mut drafter, pending, cap)
                .map_err(EngineError::Mlx)?;
            rounds += 1;
            proposed += round.proposed;
            accepted += round.accepted;
            batch = round.tokens;
        }
        tracing::debug!(rounds, proposed, accepted, "Native Inkling 2DSD completed");
        Ok(GenerationOutput {
            text: match truncated {
                Some(text) => text,
                None => self.decode_tokens(&tokens)?,
            },
            finish_reason: finish_reason.to_owned(),
            prompt_tokens: prompt_len,
            completion_tokens: Self::completion_len(&tokens)?,
            token_logprobs: None,
            reasoning_content: None,
            cached_prompt_tokens: 0,
        })
    }

    /// Buffered `DFlash` generation (non-streaming response path).
    fn generate_dflash_inner(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        enable_thinking: bool,
        thinking_budget: u32,
        compressed_prefill: Option<&SurvivalPlan>,
    ) -> Result<GenerationOutput, EngineError> {
        self.dflash_decode(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            enable_thinking,
            thinking_budget,
            compressed_prefill,
            DflashBufferedSink::default(),
        )
    }

    /// Streaming `DFlash` generation: same draft-verify loop, tokens delivered
    /// chunk-by-chunk over `sender` as they are accepted.
    fn generate_dflash_streaming(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        params: &SamplingParams,
        stop_sequences: &[String],
        sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
        enable_thinking: bool,
        thinking_budget: u32,
        compressed_prefill: Option<&SurvivalPlan>,
    ) -> Result<(), EngineError> {
        let detok = IncrementalDetok::new(
            String::new(),
            0,
            std::sync::Arc::clone(&self.decode_skip_ids),
        );
        self.dflash_decode(
            prompt_tokens,
            max_tokens,
            params,
            stop_sequences,
            enable_thinking,
            thinking_budget,
            compressed_prefill,
            DflashStreamSink { sender, detok },
        )
    }
}

fn observe_streaming_prefill_boundary(
    stop: Option<&crate::stop::GenerationStop>,
    client_closed: bool,
) -> Result<(), higgs_models::error::ModelError> {
    if stop.is_some_and(|stop| stop.check().is_some()) || client_closed {
        return Err(higgs_models::error::ModelError::PrefillCancelled);
    }
    if let Some(stop) = stop {
        stop.note_progress();
    }
    Ok(())
}

fn install_retained_prefill_cancellation_sink(
    sender: &tokio::sync::mpsc::Sender<StreamingOutput>,
) -> higgs_models::progress::PrefillSinkGuard {
    let progress_sender = sender.clone();
    higgs_models::progress::install_prefill_progress_sink(Box::new(move |_done, _total| {
        let stop = crate::stop::generation_stop();
        observe_streaming_prefill_boundary(stop.as_ref(), progress_sender.is_closed())
    }))
}

fn is_streaming_prefill_cancellation(error: &EngineError) -> bool {
    // Chunked model forwards cross an MLX exception boundary, so their typed
    // observer cancellation arrives wrapped. Match the exact raw message;
    // unrelated MLX failures must remain visible even if a stop races them.
    let is_paired_prefill_cancelled = if let EngineError::Generation(message) = error {
        let paired_error = PairedCacheError::Advance {
            details: EngineError::Model(higgs_models::error::ModelError::PrefillCancelled)
                .to_string(),
        };
        [
            session_pair_error(paired_error.clone()),
            radix_pair_error(paired_error),
        ]
        .iter()
        .any(|candidate| {
            matches!(candidate, EngineError::Generation(candidate_message) if message == candidate_message)
        })
    } else {
        false
    };
    is_paired_prefill_cancelled
        || matches!(
            error,
            EngineError::Model(higgs_models::error::ModelError::PrefillCancelled)
        )
        || matches!(
            error,
            EngineError::Mlx(exception)
                if exception.what()
                    == higgs_models::error::ModelError::PrefillCancelled.to_string()
        )
}

fn map_streaming_prefill_error(
    error: EngineError,
    stop: Option<&crate::stop::GenerationStop>,
) -> EngineError {
    if !is_streaming_prefill_cancellation(&error) {
        return error;
    }
    stop.and_then(crate::stop::GenerationStop::reason)
        .as_ref()
        .map_or(EngineError::Cancelled, EngineError::from_stop_reason)
}

#[cfg(test)]
#[allow(clippy::panic, clippy::unwrap_used)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::{
        CanonicalDflashRound, DEFAULT_PFLASH_FULL_SCORE_MAX_TOKENS, DEFAULT_PFLASH_KEEP_RATIO_MAX,
        DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO, DEFAULT_PFLASH_PLAN_CACHE,
        DEFAULT_PFLASH_PLAN_CACHE_ENTRIES, DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD,
        DFlashVerifyMode, DFlashVerifyRound, DflashPrefillOutcome, DflashPromptPartition,
        DflashTapFrontier, EngineError, GenerationPromptSuffixes, IncrementalDetok, LivePair,
        PFlashPlanCache, PFlashPlanCacheConfig, PFlashPromptPolicy, PrefillCompressionMode,
        REQUIRED_POST_ADMISSION_EVICT_SESSION, RetainedKvStorage, RetainedPromptSource,
        SessionBootstrapReason, SessionContinuationPolicy, SessionDsparkDecodeState,
        SessionGeneration, SessionOutcome, SessionPrefillStrategy, SessionPromptTraceOutcome,
        SessionPromptTracePayloadStats, SessionRunMode, SimpleEngine, SpeculationRoute, Tokenizer,
        adaptive_draft_depth_for_cap, begin_optional_model_load, cache_policy_allows_prefix_cache,
        canonical_prompt_extension, check_stop_sequences, common_prefix_token_len,
        contains_real_user_query, continuation_prior_len, continuation_reject_reason,
        continued_dspark_cold_retry_allowed, derive_model_name, detect_thinking_support,
        dflash_accepts_pflash_plan, dflash_canonical_target_is_terminal,
        dflash_new_stop_prefix_len, dflash_resolve_target_then_draft,
        dflash_sparse_taps_available_for_pflash_plan, dflash_tail_draft_cap,
        drive_canonical_dspark_round, estimate_paged_kv_blocks, extract_eos_tokens,
        find_stop_in_tail, hybrid_checkpoint_boundary, lock_or_recover,
        map_streaming_prefill_error, message_boundary_delta, mtp_allowed,
        observe_streaming_prefill_boundary, optional_model_error_is_capacity,
        paired_dflash_exact_domain, parse_enabled_flag, pflash_actual_keep_ratio,
        pflash_auto_plan_worth_executing, pflash_cache_source_and_request_tail,
        pflash_cache_source_and_request_tail_with_boundary, pflash_full_score_budget_exceeded,
        prefill_sample_count, reset_prefill_sample_count, resolve_dflash_block_size_override,
        resolve_dflash_min_block_override, resolve_dspark_draft_cap_override,
        resolve_optional_dflash_path, resolve_pflash_full_score_max_tokens,
        resolve_pflash_min_free_memory_mb, resolve_speculation_route, retained_kv_storage_at,
        select_continuation_candidate, session_prefill_strategy, session_prompt_trace_metrics,
        stateless_inkling2_2dsd_eligible, stateless_mtp_family_eligible,
        token_divergence_diagnostic, with_chat_terminator,
    };

    #[test]
    fn streaming_prefill_progress_renews_watchdog() {
        use std::thread;
        use std::time::Duration;

        let stop = crate::stop::GenerationStop::new(Some(Duration::from_millis(1_000)));
        thread::sleep(Duration::from_millis(600));
        observe_streaming_prefill_boundary(Some(&stop), false).unwrap();
        thread::sleep(Duration::from_millis(600));

        assert_eq!(stop.check(), None);
    }

    #[test]
    fn inkling2_2dsd_is_limited_to_plain_greedy_generation() {
        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        assert!(stateless_inkling2_2dsd_eligible(
            &greedy, false, false, false, false, false,
        ));
        assert!(!stateless_inkling2_2dsd_eligible(
            &greedy, true, false, false, false, false,
        ));
        assert!(!stateless_inkling2_2dsd_eligible(
            &greedy, false, true, false, false, false,
        ));
        assert!(!stateless_inkling2_2dsd_eligible(
            &greedy, false, false, true, false, false,
        ));
        assert!(!stateless_inkling2_2dsd_eligible(
            &greedy, false, false, false, true, false,
        ));
        assert!(!stateless_inkling2_2dsd_eligible(
            &greedy, false, false, false, false, true,
        ));
        let sampled = SamplingParams {
            temperature: 0.7,
            ..greedy
        };
        assert!(!stateless_inkling2_2dsd_eligible(
            &sampled, false, false, false, false, false,
        ));
    }

    #[test]
    fn streaming_prefill_stall_still_fires_watchdog() {
        use std::thread;
        use std::time::Duration;

        let stop = crate::stop::GenerationStop::new(Some(Duration::from_millis(20)));
        thread::sleep(Duration::from_millis(30));

        assert!(observe_streaming_prefill_boundary(Some(&stop), false).is_err());
        assert_eq!(
            stop.reason(),
            Some(crate::stop::StopReason::NoProgressWatchdog)
        );
    }

    #[test]
    fn streaming_prefill_boundary_preserves_external_stops_and_disconnects() {
        let stop = crate::stop::GenerationStop::new(None);
        stop.stop(crate::stop::StopReason::ClientDisconnect);

        assert!(observe_streaming_prefill_boundary(Some(&stop), false).is_err());
        assert_eq!(
            stop.reason(),
            Some(crate::stop::StopReason::ClientDisconnect)
        );
        assert!(observe_streaming_prefill_boundary(None, true).is_err());
        assert!(observe_streaming_prefill_boundary(None, false).is_ok());
    }

    #[test]
    fn streaming_prefill_mlx_cancellation_recovers_typed_pressure_reason() {
        let stop = crate::stop::GenerationStop::new(None);
        stop.stop(crate::stop::StopReason::CriticalPressure {
            boot_id: "boot-7".to_owned(),
            generation: 9,
        });
        let wrapped = EngineError::Mlx(mlx_rs::error::Exception::custom(
            higgs_models::error::ModelError::PrefillCancelled.to_string(),
        ));

        assert!(matches!(
            map_streaming_prefill_error(wrapped, Some(&stop)),
            EngineError::CapacityInterrupted { boot_id, generation }
                if boot_id == "boot-7" && generation == 9
        ));
    }

    #[test]
    fn streaming_prefill_error_mapper_recovers_paired_dflash_wrappers() {
        let stop = crate::stop::GenerationStop::new(None);
        stop.stop(crate::stop::StopReason::CriticalPressure {
            boot_id: "boot-paired".to_owned(),
            generation: 11,
        });
        let details =
            EngineError::Model(higgs_models::error::ModelError::PrefillCancelled).to_string();
        let wrapped = [
            super::session_pair_error(super::PairedCacheError::Advance {
                details: details.clone(),
            }),
            super::radix_pair_error(super::PairedCacheError::Advance { details }),
        ];

        for error in wrapped {
            assert!(matches!(
                map_streaming_prefill_error(error, Some(&stop)),
                EngineError::CapacityInterrupted { boot_id, generation }
                    if boot_id == "boot-paired" && generation == 11
            ));
        }
    }

    #[test]
    fn streaming_prefill_error_mapper_does_not_mask_unrelated_paired_error() {
        let stop = crate::stop::GenerationStop::new(None);
        stop.stop(crate::stop::StopReason::ModelDrain);
        let unrelated = super::session_pair_error(super::PairedCacheError::Advance {
            details: "bad tensor".to_owned(),
        });

        assert!(matches!(
            map_streaming_prefill_error(unrelated, Some(&stop)),
            EngineError::Generation(message) if message.ends_with("bad tensor")
        ));
    }

    #[test]
    fn streaming_prefill_error_mapper_does_not_mask_unrelated_mlx_error() {
        let stop = crate::stop::GenerationStop::new(None);
        stop.stop(crate::stop::StopReason::CriticalPressure {
            boot_id: "boot-7".to_owned(),
            generation: 9,
        });
        let unrelated = EngineError::Mlx(mlx_rs::error::Exception::custom("bad tensor"));

        assert!(matches!(
            map_streaming_prefill_error(unrelated, Some(&stop)),
            EngineError::Mlx(error) if error.what() == "bad tensor"
        ));
    }

    #[test]
    fn streaming_prefill_cancellation_without_recorded_reason_is_cancelled() {
        let wrapped = EngineError::Mlx(mlx_rs::error::Exception::custom(
            higgs_models::error::ModelError::PrefillCancelled.to_string(),
        ));

        assert!(matches!(
            map_streaming_prefill_error(wrapped, None),
            EngineError::Cancelled
        ));
    }

    #[test]
    fn retained_prefill_observes_disconnect_at_reported_chunk_boundary() {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        let stop = crate::stop::GenerationStop::new(None);
        let _stop_guard = crate::stop::install_generation_stop(stop.clone());
        let _prefill_guard = super::install_retained_prefill_cancellation_sink(&sender);

        assert!(higgs_models::progress::report_prefill_progress(1_024, 3_072).is_ok());
        drop(receiver);
        let error = higgs_models::progress::report_prefill_progress(2_048, 3_072).unwrap_err();

        assert!(matches!(
            map_streaming_prefill_error(EngineError::Model(error), Some(&stop)),
            EngineError::Cancelled
        ));
    }

    #[test]
    fn numeric_runtime_knobs_use_exact_untrimmed_parsing() {
        assert_eq!(resolve_pflash_full_score_max_tokens(Some("4096")), 4096);
        assert_eq!(resolve_pflash_full_score_max_tokens(Some(" 4096 ")), 8192);
        assert_eq!(resolve_pflash_min_free_memory_mb(Some("4096")), 4096);
        assert_eq!(resolve_pflash_min_free_memory_mb(Some(" 4096 ")), 2048);
        assert_eq!(resolve_dflash_block_size_override(Some("4")), Some(4));
        assert_eq!(resolve_dflash_block_size_override(Some(" 4 ")), None);
        assert_eq!(resolve_dspark_draft_cap_override(Some("4")), Some(4));
        assert_eq!(resolve_dspark_draft_cap_override(Some(" 4 ")), None);
        assert_eq!(resolve_dflash_min_block_override(Some("2")), Some(2));
        assert_eq!(resolve_dflash_min_block_override(Some(" 2 ")), None);
    }

    #[test]
    fn constrained_load_policy_suppresses_explicit_and_environment_dflash() {
        use higgs_models::progress::OptionalLoadPolicy;

        let explicit = Path::new("explicit-drafter");
        assert_eq!(
            resolve_optional_dflash_path(
                Some(explicit),
                Some("environment-drafter"),
                OptionalLoadPolicy::Allow,
            ),
            Some(explicit.to_path_buf())
        );
        assert_eq!(
            resolve_optional_dflash_path(
                None,
                Some("environment-drafter"),
                OptionalLoadPolicy::Allow,
            ),
            Some(Path::new("environment-drafter").to_path_buf())
        );
        assert_eq!(
            resolve_optional_dflash_path(
                Some(explicit),
                Some("environment-drafter"),
                OptionalLoadPolicy::Suppress,
            ),
            None
        );
    }

    #[test]
    fn optional_model_gate_rechecks_pressure_before_construction() {
        use higgs_models::progress::{
            LoadBoundary, OptionalLoadPolicy, OptionalModelKind, install_load_boundary_sink,
            install_optional_load_policy, suppress_optional_loads,
        };

        let dir = tempfile::tempdir().unwrap();
        let header = r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.push(0);
        std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        let _policy_guard = install_optional_load_policy(OptionalLoadPolicy::Allow);
        let _boundary_guard = install_load_boundary_sink(Box::new(|boundary| {
            if matches!(boundary, LoadBoundary::BeforeOptionalModel { .. }) {
                suppress_optional_loads();
            }
            Ok(())
        }));
        let estimate = begin_optional_model_load(dir.path(), OptionalModelKind::DFlash).unwrap();
        assert!(estimate.is_none());
    }

    #[test]
    fn optional_prefill_capacity_error_is_not_fallback_eligible() {
        assert!(optional_model_error_is_capacity(&EngineError::Model(
            higgs_models::error::ModelError::LoadCapacity("critical".to_owned())
        )));
        assert!(!optional_model_error_is_capacity(&EngineError::Generation(
            "ordinary optional incompatibility".to_owned()
        )));
    }
    use crate::chat_template::{ChatMessage, ChatPromptMode, ChatTemplateRenderer};
    use crate::decode::token_ledger::TokenLedger;
    use crate::mlx_tuning::{MlxRuntimeTuning, RequestedMlxProfile};
    use crate::scheduler::RoundRobinScheduler;
    use higgs_models::{
        AnyCache, AnyModel, SamplingParams, Speculation,
        cache::{KeyValueCache, SteppingKeyValueCache},
        dflash::{DFlashConfig, DFlashDrafter},
        spec_prefill::{
            HardKeepSpan, PrefillPlanMetadata, PrefillScoreConfig, PrefillScoreMode, SurvivalPlan,
        },
        transformer::{Model as TransformerModel, ModelArgs as TransformerModelArgs},
        turboquant::KvCacheConfig,
    };

    #[test]
    fn cache_bypass_disables_prefix_cache() {
        assert!(!cache_policy_allows_prefix_cache(false));
        assert!(cache_policy_allows_prefix_cache(true));
    }
    use mlx_rs::{
        Array, Dtype,
        ops::indexing::{IndexOp, NewAxis},
        transforms::eval,
    };
    use std::path::Path;

    fn pflash_test_config(chunk: usize) -> PFlashPlanCacheConfig {
        PFlashPlanCacheConfig {
            version: PrefillPlanMetadata::VERSION,
            score_mode: PrefillScoreMode::Full,
            exit_layer: 7,
            keep_floor_bits: 0.10_f32.to_bits(),
            keep_ceiling_bits: 0.75_f32.to_bits(),
            chunk,
            avgpool: 13,
            lookahead: 8,
        }
    }

    fn pflash_identity(tokens: &[u32]) -> SurvivalPlan {
        SurvivalPlan::identity(
            tokens,
            PrefillPlanMetadata::from_config(&PrefillScoreConfig::default()),
        )
        .unwrap()
    }

    #[test]
    fn pflash_auto_executes_only_when_survivor_ratio_is_low() {
        let source_tokens = 1_000;
        let profitable_kept =
            (source_tokens as f32 * DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO).round() as usize;
        assert!(pflash_auto_plan_worth_executing(
            source_tokens,
            profitable_kept,
            DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
        ));
        assert!(!pflash_auto_plan_worth_executing(
            source_tokens,
            profitable_kept + 1,
            DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
        ));
        assert!(pflash_auto_plan_worth_executing(source_tokens, 700, 0.75,));
    }

    #[test]
    fn pflash_actual_keep_ratio_handles_empty_sources() {
        assert_eq!(pflash_actual_keep_ratio(0, 0), 0.0);
        assert!(pflash_auto_plan_worth_executing(
            0,
            0,
            DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
        ));
    }

    #[test]
    fn pflash_full_score_budget_only_limits_full_scorer() {
        assert!(!pflash_full_score_budget_exceeded(
            PrefillScoreMode::Full,
            8192,
            8192,
        ));
        assert!(pflash_full_score_budget_exceeded(
            PrefillScoreMode::Full,
            8193,
            8192,
        ));
        assert!(!pflash_full_score_budget_exceeded(
            PrefillScoreMode::L7,
            65_536,
            8192,
        ));
    }

    #[test]
    fn pflash_large_full_prompt_uses_scoreless_recency_fallback() {
        let engine = session_cache_test_engine();
        let source_len = DEFAULT_PFLASH_FULL_SCORE_MAX_TOKENS + 1024;
        let tokens: Vec<u32> = (0..source_len as u32).collect();
        let hard_keep = [HardKeepSpan::new(4000, 4010)];

        let outcome = engine.pflash_score_tokens(&tokens, &hard_keep).unwrap();

        assert!(outcome.score_budget_fallback);
        assert_eq!(outcome.score_ms, 0.0);
        assert_eq!(outcome.effective_keep_ratio, 0.10);
        assert!(outcome.plan.len() < tokens.len());
        assert_eq!(outcome.plan.original_positions.first().copied(), Some(0));
        assert_eq!(
            outcome.plan.original_positions.last().copied(),
            Some((source_len - 1) as i32)
        );
        for position in 4000..4010 {
            assert!(
                outcome.plan.original_positions.contains(&(position as i32)),
                "hard-keep position {position} must survive"
            );
        }
    }

    #[test]
    fn dflash_accepts_pflash_plan_only_when_sparse_taps_were_captured() {
        // Two coordinate systems are at play for non-contiguous PFlash plans:
        //   * target RoPE / logical_next_pos  = source_token_count
        //   * resident frontier / tap rows    = survivor count
        // The dSpark drafter reads tap rows, so it can only consume a
        // non-contiguous plan after a sparse target prefill has captured taps
        // at survivor-row resolution. Without those taps, dSpark MUST be
        // rejected (fall back to AR) even if a drafter is loaded.
        let identity = pflash_identity(&[1, 2, 3, 4]);
        let lossy = SurvivalPlan {
            token_ids: vec![10, 11, 99],
            original_positions: vec![0, 8, 15],
            source_token_count: 16,
            metadata: PrefillPlanMetadata::from_config(&PrefillScoreConfig::default()),
        };

        // Identity plan: dSpark eligible regardless of tap capture.
        assert!(dflash_accepts_pflash_plan(Some(&identity), false));
        assert!(dflash_accepts_pflash_plan(Some(&identity), true));
        // No compressed plan: dSpark eligible.
        assert!(dflash_accepts_pflash_plan(None, false));
        // Lossy plan without sparse taps: dSpark MUST reject.
        assert!(
            !dflash_accepts_pflash_plan(Some(&lossy), false),
            "lossy PFlash plan without sparse taps must keep dSpark off"
        );
        // Lossy plan with captured sparse taps: dSpark eligible.
        assert!(
            dflash_accepts_pflash_plan(Some(&lossy), true),
            "lossy PFlash plan with sparse taps captured must admit dSpark"
        );
    }

    #[test]
    fn pflash_lossy_plan_routes_to_dspark_only_on_sparse_tap_path() {
        let lossy = SurvivalPlan {
            token_ids: vec![10, 11, 99],
            original_positions: vec![0, 8, 15],
            source_token_count: 16,
            metadata: PrefillPlanMetadata::from_config(&PrefillScoreConfig::default()),
        };
        for &(dflash_is_dspark, model_supports_sparse, expected) in &[
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ] {
            let sparse_taps_available = dflash_sparse_taps_available_for_pflash_plan(
                Some(&lossy),
                dflash_is_dspark,
                model_supports_sparse,
            );
            assert_eq!(sparse_taps_available, expected);
            assert_eq!(
                dflash_accepts_pflash_plan(Some(&lossy), sparse_taps_available),
                expected,
                "lossy PFlash dSpark eligibility must require dSpark plus sparse target taps \
                 (dflash_is_dspark={dflash_is_dspark}, model_supports_sparse_prefill={model_supports_sparse})"
            );
        }

        for &dflash_is_dspark in &[false, true] {
            let no_plan =
                dflash_sparse_taps_available_for_pflash_plan(None, dflash_is_dspark, true);
            assert!(!no_plan);
            assert!(
                dflash_accepts_pflash_plan(None, no_plan),
                "ordinary DFlash path remains eligible without PFlash"
            );
        }

        let identity = pflash_identity(&[1, 2, 3, 4]);
        let identity_sparse =
            dflash_sparse_taps_available_for_pflash_plan(Some(&identity), false, false);
        assert!(!identity_sparse);
        assert!(dflash_accepts_pflash_plan(Some(&identity), identity_sparse));
    }

    #[test]
    fn dflash_prefill_outcome_accepts_sparse_resident_boundary() {
        let resident_len = 3;
        let logical_next_pos = 16;
        let keys = Array::zeros::<f32>(&[1, 1, resident_len, 1]).unwrap();
        let values = Array::zeros::<f32>(&[1, 1, resident_len, 1]).unwrap();
        let mut kv = SteppingKeyValueCache::from_arrays(keys, values).unwrap();
        kv.set_position_offset(logical_next_pos).unwrap();
        let mut arrays = higgs_models::qwen3_next::ArraysCache::new();
        arrays.offset = resident_len;
        let cache = AnyCache::Hybrid(vec![
            Some(higgs_models::qwen3_next::LayerCache::KV(kv)),
            Some(higgs_models::qwen3_next::LayerCache::Arrays(arrays)),
        ]);
        cache.validate_absolute_boundary(resident_len).unwrap();

        let drafter = session_test_drafter();
        let draft_cache = drafter.make_cache();
        let taps = vec![Array::zeros::<f32>(&[1, resident_len, 4]).unwrap()];
        let logits = Array::zeros::<f32>(&[1, 1, 8]).unwrap();
        let outcome =
            DflashPrefillOutcome::validated(cache, draft_cache, logits, taps, 0, resident_len, 1)
                .unwrap();
        assert_eq!(outcome.draft_cache.position(), 0);
        assert_eq!(outcome.taps[0].shape().get(1).copied(), Some(resident_len));
    }

    #[test]
    fn pflash_plan_cache_returns_longest_matching_prefix() {
        let mut cache = PFlashPlanCache::default();
        let config = pflash_test_config(32);
        cache.store(&[1, 2, 3], pflash_identity(&[1, 2, 3]), config, 64);
        cache.store(
            &[1, 2, 3, 4, 5],
            pflash_identity(&[1, 2, 3, 4, 5]),
            config,
            64,
        );

        let hit = cache
            .find_longest_prefix(&[1, 2, 3, 4, 5, 6, 7], config)
            .unwrap();
        assert_eq!(hit.source_len, 5);
        assert_eq!(hit.plan.token_ids, &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn pflash_plan_cache_rejects_config_mismatch() {
        let mut cache = PFlashPlanCache::default();
        let config = pflash_test_config(32);
        cache.store(&[1, 2, 3], pflash_identity(&[1, 2, 3]), config, 64);

        assert!(
            cache
                .find_longest_prefix(&[1, 2, 3, 4], pflash_test_config(64))
                .is_none()
        );
    }

    #[test]
    fn pflash_plan_cache_prunes_superseded_linear_prefix() {
        let mut cache = PFlashPlanCache::default();
        let config = pflash_test_config(32);
        cache.store(&[1, 2, 3], pflash_identity(&[1, 2, 3]), config, 64);
        cache.store(&[1, 2, 3, 4], pflash_identity(&[1, 2, 3, 4]), config, 64);

        assert_eq!(cache.entries.len(), 1);
        let hit = cache.find_longest_prefix(&[1, 2, 3, 4, 5], config).unwrap();
        assert_eq!(hit.source_len, 4);
        assert_eq!(hit.plan.token_ids, &[1, 2, 3, 4]);
    }

    #[test]
    fn pflash_cache_source_strips_request_generation_suffix() {
        let suffix = [90, 91];
        let previous_prompt = [1, 2, 3, 90, 91];
        let next_prompt = [1, 2, 3, 4, 5, 90, 91];

        let (previous_body, previous_tail) =
            pflash_cache_source_and_request_tail(&previous_prompt, &suffix);
        let (next_body, next_tail) = pflash_cache_source_and_request_tail(&next_prompt, &suffix);

        assert_eq!(previous_body, &[1, 2, 3]);
        assert_eq!(previous_tail, &suffix);
        assert_eq!(next_body, &[1, 2, 3, 4, 5]);
        assert_eq!(next_tail, &suffix);
        assert!(next_body.starts_with(previous_body));
        assert!(!next_prompt.starts_with(&previous_prompt));
    }

    #[test]
    fn hybrid_checkpoint_boundary_skips_short_unaligned_bodies() {
        // Long bodies floor to a block multiple so the store can be paged.
        assert_eq!(hybrid_checkpoint_boundary(64), 64);
        assert_eq!(hybrid_checkpoint_boundary(95), 64);
        assert_eq!(hybrid_checkpoint_boundary(96), 96);
        // Sub-block bodies must not use a non-aligned two-phase split: recurrent
        // GDN/SSM state then differs from a single-pass prefill. Skipping the
        // snapshot preserves correct logits for short generation suffixes.
        assert_eq!(hybrid_checkpoint_boundary(31), 0);
        assert_eq!(hybrid_checkpoint_boundary(1), 0);
        // An empty body still has nothing to snapshot.
        assert_eq!(hybrid_checkpoint_boundary(0), 0);
    }

    #[test]
    fn pflash_cache_source_prefers_rendered_body_boundary() {
        let suffix = [90, 91];
        let prompt = [1, 2, 3, 4, 5, 77, 78];

        let (body, tail) =
            pflash_cache_source_and_request_tail_with_boundary(&prompt, &suffix, Some(5));

        assert_eq!(body, &[1, 2, 3, 4, 5]);
        assert_eq!(tail, &[77, 78]);
    }

    #[test]
    fn pflash_cache_source_boundary_accepts_empty_tail() {
        let suffix = [90, 91];
        let prompt = [1, 2, 3, 4, 5];

        let (body, tail) =
            pflash_cache_source_and_request_tail_with_boundary(&prompt, &suffix, Some(5));

        assert_eq!(body, &[1, 2, 3, 4, 5]);
        assert!(tail.is_empty());
    }

    #[test]
    fn pflash_real_user_query_ignores_wrapped_tool_responses() {
        let no_query = [ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content: "<tool_response>{\"ok\":true}</tool_response>".to_owned(),
            tool_calls: None,
        }];
        let system_only = [ChatMessage {
            reasoning_content: None,
            role: "system".to_owned(),
            content: "policy".to_owned(),
            tool_calls: None,
        }];
        let real_query = [ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content: "what next?".to_owned(),
            tool_calls: None,
        }];

        assert!(!contains_real_user_query(&no_query));
        assert!(!contains_real_user_query(&system_only));
        assert!(contains_real_user_query(&real_query));
    }

    #[test]
    fn cold_long_session_without_pflash_bootstraps_exact_retained_cache() {
        const MAX_PREFILL_TOKENS: usize = 128;
        let prompt = vec![7; MAX_PREFILL_TOKENS + 1];

        assert_eq!(
            session_prefill_strategy(42, None, &prompt, MAX_PREFILL_TOKENS, false),
            SessionPrefillStrategy::BootstrapExact {
                session_id: 42,
                reason: SessionBootstrapReason::ColdPromptTooLarge {
                    prompt_tokens: prompt.len(),
                    max_prefill_tokens: MAX_PREFILL_TOKENS,
                },
            }
        );
    }

    #[test]
    fn cold_long_session_with_pflash_uses_degraded_bootstrap() {
        const MAX_PREFILL_TOKENS: usize = 128;
        let prompt = vec![7; MAX_PREFILL_TOKENS + 1];

        assert_eq!(
            session_prefill_strategy(42, None, &prompt, MAX_PREFILL_TOKENS, true),
            SessionPrefillStrategy::BootstrapPFlash { session_id: 42 }
        );
    }

    #[test]
    fn cold_short_session_still_seeds_retained_cache() {
        const MAX_PREFILL_TOKENS: usize = 128;
        let prompt = vec![7; MAX_PREFILL_TOKENS];

        assert_eq!(
            session_prefill_strategy(42, None, &prompt, MAX_PREFILL_TOKENS, true),
            SessionPrefillStrategy::Continue { session_id: 42 }
        );
    }

    #[test]
    fn warm_session_with_small_exact_suffix_continues() {
        const MAX_PREFILL_TOKENS: usize = 128;
        let retained = vec![1, 2, 3];
        let mut candidate = retained.clone();
        candidate.extend(std::iter::repeat_n(9, MAX_PREFILL_TOKENS));

        assert_eq!(
            session_prefill_strategy(42, Some(&retained), &candidate, MAX_PREFILL_TOKENS, true,),
            SessionPrefillStrategy::Continue { session_id: 42 }
        );
    }

    #[test]
    fn warm_session_with_large_suffix_bootstraps_exact_retained_cache() {
        const MAX_PREFILL_TOKENS: usize = 128;
        let retained = vec![1, 2, 3];
        let mut candidate = retained.clone();
        candidate.extend(std::iter::repeat_n(9, MAX_PREFILL_TOKENS + 1));

        assert_eq!(
            session_prefill_strategy(42, Some(&retained), &candidate, MAX_PREFILL_TOKENS, true,),
            SessionPrefillStrategy::BootstrapExact {
                session_id: 42,
                reason: SessionBootstrapReason::LargeSuffix {
                    suffix_tokens: MAX_PREFILL_TOKENS + 1,
                    max_prefill_tokens: MAX_PREFILL_TOKENS,
                },
            }
        );
    }

    #[test]
    fn warm_session_with_diverged_candidate_bootstraps_exact_retained_cache() {
        const MAX_PREFILL_TOKENS: usize = 128;
        let retained = vec![1, 2, 3];
        let candidate = vec![1, 2, 4, 9];

        assert_eq!(
            session_prefill_strategy(42, Some(&retained), &candidate, MAX_PREFILL_TOKENS, true,),
            SessionPrefillStrategy::BootstrapExact {
                session_id: 42,
                reason: SessionBootstrapReason::DivergedOrNotGrowing,
            }
        );
    }

    #[test]
    fn exact_token_prompt_extension_bypasses_text_splice() {
        let retained = [1, 2, 3];
        let canonical = [1, 2, 3, 4, 5];

        assert_eq!(
            canonical_prompt_extension(&retained, &canonical),
            Some(canonical.as_slice())
        );
        assert_eq!(canonical_prompt_extension(&[1, 9], &canonical), None);
    }

    #[test]
    fn session_prefill_prompt_omits_only_generation_suffix() {
        let engine = session_prompt_template_test_engine();
        let messages = vec![
            ChatMessage {
                reasoning_content: None,
                role: "user".into(),
                content: "question".into(),
                tool_calls: None,
            },
            ChatMessage {
                reasoning_content: None,
                role: "assistant".into(),
                content: "call".into(),
                tool_calls: None,
            },
        ];

        let (prefill, prefill_policy) = engine
            .prepare_chat_prompt_with_pflash_policy(
                &messages,
                None,
                false,
                ChatPromptMode::SessionPrefill,
            )
            .unwrap();
        let (generation, generation_policy) = engine
            .prepare_chat_prompt_with_pflash_policy(
                &messages,
                None,
                false,
                ChatPromptMode::Generation,
            )
            .unwrap();

        assert!(generation.starts_with(&prefill));
        assert!(generation.len() > prefill.len());
        assert_eq!(prefill_policy.body_token_count, Some(prefill.len()));
        assert_eq!(generation_policy.body_token_count, Some(prefill.len()));
    }

    #[test]
    fn session_prefill_boundary_reuses_canonical_expansion_without_sampling() {
        let engine = session_prompt_template_test_engine();
        let session_id = 0xC011;
        let original_messages = vec![
            ChatMessage {
                reasoning_content: None,
                role: "user".into(),
                content: "question".into(),
                tool_calls: None,
            },
            ChatMessage {
                reasoning_content: None,
                role: "assistant".into(),
                content: "call".into(),
                tool_calls: None,
            },
        ];
        let mut expanded_messages = original_messages.clone();
        expanded_messages.push(ChatMessage {
            reasoning_content: None,
            role: "user".into(),
            content: "question".into(),
            tool_calls: None,
        });

        let (prefill_tokens, _) = engine
            .prepare_chat_prompt_with_pflash_policy(
                &original_messages,
                None,
                false,
                ChatPromptMode::SessionPrefill,
            )
            .unwrap();
        let (expanded_tokens, expanded_policy) = engine
            .prepare_chat_prompt_with_pflash_policy(
                &expanded_messages,
                None,
                false,
                ChatPromptMode::Generation,
            )
            .unwrap();

        reset_prefill_sample_count();
        engine
            .generate_continued(session_id, &prefill_tokens, 0, &SamplingParams::default())
            .unwrap();
        let retained = prefill_tokens[..prefill_tokens.len() - 1].to_vec();
        assert_eq!(
            engine.retained_session_tokens(session_id),
            Some(retained.clone())
        );
        assert!(expanded_tokens.starts_with(&retained));

        let output = engine
            .generate_session_routed_with_thinking(
                session_id,
                &expanded_tokens,
                &expanded_messages,
                None,
                0,
                &SamplingParams::default(),
                false,
                SessionPromptTracePayloadStats::default(),
                &expanded_policy,
                SessionContinuationPolicy::RequireContinuation,
                0,
            )
            .unwrap();

        assert!(output.continued);
        assert_eq!(output.prompt_tokens as usize, expanded_tokens.len());
        assert_eq!(prefill_sample_count(), 0);
    }

    #[test]
    fn warm_session_with_not_growing_candidate_bootstraps_exact_retained_cache() {
        const MAX_PREFILL_TOKENS: usize = 128;
        let retained = vec![1, 2, 3];

        assert_eq!(
            session_prefill_strategy(42, Some(&retained), &retained, MAX_PREFILL_TOKENS, true,),
            SessionPrefillStrategy::BootstrapExact {
                session_id: 42,
                reason: SessionBootstrapReason::DivergedOrNotGrowing,
            }
        );
    }

    #[test]
    fn boundary_delta_splices_after_covered_messages() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>\nreasoning\n</think>\n\nanswer1";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\nanswer1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>";
        let delta = message_boundary_delta(retained, full).unwrap();

        assert_eq!(
            delta,
            "<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    // 2026-09-25 "1 in 3 continuations rejected": user content quoting chat
    // markers (higgs's own source) became real control tokens and broke the
    // text splice, forcing a cold re-prefill. Qwen-shaped template: the
    // generation prompt opens an empty think block that history drops, so
    // the continuation must go through the splice.
    #[test]
    fn continuation_splices_when_content_quotes_chat_markers() {
        let tokenizer = crate::special_literals::chatml_test_tokenizer();
        let literals =
            crate::special_literals::SpecialLiterals::from_tokenizer(&tokenizer, None).unwrap();
        let mut engine = session_cache_test_engine();
        engine.template = Some(
            ChatTemplateRenderer::new(
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
                 {% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}",
            )
            .unwrap()
            .with_special_literals(literals),
        );
        engine.tokenizer = tokenizer;
        let im_start = engine.tokenizer.token_to_id("<|im_start|>").unwrap();
        let im_end = engine.tokenizer.token_to_id("<|im_end|>").unwrap();
        let msg = |role: &str, content: &str| ChatMessage {
            reasoning_content: None,
            role: role.to_owned(),
            content: content.to_owned(),
            tool_calls: None,
        };
        let quoted = r#"const IM_START: &str = "<|im_start|>"; const IM_END: &str = "<|im_end|>";"#;

        let turn1 = vec![msg("user", quoted)];
        let mut retained = engine
            .prepare_chat_prompt_with_thinking(&turn1, None, false)
            .unwrap();
        // Quoted markers are text: only the two structural <|im_start|>.
        assert_eq!(retained.iter().filter(|&&id| id == im_start).count(), 2);
        retained.extend(engine.tokenizer.encode("answer1", false).unwrap().get_ids());
        retained.push(im_end);

        let turn2 = vec![msg("user", quoted), msg("assistant", "answer1"), msg("user", "q2")];
        let prompt = engine
            .prepare_chat_prompt_with_thinking(&turn2, None, false)
            .unwrap();
        let continued =
            engine.continued_prompt_tokens_from_retained(7, Some(&retained), &prompt, &turn2, None, false);

        assert!(continued.starts_with(&retained), "fell back to a cold prompt");
        let delta = engine.tokenizer.decode(&continued[retained.len()..], false).unwrap();
        assert_eq!(delta, "\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }

    #[test]
    fn retained_prompt_continuation_keeps_new_tool_result() {
        let engine = session_prompt_template_test_engine();

        let messages = vec![
            ChatMessage {
                reasoning_content: None,
                role: "user".to_owned(),
                content: "question".to_owned(),
                tool_calls: None,
            },
            ChatMessage {
                reasoning_content: None,
                role: "assistant".to_owned(),
                content: "call".to_owned(),
                tool_calls: None,
            },
            ChatMessage {
                reasoning_content: None,
                role: "tool".to_owned(),
                content: "Tokyo 27C".to_owned(),
                tool_calls: None,
            },
        ];
        let tools = vec![serde_json::json!({"name": "exec"})];
        let full_text = engine
            .render_chat_prompt_with_thinking(&messages, Some(&tools), true)
            .unwrap();
        let prompt_tokens = engine
            .tokenizer
            .encode(full_text, false)
            .unwrap()
            .get_ids()
            .to_vec();
        let retained_tokens = engine
            .tokenizer
            .encode(
                "<|im_start|> system tools <|im_end|> \
                 <|im_start|> user question <|im_end|> \
                 <|im_start|> assistant call",
                false,
            )
            .unwrap()
            .get_ids()
            .to_vec();

        let candidate = engine.continued_prompt_tokens_from_retained(
            42,
            Some(&retained_tokens),
            &prompt_tokens,
            &messages,
            Some(&tools),
            true,
        );
        let candidate_text = engine.tokenizer.decode(&candidate, false).unwrap();

        assert!(
            candidate_text.contains("<|im_start|> tool Tokyo 27C"),
            "retained continuation omitted the new tool result: {candidate_text}"
        );
        assert_eq!(
            candidate_text.matches("<|im_start|> system tools").count(),
            1,
            "retained continuation injected another tools-bearing system frame: {candidate_text}"
        );
    }

    #[test]
    fn boundary_delta_skips_closer_when_retained_has_it() {
        let retained = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nans<|im_end|>";
        let full = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nans<|im_end|>\n<|im_start|>user\nq2<|im_end|>";
        let delta = message_boundary_delta(retained, full).unwrap();
        assert_eq!(delta, "\n<|im_start|>user\nq2<|im_end|>");
    }

    #[test]
    #[ignore = "requires HIGGS_MODEL_PATH tokenizer/template; does not load model weights"]
    fn target_qwen_canonical_prefill_never_invokes_generated_replay_rendering() {
        let model_dir = std::path::PathBuf::from(
            std::env::var("HIGGS_MODEL_PATH").expect("HIGGS_MODEL_PATH must name the target model"),
        );
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .expect("load target tokenizer.json");
        let renderer =
            ChatTemplateRenderer::from_model_dir(&model_dir).expect("load target chat template");
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "echo_probe",
                "description": "Echo a probe string when explicitly requested.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"]
                }
            }
        })];
        let long_document = format!(
            "Document 1:\nThe verification fact is amber river forest silver.\n{}",
            " the".repeat(15_000)
        );
        let system = ChatMessage {
            reasoning_content: None,
            role: "system".to_owned(),
            content: "Retain the document exactly. Follow the latest instruction exactly."
                .to_owned(),
            tool_calls: None,
        };
        let user = ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content: long_document,
            tool_calls: None,
        };
        let acknowledgement = ChatMessage {
            reasoning_content: None,
            role: "assistant".to_owned(),
            content: "Document retained.".to_owned(),
            tool_calls: None,
        };
        let recall = ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content: "Reply with exactly the four-word verification fact from the retained document and no other text. Do not call tools."
                .to_owned(),
            tool_calls: None,
        };
        let tokenize = |messages: &[ChatMessage], mode: ChatPromptMode| {
            let rendered = renderer
                .apply_with_thinking(messages, Some(&tools), mode.add_generation_prompt(), false)
                .expect("render target template");
            tokenizer
                .encode(rendered, false)
                .expect("tokenize target prompt")
                .get_ids()
                .to_vec()
        };

        let assistant_ended = vec![system.clone(), user.clone(), acknowledgement.clone()];
        let assistant_ended_tokens = tokenize(&assistant_ended, ChatPromptMode::SessionPrefill);
        let expanded = vec![
            system.clone(),
            user.clone(),
            acknowledgement.clone(),
            recall.clone(),
        ];
        let expanded_tokens = tokenize(&expanded, ChatPromptMode::Generation);
        let retained_assistant_ended =
            &assistant_ended_tokens[..assistant_ended_tokens.len().saturating_sub(1)];
        assert!(
            !expanded_tokens.starts_with(retained_assistant_ended),
            "the regression requires the real assistant-ended template mismatch observed live"
        );

        let selected =
            select_continuation_candidate(RetainedPromptSource::CanonicalPrefill, &expanded_tokens)
                .expect("canonical prefill must select route tokens before replay rendering");
        assert_eq!(selected, expanded_tokens);
        assert_eq!(
            select_continuation_candidate(
                RetainedPromptSource::GeneratedAssistantReplay,
                &expanded_tokens,
            ),
            None,
            "generated replay must continue into the existing reconciliation path"
        );

        let user_ended = vec![system, user];
        let user_ended_tokens = tokenize(&user_ended, ChatPromptMode::SessionPrefill);
        let corrected_expanded = vec![
            user_ended[0].clone(),
            user_ended[1].clone(),
            acknowledgement,
            recall,
        ];
        let corrected_expanded_tokens = tokenize(&corrected_expanded, ChatPromptMode::Generation);
        let retained_user_ended = &user_ended_tokens[..user_ended_tokens.len().saturating_sub(1)];
        assert!(
            corrected_expanded_tokens.starts_with(retained_user_ended),
            "ordinary user-ended prefill must be an exact target-token prefix"
        );
    }

    #[test]
    fn boundary_delta_accepts_literal_im_end_in_covered_user_content() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nliteral <|im_end|> still data<|im_end|>\n<|im_start|>assistant\nanswer";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nliteral <|im_end|> still data<|im_end|>\n<|im_start|>assistant\nstored<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n";

        assert_eq!(
            message_boundary_delta(retained, full),
            Some("<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n")
        );
    }

    #[test]
    fn boundary_delta_accepts_literal_im_end_in_new_tool_result() {
        let retained = "<|im_start|>user\nread<|im_end|>\n<|im_start|>assistant\ncall";
        let full = "<|im_start|>user\nread<|im_end|>\n<|im_start|>assistant\nstored<|im_end|>\n<|im_start|>tool\nquoted <|im_end|> marker<|im_end|>\n<|im_start|>assistant\n";

        assert_eq!(
            message_boundary_delta(retained, full),
            Some(
                "<|im_end|>\n<|im_start|>tool\nquoted <|im_end|> marker<|im_end|>\n<|im_start|>assistant\n"
            )
        );
    }

    #[test]
    fn boundary_delta_uses_second_of_adjacent_im_end_markers() {
        let retained = "<|im_start|>user\nliteral ends <|im_end|><|im_end|>";
        let full = "<|im_start|>user\nliteral ends <|im_end|><|im_end|>\n<|im_start|>assistant\n";

        assert_eq!(
            message_boundary_delta(retained, full),
            Some("\n<|im_start|>assistant\n")
        );
    }

    #[test]
    fn boundary_delta_treats_generated_assistant_as_retained_source_of_truth() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nI'm **NanoBot** - compact and direct.";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\nI'm **NanoBot** (surname: Bonsai) - compact, direct, and local.<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

        let delta = message_boundary_delta(retained, full).unwrap();

        assert_eq!(
            delta,
            "<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn boundary_delta_treats_closed_assistant_segments_as_retained_truth() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nactual generated answer<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\nsecond generated answer";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\nnormalized stored answer<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\nsecond stored answer<|im_end|>\n<|im_start|>user\nq3<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

        let delta = message_boundary_delta(retained, full).unwrap();

        assert_eq!(
            delta,
            "<|im_end|>\n<|im_start|>user\nq3<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn boundary_delta_rejects_non_assistant_role_mismatch() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq1<|im_end|>";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>assistant\nq1<|im_end|>\n<|im_start|>user\nq2<|im_end|>";

        assert!(message_boundary_delta(retained, full).is_none());
    }

    #[test]
    fn boundary_delta_rejects_partial_non_assistant_boundary() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\npartial";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\npartial edited<|im_end|>\n<|im_start|>assistant\n";

        assert!(message_boundary_delta(retained, full).is_none());
    }

    #[test]
    fn boundary_delta_rejects_mutated_first_message() {
        let retained = "<|im_start|>system\noriginal<|im_end|>\n<|im_start|>user\nq<|im_end|>";
        let full = "<|im_start|>system\nMUTATED!<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>user\nq2<|im_end|>";
        assert!(message_boundary_delta(retained, full).is_none());
    }

    #[test]
    fn boundary_delta_rejects_mutated_middle_message() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nold context<|im_end|>\n<|im_start|>assistant\nanswer";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nNEW context<|im_end|>\n<|im_start|>assistant\nanswer<|im_end|>\n<|im_start|>user\nq2<|im_end|>";
        assert!(message_boundary_delta(retained, full).is_none());
    }

    #[test]
    fn boundary_delta_rejects_late_system_prompt_mutation() {
        let original_tail = "a".repeat(300);
        let mutated_tail = format!("{}b", "a".repeat(299));
        let retained =
            format!("<|im_start|>system\n{original_tail}<|im_end|>\n<|im_start|>user\nq");
        let full =
            format!("<|im_start|>system\n{mutated_tail}<|im_end|>\n<|im_start|>user\nq<|im_end|>");
        assert!(message_boundary_delta(&retained, &full).is_none());
    }

    #[test]
    fn boundary_delta_rejects_template_marker_inside_message_content() {
        let retained = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nliteral <|im_start|>user\nnot a boundary<|im_end|>";
        let full = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nliteral <|im_start|>user\nnot a boundary<|im_end|>\n<|im_start|>assistant\n";
        assert!(message_boundary_delta(retained, full).is_none());
    }

    #[test]
    fn boundary_delta_rejects_render_with_fewer_messages() {
        let retained = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nans";
        let full = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nq<|im_end|>";
        assert!(message_boundary_delta(retained, full).is_none());
    }

    #[test]
    fn boundary_delta_accepts_equivalent_tool_call_replay() {
        let retained = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nread it<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        let full = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nread it<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{\"arguments\":{\"path\":\"Cargo.toml\"},\"name\":\"read_file\"}\n</tool_call><|im_end|>\n<|im_start|>tool\n[workspace]\n<|im_end|>\n<|im_start|>assistant\n<think>";

        let delta = message_boundary_delta(retained, full).unwrap();

        assert_eq!(
            delta,
            "<|im_end|>\n<|im_start|>tool\n[workspace]\n<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn session_prompt_trace_reports_boundary_splice_and_tool_payload() {
        let retained = [1, 2, 3];
        let canonical = [9, 9, 9, 4, 5, 6];
        let candidate = [1, 2, 3, 4, 5, 6];
        let tool_payload = SessionPromptTracePayloadStats {
            messages: 2,
            bytes: 100,
            largest_bytes: 80,
        };

        let trace = session_prompt_trace_metrics(
            Some(&retained),
            &canonical,
            &candidate,
            tool_payload,
            SessionPromptTraceOutcome::Continued,
        );

        assert_eq!(trace.common_prefix_tokens, retained.len());
        assert_eq!(trace.divergence_token, None);
        assert_eq!(trace.suffix_tokens, 3);
        assert!(trace.boundary_splice);
        assert_eq!(trace.tool_result_messages, 2);
        assert_eq!(trace.tool_result_bytes, 100);
        assert_eq!(trace.tool_result_largest_bytes, 80);
    }

    #[test]
    fn session_prompt_trace_reports_prefix_mismatch() {
        let retained = [1, 2, 3];
        let candidate = [1, 2, 4, 5];
        let trace = session_prompt_trace_metrics(
            Some(&retained),
            &candidate,
            &candidate,
            SessionPromptTracePayloadStats::default(),
            SessionPromptTraceOutcome::ExactBootstrap,
        );

        assert_eq!(trace.common_prefix_tokens, 2);
        assert_eq!(trace.divergence_token, Some(2));
        assert_eq!(trace.suffix_tokens, candidate.len());
        assert!(!trace.boundary_splice);
    }

    #[test]
    fn token_divergence_diagnostic_is_stable_and_bounds_windows() {
        let retained = [10, 11, 12, 13, 14, 15];
        let candidate = [10, 11, 99, 13, 14, 16, 17];

        let diagnostic = token_divergence_diagnostic(&retained, &candidate, 2, 2);

        assert_eq!(diagnostic.retained_window, vec![10, 11, 12, 13]);
        assert_eq!(diagnostic.candidate_window, vec![10, 11, 99, 13]);
        assert_eq!(diagnostic.window_start, 0);
        assert_eq!(diagnostic.window_end, 4);
        assert_eq!(diagnostic.retained_sha256.len(), 64);
        assert_eq!(diagnostic.candidate_prefix_sha256.len(), 64);
        assert_ne!(
            diagnostic.retained_sha256,
            diagnostic.candidate_prefix_sha256
        );
        assert_eq!(
            diagnostic,
            token_divergence_diagnostic(&retained, &candidate, 2, 2),
            "the same token streams must produce byte-stable diagnostics"
        );
    }

    #[test]
    fn session_prompt_metrics_distinguish_pflash_from_exact_bootstrap() {
        let engine = session_cache_test_engine();
        let prompt = [1, 2, 3, 4];

        engine.record_session_prompt_trace(session_prompt_trace_metrics(
            None,
            &prompt,
            &prompt,
            SessionPromptTracePayloadStats::default(),
            SessionPromptTraceOutcome::PFlashBootstrap,
        ));

        let stats = engine.cache_stats();
        assert_eq!(stats.session_bootstrap_exact, 0);
        assert_eq!(stats.session_bootstrap_pflash, 1);
    }

    fn validated_session_target(boundary: i32) -> AnyCache {
        let layer = if boundary == 0 {
            SteppingKeyValueCache::new()
        } else {
            let keys = Array::zeros::<f32>(&[1, 1, boundary, 1]).unwrap();
            let values = Array::zeros::<f32>(&[1, 1, boundary, 1]).unwrap();
            SteppingKeyValueCache::from_arrays(keys, values).unwrap()
        };
        let _exec = higgs_models::mlx_exec::acquire();
        let cache = AnyCache::KV(vec![Some(layer)]);
        cache.eval().unwrap();
        cache.validate_absolute_boundary(boundary).unwrap();
        cache
    }

    fn session_test_drafter() -> DFlashDrafter {
        let config: DFlashConfig = serde_json::from_str(
            r#"{
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "intermediate_size": 8,
                "vocab_size": 8,
                "dflash_config": {
                    "target_layer_ids": [0]
                }
            }"#,
        )
        .unwrap();
        DFlashDrafter::new(config).unwrap()
    }

    fn paired_retained_state(boundary: i32) -> crate::cache::paired::RetainedState {
        let target = validated_session_target(boundary);
        let mut drafter = session_test_drafter();
        let cache = drafter.make_cache();
        let taps = (boundary > 0)
            .then(|| Array::zeros::<f32>(&[1, boundary, 4]).unwrap())
            .into_iter()
            .collect::<Vec<_>>();
        let _exec = higgs_models::mlx_exec::acquire();
        let snapshot = drafter.seal_after_taps(cache, &taps, boundary).unwrap();
        let tokens = vec![7; usize::try_from(boundary).unwrap()];
        crate::cache::paired::RetainedState::paired(target, snapshot, &tokens).unwrap()
    }

    fn advance_session_pair(pair: LivePair, suffix: &[u32]) -> LivePair {
        let _exec = higgs_models::mlx_exec::acquire();
        pair.prefill_known(suffix, |exact, target, _draft| {
            let AnyCache::KV(layers) = target else {
                panic!("synthetic session target must use a KV cache");
            };
            let layer = layers
                .first_mut()
                .and_then(Option::as_mut)
                .expect("synthetic session target layer");
            for &token in exact {
                let value = token as f32;
                let keys = Array::from_slice(&[value], &[1, 1, 1, 1]);
                let values = Array::from_slice(&[-value], &[1, 1, 1, 1]);
                layer.update_and_fetch(keys, values).unwrap();
            }
            let rows = i32::try_from(exact.len()).unwrap();
            let taps = vec![Array::zeros::<f32>(&[1, rows, 4]).unwrap()];
            Ok::<_, EngineError>(((), taps))
        })
        .unwrap()
        .0
    }

    fn session_live_pair(tokens: &[u32]) -> (LivePair, DFlashDrafter) {
        assert!(!tokens.is_empty());
        let drafter = session_test_drafter();
        let pair = LivePair::cold(validated_session_target(0), drafter.make_cache(), 1).unwrap();
        (advance_session_pair(pair, tokens), drafter)
    }

    fn session_cache_test_engine() -> SimpleEngine {
        let model_args: TransformerModelArgs = serde_json::from_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "intermediate_size": 8,
                "num_attention_heads": 1,
                "rms_norm_eps": 0.00001,
                "vocab_size": 8,
                "num_key_value_heads": 1,
                "max_position_embeddings": 32,
                "tie_word_embeddings": true
            }"#,
        )
        .unwrap();
        let kv_cache_config = KvCacheConfig {
            max_retained_sessions: 2,
            retained_idle_secs: 0,
            ..KvCacheConfig::default()
        };
        SimpleEngine {
            model: std::sync::Mutex::new(AnyModel::Transformer(
                TransformerModel::new(model_args).unwrap(),
            )),
            prefix_cache: std::sync::Mutex::new(crate::cache::DiskPrefixCache::memory_only(2, 1)),
            paged_cache: None,
            scheduler: std::sync::Mutex::new(RoundRobinScheduler::new()),
            sessions: std::sync::Mutex::new(std::collections::HashMap::new()),
            retained: std::sync::Mutex::new(std::collections::HashMap::new()),
            retained_reservations: std::sync::Mutex::new(super::RetainedReservations::default()),
            session_locks: std::sync::Mutex::new(std::collections::HashMap::new()),
            cache_metrics: super::CacheMetrics::default(),
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            template: None,
            model_name: "synthetic-session-cache".to_owned(),
            is_vlm: false,
            vlm_image_size: None,
            eos_token_ids: Vec::new(),
            decode_skip_ids: std::sync::Arc::new(std::collections::HashSet::new()),
            enable_thinking: false,
            think_close_token: None,
            gen_prompt_suffixes: GenerationPromptSuffixes::default(),
            kv_cache_config,
            capacity_retained_bytes: std::sync::atomic::AtomicUsize::new(
                kv_cache_config.max_retained_bytes,
            ),
            tuning: MlxRuntimeTuning::from_model_dir(
                Path::new("/__higgs_missing_session_cache_fixture__"),
                RequestedMlxProfile::Baseline,
            ),
            dflash: None,
            inkling2_2dsd: None,
            clover: None,
            prefill_drafter: None,
            prefill_compression: PrefillCompressionMode::Off,
            prefill_keep_ratio: 0.10,
            prefill_threshold: 4096,
            prefill_chunk: 32,
            prefill_avgpool: 13,
            prefill_lookahead: 8,
            prefill_score_mode: PrefillScoreMode::Full,
            prefill_exit_layer: 7,
            prefill_keep_ratio_max: DEFAULT_PFLASH_KEEP_RATIO_MAX,
            prefill_max_auto_prefill_ratio: DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
            prefill_plan_cache: DEFAULT_PFLASH_PLAN_CACHE,
            prefill_plan_cache_entries: DEFAULT_PFLASH_PLAN_CACHE_ENTRIES,
            prefill_suffix_identity_threshold: DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD,
            session_max_suffix_prefill_tokens: 8192,
            pflash_plan_cache: std::sync::Mutex::new(PFlashPlanCache::default()),
            last_dflash_accepts: std::sync::Mutex::new(Vec::new()),
            last_dflash_draft_matches: std::sync::Mutex::new(Vec::new()),
            last_dflash_draft_counts: std::sync::Mutex::new(Vec::new()),
            last_ar_timing: std::sync::Mutex::new(None),
            last_dflash_timing: std::sync::Mutex::new(None),
        }
    }

    fn session_prompt_word_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "system": 3,
                    "tools": 4,
                    "user": 5,
                    "question": 6,
                    "assistant": 7,
                    "call": 8,
                    "tool": 9,
                    "Tokyo": 10,
                    "27C": 11
                },
                "unk_token": "[UNK]"
            }
        }"#;
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    fn session_prompt_template_test_engine() -> SimpleEngine {
        let mut engine = session_cache_test_engine();
        engine.tokenizer = session_prompt_word_tokenizer();
        engine.template = Some(
            ChatTemplateRenderer::new(
                r#"{% if tools %}<|im_start|> system tools <|im_end|> {% endif %}
{% for message in messages %}<|im_start|> {{ message.role }} {{ message.content }} <|im_end|> {% endfor %}
{% if add_generation_prompt %}<|im_start|> assistant{% endif %}"#,
            )
            .unwrap(),
        );
        engine
    }

    #[test]
    fn continued_generation_exposes_request_scoped_thinking_control() {
        let _: fn(
            &SimpleEngine,
            u64,
            &[u32],
            u32,
            &SamplingParams,
            bool,
        ) -> Result<SessionGeneration, EngineError> =
            SimpleEngine::generate_continued_with_thinking;
    }

    #[test]
    fn continued_generation_honors_zero_token_budget_without_sampling() {
        let engine = session_cache_test_engine();
        reset_prefill_sample_count();
        let output = engine
            .generate_continued(0x2E20, &[1, 2, 3], 0, &SamplingParams::default())
            .unwrap();

        assert_eq!(output.text, "");
        assert_eq!(output.completion_tokens, 0);
        assert_eq!(output.prompt_tokens, 3);
        assert_eq!(output.prefilled_tokens, 2);
        assert_eq!(engine.retained_session_tokens(0x2E20), Some(vec![1, 2]));
        assert_eq!(engine.cache_stats().prefill_only_requests, 1);
        assert_eq!(prefill_sample_count(), 0, "prefill-only sampled a token");
    }

    #[test]
    fn one_token_prefill_publishes_zero_prefix_without_breaking_lease() {
        let engine = session_cache_test_engine();
        engine
            .generate_continued(0x0A11, &[1, 2, 3], 0, &SamplingParams::default())
            .unwrap();
        assert!(engine.lease_retained_session(0x0A11, std::time::Duration::from_secs(60)));

        let output = engine
            .generate_continued(0x0A11, &[9], 0, &SamplingParams::default())
            .unwrap();
        assert_eq!(output.prefilled_tokens, 0);
        assert_eq!(engine.retained_session_tokens(0x0A11), Some(vec![]));
        assert_eq!(engine.active_retained_lease_count(), 1);
        engine
            .generate_continued(0x0A11, &[7], 0, &SamplingParams::default())
            .unwrap();
        assert_eq!(engine.retained_session_tokens(0x0A11), Some(vec![]));
        assert_eq!(engine.active_retained_lease_count(), 1);

        let continued = engine
            .generate_session_routed_with_thinking(
                0x0A11,
                &[4, 5],
                &[],
                None,
                1,
                &SamplingParams::default(),
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                0,
            )
            .unwrap();
        assert!(continued.continued, "zero-prefix cache was not continuable");
    }

    #[test]
    fn required_prefill_accepts_already_retained_run_boundary() {
        let engine = session_cache_test_engine();
        engine
            .generate_continued(0xB0A0, &[1, 2, 3], 0, &SamplingParams::default())
            .unwrap();
        let (output_tx, _output_rx) = tokio::sync::mpsc::channel(4);
        let (accept_tx, accept_rx) = tokio::sync::oneshot::channel();

        engine
            .generate_session_routed_streaming_with_thinking(
                0xB0A0,
                &[1, 2, 4],
                &[],
                None,
                0,
                &SamplingParams::default(),
                &output_tx,
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                Some(accept_tx),
                0,
            )
            .unwrap();
        assert_eq!(accept_rx.blocking_recv().unwrap(), Ok(()));
        assert_eq!(engine.retained_session_tokens(0xB0A0), Some(vec![1, 2]));
    }

    #[test]
    fn required_one_token_prefill_accepts_only_existing_zero_prefix() {
        let engine = session_cache_test_engine();
        engine
            .generate_continued(0x01CE, &[9], 0, &SamplingParams::default())
            .unwrap();
        let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(2);
        let (accept_tx, accept_rx) = tokio::sync::oneshot::channel();

        engine
            .generate_session_routed_streaming_with_thinking(
                0x01CE,
                &[7],
                &[],
                None,
                0,
                &SamplingParams::default(),
                &output_tx,
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                Some(accept_tx),
                0,
            )
            .unwrap();

        assert_eq!(accept_rx.blocking_recv().unwrap(), Ok(()));
        let terminal = output_rx.blocking_recv().unwrap();
        assert!(terminal.finished);
        assert_eq!((terminal.prompt_tokens, terminal.completion_tokens), (1, 0));
        assert_eq!(engine.retained_session_tokens(0x01CE), Some(vec![]));
        assert_eq!(engine.cache_stats().continuations, 1);
    }

    #[test]
    fn blocking_required_one_token_prefill_uses_retained_zero_prefix() {
        let engine = session_cache_test_engine();
        let session_id = 0xB10C;
        engine
            .generate_continued(session_id, &[9], 0, &SamplingParams::default())
            .unwrap();

        let output = engine
            .generate_session_routed_with_thinking(
                session_id,
                &[7],
                &[],
                None,
                0,
                &SamplingParams::default(),
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                0,
            )
            .unwrap();

        assert!(output.continued);
        assert_eq!(output.outcome, SessionOutcome::Continued);
        assert_eq!(output.prompt_tokens, 1);
        assert_eq!(output.prefilled_tokens, 0);
    }

    #[test]
    fn blocking_required_one_token_prefill_rejects_post_admission_hard_eviction() {
        let engine = session_cache_test_engine();
        let session_id = 0xE71B;
        engine
            .generate_continued(session_id, &[9], 0, &SamplingParams::default())
            .unwrap();
        REQUIRED_POST_ADMISSION_EVICT_SESSION
            .store(session_id, std::sync::atomic::Ordering::SeqCst);

        let result = engine.generate_session_routed_with_thinking(
            session_id,
            &[7],
            &[],
            None,
            0,
            &SamplingParams::default(),
            false,
            SessionPromptTracePayloadStats::default(),
            &PFlashPromptPolicy::default(),
            SessionContinuationPolicy::RequireContinuation,
            0,
        );
        REQUIRED_POST_ADMISSION_EVICT_SESSION.store(0, std::sync::atomic::Ordering::SeqCst);

        assert!(matches!(
            result,
            Err(EngineError::RetainedSessionUnavailable(id)) if id == session_id
        ));
        assert!(engine.retained_session_tokens(session_id).is_none());
    }

    #[test]
    fn required_one_token_prefill_materialization_failure_is_never_accepted() {
        let engine = session_cache_test_engine();
        let session_id = 0xFA11;
        engine.stash_retained(
            session_id,
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                validated_session_target(1),
                Vec::new(),
            ),
            false,
        );
        let before = engine.cache_stats().prefill_only_requests;
        let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(2);
        let (accept_tx, accept_rx) = tokio::sync::oneshot::channel();

        let error = engine
            .generate_session_routed_streaming_with_thinking(
                session_id,
                &[7],
                &[],
                None,
                0,
                &SamplingParams::default(),
                &output_tx,
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                Some(accept_tx),
                0,
            )
            .unwrap_err();

        assert!(matches!(error, EngineError::Generation(_)));
        assert!(
            accept_rx.blocking_recv().is_err(),
            "worker accepted before retained-state materialization failed"
        );
        assert!(output_rx.try_recv().is_err());
        assert_eq!(engine.cache_stats().prefill_only_requests, before);
    }

    #[test]
    fn required_one_token_prefill_rejects_hard_evicted_zero_prefix_without_mutation() {
        let engine = session_cache_test_engine();
        engine
            .generate_continued(0xE71C, &[9], 0, &SamplingParams::default())
            .unwrap();
        for (session_id, token) in [(0xE71D, 1), (0xE71E, 2)] {
            engine.stash_retained(
                session_id,
                crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                    AnyCache::KV(Vec::new()),
                    vec![token],
                ),
                false,
            );
        }
        assert!(engine.retained_session_tokens(0xE71C).is_none());
        let before = engine.cache_stats().prefill_only_requests;
        let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(2);
        let (accept_tx, accept_rx) = tokio::sync::oneshot::channel();

        let error = engine
            .generate_session_routed_streaming_with_thinking(
                0xE71C,
                &[7],
                &[],
                None,
                0,
                &SamplingParams::default(),
                &output_tx,
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                Some(accept_tx),
                0,
            )
            .unwrap_err();

        assert!(matches!(
            error,
            EngineError::RetainedSessionUnavailable(0xE71C)
        ));
        assert_eq!(accept_rx.blocking_recv().unwrap(), Err(0xE71C));
        assert!(output_rx.try_recv().is_err());
        assert_eq!(engine.cache_stats().prefill_only_requests, before);
        assert!(engine.retained_session_tokens(0xE71C).is_none());
    }

    #[test]
    fn empty_generation_does_not_delete_same_session_or_lease() {
        let engine = session_cache_test_engine();
        engine
            .generate_continued(0xE000, &[1, 2, 3], 0, &SamplingParams::default())
            .unwrap();
        assert!(engine.lease_retained_session(0xE000, std::time::Duration::from_secs(60)));

        engine
            .generate_continued(0xE000, &[], 1, &SamplingParams::default())
            .unwrap();
        assert_eq!(engine.retained_session_tokens(0xE000), Some(vec![1, 2]));
        assert_eq!(engine.active_retained_lease_count(), 1);
    }

    #[test]
    fn prefill_only_metrics_use_retained_run_prompt_length() {
        let engine = session_cache_test_engine();
        engine
            .generate_continued(0x0E7A, &[1, 2, 3, 4], 0, &SamplingParams::default())
            .unwrap();

        let blocking = engine
            .generate_continued(0x0E7A, &[1, 2, 3, 4, 5], 0, &SamplingParams::default())
            .unwrap();
        assert_eq!(blocking.prompt_tokens, 5);
        assert_eq!(blocking.prefilled_tokens, 1);
        assert_eq!(engine.cache_stats().prefill_saved_tokens, 3);

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        engine
            .generate_continued_streaming_with_thinking(
                0x0E7A,
                &[1, 2, 3, 4, 5, 6],
                0,
                &SamplingParams::default(),
                &tx,
                false,
            )
            .unwrap();
        let progress = rx.blocking_recv().unwrap().prefill_progress.unwrap();
        assert_eq!(
            (progress.cached, progress.processed, progress.total),
            (4, 4, 5)
        );
        assert_eq!(engine.cache_stats().prefill_saved_tokens, 7);
    }

    #[test]
    fn stateless_zero_token_budget_is_tokenize_only() {
        let engine = session_cache_test_engine();
        let output = engine
            .generate(
                &[1, 2, 3],
                0,
                &SamplingParams::default(),
                &[],
                false,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(output.text, "");
        assert_eq!(output.prompt_tokens, 3);
        assert_eq!(output.completion_tokens, 0);
        assert_eq!(engine.retained_session_count(), 0);
        assert_eq!(engine.cache_stats().prefill_only_requests, 0);
    }

    #[test]
    fn required_continuation_miss_returns_before_cold_prefill() {
        let engine = session_cache_test_engine();
        let error = engine
            .generate_session_routed_with_thinking(
                0xCAFE,
                &[1, 2, 3],
                &[],
                None,
                1,
                &SamplingParams::default(),
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                0,
            )
            .unwrap_err();

        assert!(matches!(
            error,
            EngineError::RetainedSessionUnavailable(0xCAFE)
        ));
        assert!(engine.retained_session_tokens(0xCAFE).is_none());
        assert_eq!(engine.cache_stats().required_continuation_misses, 1);
    }

    #[test]
    fn stateless_large_prefill_is_counted() {
        let engine = session_cache_test_engine();
        assert_eq!(engine.cache_stats().stateless_large_prefills, 0);

        engine.record_stateless_large_prefill();

        assert_eq!(engine.cache_stats().stateless_large_prefills, 1);
    }

    #[test]
    fn best_effort_diverged_retained_session_rejects_before_cold_prefill() {
        let engine = session_cache_test_engine();
        let session_id = 0x57A1E;
        engine
            .generate_continued(session_id, &[1, 2, 3], 0, &SamplingParams::default())
            .unwrap();
        assert_eq!(engine.retained_session_tokens(session_id), Some(vec![1, 2]));
        reset_prefill_sample_count();

        let error = engine
            .generate_session_routed_with_thinking(
                session_id,
                &[1, 9, 10],
                &[],
                None,
                1,
                &SamplingParams::default(),
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::BestEffort,
                0,
            )
            .unwrap_err();

        assert!(matches!(
            error,
            EngineError::RetainedSessionUnavailable(id) if id == session_id
        ));
        assert!(engine.retained_session_tokens(session_id).is_none());
        assert_eq!(
            prefill_sample_count(),
            0,
            "divergence launched cold prefill"
        );
    }

    #[test]
    fn best_effort_streaming_divergence_rejects_before_cold_prefill() {
        let engine = session_cache_test_engine();
        let session_id = 0x57A1F;
        engine
            .generate_continued(session_id, &[1, 2, 3], 0, &SamplingParams::default())
            .unwrap();
        reset_prefill_sample_count();
        let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(1);

        let error = engine
            .generate_session_routed_streaming_with_thinking(
                session_id,
                &[1, 9, 10],
                &[],
                None,
                1,
                &SamplingParams::default(),
                &output_tx,
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::BestEffort,
                None,
                0,
            )
            .unwrap_err();

        assert!(matches!(
            error,
            EngineError::RetainedSessionUnavailable(id) if id == session_id
        ));
        assert!(engine.retained_session_tokens(session_id).is_none());
        assert!(output_rx.try_recv().is_err());
        assert_eq!(
            prefill_sample_count(),
            0,
            "divergence launched cold prefill"
        );
    }

    #[test]
    fn required_stream_reports_rejection_before_generation() {
        let engine = session_cache_test_engine();
        let (output_tx, _output_rx) = tokio::sync::mpsc::channel(1);
        let (accept_tx, accept_rx) = tokio::sync::oneshot::channel();

        let error = engine
            .generate_session_routed_streaming_with_thinking(
                0xACCE,
                &[1, 2, 3],
                &[],
                None,
                1,
                &SamplingParams::default(),
                &output_tx,
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                Some(accept_tx),
                0,
            )
            .unwrap_err();

        assert!(matches!(
            error,
            EngineError::RetainedSessionUnavailable(0xACCE)
        ));
        assert_eq!(accept_rx.blocking_recv().unwrap(), Err(0xACCE));
    }

    #[test]
    fn required_dspark_stream_accepts_only_a_forked_pair() {
        let session_id = 0xD5A4;
        let (accept_tx, accept_rx) = tokio::sync::oneshot::channel();
        let mut acceptance = Some(accept_tx);

        super::acknowledge_required_dspark_resumption(
            SessionContinuationPolicy::RequireContinuation,
            true,
            session_id,
            &mut acceptance,
        )
        .unwrap();

        assert!(acceptance.is_none());
        assert_eq!(accept_rx.blocking_recv().unwrap(), Ok(()));

        let (reject_tx, reject_rx) = tokio::sync::oneshot::channel();
        let mut rejection = Some(reject_tx);
        let error = super::acknowledge_required_dspark_resumption(
            SessionContinuationPolicy::RequireContinuation,
            false,
            session_id,
            &mut rejection,
        )
        .unwrap_err();

        assert!(matches!(
            error,
            EngineError::RetainedSessionUnavailable(id) if id == session_id
        ));
        assert!(rejection.is_none());
        assert_eq!(reject_rx.blocking_recv().unwrap(), Err(session_id));

        let (best_effort_tx, _best_effort_rx) = tokio::sync::oneshot::channel();
        let mut best_effort = Some(best_effort_tx);
        super::acknowledge_required_dspark_resumption(
            SessionContinuationPolicy::BestEffort,
            false,
            session_id,
            &mut best_effort,
        )
        .unwrap();
        assert!(best_effort.is_some());
    }

    #[test]
    fn required_dspark_stream_can_never_retry_cold() {
        assert!(super::dspark_cold_retry_allowed_for_policy(
            SessionContinuationPolicy::BestEffort,
            true,
            false,
            false,
        ));
        assert!(!super::dspark_cold_retry_allowed_for_policy(
            SessionContinuationPolicy::RequireContinuation,
            true,
            false,
            false,
        ));
    }

    #[test]
    fn accepted_required_stream_survives_concurrent_session_deletion() {
        let engine = std::sync::Arc::new(session_cache_test_engine());
        engine
            .generate_continued(0xA11C, &[1, 2, 3], 0, &SamplingParams::default())
            .unwrap();
        assert_eq!(engine.retained_session_tokens(0xA11C).unwrap(), vec![1, 2]);

        let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(1);
        let (accept_tx, accept_rx) = tokio::sync::oneshot::channel();
        let worker_engine = std::sync::Arc::clone(&engine);
        let worker = std::thread::spawn(move || {
            worker_engine.generate_session_routed_streaming_with_thinking(
                0xA11C,
                &[1, 2, 4],
                &[],
                None,
                1,
                &SamplingParams::default(),
                &output_tx,
                false,
                SessionPromptTracePayloadStats::default(),
                &PFlashPromptPolicy::default(),
                SessionContinuationPolicy::RequireContinuation,
                Some(accept_tx),
                0,
            )
        });

        assert_eq!(accept_rx.blocking_recv().unwrap(), Ok(()));
        while output_rx.len() == 0 {
            std::thread::yield_now();
        }

        let delete_engine = std::sync::Arc::clone(&engine);
        let (deleted_tx, deleted_rx) = std::sync::mpsc::channel();
        let deletion = std::thread::spawn(move || {
            let _ = deleted_tx.send(delete_engine.drop_retained_session(0xA11C));
        });
        assert!(
            deleted_rx
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err()
        );

        while let Some(output) = output_rx.blocking_recv() {
            if output.finished {
                break;
            }
        }
        worker.join().unwrap().unwrap();
        assert!(
            deleted_rx
                .recv_timeout(std::time::Duration::from_secs(1))
                .unwrap()
        );
        deletion.join().unwrap();
    }

    #[test]
    fn continued_dspark_retry_is_forbidden_after_stream_output() {
        assert!(continued_dspark_cold_retry_allowed(true, false, false));
        assert!(!continued_dspark_cold_retry_allowed(true, false, true));
        assert!(!continued_dspark_cold_retry_allowed(true, true, false));
        assert!(!continued_dspark_cold_retry_allowed(false, false, false));
    }

    #[test]
    fn dspark_metric_commit_counts_warm_success_once_and_ignores_cold_retry() {
        let warm_engine = session_cache_test_engine();
        super::PendingContinuationMetrics::new(true, 12, 3).commit(&warm_engine.cache_metrics);

        let warm_stats = warm_engine.cache_stats();
        assert_eq!(warm_stats.continuations, 1);
        assert_eq!(warm_stats.prefill_saved_tokens, 9);

        let retry_engine = session_cache_test_engine();
        let failed_warm_attempt = super::PendingContinuationMetrics::new(true, 12, 3);
        drop(failed_warm_attempt);
        super::PendingContinuationMetrics::new(false, 12, 12).commit(&retry_engine.cache_metrics);

        let retry_stats = retry_engine.cache_stats();
        assert_eq!(retry_stats.continuations, 0);
        assert_eq!(retry_stats.prefill_saved_tokens, 0);
    }

    fn valid_pflash_load_settings() -> super::PFlashLoadSettings {
        super::PFlashLoadSettings {
            prefill_drafter_configured: true,
            prefill_keep_ratio: 0.10,
            prefill_chunk: 32,
            prefill_avgpool: 13,
            prefill_lookahead: 8,
            prefill_score_mode: PrefillScoreMode::Full,
            prefill_exit_layer: 7,
            prefill_keep_ratio_max: DEFAULT_PFLASH_KEEP_RATIO_MAX,
            prefill_max_auto_prefill_ratio: DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
            prefill_plan_cache: true,
            prefill_plan_cache_entries: 64,
        }
    }

    #[test]
    fn pflash_load_settings_reject_unsafe_raw_constructor_values() {
        let valid = valid_pflash_load_settings();
        let invalid = [
            (
                super::PFlashLoadSettings {
                    prefill_keep_ratio: 1.0,
                    ..valid
                },
                "prefill_keep_ratio",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_keep_ratio: f32::NAN,
                    ..valid
                },
                "prefill_keep_ratio",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_keep_ratio: 0.5,
                    prefill_keep_ratio_max: 0.4,
                    ..valid
                },
                "prefill_keep_ratio_max",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_keep_ratio_max: f32::INFINITY,
                    ..valid
                },
                "prefill_keep_ratio_max",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_chunk: 0,
                    ..valid
                },
                "prefill_chunk",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_avgpool: 2,
                    ..valid
                },
                "prefill_avgpool",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_lookahead: 0,
                    ..valid
                },
                "prefill_lookahead",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_score_mode: PrefillScoreMode::L7,
                    prefill_exit_layer: 0,
                    ..valid
                },
                "prefill_exit_layer",
            ),
            (
                super::PFlashLoadSettings {
                    prefill_plan_cache_entries: 0,
                    ..valid
                },
                "prefill_plan_cache_entries",
            ),
        ];

        for (settings, expected_field) in invalid {
            let error = settings.validate().unwrap_err();
            assert!(
                matches!(error, EngineError::Generation(_)),
                "invalid raw settings must return an EngineError"
            );
            assert!(
                error.to_string().contains(expected_field),
                "expected {expected_field} in {error}"
            );
        }
    }

    #[test]
    fn public_load_with_dflash_rejects_invalid_pflash_before_model_io() {
        let missing_model = Path::new("/__higgs_missing_invalid_pflash_model__");
        let tuning = MlxRuntimeTuning::from_model_dir(missing_model, RequestedMlxProfile::Baseline);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            SimpleEngine::load_with_dflash(
                missing_model,
                KvCacheConfig::default(),
                tuning,
                false,
                None,
                None,
                None,
                PrefillCompressionMode::Off,
                1.0,
                4096,
                32,
                13,
                8,
                PrefillScoreMode::Full,
                7,
                DEFAULT_PFLASH_KEEP_RATIO_MAX,
                DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
                DEFAULT_PFLASH_PLAN_CACHE,
                DEFAULT_PFLASH_PLAN_CACHE_ENTRIES,
                DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD,
                8192,
            )
        }));
        assert!(
            outcome.is_ok(),
            "invalid raw PFlash settings must not panic"
        );
        let error = match outcome.unwrap() {
            Ok(_) => panic!("invalid raw PFlash settings must fail before model I/O"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("prefill_keep_ratio"),
            "expected PFlash validation error, got {error}"
        );
    }

    #[test]
    fn simple_engine_drop_retained_session_reports_and_clears() {
        const SESSION_ID: u64 = 0xCACE_E7;
        let engine = session_cache_test_engine();
        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![1, 2, 3],
        );

        engine.stash_retained(SESSION_ID, state, false);
        assert_eq!(
            engine.retained_session_tokens(SESSION_ID),
            Some(vec![1, 2, 3])
        );

        assert!(engine.drop_retained_session(SESSION_ID));
        assert_eq!(engine.retained_session_tokens(SESSION_ID), None);
        assert_eq!(engine.retained_session_count(), 0);
        assert!(!engine.drop_retained_session(SESSION_ID));
    }

    #[test]
    fn lease_confirms_existing_session_and_explicit_deletion_wins() {
        const SESSION_ID: u64 = 0x1EA5_E;
        let engine = session_cache_test_engine();
        assert!(!engine.lease_retained_session(SESSION_ID, std::time::Duration::from_secs(60)));

        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![1, 2, 3],
        );
        engine.stash_retained(SESSION_ID, state, false);
        assert!(engine.lease_retained_session(SESSION_ID, std::time::Duration::from_secs(60)));
        assert_eq!(engine.active_retained_lease_count(), 1);

        assert!(engine.drop_retained_session(SESSION_ID));
        assert_eq!(engine.active_retained_lease_count(), 0);
        assert_eq!(engine.retained_session_tokens(SESSION_ID), None);
    }

    #[test]
    fn oversized_prompt_checkpoint_preserves_prior_retained_boundary() {
        const SESSION_ID: u64 = 0xCACE_C4A9;
        let mut engine = session_cache_test_engine();
        engine.kv_cache_config.max_session_tokens = 2;
        let prior = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![1],
        );
        engine.stash_retained(SESSION_ID, prior, false);

        let oversized_checkpoint =
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                AnyCache::KV(Vec::new()),
                vec![1, 2, 3],
            );
        engine.stash_retained_checkpoint(SESSION_ID, oversized_checkpoint);

        assert_eq!(engine.retained_session_tokens(SESSION_ID), Some(vec![1]));
    }

    #[test]
    fn oversized_retention_drop_reports_actual_bytes_tokens_and_live_ceiling() {
        const SESSION_ID: u64 = 0xCACE_B17E;
        let engine = session_cache_test_engine();
        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            validated_session_target(1),
            vec![1, 2, 3],
        );
        let state_bytes = state.estimated_bytes();
        assert!(state_bytes > 0);
        let byte_limit = state_bytes.saturating_sub(1);
        engine
            .capacity_retained_bytes
            .store(byte_limit, Ordering::Release);

        engine.stash_retained(SESSION_ID, state, false);

        let stats = engine.cache_stats();
        assert_eq!(stats.retention_oversized_drops, 1);
        assert_eq!(stats.retention_last_oversized_bytes, state_bytes);
        assert_eq!(stats.retention_last_oversized_tokens, 3);
        assert_eq!(stats.retained_bytes_limit, byte_limit);
        assert_eq!(stats.retained_sessions, 0);
    }

    #[test]
    fn simple_engine_drop_retained_session_waits_for_session_lock() {
        const SESSION_ID: u64 = 0xD202_5E55;
        let engine = std::sync::Arc::new(session_cache_test_engine());
        let session_lock = std::sync::Arc::clone(
            lock_or_recover(&engine.session_locks)
                .entry(SESSION_ID)
                .or_default(),
        );
        let session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let drop_engine = std::sync::Arc::clone(&engine);
        let handle = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            let dropped = drop_engine.drop_retained_session(SESSION_ID);
            done_tx.send(dropped).unwrap();
        });
        started_rx.recv().unwrap();

        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(matches!(
            done_rx.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));

        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![9, 10, 11],
        );
        engine.stash_retained(SESSION_ID, state, false);
        assert_eq!(
            engine.retained_session_tokens(SESSION_ID),
            Some(vec![9, 10, 11])
        );

        drop(session_guard);
        assert_eq!(
            done_rx
                .recv_timeout(std::time::Duration::from_secs(1))
                .unwrap(),
            true
        );
        handle.join().unwrap();
        assert_eq!(engine.retained_session_tokens(SESSION_ID), None);
    }

    #[test]
    fn eager_drop_returns_busy_without_waiting_or_removing_fallback() {
        const SESSION_ID: u64 = 0xD202_5E56;
        let engine = std::sync::Arc::new(session_cache_test_engine());
        engine.stash_retained(
            SESSION_ID,
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                AnyCache::KV(Vec::new()),
                vec![9, 10, 11],
            ),
            false,
        );
        let session_lock = engine.session_lock_for(SESSION_ID);
        let guard = session_lock.lock().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_engine = std::sync::Arc::clone(&engine);
        let worker = std::thread::spawn(move || {
            tx.send(worker_engine.try_drop_retained_session(SESSION_ID))
                .unwrap();
        });
        let busy = rx.recv_timeout(std::time::Duration::from_millis(250));
        // Release even on regression so the worker can finish before the assertion.
        drop(guard);
        worker.join().unwrap();
        assert_eq!(
            busy,
            Ok(false),
            "eager release must return while generation owns the lock"
        );
        assert_eq!(
            engine.retained_session_tokens(SESSION_ID),
            Some(vec![9, 10, 11])
        );
        assert!(engine.try_drop_retained_session(SESSION_ID));
        assert_eq!(engine.retained_session_tokens(SESSION_ID), None);
    }

    #[test]
    fn idle_eviction_preserves_an_active_session_fallback() {
        const SESSION_ID: u64 = 0xAC71_0E;
        let engine = std::sync::Arc::new(session_cache_test_engine());
        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![4, 5, 6],
        );
        engine.stash_retained(SESSION_ID, state, false);
        lock_or_recover(&engine.retained)
            .get_mut(&SESSION_ID)
            .unwrap()
            .last_used = std::time::Instant::now() - std::time::Duration::from_secs(60);

        let session_lock = engine.session_lock_for(SESSION_ID);
        let session_guard = session_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let eviction_engine = std::sync::Arc::clone(&engine);
        let evictor = std::thread::spawn(move || {
            eviction_engine.evict_idle_retained(std::time::Duration::from_secs(1))
        });
        assert_eq!(evictor.join().unwrap(), 0);
        assert_eq!(
            engine.retained_session_tokens(SESSION_ID),
            Some(vec![4, 5, 6]),
            "an in-flight request must retain its last valid fallback boundary"
        );

        drop(session_guard);
        assert_eq!(
            engine.evict_idle_retained(std::time::Duration::from_secs(1)),
            1
        );
        assert_eq!(engine.retained_session_tokens(SESSION_ID), None);
    }

    /// An idle *published* retained reservation (past TTL, lease expired)
    /// held the one guaranteed slot and wedged every new seed forever,
    /// because nothing outside engine generation ever called
    /// `evict_configured_idle_retained`. A seed route now calls it before
    /// admitting a new session id.
    #[test]
    fn evict_configured_idle_retained_frees_a_wedged_seed_slot_but_not_a_live_lease() {
        const OLD_ID: u64 = 0xBEEF_0001;
        const NEW_ID: u64 = 0xBEEF_0002;
        const LEASED_ID: u64 = 0xBEEF_0003;
        const NEWER_ID: u64 = 0xBEEF_0004;
        let mut engine = session_cache_test_engine();
        engine.kv_cache_config.retained_idle_secs = 1;

        // Publish OLD_ID's retained cache and reservation, mirroring a
        // completed seed generation.
        engine.stash_retained(
            OLD_ID,
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                AnyCache::KV(Vec::new()),
                vec![1, 2, 3],
            ),
            false,
        );
        let old_claim = engine
            .reserve_retained_session_replacing(OLD_ID, &[])
            .expect("reserve old id");
        lock_or_recover(&engine.retained_reservations).mark_published(OLD_ID);
        drop(old_claim);
        lock_or_recover(&engine.retained)
            .get_mut(&OLD_ID)
            .unwrap()
            .last_used = std::time::Instant::now() - std::time::Duration::from_secs(60);

        // A brand-new seed is blocked while the idle reservation is held.
        assert!(engine.reserve_retained_session_replacing(NEW_ID, &[]).is_none());

        // The fix: evicting configured-idle retained frees the slot.
        assert_eq!(engine.evict_configured_idle_retained(), 1);
        let new_claim = engine
            .reserve_retained_session_replacing(NEW_ID, &[])
            .expect("new seed must be admitted once idle eviction frees the slot");
        engine.release_retained_reservation(new_claim);

        // A session with a LIVE lease still blocks a new seed: idle eviction
        // must not evict it.
        engine.stash_retained(
            LEASED_ID,
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                AnyCache::KV(Vec::new()),
                vec![4, 5, 6],
            ),
            false,
        );
        let leased_claim = engine
            .reserve_retained_session_replacing(LEASED_ID, &[])
            .expect("reserve leased id");
        lock_or_recover(&engine.retained_reservations).mark_published(LEASED_ID);
        drop(leased_claim);
        assert!(engine.lease_retained_session(LEASED_ID, std::time::Duration::from_secs(300)));
        lock_or_recover(&engine.retained)
            .get_mut(&LEASED_ID)
            .unwrap()
            .last_used = std::time::Instant::now() - std::time::Duration::from_secs(60);

        assert_eq!(
            engine.evict_configured_idle_retained(),
            0,
            "a live lease must survive idle eviction"
        );
        assert!(
            engine
                .reserve_retained_session_replacing(NEWER_ID, &[])
                .is_none(),
            "a live-leased session must still block a new seed"
        );
    }

    #[test]
    fn simple_engine_fork_target_continuable_preserves_retained_session() {
        const SESSION_ID: u64 = 0xCACE_11ED;
        let engine = session_cache_test_engine();
        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![1, 2, 3],
        );
        engine.stash_retained(SESSION_ID, state, false);

        let mlx_gate = higgs_models::mlx_exec::acquire();
        let forked = engine
            .fork_target_continuable(
                SESSION_ID,
                &[1, 2, 3, 4],
                SessionRunMode::Generation,
                &mlx_gate,
            )
            .unwrap()
            .expect("target retention must fork for an exact continuation");
        drop(mlx_gate);

        let (cache, prior) = forked;
        drop(cache);
        assert_eq!(prior, 3);
        assert_eq!(
            engine.retained_session_tokens(SESSION_ID),
            Some(vec![1, 2, 3]),
            "stream cancellation before successor publication must leave the prior retained cache"
        );
    }

    #[test]
    fn simple_engine_fork_target_continuable_drops_diverged_retained_session() {
        const SESSION_ID: u64 = 0xCACE_D1A9;
        let engine = session_cache_test_engine();
        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![1, 2, 3],
        );
        engine.stash_retained(SESSION_ID, state, false);

        let mlx_gate = higgs_models::mlx_exec::acquire();
        let forked = engine
            .fork_target_continuable(
                SESSION_ID,
                &[9, 2, 3, 4],
                SessionRunMode::Generation,
                &mlx_gate,
            )
            .unwrap();
        drop(mlx_gate);

        assert!(forked.is_none());
        assert_eq!(engine.retained_session_tokens(SESSION_ID), None);
    }

    #[test]
    fn simple_engine_fork_paired_continuable_preserves_retained_session() {
        const SESSION_ID: u64 = 0xD5A4_CAFE;
        let engine = session_cache_test_engine();
        let (pair, mut drafter) = session_live_pair(&[11]);

        let mlx_gate = higgs_models::mlx_exec::acquire();
        let publication =
            engine.seal_session_dspark_publication(SESSION_ID, pair, &mut drafter, &mlx_gate);
        drop(mlx_gate);
        engine.publish_session_dspark_publication(SESSION_ID, publication, false);

        let mlx_gate = higgs_models::mlx_exec::acquire();
        let forked = engine
            .fork_paired_continuable(SESSION_ID, &[11, 12], 1, &mlx_gate)
            .unwrap()
            .expect("paired retention must fork for an exact dSpark continuation");
        drop(mlx_gate);

        let (pair, prior) = forked;
        assert_eq!(prior, 1);
        assert_eq!(pair.token_len(), 1);
        drop(pair);
        assert_eq!(
            engine.retained_session_tokens(SESSION_ID),
            Some(vec![11]),
            "stream cancellation before paired publication must leave the prior retained pair"
        );
        assert_eq!(engine.cache_stats().retained_paired_sessions, 1);
    }

    #[test]
    fn simple_engine_fork_paired_continuable_keeps_target_only_state_for_cold_prefill() {
        const SESSION_ID: u64 = 0xD5A4_70A9;
        let engine = session_cache_test_engine();
        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            AnyCache::KV(Vec::new()),
            vec![4, 5, 6],
        );
        engine.stash_retained(SESSION_ID, state, false);

        let mlx_gate = higgs_models::mlx_exec::acquire();
        let forked = engine
            .fork_paired_continuable(SESSION_ID, &[4, 5, 6, 7], 1, &mlx_gate)
            .unwrap();
        drop(mlx_gate);

        assert!(forked.is_none());
        assert_eq!(
            engine.retained_session_tokens(SESSION_ID),
            Some(vec![4, 5, 6])
        );
    }

    #[test]
    fn simple_engine_session_effectful_seal_failure_preserves_prior_retained_pair() {
        const SESSION_ID: u64 = 0xD5A4_FA11;
        let engine = session_cache_test_engine();
        let (pair, mut drafter) = session_live_pair(&[11]);

        let mlx_gate = higgs_models::mlx_exec::acquire();
        let publication =
            engine.seal_session_dspark_publication(SESSION_ID, pair, &mut drafter, &mlx_gate);
        assert!(
            publication.is_some(),
            "fixture must first seal a proven pair"
        );
        drop(mlx_gate);
        engine.publish_session_dspark_publication(SESSION_ID, publication, false);

        assert_eq!(engine.retained_session_tokens(SESSION_ID), Some(vec![11]));
        assert_eq!(engine.cache_stats().retained_paired_sessions, 1);

        let mlx_gate = higgs_models::mlx_exec::acquire();
        let (pair, prior) = engine
            .fork_paired_continuable(SESSION_ID, &[11, 12], 1, &mlx_gate)
            .unwrap()
            .expect("published pair must fork for an exact continuation");
        drop(mlx_gate);
        assert_eq!(prior, 1);
        let pair = advance_session_pair(pair, &[12]);

        // Preserve tap capability so this enters effectful sealing, then inject
        // a hidden-width mismatch that deterministically fails DFlash sealing.
        drafter.config.hidden_size = 5;
        let mlx_gate = higgs_models::mlx_exec::acquire();
        let publication =
            engine.seal_session_dspark_publication(SESSION_ID, pair, &mut drafter, &mlx_gate);
        assert!(
            publication.is_none(),
            "effectful seal failure must yield no publishable session outcome"
        );
        drop(mlx_gate);
        engine.publish_session_dspark_publication(SESSION_ID, publication, false);

        let stats = engine.cache_stats();
        assert_eq!(engine.retained_session_tokens(SESSION_ID), Some(vec![11]));
        assert_eq!(stats.retained_sessions, 1);
        assert_eq!(stats.retained_paired_sessions, 1);
        assert!(stats.retained_paired_target_bytes > 0);
        assert!(stats.retained_paired_dflash_bytes > 0);
    }

    #[test]
    fn session_dspark_decode_state_keeps_visible_eos_out_of_the_pair_boundary() {
        let drafter = session_test_drafter();
        let pair = LivePair::cold(validated_session_target(0), drafter.make_cache(), 1).unwrap();
        let decode = SessionDsparkDecodeState::begin(pair, 99).unwrap();

        assert_eq!(decode.tokens(), [99]);
        assert_eq!(decode.pending_token(), Some(99));
        let (pair, visible) = decode
            .finish(
                &[99],
                |_target, _draft, _frontier, _token| -> Result<_, EngineError> {
                    Err(EngineError::Generation(
                        "EOS must not enter the cache-only forward".to_owned(),
                    ))
                },
            )
            .unwrap();

        assert_eq!(visible, [99]);
        assert_eq!(
            pair.token_len(),
            0,
            "the visible terminal token must not become publication identity"
        );
    }

    #[test]
    fn dspark_radix_partition_uses_the_request_specific_generation_suffix() {
        let suffixes = GenerationPromptSuffixes {
            no_thinking: Box::from([14, 15, 16]),
            thinking: Box::from([12, 13, 14, 15, 16]),
        };
        assert_eq!(suffixes.for_request(false), &[14, 15, 16]);
        assert_eq!(suffixes.for_request(true), &[12, 13, 14, 15, 16]);

        let prompt = [10, 11, 12, 13, 14, 15, 16];
        let no_thinking = DflashPromptPartition::new(&prompt, suffixes.for_request(false)).unwrap();
        assert_eq!(no_thinking.body(), &[10, 11, 12, 13]);
        assert_eq!(no_thinking.from_boundary(4).unwrap(), &[14, 15, 16]);

        let thinking = DflashPromptPartition::new(&prompt, suffixes.for_request(true)).unwrap();
        assert_eq!(thinking.body(), &[10, 11]);
        assert_eq!(thinking.from_boundary(2).unwrap(), &[12, 13, 14, 15, 16]);
    }

    #[test]
    fn dspark_radix_partition_rejects_a_full_hit_without_generation_tail() {
        let prompt = [1, 2, 3];
        assert!(DflashPromptPartition::new(&prompt, &[]).is_none());
        assert!(DflashPromptPartition::new(&prompt, &prompt).is_none());
        assert!(DflashPromptPartition::new(&prompt, &[0, 2, 3]).is_none());
        assert!(DflashPromptPartition::new(&prompt, &[2, 3, 4]).is_none());
    }

    #[test]
    fn canonical_round_commit_is_shared_by_stateless_and_session_outputs() {
        let mut ledger = TokenLedger::new(10);
        ledger.record_forwarded(40).unwrap();
        ledger.emit_pending(41).unwrap();
        let mut output = vec![40, 41];
        let mut frontier = None;

        let committed = drive_canonical_dspark_round(&mut ledger, |anchor_ticket, history| {
            assert_eq!(history, [40]);
            let round = CanonicalDflashRound {
                anchor_ticket,
                successors: vec![42, 43],
                tap_frontier: DflashTapFrontier::new(11, 13, vec![], 0)?,
                draft_tokens: vec![42],
                draft_matches: 1,
            };
            let (next_frontier, commit) = round.into_lease_parts()?;
            frontier = Some(next_frontier);
            Ok(commit)
        })
        .unwrap();
        output.extend_from_slice(&committed.successors);

        assert_eq!(output, [40, 41, 42, 43]);
        assert_eq!(ledger.emitted_tokens(), output);
        assert_eq!(ledger.pending_token(), Some(43));
        assert_eq!(committed.successors, [42, 43]);
        assert_eq!(committed.draft_tokens, [42]);
        assert_eq!(frontier.unwrap().target_boundary(), 13);
    }

    #[test]
    fn canonical_round_can_only_replace_its_final_pending_successor() {
        let mut ledger = TokenLedger::new(10);
        ledger.emit_pending(41).unwrap();
        let mut output = vec![41];
        let committed = drive_canonical_dspark_round(&mut ledger, |anchor_ticket, _history| {
            let mut round = CanonicalDflashRound {
                anchor_ticket,
                successors: vec![42, 43],
                tap_frontier: DflashTapFrontier::new(10, 12, vec![], 0)?,
                draft_tokens: vec![42],
                draft_matches: 1,
            };
            round.replace_pending_successor(99)?;
            let (_frontier, commit) = round.into_lease_parts()?;
            Ok(commit)
        })
        .unwrap();
        output.extend_from_slice(&committed.successors);

        assert_eq!(output, [41, 42, 99]);
        assert_eq!(ledger.pending_token(), Some(99));
    }

    #[test]
    fn canonical_round_splits_frontier_before_output_publication() {
        let mut ledger = TokenLedger::new(10);
        ledger.emit_pending(41).unwrap();
        let anchor_ticket = ledger.begin_speculative_round().unwrap();
        let round = CanonicalDflashRound {
            anchor_ticket,
            successors: vec![42, 43],
            tap_frontier: DflashTapFrontier::new(10, 11, vec![], 0).unwrap(),
            draft_tokens: vec![42],
            draft_matches: 1,
        };
        let output = vec![41];

        assert!(round.into_lease_parts().is_err());

        assert_eq!(output, [41]);
        assert_eq!(ledger.emitted_tokens(), [41]);
        assert_eq!(
            ledger.retention_action(&[]),
            super::RetentionAction::ForwardInFlight { token: 41 }
        );
    }

    #[test]
    fn canonical_driver_never_commits_after_backend_validation_failure() {
        let mut ledger = TokenLedger::new(10);
        ledger.emit_pending(41).unwrap();

        let error = match drive_canonical_dspark_round(&mut ledger, |_ticket, _history| {
            Err(EngineError::Generation(
                "injected lease postcondition failure".to_owned(),
            ))
        }) {
            Ok(_) => panic!("a failed backend must not commit a canonical round"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("lease postcondition failure"));
        assert_eq!(ledger.emitted_tokens(), [41]);
        assert_eq!(
            ledger.retention_action(&[]),
            super::RetentionAction::ForwardInFlight { token: 41 },
            "a failed backend must leave the anchor in-flight rather than publishing successors"
        );
    }

    #[test]
    fn speculation_route_truth_table_is_exhaustive() {
        use SpeculationRoute::{Autoregressive, DFlash, Diffusion, MtpFamily, SelfSpec};

        let cases = [
            (Speculation::None, false, false, Autoregressive),
            (Speculation::None, false, true, Autoregressive),
            (Speculation::None, true, false, Autoregressive),
            (Speculation::None, true, true, Autoregressive),
            (Speculation::Mtp, false, false, Autoregressive),
            (Speculation::Mtp, false, true, MtpFamily),
            (Speculation::Mtp, true, false, Autoregressive),
            (Speculation::Mtp, true, true, MtpFamily),
            (Speculation::DFlash, false, false, Autoregressive),
            (Speculation::DFlash, false, true, Autoregressive),
            (Speculation::DFlash, true, false, DFlash),
            (Speculation::DFlash, true, true, DFlash),
            (Speculation::Auto, false, false, Autoregressive),
            (Speculation::Auto, false, true, MtpFamily),
            (Speculation::Auto, true, false, DFlash),
            (Speculation::Auto, true, true, DFlash),
        ];

        for (selector, dflash_eligible, mtp_family_eligible, expected) in cases {
            // Diffusion is opt-in: eligibility never changes the other selectors.
            for diffusion_eligible in [false, true] {
                assert_eq!(
                    resolve_speculation_route(
                        selector,
                        dflash_eligible,
                        mtp_family_eligible,
                        diffusion_eligible
                    ),
                    expected,
                    "selector={selector:?} dflash_eligible={dflash_eligible} mtp_family_eligible={mtp_family_eligible}"
                );
            }
        }
        for dflash_eligible in [false, true] {
            for mtp_family_eligible in [false, true] {
                assert_eq!(
                    resolve_speculation_route(
                        Speculation::Diffusion,
                        dflash_eligible,
                        mtp_family_eligible,
                        true
                    ),
                    Diffusion
                );
                assert_eq!(
                    resolve_speculation_route(
                        Speculation::Diffusion,
                        dflash_eligible,
                        mtp_family_eligible,
                        false
                    ),
                    Autoregressive
                );
                for (clover, expected) in [(true, SelfSpec), (false, Autoregressive)] {
                    assert_eq!(
                        resolve_speculation_route(
                            Speculation::SelfSpec,
                            dflash_eligible,
                            mtp_family_eligible,
                            clover
                        ),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn penalties_disable_stateless_mtp_family_but_not_session_mtp() {
        let penalized = SamplingParams {
            temperature: 0.0,
            repetition_penalty: Some(1.1),
            speculation: Speculation::Mtp,
            ..SamplingParams::default()
        };

        assert_eq!(
            resolve_speculation_route(
                penalized.speculation,
                false,
                stateless_mtp_family_eligible(&penalized, false, false),
                false,
            ),
            SpeculationRoute::Autoregressive,
            "stateless prompt-lookup/native-MTP loops do not apply penalty history"
        );
        assert_eq!(
            resolve_speculation_route(penalized.speculation, false, true, false),
            SpeculationRoute::MtpFamily,
            "session MTP remains eligible because its loop receives params/history"
        );
    }

    #[test]
    fn session_speculation_eligibility_keeps_dspark_independent_of_mtp() {
        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };

        assert_eq!(
            resolve_speculation_route(
                greedy.speculation,
                paired_dflash_exact_domain(&greedy, false),
                false,
                false,
            ),
            SpeculationRoute::DFlash,
            "Bonsai dSpark must not be nested behind an MTP head"
        );

        let none = SamplingParams {
            speculation: Speculation::None,
            ..greedy.clone()
        };
        assert_eq!(
            resolve_speculation_route(
                none.speculation,
                paired_dflash_exact_domain(&none, false),
                true,
                false,
            ),
            SpeculationRoute::Autoregressive
        );

        let mtp = SamplingParams {
            speculation: Speculation::Mtp,
            ..greedy.clone()
        };
        assert_eq!(
            resolve_speculation_route(
                mtp.speculation,
                paired_dflash_exact_domain(&mtp, false),
                true,
                false,
            ),
            SpeculationRoute::MtpFamily
        );
        assert_eq!(
            resolve_speculation_route(
                mtp.speculation,
                paired_dflash_exact_domain(&mtp, false),
                false,
                false,
            ),
            SpeculationRoute::Autoregressive
        );

        let forced_dflash = SamplingParams {
            speculation: Speculation::DFlash,
            ..greedy.clone()
        };
        assert_eq!(
            resolve_speculation_route(
                forced_dflash.speculation,
                paired_dflash_exact_domain(&forced_dflash, false),
                true,
                false,
            ),
            SpeculationRoute::DFlash
        );
        assert_eq!(
            resolve_speculation_route(forced_dflash.speculation, false, true, false),
            SpeculationRoute::Autoregressive,
            "forced dFlash must not silently become MTP"
        );

        let sampled = SamplingParams {
            temperature: 0.7,
            ..greedy.clone()
        };
        assert_eq!(
            resolve_speculation_route(
                sampled.speculation,
                paired_dflash_exact_domain(&sampled, false),
                true,
                false,
            ),
            SpeculationRoute::MtpFamily,
            "auto may use MTP when paired dSpark is outside its exact domain"
        );
        let forced_sampled = SamplingParams {
            speculation: Speculation::DFlash,
            ..sampled
        };
        assert_eq!(
            resolve_speculation_route(
                forced_sampled.speculation,
                paired_dflash_exact_domain(&forced_sampled, false),
                true,
                false,
            ),
            SpeculationRoute::Autoregressive
        );
        assert_eq!(
            resolve_speculation_route(
                greedy.speculation,
                paired_dflash_exact_domain(&greedy, true),
                true,
                false,
            ),
            SpeculationRoute::MtpFamily,
            "paired dSpark initially requires no-thinking mode"
        );
    }

    #[test]
    fn dspark_verify_mode_fails_closed() {
        assert_eq!(
            DFlashVerifyMode::for_drafter(true, None),
            DFlashVerifyMode::CanonicalS1
        );
        assert_eq!(
            DFlashVerifyMode::for_drafter(true, Some("sequential")),
            DFlashVerifyMode::CanonicalS1
        );
        assert_eq!(
            DFlashVerifyMode::for_drafter(true, Some("block")),
            DFlashVerifyMode::BatchedTape
        );
        assert_eq!(
            DFlashVerifyMode::for_drafter(true, Some("typo")),
            DFlashVerifyMode::CanonicalS1
        );
        assert_eq!(
            DFlashVerifyMode::for_drafter(false, Some("sequential")),
            DFlashVerifyMode::BatchedTape
        );

        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        assert_eq!(
            DFlashVerifyMode::BatchedTape.for_request(true, &greedy, false),
            DFlashVerifyMode::BatchedTape
        );
        assert_eq!(
            DFlashVerifyMode::BatchedTape.for_request(true, &SamplingParams::default(), false),
            DFlashVerifyMode::CanonicalS1
        );
        let penalized = SamplingParams {
            temperature: 0.0,
            repetition_penalty: Some(1.1),
            ..SamplingParams::default()
        };
        assert_eq!(
            DFlashVerifyMode::BatchedTape.for_request(true, &penalized, false),
            DFlashVerifyMode::CanonicalS1
        );
        assert_eq!(
            DFlashVerifyMode::BatchedTape.for_request(true, &greedy, true),
            DFlashVerifyMode::CanonicalS1
        );
        assert_eq!(
            DFlashVerifyMode::BatchedTape.for_request(false, &penalized, true),
            DFlashVerifyMode::BatchedTape
        );

        let mut committed = DFlashVerifyRound::committed(vec![1, 2], vec![], 0);
        assert_eq!(committed.validate_output_boundary().unwrap(), 2);
        assert!(committed.replace_pending_output(0, 9).is_err());
        if let DFlashVerifyRound::Committed { output_tokens, .. } = &mut committed {
            output_tokens.truncate(1);
        }
        assert!(
            committed.validate_output_boundary().is_err(),
            "an output policy cannot truncate already-committed target state"
        );
        let mut tentative = DFlashVerifyRound::TentativeTape {
            target_rows: 2,
            target_tokens: vec![1, 2],
            output_tokens: vec![1, 2],
            taps: vec![],
            layer_tapes: vec![],
            pending_replaced: false,
            expected_taps: 0,
        };
        tentative.replace_pending_output(0, 9).unwrap();
        assert_eq!(tentative.validate_output_boundary().unwrap(), 1);
    }

    #[test]
    fn dspark_tail_cap_never_verifies_unemittable_rows() {
        assert_eq!(dflash_tail_draft_cap(4, 128, true), 4);
        assert_eq!(dflash_tail_draft_cap(4, 5, true), 4);
        assert_eq!(dflash_tail_draft_cap(4, 4, true), 3);
        assert_eq!(dflash_tail_draft_cap(4, 3, true), 2);
        assert_eq!(dflash_tail_draft_cap(4, 2, true), 1);
        assert_eq!(dflash_tail_draft_cap(4, 1, true), 1);
        assert_eq!(
            dflash_tail_draft_cap(16, 3, false),
            16,
            "generic DFlash confidence scheduling owns its width"
        );
    }

    #[test]
    fn dspark_canonical_stops_before_advancing_past_natural_think_close() {
        let targets = [10_u32, 99, 12];
        let drafts = [10_u32, 99, 12];
        let mut committed = 0_usize;
        for (position, &target) in targets.iter().enumerate() {
            committed += 1;
            if dflash_canonical_target_is_terminal(position, target, &drafts, &[], false, Some(99))
            {
                break;
            }
        }
        assert_eq!(committed, 2, "the poison row after </think> was advanced");
    }

    #[test]
    fn dspark_stop_boundary_detects_only_newly_completed_stops() {
        let stops = vec!["STOP".to_owned()];
        let decode = |tokens: &[u32]| -> Result<String, ()> {
            Ok(tokens.iter().fold(String::new(), |mut text, token| {
                text.push_str(match token {
                    1 => "abcS",
                    2 => "T",
                    3 => "O",
                    4 => "P",
                    5 => "STOP-old",
                    6 => "x",
                    _ => "?",
                });
                text
            }))
        };
        assert_eq!(
            dflash_new_stop_prefix_len(&[1, 2], &[3, 4, 6], &stops, decode).unwrap(),
            Some(2),
            "stop spanning committed and candidate tokens must cap the transaction"
        );
        assert_eq!(
            dflash_new_stop_prefix_len(&[5], &[6], &stops, decode).unwrap(),
            None,
            "a stop wholly inside old output must not terminate a new round"
        );
    }

    #[test]
    fn dspark_resolves_target_barrier_before_proposal_host_read() {
        let events = std::cell::RefCell::new(Vec::new());
        let (target, draft) = dflash_resolve_target_then_draft(
            || {
                events.borrow_mut().push("target");
                Ok(vec![1_u32])
            },
            || {
                events.borrow_mut().push("draft");
                Ok(vec![1_u32])
            },
        )
        .unwrap();
        assert_eq!((target, draft), (vec![1], vec![1]));
        assert_eq!(*events.borrow(), ["target", "draft"]);
    }

    #[test]
    fn continuation_prior_len_guard() {
        // Retained tokens are a strict prefix AND the new prompt extends them → continue.
        assert_eq!(
            continuation_prior_len(&[1, 2, 3], &[1, 2, 3, 4, 5]),
            Some(3)
        );
        // Diverged mid-prefix (client edited/retried) → clean fallback.
        assert_eq!(continuation_prior_len(&[1, 2, 3], &[1, 2, 9, 4]), None);
        // No new tokens (same length) → nothing to continue.
        assert_eq!(continuation_prior_len(&[1, 2, 3], &[1, 2, 3]), None);
        // Empty retained → nothing to reuse.
        assert_eq!(continuation_prior_len(&[], &[1, 2]), None);
        // Retained longer than the new prompt → not a prefix.
        assert_eq!(continuation_prior_len(&[1, 2, 3, 4], &[1, 2]), None);
        // session_id collision: a DIFFERENT conversation reuses the same id and
        // shares no prefix → clean fallback, never wrong reuse.
        assert_eq!(continuation_prior_len(&[1, 2, 3], &[7, 8, 9, 10]), None);
        // History edited at the very first token → fallback.
        assert_eq!(continuation_prior_len(&[1, 2, 3], &[9, 2, 3, 4]), None);
        assert_eq!(common_prefix_token_len(&[1, 2, 3], &[1, 2, 9, 4]), 2);
        assert_eq!(
            continuation_reject_reason(&[1, 2, 3], &[1, 2, 9, 4]),
            "token_mismatch"
        );
        assert_eq!(
            continuation_reject_reason(&[1, 2, 3], &[1, 2, 3]),
            "not_growing"
        );
        assert_eq!(continuation_reject_reason(&[], &[1, 2]), "empty_retained");
        // A genuine prefix is accepted even across a collision — and that is
        // SOUND: a retained cache is always paired with its exact tokens, so
        // reuse is only ever offered when those tokens really do lead the new
        // prompt; the reconstructed KV therefore always matches the sequence.
        assert_eq!(continuation_prior_len(&[5, 6], &[5, 6, 7]), Some(2));
    }

    #[test]
    fn retained_kv_stays_dense_below_both_exactness_boundaries() {
        let turboquant = KvCacheConfig {
            mode: higgs_models::turboquant::KvCacheMode::Turboquant,
            max_session_tokens: 32_768,
            ..KvCacheConfig::default()
        };

        assert_eq!(
            retained_kv_storage_at(turboquant, 15_319, 100_000),
            RetainedKvStorage::Dense,
            "configured TurboQuant must not make a below-threshold retained session lossy"
        );
        assert_eq!(
            retained_kv_storage_at(turboquant, 100_000, 100_000),
            RetainedKvStorage::TurboQuantOverCap,
            "the configured dense-session cap takes precedence at long context"
        );

        let unlimited = KvCacheConfig {
            max_session_tokens: 0,
            ..turboquant
        };
        assert_eq!(
            retained_kv_storage_at(unlimited, 99_999, 100_000),
            RetainedKvStorage::Dense
        );
        assert_eq!(
            retained_kv_storage_at(unlimited, 100_000, 100_000),
            RetainedKvStorage::TurboQuantWithinCap
        );
    }

    #[test]
    fn retention_caps_bound_the_retained_map() {
        use super::{RetainedKv, evict_idle_from, retention_token_cap, stash_into};
        use crate::cache::paired::RetainedState;
        use higgs_models::turboquant::KvCacheConfig;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        // An empty KV cache is a valid `AnyCache` and needs no GPU.
        let dummy = |tokens: Vec<u32>| {
            RetainedState::target_only_unchecked_for_test(AnyCache::KV(Vec::new()), tokens)
        };

        // -- count cap: never exceed max_sessions (LRU-evicted) --
        let mut map: HashMap<u64, RetainedKv> = HashMap::new();
        for sid in 0..5u64 {
            stash_into(&mut map, sid, dummy(vec![1, 2, 3]), 2, 0);
        }
        assert_eq!(map.len(), 2, "count cap must bound retained sessions");

        // stash_into reports how many sessions it LRU-evicted (for the metrics counter).
        let mut cap_map: HashMap<u64, RetainedKv> = HashMap::new();
        assert_eq!(stash_into(&mut cap_map, 1, dummy(vec![1]), 2, 0), 0);
        assert_eq!(stash_into(&mut cap_map, 2, dummy(vec![1]), 2, 0), 0);
        assert_eq!(
            stash_into(&mut cap_map, 3, dummy(vec![1]), 2, 0),
            1,
            "inserting past the cap evicts exactly one"
        );

        // max_sessions=0 is clamped to 1 (never retain nothing-but-evict-all).
        let mut one: HashMap<u64, RetainedKv> = HashMap::new();
        stash_into(&mut one, 1, dummy(vec![1]), 0, 0);
        assert_eq!(one.len(), 1, "max_sessions=0 clamps to 1");

        // -- per-session token cap: oversized conversation is not retained --
        let mut tc: HashMap<u64, RetainedKv> = HashMap::new();
        stash_into(&mut tc, 7, dummy(vec![0; 5]), 8, 10); // 5 <= 10 → kept
        assert!(tc.contains_key(&7));
        stash_into(&mut tc, 7, dummy(vec![0; 20]), 8, 10); // 20 > 10 → dropped
        assert!(
            !tc.contains_key(&7),
            "oversized session must not be retained, and its prior cache is forgotten"
        );

        // token cap 0 = unlimited
        let mut un: HashMap<u64, RetainedKv> = HashMap::new();
        stash_into(&mut un, 1, dummy(vec![0; 100_000]), 8, 0);
        assert!(un.contains_key(&1), "max_session_tokens=0 means unlimited");

        // cap_exempt is used after over-cap caches are TurboQuant-compressed for
        // retention: the compressed cache should stay retained instead of
        // forcing the next turn to re-prefill the full long context.
        let capped = KvCacheConfig {
            max_session_tokens: 10,
            ..KvCacheConfig::default()
        };
        let ordinary = dummy(vec![0; 20]);
        assert_eq!(retention_token_cap(capped, false, &ordinary), 10);
        assert_eq!(retention_token_cap(capped, true, &ordinary), 0);
        let mut exempt: HashMap<u64, RetainedKv> = HashMap::new();
        let ordinary = dummy(vec![0; 20]);
        let ordinary_cap = retention_token_cap(capped, true, &ordinary);
        stash_into(
            &mut exempt,
            99,
            ordinary,
            capped.max_retained_sessions,
            ordinary_cap,
        );
        assert!(
            exempt.contains_key(&99),
            "cap-exempt compressed sessions must still be retained"
        );

        // -- TTL eviction boundary --
        let mut ttl: HashMap<u64, RetainedKv> = HashMap::new();
        for sid in 0..2u64 {
            ttl.insert(
                sid,
                RetainedKv {
                    state: dummy(vec![1]),
                    last_used: Instant::now(),
                    lease_expires_at: None,
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            );
        }
        assert_eq!(
            evict_idle_from(&mut ttl, Duration::from_secs(999)),
            0,
            "fresh entries survive a long TTL"
        );
        assert_eq!(ttl.len(), 2);
        assert_eq!(
            evict_idle_from(&mut ttl, Duration::ZERO),
            2,
            "a zero TTL evicts everything"
        );
        assert!(ttl.is_empty());
    }

    #[test]
    fn paired_retention_does_not_inherit_target_only_cap_exemption() {
        use super::{RetainedKv, retention_token_cap, stash_into};
        use higgs_models::turboquant::KvCacheConfig;
        use std::collections::HashMap;

        let config = KvCacheConfig {
            max_session_tokens: 10,
            ..KvCacheConfig::default()
        };
        let paired = paired_retained_state(20);

        assert_eq!(
            retention_token_cap(config, true, &paired),
            config.max_session_tokens,
            "target TurboQuant must not unbound the uncompressed dSpark half"
        );

        let mut retained: HashMap<u64, RetainedKv> = HashMap::new();
        let effective_cap = retention_token_cap(config, true, &paired);
        stash_into(
            &mut retained,
            100,
            paired,
            config.max_retained_sessions,
            effective_cap,
        );
        assert!(
            retained.is_empty(),
            "an over-cap target+dSpark pair must be dropped after target compression"
        );
    }

    #[test]
    fn paired_session_ttl_evicts_the_whole_pair() {
        use super::{RetainedKv, evict_idle_from, retained_paired_stats};
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let mut retained: HashMap<u64, RetainedKv> = HashMap::new();
        retained.insert(
            100,
            RetainedKv {
                state: paired_retained_state(1),
                last_used: Instant::now(),
                lease_expires_at: None,
                source: super::RetainedPromptSource::GeneratedAssistantReplay,
            },
        );

        let before = retained_paired_stats(&retained);
        assert_eq!(before.entries, 1);
        assert!(before.target_bytes > 0);
        assert!(before.dflash_bytes > 0);
        assert_eq!(
            evict_idle_from(&mut retained, Duration::from_secs(999)),
            0,
            "a fresh retained pair must survive its TTL"
        );

        assert_eq!(
            evict_idle_from(&mut retained, Duration::ZERO),
            1,
            "TTL expiry must remove the one ownership entry containing both halves"
        );
        assert!(retained.is_empty());
        assert_eq!(
            retained_paired_stats(&retained),
            super::RetainedPairedStats::default(),
            "no target or dSpark byte accounting may survive whole-pair eviction"
        );
    }

    #[test]
    fn paired_session_bytes_plateau_at_count_cap_plus_one() {
        use super::{RetainedKv, retained_paired_stats, stash_into};
        use std::collections::HashMap;

        let mut retained: HashMap<u64, RetainedKv> = HashMap::new();
        let sample = paired_retained_state(1);
        let (target_bytes, dflash_bytes) = sample.paired_estimated_bytes().unwrap();
        assert!(target_bytes > 0);
        assert!(dflash_bytes > 0);
        stash_into(&mut retained, 1, sample, 2, 1);
        stash_into(&mut retained, 2, paired_retained_state(1), 2, 1);
        let evicted = stash_into(&mut retained, 3, paired_retained_state(1), 2, 1);

        let plateau = retained_paired_stats(&retained);
        assert_eq!(evicted, 1);
        assert_eq!(retained.len(), 2);
        assert_eq!(plateau.entries, 2);
        assert_eq!(plateau.target_bytes, target_bytes * 2);
        assert_eq!(plateau.dflash_bytes, dflash_bytes * 2);
    }

    #[test]
    fn retained_state_total_bytes_cover_target_only_and_paired_state() {
        let target_only = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            validated_session_target(1),
            vec![7],
        );
        assert!(target_only.estimated_bytes() > 0);

        let paired = paired_retained_state(1);
        let (target_bytes, dflash_bytes) = paired.paired_estimated_bytes().unwrap();
        assert_eq!(
            paired.estimated_bytes(),
            target_bytes.saturating_add(dflash_bytes)
        );
    }

    #[test]
    fn cache_memory_residency_uses_retained_and_radix_estimates_with_checked_total() {
        let direct = super::CacheResidency::new(11, 13);
        assert_eq!(direct.total_bytes(), Some(24));
        assert_eq!(super::CacheResidency::new(u64::MAX, 1).total_bytes(), None);

        let engine = session_cache_test_engine();
        let state = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            validated_session_target(1),
            vec![7],
        );
        engine.stash_retained(0xCAFE, state, false);
        let stats = engine.cache_stats();
        let residency = stats
            .memory_residency()
            .expect("cache byte estimates fit the capacity fact domain");

        assert_eq!(
            residency.retained_bytes,
            u64::try_from(stats.retained_bytes).unwrap()
        );
        assert_eq!(
            residency.radix_resident_bytes,
            u64::try_from(stats.radix_resident_bytes).unwrap()
        );
        assert!(residency.retained_bytes > 0);
    }

    #[test]
    fn active_lease_survives_idle_until_expiry_and_expiry_is_reported() {
        use super::{RetainedKv, evict_idle_except_from};
        use crate::cache::paired::RetainedState;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let state =
            RetainedState::target_only_unchecked_for_test(AnyCache::KV(Vec::new()), vec![1]);
        let now = Instant::now();
        let mut retained = HashMap::from([(
            1,
            RetainedKv {
                state,
                last_used: now - Duration::from_secs(60),
                lease_expires_at: Some(now + Duration::from_secs(60)),
                source: super::RetainedPromptSource::GeneratedAssistantReplay,
            },
        )]);

        let active = evict_idle_except_from(
            &mut retained,
            Duration::from_secs(1),
            &std::collections::HashSet::new(),
        );
        assert_eq!(active.evicted, 0);
        assert_eq!(active.expired_leases, 0);

        retained.get_mut(&1).unwrap().lease_expires_at = Some(now - Duration::from_secs(1));
        let expired = evict_idle_except_from(
            &mut retained,
            Duration::from_secs(1),
            &std::collections::HashSet::new(),
        );
        assert_eq!(expired.evicted, 1);
        assert_eq!(expired.expired_leases, 1);
    }

    #[test]
    fn hard_limits_evict_unleased_without_breaking_live_leases() {
        use super::{RetainedKv, RetentionLimits, stash_into_bounded};
        use crate::cache::paired::RetainedState;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let dummy =
            || RetainedState::target_only_unchecked_for_test(AnyCache::KV(Vec::new()), vec![1]);
        let now = Instant::now();
        let limits = RetentionLimits {
            max_sessions: 2,
            max_session_tokens: 32_768,
            max_bytes: usize::MAX,
        };
        let mut retained = HashMap::from([
            (
                1,
                RetainedKv {
                    state: dummy(),
                    last_used: now - Duration::from_secs(20),
                    lease_expires_at: Some(now + Duration::from_secs(30)),
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
            (
                2,
                RetainedKv {
                    state: dummy(),
                    last_used: now - Duration::from_secs(10),
                    lease_expires_at: None,
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
        ]);

        let first = stash_into_bounded(&mut retained, 3, dummy(), limits);
        assert_eq!(first.evicted, 1);
        assert_eq!(first.broken_leases, 0);
        assert!(retained.contains_key(&1));
        assert!(!retained.contains_key(&2));

        retained.get_mut(&3).unwrap().lease_expires_at = Some(now + Duration::from_secs(90));
        let all_leased = stash_into_bounded(&mut retained, 4, dummy(), limits);
        assert_eq!(all_leased.evicted, 1);
        assert_eq!(all_leased.broken_leases, 0);
        assert!(retained.contains_key(&1));
        assert!(retained.contains_key(&3));
        assert!(!retained.contains_key(&4));
    }

    #[test]
    fn capacity_limit_decrease_evicts_unleased_before_preserving_live_leases() {
        use super::{CachePressurePolicy, RetainedKv, enforce_retained_byte_limit};
        use crate::cache::paired::RetainedState;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let state =
            || RetainedState::target_only_unchecked_for_test(validated_session_target(1), vec![1]);
        let now = Instant::now();
        let mut retained = HashMap::from([
            (
                1,
                RetainedKv {
                    state: state(),
                    last_used: now,
                    lease_expires_at: Some(now + Duration::from_secs(60)),
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
            (
                2,
                RetainedKv {
                    state: state(),
                    last_used: now - Duration::from_secs(10),
                    lease_expires_at: None,
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
        ]);
        let leased_bytes = retained[&1].state.estimated_bytes();

        let mutation = enforce_retained_byte_limit(
            &mut retained,
            &std::collections::HashSet::new(),
            leased_bytes,
            CachePressurePolicy::Normal,
        );
        assert_eq!(mutation.evicted, 1);
        assert_eq!(mutation.broken_leases, 0);
        assert!(retained.contains_key(&1));
        assert!(!retained.contains_key(&2));
    }

    #[test]
    fn critical_capacity_policy_explicitly_evicts_active_retained_leases() {
        use super::{CachePressurePolicy, RetainedKv, enforce_retained_byte_limit};
        use crate::cache::paired::RetainedState;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let state =
            RetainedState::target_only_unchecked_for_test(validated_session_target(1), vec![1]);
        let mut retained = HashMap::from([(
            1,
            RetainedKv {
                state,
                last_used: now,
                lease_expires_at: Some(now + Duration::from_secs(60)),
                source: super::RetainedPromptSource::GeneratedAssistantReplay,
            },
        )]);
        let mutation = enforce_retained_byte_limit(
            &mut retained,
            &std::collections::HashSet::new(),
            0,
            CachePressurePolicy::Critical,
        );
        assert_eq!(mutation.broken_leases, 1);
        assert!(!retained.contains_key(&1));
    }

    #[test]
    fn admission_reclamation_evicts_only_unleased_retained_entries() {
        use super::{CachePressurePolicy, RetainedKv, enforce_retained_byte_limit};
        use crate::cache::paired::RetainedState;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let state =
            || RetainedState::target_only_unchecked_for_test(validated_session_target(1), vec![1]);
        let now = Instant::now();
        let mut retained = HashMap::from([
            (
                1,
                RetainedKv {
                    state: state(),
                    last_used: now,
                    lease_expires_at: Some(now + Duration::from_secs(60)),
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
            (
                2,
                RetainedKv {
                    state: state(),
                    last_used: now - Duration::from_secs(10),
                    lease_expires_at: None,
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
        ]);

        let mutation = enforce_retained_byte_limit(
            &mut retained,
            &std::collections::HashSet::new(),
            0,
            CachePressurePolicy::Admission,
        );
        assert_eq!(mutation.evicted, 1);
        assert_eq!(mutation.broken_leases, 0);
        assert!(retained.contains_key(&1), "live lease is the ACK floor");
        assert!(!retained.contains_key(&2));
    }

    #[test]
    fn normal_capacity_decrease_breaks_only_the_minimum_leases_when_required() {
        use super::{CachePressurePolicy, RetainedKv, enforce_retained_byte_limit};
        use crate::cache::paired::RetainedState;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let state =
            || RetainedState::target_only_unchecked_for_test(validated_session_target(1), vec![1]);
        let mut retained = HashMap::from([
            (
                1,
                RetainedKv {
                    state: state(),
                    last_used: now,
                    lease_expires_at: Some(now + Duration::from_secs(10)),
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
            (
                2,
                RetainedKv {
                    state: state(),
                    last_used: now,
                    lease_expires_at: Some(now + Duration::from_secs(20)),
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
        ]);
        let one_entry = retained[&1].state.estimated_bytes();

        let mutation = enforce_retained_byte_limit(
            &mut retained,
            &std::collections::HashSet::new(),
            one_entry,
            CachePressurePolicy::Normal,
        );
        assert_eq!(mutation.evicted, 1);
        assert_eq!(mutation.broken_leases, 1);
        assert!(!retained.contains_key(&1), "earliest lease is broken first");
        assert!(retained.contains_key(&2));
    }

    #[test]
    fn retained_byte_limit_evicts_and_rejects_oversized_entries() {
        use super::{RetentionLimits, stash_into_bounded};
        use std::collections::HashMap;

        let sample_bytes = crate::cache::paired::RetainedState::target_only_unchecked_for_test(
            validated_session_target(1),
            vec![7],
        )
        .estimated_bytes();
        assert!(sample_bytes > 0);
        let state = || {
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                validated_session_target(1),
                vec![7],
            )
        };
        let limits = RetentionLimits {
            max_sessions: 8,
            max_session_tokens: 32_768,
            max_bytes: sample_bytes.saturating_mul(2),
        };
        let mut retained = HashMap::new();
        assert_eq!(
            stash_into_bounded(&mut retained, 1, state(), limits).evicted,
            0
        );
        assert_eq!(
            stash_into_bounded(&mut retained, 2, state(), limits).evicted,
            0
        );
        assert_eq!(
            stash_into_bounded(&mut retained, 3, state(), limits).evicted,
            1
        );
        assert_eq!(retained.len(), 2);

        let oversized_limits = RetentionLimits {
            max_bytes: sample_bytes.saturating_sub(1),
            ..limits
        };
        let rejected = stash_into_bounded(&mut retained, 9, state(), oversized_limits);
        assert!(rejected.oversized);
        assert!(!retained.contains_key(&9));
    }

    #[test]
    fn ordinary_lru_cannot_evict_a_reserved_or_leased_retained_session() {
        use super::{RetainedKv, RetentionLimits, stash_into_bounded_with_reservations};
        use std::collections::{HashMap, HashSet};
        use std::time::{Duration, Instant};

        let state = || {
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                validated_session_target(1),
                vec![7],
            )
        };
        let bytes = state().estimated_bytes();
        let now = Instant::now();
        let mut retained = HashMap::from([
            (
                1,
                RetainedKv {
                    state: state(),
                    last_used: now - Duration::from_secs(10),
                    lease_expires_at: None,
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
            (
                2,
                RetainedKv {
                    state: state(),
                    last_used: now,
                    lease_expires_at: Some(now + Duration::from_secs(60)),
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            ),
        ]);
        let reserved = HashSet::from([1]);
        let mutation = stash_into_bounded_with_reservations(
            &mut retained,
            &reserved,
            3,
            state(),
            RetentionLimits {
                max_sessions: 2,
                max_session_tokens: 32_768,
                max_bytes: bytes.saturating_mul(2),
            },
            super::RetainedPromptSource::GeneratedAssistantReplay,
        );

        assert_eq!(mutation.broken_leases, 0);
        assert!(retained.contains_key(&1));
        assert!(retained.contains_key(&2));
        assert!(!retained.contains_key(&3));
    }

    #[test]
    fn retained_capacity_reservation_reclaims_ordinary_cache_and_rotates_after_drop() {
        let engine = session_cache_test_engine();
        engine.stash_retained(
            1,
            crate::cache::paired::RetainedState::target_only_unchecked_for_test(
                validated_session_target(1),
                vec![7],
            ),
            false,
        );
        assert!(engine.reserve_retained_session(2).is_some());
        assert!(!lock_or_recover(&engine.retained).contains_key(&1));
        assert!(engine.reserve_retained_session(3).is_none());
        assert!(engine.reserve_retained_session_replacing(3, &[2]).is_some());
    }

    #[test]
    fn reservation_claim_ownership_rejects_duplicate_and_foreign_release() {
        let mut reservations = super::RetainedReservations::default();
        let owner = reservations.claim_replacing(7, &[], 1024).unwrap();
        assert!(reservations.claim_replacing(7, &[], 1024).is_none());
        assert!(!reservations.release(super::RetainedReservationClaim {
            session_id: 7,
            owner: owner.owner.wrapping_add(1),
        }));
        assert!(reservations.is_reserved(7));
        assert!(reservations.release(owner));
        assert!(!reservations.is_reserved(7));
    }

    #[test]
    fn reservation_claim_rotates_slot_atomically() {
        let mut reservations = super::RetainedReservations::default();
        let old = reservations.claim_replacing(7, &[], 1024).unwrap();
        let new = reservations.claim_replacing(8, &[7], 1024).unwrap();
        assert!(!reservations.release(old));
        assert!(reservations.is_reserved(8));
        assert!(reservations.release(new));
    }

    #[test]
    fn owner_release_allows_next_seed() {
        let mut reservations = super::RetainedReservations::default();
        let claim = reservations.claim_replacing(7, &[], 1024).unwrap();
        assert!(reservations.release(claim));
        assert!(reservations.claim_replacing(8, &[], 1024).is_some());
    }

    #[test]
    fn live_claim_survives_idle_sweep_and_defines_shrink_floor() {
        let mut reservations = super::RetainedReservations::default();
        reservations.claim_replacing(7, &[], 4096).unwrap();
        reservations.retain_sessions(&std::collections::HashSet::new());
        assert!(reservations.is_reserved(7));
        assert_eq!(reservations.floor_bytes(), 4096);
        assert_eq!(
            super::validate_retained_allocation_floor(4095, 4096),
            Err(4096)
        );
        assert_eq!(
            super::validate_retained_allocation_floor(4096, 4096),
            Ok(())
        );
    }

    #[test]
    fn capacity_apply_serializes_reservation_with_validation_and_swap() {
        use std::sync::{Arc, Mutex, atomic::AtomicUsize};

        let reservations = Arc::new(Mutex::new(super::RetainedReservations::default()));
        let retained = Arc::new(Mutex::new(std::collections::HashMap::new()));
        let capacity = Arc::new(AtomicUsize::new(8192));
        let retained_guard = retained.lock().unwrap();

        let apply_reservations = Arc::clone(&reservations);
        let apply_retained = Arc::clone(&retained);
        let apply_capacity = Arc::clone(&capacity);
        let apply = std::thread::spawn(move || {
            super::apply_retained_capacity_limit_atomic(
                &apply_reservations,
                &apply_retained,
                &apply_capacity,
                4096,
                super::CachePressurePolicy::Normal,
            )
        });

        while reservations.try_lock().is_ok() {
            std::thread::yield_now();
        }
        let claim_reservations = Arc::clone(&reservations);
        let claim_capacity = Arc::clone(&capacity);
        let claim = std::thread::spawn(move || {
            claim_reservations
                .lock()
                .unwrap()
                .claim_replacing(
                    7,
                    &[],
                    claim_capacity.load(std::sync::atomic::Ordering::Acquire),
                )
                .unwrap();
        });

        drop(retained_guard);
        assert!(apply.join().unwrap().is_ok());
        claim.join().unwrap();
        assert_eq!(capacity.load(std::sync::atomic::Ordering::Acquire), 4096);
        assert_eq!(reservations.lock().unwrap().floor_bytes(), 4096);
    }

    #[test]
    fn protected_growth_rejects_shrink_without_publishing_smaller_cap() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let capacity = AtomicUsize::new(8192);
        assert_eq!(
            super::swap_retained_capacity_above_floor(&capacity, 4096, 4096, 6144),
            Err(6144)
        );
        assert_eq!(capacity.load(Ordering::Acquire), 8192);
    }

    #[test]
    fn normal_and_critical_pressure_preserve_reserved_guarantee() {
        use super::{CachePressurePolicy, RetainedKv, enforce_retained_byte_limit};
        use crate::cache::paired::RetainedState;
        use std::collections::{HashMap, HashSet};
        use std::time::Instant;

        for policy in [CachePressurePolicy::Normal, CachePressurePolicy::Critical] {
            let mut retained = HashMap::from([(
                7,
                RetainedKv {
                    state: RetainedState::target_only_unchecked_for_test(
                        AnyCache::KV(Vec::new()),
                        vec![1],
                    ),
                    last_used: Instant::now(),
                    lease_expires_at: None,
                    source: super::RetainedPromptSource::GeneratedAssistantReplay,
                },
            )]);
            let mutation =
                enforce_retained_byte_limit(&mut retained, &HashSet::from([7]), 0, policy);
            assert_eq!(mutation.evicted, 0);
            assert!(retained.contains_key(&7));
        }
    }

    #[test]
    #[ignore = "synthetic MLX engine aborts on this host before lock interleaving runs"]
    fn best_effort_drop_cannot_strip_busy_seed_reservation() {
        let engine = session_cache_test_engine();
        assert!(engine.reserve_retained_session(7).is_some());
        let lock = engine.session_lock_for(7);
        let guard = lock.lock().unwrap();
        assert!(!engine.try_drop_retained_session(7));
        assert!(lock_or_recover(&engine.retained_reservations).is_reserved(7));
        drop(guard);
        assert!(engine.try_drop_retained_session(7));
        assert!(!lock_or_recover(&engine.retained_reservations).is_reserved(7));
    }

    /// Write a config.json file into the given directory with the provided JSON content.
    fn write_config(dir: &std::path::Path, json: &str) {
        std::fs::write(dir.join("config.json"), json).unwrap();
    }

    /// The streaming DFlash path must produce byte-for-byte the same text as the
    /// non-streaming DFlash path — only delivery differs — and the `speculation`
    /// selector must route correctly. Greedy + a low-entropy counting prompt so
    /// the exact decoders agree. Manual:
    ///
    /// ```text
    /// HIGGS_DFLASH_TARGET_DIR=<target dir> HIGGS_DFLASH_DRAFTER_DIR=<drafter dir> \
    /// cargo test -p higgs-engine dflash_streaming_matches_nonstreaming -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "loads real DFlash target + drafter; set HIGGS_DFLASH_TARGET_DIR + HIGGS_DFLASH_DRAFTER_DIR"]
    fn dflash_streaming_matches_nonstreaming() {
        use super::{SimpleEngine, StreamingOutput};
        use crate::chat_template::ChatMessage;
        use crate::mlx_tuning::{MlxRuntimeTuning, RequestedMlxProfile};
        use higgs_models::{SamplingParams, Speculation, turboquant::KvCacheConfig};

        let _ = tracing_subscriber::fmt()
            .with_env_filter("info")
            .with_test_writer()
            .try_init();

        let (Ok(target), Ok(drafter)) = (
            std::env::var("HIGGS_DFLASH_TARGET_DIR"),
            std::env::var("HIGGS_DFLASH_DRAFTER_DIR"),
        ) else {
            println!(
                "skipping dflash_streaming_matches_nonstreaming: set HIGGS_DFLASH_TARGET_DIR + HIGGS_DFLASH_DRAFTER_DIR"
            );
            return;
        };

        let tuning =
            MlxRuntimeTuning::from_model_dir(Path::new(&target), RequestedMlxProfile::Auto);
        let engine = SimpleEngine::load_with_dflash(
            &target,
            KvCacheConfig::default(),
            tuning,
            false,
            Some(Path::new(&drafter)),
            None,
            None,
            PrefillCompressionMode::Off,
            0.10,
            4096,
            32,
            13,
            8,
            PrefillScoreMode::Full,
            7,
            DEFAULT_PFLASH_KEEP_RATIO_MAX,
            DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
            DEFAULT_PFLASH_PLAN_CACHE,
            DEFAULT_PFLASH_PLAN_CACHE_ENTRIES,
            DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD,
            8192,
        )
        .expect("load DFlash engine");

        let messages = [ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content: "Count from 1 to 40. Print only the numbers separated by commas.".to_owned(),
            tool_calls: None,
        }];
        // Thinking OFF: compare the raw counting stream.
        let toks = engine
            .prepare_chat_prompt_with_thinking(&messages, None, false)
            .expect("chat prompt");
        let max_tokens = 96;
        let params = |spec| SamplingParams {
            temperature: 0.0,
            speculation: spec,
            ..SamplingParams::default()
        };
        // Make DFlash deterministic for an exact streaming-vs-buffered diff. The
        // realized-speedup gate is wall-clock dependent (cold vs warm kernels
        // floor to AR differently → different block overshoot at the length
        // limit), so two *separate* gated runs can differ in length. Gate OFF +
        // a fixed block removes that timing dependence; both runs then follow
        // the identical trajectory and must match byte-for-byte.
        dflash_set_fixed_block_env(16);

        // speculation=mtp must reach the MTP head even though a drafter is
        // loaded. `dflash_decode` clears `last_dflash_accepts` on entry and is
        // the only writer; running MTP first leaves it empty, proving the
        // DFlash loop was not entered.
        let mtp = engine
            .generate_with_thinking(
                &toks,
                max_tokens,
                &params(Speculation::Mtp),
                &[],
                false,
                None,
                false,
                None,
                None,
                None,
            )
            .expect("mtp");
        assert!(!mtp.text.is_empty(), "speculation=mtp produced output");
        assert!(
            engine.last_dflash_accepts().is_empty(),
            "speculation=mtp must not enter the DFlash loop"
        );

        // Non-streaming DFlash.
        let non_stream = engine
            .generate_with_thinking(
                &toks,
                max_tokens,
                &params(Speculation::DFlash),
                &[],
                false,
                None,
                false,
                None,
                None,
                None,
            )
            .expect("non-stream dflash");
        assert!(
            !engine.last_dflash_accepts().is_empty(),
            "speculation=dflash must drive the DFlash loop"
        );

        // Streaming DFlash. Capacity exceeds the chunk count, so the engine's
        // blocking_send never blocks without a concurrent receiver.
        let (tx, mut rx) = tokio::sync::mpsc::channel::<StreamingOutput>(8192);
        engine
            .generate_streaming_with_thinking(
                &toks,
                max_tokens,
                &params(Speculation::DFlash),
                &[],
                false,
                None,
                &tx,
                false,
                false,
                None,
                None,
                None,
            )
            .expect("stream dflash");
        drop(tx);
        let mut streamed = String::new();
        let mut saw_finished = false;
        while let Ok(chunk) = rx.try_recv() {
            streamed.push_str(&chunk.new_text);
            saw_finished |= chunk.finished;
        }
        assert!(
            saw_finished,
            "streaming must emit a terminal finished chunk"
        );
        assert_eq!(
            non_stream.text, streamed,
            "streaming DFlash must equal non-streaming DFlash byte-for-byte"
        );

        // Exact greedy decoders agree on token values for this deterministic
        // prompt; lengths may differ by block overshoot, so check prefix.
        assert!(
            dflash_prefix_consistent(&non_stream.text, &mtp.text),
            "MTP and DFlash must agree on the counting sequence:\n dflash={:?}\n mtp={:?}",
            non_stream.text,
            mtp.text
        );
    }

    /// P5: `DFlash` speculative decode must be byte-identical to plain AR greedy
    /// decode (T=0) and reports acceptance length + tok/s. Loads one paired
    /// target/drafter engine, warms both request paths, then alternates plain AR
    /// and `DFlash` in a palindromic order to reduce load and thermal bias.
    /// Manual:
    ///
    /// ```text
    /// HIGGS_DFLASH_TARGET_DIR=<target dir> \
    /// HIGGS_DFLASH_DRAFTER_DIR=<full-Q4 dSpark MLX dir> \
    /// cargo test -p higgs-engine --release \
    ///   dflash_matches_ar_greedy_and_reports_accept_len -- \
    ///   --ignored --exact --nocapture --test-threads=1
    /// ```
    #[test]
    #[ignore = "loads real Bonsai target + full-Q4 dSpark drafter; set HIGGS_DFLASH_TARGET_DIR + HIGGS_DFLASH_DRAFTER_DIR"]
    fn dflash_matches_ar_greedy_and_reports_accept_len() {
        use super::{GenerationPhaseTiming, SimpleEngine};
        use crate::chat_template::ChatMessage;
        use crate::mlx_tuning::{MlxRuntimeTuning, RequestedMlxProfile};
        use higgs_models::{SamplingParams, Speculation, turboquant::KvCacheConfig};

        // Surface the engine's accept_len / per-iter trace logs.
        let _ = tracing_subscriber::fmt()
            .with_env_filter("info")
            .with_test_writer()
            .try_init();

        let target = std::env::var("HIGGS_DFLASH_TARGET_DIR")
            .expect("set HIGGS_DFLASH_TARGET_DIR to the Bonsai-27B target model dir");
        let drafter = std::env::var("HIGGS_DFLASH_DRAFTER_DIR")
            .expect("set HIGGS_DFLASH_DRAFTER_DIR to the full-Q4 dSpark MLX dir");
        dflash_assert_benchmark_power_state("preflight");

        // Own every performance-sensitive policy knob inside the ignored
        // single-test process. In particular, disabling prefix caching makes
        // AR use the same one-shot prompt schedule as DFlash and excludes
        // cache snapshot/store work from the ppN+tg128 wall measurement.
        // Pinning row4 here prevents a nominal "reference" run from silently
        // measuring the pre-TG-LUT verifier when the shell command omits flags.
        let benchmark_draft_cap = std::env::var("HIGGS_TEST_DRAFT_CAP")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|value| (1..=4).contains(value))
            .unwrap_or(4);
        dflash_set_test_env("HIGGS_DFLASH_VERIFY_MODE", "block");
        dflash_set_test_env("HIGGS_DFLASH_GATE", "0");
        dflash_set_test_env("HIGGS_DSPARK_DRAFT_CAP", &benchmark_draft_cap.to_string());
        dflash_set_test_env("HIGGS_DSPARK_TARGET_HEAD", "0");
        dflash_set_test_env("HIGGS_PREFIX_CACHE", "0");
        dflash_set_test_env("HIGGS_BONSAI_TG_LUT4", "1");
        dflash_set_test_env("HIGGS_BONSAI_TG_LUT4_FUSED_MLP", "0");
        dflash_set_test_env("HIGGS_BONSAI_TG_LUT4_M5_WG", "256");
        dflash_set_test_env("HIGGS_DFLASH_FUSED_CONV", "0");
        dflash_set_test_env("HIGGS_DFLASH_GDN_CONFIG_CACHE", "0");
        dflash_set_test_env("HIGGS_BONSAI_ALIGNED_FAST_QMV", "0");

        // Use a chat-templated code/reasoning prompt (dSpark is trained and
        // measured on tasks such as GSM8K/HumanEval/MT-Bench, not raw factual
        // completions). The block verifier's proven request boundary is
        // greedy, no-thinking, no penalties, with the realized-speed gate off.
        let user_prompt = std::env::var("HIGGS_TEST_PROMPT").unwrap_or_else(|_| {
            "Write a Python function that returns the n-th Fibonacci number iteratively.".to_owned()
        });
        let user_prompt = user_prompt.as_str();
        // This throughput harness deliberately rejects thinking mode: forced
        // thinking tokens make the request fall back to canonical S=1.
        let enable_thinking = std::env::var("HIGGS_TEST_THINKING")
            .map(|v| v != "0")
            .unwrap_or(false);
        assert!(
            !enable_thinking,
            "full-Q4 block benchmark requires HIGGS_TEST_THINKING=0"
        );
        let max_tokens = std::env::var("HIGGS_TEST_MAX_TOKENS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(128);
        assert_eq!(max_tokens, 128, "paired benchmark is the tg128 workload");
        assert!(
            std::env::var("HIGGS_DFLASH_GATE").is_ok_and(|value| value == "0"),
            "raw block benchmark requires HIGGS_DFLASH_GATE=0"
        );
        let params = |speculation| SamplingParams {
            temperature: 0.0,
            speculation,
            ..SamplingParams::default()
        };

        let tuning =
            MlxRuntimeTuning::from_model_dir(Path::new(&target), RequestedMlxProfile::Auto);
        let engine = SimpleEngine::load_with_dflash(
            &target,
            KvCacheConfig::default(),
            tuning,
            false,
            Some(Path::new(&drafter)),
            None,
            None,
            PrefillCompressionMode::Off,
            0.10,
            4096,
            32,
            13,
            8,
            PrefillScoreMode::Full,
            7,
            DEFAULT_PFLASH_KEEP_RATIO_MAX,
            DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
            DEFAULT_PFLASH_PLAN_CACHE,
            DEFAULT_PFLASH_PLAN_CACHE_ENTRIES,
            DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD,
            8192,
        )
        .expect("load paired target + drafter");
        let dflash = engine.dflash.as_ref().expect("DFlash state");
        assert!(
            dflash.is_dspark,
            "paired benchmark requires a dSpark sidecar"
        );
        assert!(
            !dflash.dspark_target_head,
            "final reference benchmark requires the drafter's frozen Q4 head"
        );
        assert_eq!(dflash.block_size, 4, "Bonsai dSpark is trained for block 4");
        assert_eq!(
            dflash.draft_cap, benchmark_draft_cap,
            "loaded draft cap must match the requested benchmark experiment"
        );
        assert_eq!(
            dflash.verify_mode,
            DFlashVerifyMode::BatchedTape,
            "final throughput benchmark requires the block verifier"
        );
        let drafter_quant = {
            let drafter = lock_or_recover(&dflash.drafter);
            drafter
                .config
                .quantization
                .clone()
                .expect("full-Q4 drafter must declare quantization")
        };
        assert_eq!(drafter_quant.bits, 4, "frozen drafter head must be Q4");
        assert_eq!(
            drafter_quant.group_size, 32,
            "frozen drafter head must use group size 32"
        );
        assert_eq!(
            drafter_quant.mode,
            higgs_models::quant_mode::QuantMode::Affine,
            "frozen drafter head must use affine Q4"
        );

        let messages = [ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content: user_prompt.to_owned(),
            tool_calls: None,
        }];
        let toks = engine
            .prepare_chat_prompt_with_thinking(&messages, None, enable_thinking)
            .expect("chat prompt");
        println!(
            "paired benchmark: prompt_tokens={} output_tokens={} full_q4=true block={} draft_cap={}",
            toks.len(),
            max_tokens,
            dflash.block_size,
            dflash.draft_cap
        );

        let run = |speculation: Speculation,
                   output_tokens: u32|
         -> (String, f64, GenerationPhaseTiming) {
            // Benchmark a fresh pp+tg request on both paths. Plain AR normally
            // benefits from the engine's in-memory radix cache on repeats,
            // whereas DFlash owns a separate shared target/drafter prefill and
            // does not consult that cache; retaining it here would compare a
            // five-token AR suffix against a full DFlash prompt.
            engine.clear_prefix_cache();
            let t = std::time::Instant::now();
            let out = engine
                .generate_with_thinking(
                    &toks,
                    output_tokens,
                    &params(speculation),
                    &[],
                    false,
                    None,
                    enable_thinking,
                    None,
                    None,
                    None,
                )
                .expect("generate");
            assert_eq!(
                out.completion_tokens, output_tokens,
                "tg workload ended before its requested output length"
            );
            assert_eq!(
                out.finish_reason, "length",
                "tg workload must end by length"
            );
            let elapsed = t.elapsed().as_secs_f64();
            let phase_timing = match speculation {
                Speculation::None => engine
                    .last_ar_timing()
                    .expect("plain AR request must publish phase timing"),
                Speculation::DFlash => engine
                    .last_dflash_timing()
                    .expect("DFlash request must publish phase timing"),
                Speculation::Auto
                | Speculation::Mtp
                | Speculation::Diffusion
                | Speculation::SelfSpec => unreachable!(),
            };
            assert_eq!(
                phase_timing.decode_tokens,
                output_tokens.saturating_sub(1),
                "prefill owns token one and decode must own the remainder"
            );
            (out.text, elapsed, phase_timing)
        };

        let warmup_tokens = std::env::var("HIGGS_TEST_WARMUP_TOKENS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(8);
        if warmup_tokens > 0 {
            let _ = run(Speculation::None, warmup_tokens);
            let _ = run(Speculation::DFlash, warmup_tokens);
        }

        let mut ar_text: Option<String> = None;
        let mut ar_wall_secs = Vec::with_capacity(2);
        let mut df_wall_secs = Vec::with_capacity(2);
        let mut ar_phase_timings = Vec::with_capacity(2);
        let mut df_phase_timings = Vec::with_capacity(2);
        let mut df_matched_drafts = 0_u64;
        let mut df_drafted_tokens = 0_u64;
        // AR, DFlash, DFlash, AR cancels a first-order thermal trend while
        // keeping one model load and fresh request-local caches for every run.
        for (index, speculation) in [
            Speculation::None,
            Speculation::DFlash,
            Speculation::DFlash,
            Speculation::None,
        ]
        .into_iter()
        .enumerate()
        {
            let (text, elapsed, phase_timing) = run(speculation, max_tokens);
            let tps = f64::from(max_tokens) / elapsed;
            println!("run={} mode={speculation:?} wall_tok_s={tps:.2}", index + 1);
            println!(
                "run={} mode={speculation:?} prefill_ms={:.1} decode_ms={:.1} request_ms={:.1} decode_tok_s={:.2}",
                index + 1,
                phase_timing.prefill.as_secs_f64() * 1e3,
                phase_timing.decode.as_secs_f64() * 1e3,
                phase_timing.request.as_secs_f64() * 1e3,
                f64::from(phase_timing.decode_tokens) / phase_timing.decode.as_secs_f64()
            );
            match speculation {
                Speculation::None => {
                    if let Some(reference) = &ar_text {
                        assert_eq!(&text, reference, "AR repeat changed greedy output");
                    } else {
                        ar_text = Some(text.clone());
                    }
                    ar_wall_secs.push(elapsed);
                    ar_phase_timings.push(phase_timing);
                }
                Speculation::DFlash => {
                    assert_eq!(
                        Some(&text),
                        ar_text.as_ref(),
                        "DFlash diverged from AR greedy or crossed max_tokens"
                    );
                    let accepts = engine.last_dflash_accepts();
                    let matches = engine.last_dflash_draft_matches();
                    let draft_counts = engine.last_dflash_draft_counts();
                    assert_eq!(
                        accepts.len(),
                        matches.len(),
                        "each spec round needs emitted and matched-draft telemetry"
                    );
                    assert_eq!(
                        accepts.len(),
                        draft_counts.len(),
                        "each spec round needs its actual proposal width"
                    );
                    let emitted: u32 = accepts.iter().copied().sum();
                    let matched: u32 = matches.iter().copied().sum();
                    assert_eq!(
                        emitted,
                        max_tokens - 1,
                        "prefill emits token one; every remaining tg token must come from spec rounds"
                    );
                    let rounds = u32::try_from(accepts.len()).expect("round count fits u32");
                    let drafted: u32 = draft_counts.iter().copied().sum();
                    df_matched_drafts += u64::from(matched);
                    df_drafted_tokens += u64::from(drafted);
                    println!("DFlash accepts: {accepts:?}");
                    println!("DFlash draft matches: {matches:?}");
                    println!("DFlash draft counts: {draft_counts:?}");
                    println!(
                        "DFlash tau={:.3} exact_match_rate={:.2}%",
                        f64::from(emitted) / f64::from(rounds),
                        100.0 * f64::from(matched) / f64::from(drafted)
                    );
                    df_wall_secs.push(elapsed);
                    df_phase_timings.push(phase_timing);
                }
                Speculation::Auto
                | Speculation::Mtp
                | Speculation::Diffusion
                | Speculation::SelfSpec => unreachable!(),
            }
        }
        dflash_assert_benchmark_power_state("postflight");

        let aggregate_wall_tps = |samples: &[f64]| {
            f64::from(max_tokens) * samples.len() as f64 / samples.iter().sum::<f64>()
        };
        let aggregate_decode_tps = |samples: &[GenerationPhaseTiming]| {
            let tokens: u32 = samples.iter().map(|sample| sample.decode_tokens).sum();
            let secs: f64 = samples
                .iter()
                .map(|sample| sample.decode.as_secs_f64())
                .sum();
            f64::from(tokens) / secs
        };
        let aggregate_request_tps = |samples: &[GenerationPhaseTiming]| {
            f64::from(max_tokens) * samples.len() as f64
                / samples
                    .iter()
                    .map(|sample| sample.request.as_secs_f64())
                    .sum::<f64>()
        };
        let mean_prefill_ms = |samples: &[GenerationPhaseTiming]| {
            samples
                .iter()
                .map(|sample| sample.prefill.as_secs_f64())
                .sum::<f64>()
                * 1e3
                / samples.len() as f64
        };
        let relative_drift = |first: f64, last: f64| {
            let midpoint = (first + last) * 0.5;
            if midpoint > 0.0 {
                (last - first).abs() / midpoint
            } else {
                0.0
            }
        };
        let ar_first = ar_phase_timings.first().expect("first AR timing");
        let ar_last = ar_phase_timings.last().expect("last AR timing");
        let ar_decode_drift = relative_drift(
            ar_first.decode.as_secs_f64() / f64::from(ar_first.decode_tokens),
            ar_last.decode.as_secs_f64() / f64::from(ar_last.decode_tokens),
        );
        let ar_wall_drift = relative_drift(
            *ar_wall_secs.first().expect("first AR wall sample"),
            *ar_wall_secs.last().expect("last AR wall sample"),
        );
        let ar_endpoint_drift = ar_decode_drift.max(ar_wall_drift);
        println!(
            "AR endpoint drift: decode={:.2}% wall={:.2}% gate=3.00%",
            ar_decode_drift * 100.0,
            ar_wall_drift * 100.0
        );
        assert!(
            ar_endpoint_drift <= 0.03,
            "AR endpoint drift {:.2}% exceeds the 3% thermal-stability gate",
            ar_endpoint_drift * 100.0
        );

        let ar_tps = aggregate_wall_tps(&ar_wall_secs);
        let df_tps = aggregate_wall_tps(&df_wall_secs);
        let ar_decode_tps = aggregate_decode_tps(&ar_phase_timings);
        let df_decode_tps = aggregate_decode_tps(&df_phase_timings);
        println!(
            "AR aggregate: wall={ar_tps:.2} decode={ar_decode_tps:.2} request={:.2} tok/s prefill_mean={:.1} ms",
            aggregate_request_tps(&ar_phase_timings),
            mean_prefill_ms(&ar_phase_timings)
        );
        println!(
            "DFlash aggregate: wall={df_tps:.2} decode={df_decode_tps:.2} request={:.2} tok/s prefill_mean={:.1} ms",
            aggregate_request_tps(&df_phase_timings),
            mean_prefill_ms(&df_phase_timings)
        );
        println!("wall speedup vs AR: {:.3}x", df_tps / ar_tps);
        println!(
            "decode speedup vs AR: {:.3}x",
            df_decode_tps / ar_decode_tps
        );

        // The established Bonsai battery result is 1.435x decode throughput
        // versus AR (20.42 -> 29.31 tok/s). Preserve that demonstrated speedup
        // with a 3% relative tolerance, rather than pinning machine-specific
        // absolute rates. Acceptance uses the Prism-style matched/drafted ratio.
        const REFERENCE_DECODE_SPEEDUP: f64 = 1.435;
        const MAX_REFERENCE_TOLERANCE: f64 = 0.03;
        const MIN_ACCEPTANCE_RATE: f64 = 0.87;
        const MIN_DECODE_SPEEDUP: f64 = REFERENCE_DECODE_SPEEDUP * (1.0 - MAX_REFERENCE_TOLERANCE);
        assert!(
            df_drafted_tokens > 0,
            "the dSpark acceptance gate requires drafted tokens"
        );
        let aggregate_acceptance = df_matched_drafts as f64 / df_drafted_tokens as f64;
        let decode_speedup = df_decode_tps / ar_decode_tps;
        println!(
            "dSpark release gates: acceptance={:.2}% floor={:.2}% decode_speedup={decode_speedup:.5}x floor={MIN_DECODE_SPEEDUP:.5}x",
            aggregate_acceptance * 100.0,
            MIN_ACCEPTANCE_RATE * 100.0,
        );
        assert!(
            aggregate_acceptance >= MIN_ACCEPTANCE_RATE,
            "aggregate dSpark acceptance {:.2}% is below the {:.2}% release floor",
            aggregate_acceptance * 100.0,
            MIN_ACCEPTANCE_RATE * 100.0
        );
        assert!(
            decode_speedup >= MIN_DECODE_SPEEDUP,
            "dSpark decode speedup {decode_speedup:.5}x is below the \
             {MIN_DECODE_SPEEDUP:.5}x release floor derived from the demonstrated \
             {REFERENCE_DECODE_SPEEDUP:.3}x battery result"
        );

        // Correctness gate: speculative decode must obey the same output bound
        // and produce exactly the same greedy text as autoregressive decode.
        assert!(
            ar_text.is_some_and(|text| !text.is_empty()),
            "empty generation"
        );
    }

    struct DFlashArMetrics {
        h_bits: f64,
        top1_prob: f64,
        tokens: Vec<u32>,
        text: String,
    }

    struct DFlashRunMetrics {
        text: String,
        accept_mean: f64,
        p10: u32,
        p50: u32,
        p90: u32,
        accept_frac: f64,
    }

    struct DFlashSweepRow {
        task: String,
        h_bits: f64,
        top1_prob: f64,
        accept_mean: f64,
        p10: u32,
        p50: u32,
        p90: u32,
        accept_frac: f64,
        byte_exact: bool,
    }

    #[allow(unsafe_code)]
    fn dflash_set_test_env(key: &str, value: &str) {
        // SAFETY: This ignored manual harness mutates DFlash env knobs before
        // model loading/generation and is intended to be run alone.
        unsafe { std::env::set_var(key, value) };
    }

    fn dflash_assert_benchmark_power_state(stage: &str) {
        #[cfg(target_os = "macos")]
        {
            if std::env::var("HIGGS_TEST_REQUIRE_AC").is_ok_and(|value| value == "0") {
                return;
            }

            let pmset = std::process::Command::new("pmset")
                .args(["-g", "batt"])
                .output()
                .expect("run pmset for dSpark benchmark power preflight");
            assert!(
                pmset.status.success(),
                "dSpark benchmark {stage}: pmset failed with {}",
                pmset.status
            );
            let pmset_stdout = String::from_utf8_lossy(&pmset.stdout);
            assert!(
                pmset_stdout.contains("AC Power"),
                "dSpark benchmark {stage} requires AC power; pmset reported: {pmset_stdout}"
            );

            let minimum_percent = std::env::var("HIGGS_TEST_MIN_BATTERY_PERCENT")
                .ok()
                .and_then(|value| value.parse::<u8>().ok())
                .unwrap_or(20);
            let battery_percent = pmset_stdout.split_whitespace().find_map(|field| {
                let percent_index = field.find('%')?;
                field.get(..percent_index)?.parse::<u8>().ok()
            });
            if let Some(percent) = battery_percent {
                assert!(
                    percent >= minimum_percent,
                    "dSpark benchmark {stage} requires battery >= {minimum_percent}%, got {percent}%"
                );
            }

            let ioreg = std::process::Command::new("ioreg")
                .args(["-rn", "AppleSmartBattery"])
                .output()
                .expect("run ioreg for dSpark benchmark charger preflight");
            assert!(
                ioreg.status.success(),
                "dSpark benchmark {stage}: ioreg failed with {}",
                ioreg.status
            );
            let ioreg_stdout = String::from_utf8_lossy(&ioreg.stdout);
            if ioreg_stdout.contains("AppleSmartBattery") {
                assert!(
                    ioreg_stdout.contains("\"ExternalConnected\" = Yes"),
                    "dSpark benchmark {stage}: charger is detected but not delivering external power"
                );
            }
        }
    }

    fn dflash_set_fixed_block_env(block_size: u32) {
        dflash_set_test_env("HIGGS_DFLASH_GATE", "0");
        dflash_set_test_env("HIGGS_DFLASH_ADAPTIVE", "0");
        dflash_set_test_env("HIGGS_DFLASH_BLOCK_SIZE", &block_size.to_string());
    }

    fn dflash_chat_tokens(engine: &SimpleEngine, prompt: &str) -> Vec<u32> {
        let messages = [ChatMessage {
            reasoning_content: None,
            role: "user".to_owned(),
            content: prompt.to_owned(),
            tool_calls: None,
        }];
        engine
            .prepare_chat_prompt_with_thinking(&messages, None, false)
            .expect("chat prompt")
    }

    fn dflash_entropy_and_top1(row: &[f32]) -> (u32, f64, f64) {
        assert!(!row.is_empty(), "empty logits row");
        let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_logit = f64::from(ranked[0].1);
        let denom = row
            .iter()
            .map(|&v| (f64::from(v) - max_logit).exp())
            .sum::<f64>();
        let denom = denom.max(f64::MIN_POSITIVE);
        let top_n = ranked.len().min(50);
        let top_probs: Vec<f64> = ranked
            .iter()
            .take(top_n)
            .map(|&(_, v)| (f64::from(v) - max_logit).exp() / denom)
            .collect();
        let top_mass = top_probs.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        let entropy = top_probs
            .iter()
            .map(|&p| {
                let q = p / top_mass;
                if q > 0.0 { -q * q.log2() } else { 0.0 }
            })
            .sum::<f64>();
        let top1_prob = top_probs.first().copied().unwrap_or(0.0);
        let token = u32::try_from(ranked[0].0).expect("vocab id overflow");
        (token, entropy, top1_prob)
    }

    fn dflash_ar_entropy_pass(
        engine: &SimpleEngine,
        prompt: &str,
        max_tokens: u32,
    ) -> DFlashArMetrics {
        let prompt_tokens = dflash_chat_tokens(engine, prompt);
        let mut model = lock_or_recover(&engine.model);
        let mut cache = model
            .make_cache_with_config(engine.kv_cache_config)
            .expect("cache");
        let prompt_array = Array::from(prompt_tokens.as_slice()).index(NewAxis);
        let seq_len = prompt_array.shape().get(1).copied().unwrap_or(0);
        let mut logits = if seq_len > engine.tuning.chunked_prefill_threshold() {
            model
                .forward_chunked(
                    &prompt_array,
                    &mut cache,
                    engine.tuning.chunked_prefill_chunk_size(),
                )
                .expect("chunked prefill")
        } else {
            model
                .forward_last_token(&prompt_array, None, &mut cache)
                .expect("prefill")
        };

        let max_tokens_usize = usize::try_from(max_tokens).expect("max_tokens overflow");
        let mut tokens = Vec::with_capacity(max_tokens_usize);
        let mut entropy_sum = 0.0_f64;
        let mut top1_sum = 0.0_f64;

        for step in 0..max_tokens_usize {
            let row = logits
                .index((.., -1, ..))
                .reshape(&[-1])
                .expect("reshape logits")
                .as_dtype(Dtype::Float32)
                .expect("f32 logits");
            eval([&row]).expect("eval logits");
            let (next_token, entropy, top1_prob) = dflash_entropy_and_top1(row.as_slice::<f32>());
            entropy_sum += entropy;
            top1_sum += top1_prob;
            tokens.push(next_token);

            if step + 1 < max_tokens_usize {
                let next_token_i32 = i32::try_from(next_token).expect("token id overflow");
                let single = Array::from_slice(&[next_token_i32], &[1, 1]);
                logits = model
                    .forward(&single, None, &mut cache)
                    .expect("decode step");
            }
        }
        drop(model);

        let text = engine.decode_tokens(&tokens).expect("decode AR tokens");
        let denom = f64::from(max_tokens);
        DFlashArMetrics {
            h_bits: entropy_sum / denom,
            top1_prob: top1_sum / denom,
            tokens,
            text,
        }
    }

    fn dflash_accept_metrics(accepts: &[u32], block_size: u32) -> (f64, u32, u32, u32, f64) {
        if accepts.is_empty() {
            return (0.0, 0, 0, 0, 0.0);
        }
        let mean = accepts.iter().map(|&n| f64::from(n)).sum::<f64>() / accepts.len() as f64;
        let mut sorted = accepts.to_vec();
        sorted.sort_unstable();
        let last = sorted.len() - 1;
        let p10 = sorted[last * 10 / 100];
        let p50 = sorted[last * 50 / 100];
        let p90 = sorted[last * 90 / 100];
        // Every emitted speculative round contains one target correction (or
        // the full-match bonus). Only the remaining rows are accepted draft
        // tokens. Subtract that mandatory target token before reporting the
        // Prism-style draft acceptance fraction.
        let matched_drafts = accepts
            .iter()
            .map(|&emitted| f64::from(emitted.saturating_sub(1).min(block_size)))
            .sum::<f64>()
            / accepts.len() as f64;
        let accept_frac = matched_drafts / f64::from(block_size.max(1));
        (mean, p10, p50, p90, accept_frac)
    }

    #[test]
    fn dspark_accept_fraction_excludes_correction_or_bonus_token() {
        let (mean, _, _, _, fraction) = dflash_accept_metrics(&[5, 4], 4);
        assert!((mean - 4.5).abs() < f64::EPSILON);
        assert!((fraction - 0.875).abs() < f64::EPSILON);
    }

    fn dflash_generation_pass(
        engine: &SimpleEngine,
        prompt: &str,
        max_tokens: u32,
        block_size: u32,
        greedy: &SamplingParams,
    ) -> DFlashRunMetrics {
        let effective_block = engine
            .dflash
            .as_ref()
            .and_then(|state| u32::try_from(state.block_size).ok())
            .expect("DFlash engine missing a positive block size");
        assert_eq!(
            block_size, effective_block,
            "metrics must use the block size selected when the engine loaded"
        );
        let prompt_tokens = dflash_chat_tokens(engine, prompt);
        let out = engine
            .generate_with_thinking(
                &prompt_tokens,
                max_tokens,
                greedy,
                &[],
                false,
                None,
                false,
                None,
                None,
                None,
            )
            .expect("DFlash generation");
        let accepts = engine.last_dflash_accepts();
        let (accept_mean, p10, p50, p90, accept_frac) = dflash_accept_metrics(&accepts, block_size);
        DFlashRunMetrics {
            text: out.text,
            accept_mean,
            p10,
            p50,
            p90,
            accept_frac,
        }
    }

    fn dflash_prefix_consistent(left: &str, right: &str) -> bool {
        if left.len() <= right.len() {
            right.starts_with(left)
        } else {
            left.starts_with(right)
        }
    }

    fn dflash_row_from_metrics(
        task: impl Into<String>,
        ar: &DFlashArMetrics,
        df: DFlashRunMetrics,
    ) -> DFlashSweepRow {
        DFlashSweepRow {
            task: task.into(),
            h_bits: ar.h_bits,
            top1_prob: ar.top1_prob,
            accept_mean: df.accept_mean,
            p10: df.p10,
            p50: df.p50,
            p90: df.p90,
            accept_frac: df.accept_frac,
            byte_exact: !ar.tokens.is_empty() && dflash_prefix_consistent(&ar.text, &df.text),
        }
    }

    fn dflash_sweep_row(
        engine: &SimpleEngine,
        task: impl Into<String>,
        prompt: &str,
        max_tokens: u32,
        block_size: u32,
        greedy: &SamplingParams,
    ) -> DFlashSweepRow {
        let ar = dflash_ar_entropy_pass(engine, prompt, max_tokens);
        let df = dflash_generation_pass(engine, prompt, max_tokens, block_size, greedy);
        dflash_row_from_metrics(task, &ar, df)
    }

    fn dflash_print_table(title: &str, rows: &[DFlashSweepRow]) {
        println!("\n{title}");
        println!(
            "| task | H_bits | top1_prob | accept_mean | p10 | p50 | p90 | accept_frac | byte_exact |"
        );
        println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |");
        for row in rows {
            println!(
                "| {} | {:.3} | {:.3} | {:.2} | {} | {} | {} | {:.3} | {} |",
                row.task,
                row.h_bits,
                row.top1_prob,
                row.accept_mean,
                row.p10,
                row.p50,
                row.p90,
                row.accept_frac,
                row.byte_exact
            );
        }
    }

    fn dflash_repeat_prompt_to_chat_tokens(
        engine: &SimpleEngine,
        prompt: &str,
        target_tokens: usize,
    ) -> String {
        let base_len = dflash_chat_tokens(engine, prompt).len().max(1);
        let reps = (target_tokens / base_len).max(1);
        let mut padded = std::iter::repeat_n(prompt, reps)
            .collect::<Vec<_>>()
            .join("\n\n");
        while dflash_chat_tokens(engine, &padded).len() < target_tokens {
            padded.push_str("\n\n");
            padded.push_str(prompt);
        }
        padded
    }

    #[test]
    #[ignore = "loads real DFlash target + drafter; set HIGGS_DFLASH_TARGET_DIR + HIGGS_DFLASH_DRAFTER_DIR"]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::as_conversions
    )]
    fn dflash_entropy_sweep() {
        use crate::mlx_tuning::{MlxRuntimeTuning, RequestedMlxProfile};
        use higgs_models::turboquant::KvCacheConfig;

        let _ = tracing_subscriber::fmt()
            .with_env_filter("info")
            .with_test_writer()
            .try_init();

        let (target, drafter) = match (
            std::env::var("HIGGS_DFLASH_TARGET_DIR"),
            std::env::var("HIGGS_DFLASH_DRAFTER_DIR"),
        ) {
            (Ok(target), Ok(drafter)) => (target, drafter),
            _ => {
                println!(
                    "skipping dflash_entropy_sweep: set HIGGS_DFLASH_TARGET_DIR + HIGGS_DFLASH_DRAFTER_DIR"
                );
                return;
            }
        };

        const MAX_TOKENS: u32 = 160;
        const DEFAULT_BLOCK_SIZE: u32 = 16;
        const MULT_TABLES: &str = "Print the multiplication tables from 1 x 1 through 12 x 12 in ascending order. Use one equation per line.";
        const COUNT_200: &str = "Count from 1 to 200. Print only the numbers separated by commas.";
        const JSON_RECORDS: &str = "Emit 24 JSON objects, one per line, with schema {\"id\": number, \"name\": \"item-N\", \"active\": true, \"score\": number}. Use deterministic ascending ids.";
        const CSV_TABLE: &str = "Create a CSV table with columns day,city,temperature_c,condition for 40 rows. Use predictable city names City01 through City40.";
        const STRUCT_GETTERS: &str = "Write repetitive Rust code for a UserProfile struct with fields id, name, email, age, city, country, plan, created_at, and add simple getter methods for every field.";
        const SORT_ALGORITHM: &str = "Write an iterative insertion sort implementation in Python, then walk through sorting [9, 4, 7, 1, 3, 8] step by step.";
        const CAPITALS: &str = "List the capitals of these countries in order: France, Germany, Italy, Spain, Portugal, Netherlands, Belgium, Austria, Poland, Czechia, Denmark, Sweden, Norway, Finland, Ireland, Greece, Turkey, Egypt, Japan, Canada.";
        const UNIT_CONVERSIONS: &str = "Create a unit conversion table for meters to feet from 1 through 40 meters. Use four decimal places.";
        const TRANSLATION: &str = "Translate this paragraph from English to French: The research team tested a compact solar pump in three villages. During the dry season, farmers used it to irrigate tomato fields, compare fuel savings, and record maintenance issues.";
        const GSM8K: &str = "Solve this word problem with clear arithmetic steps: A bakery made 186 muffins. It sold 48 before lunch, baked 3 more trays with 24 muffins each, then packed the rest equally into 7 boxes. How many muffins were in each box, and how many were left over?";
        const PHOTOSYNTHESIS: &str = "Explain photosynthesis for a technically curious reader. Cover chlorophyll, light reactions, carbon fixation, water splitting, and why the process matters to ecosystems.";
        const STORY: &str = "Write a vivid short story about an archivist who discovers that a city map changes every midnight. Include sensory detail and an unresolved final image.";

        const PROMPTS: [(&str, &str); 12] = [
            ("multiplication tables", MULT_TABLES),
            ("count 1..200", COUNT_200),
            ("fixed-schema JSON", JSON_RECORDS),
            ("CSV table", CSV_TABLE),
            ("struct getters", STRUCT_GETTERS),
            ("iterative sort", SORT_ALGORITHM),
            ("capitals list", CAPITALS),
            ("unit conversion", UNIT_CONVERSIONS),
            ("EN-FR translation", TRANSLATION),
            ("GSM8K word problem", GSM8K),
            ("photosynthesis", PHOTOSYNTHESIS),
            ("short story", STORY),
        ];

        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };

        let load_engine = |block_size: u32| -> SimpleEngine {
            dflash_set_fixed_block_env(block_size);
            let tuning =
                MlxRuntimeTuning::from_model_dir(Path::new(&target), RequestedMlxProfile::Auto);
            SimpleEngine::load_with_dflash(
                &target,
                KvCacheConfig::default(),
                tuning,
                false,
                Some(Path::new(&drafter)),
                None,
                None,
                PrefillCompressionMode::Off,
                0.10,
                4096,
                32,
                13,
                8,
                PrefillScoreMode::Full,
                7,
                DEFAULT_PFLASH_KEEP_RATIO_MAX,
                DEFAULT_PFLASH_MAX_AUTO_PREFILL_RATIO,
                DEFAULT_PFLASH_PLAN_CACHE,
                DEFAULT_PFLASH_PLAN_CACHE_ENTRIES,
                DEFAULT_PFLASH_SUFFIX_IDENTITY_THRESHOLD,
                8192,
            )
            .expect("load DFlash engine")
        };

        let engine = load_engine(DEFAULT_BLOCK_SIZE);
        let effective_block = engine
            .dflash
            .as_ref()
            .and_then(|state| u32::try_from(state.block_size).ok())
            .expect("loaded DFlash state");
        let is_dspark = engine.dflash.as_ref().is_some_and(|state| state.is_dspark);

        let mut entropy_rows = Vec::new();
        for &(label, prompt) in &PROMPTS {
            entropy_rows.push(dflash_sweep_row(
                &engine,
                label,
                prompt,
                MAX_TOKENS,
                effective_block,
                &greedy,
            ));
        }
        entropy_rows.sort_by(|a, b| a.h_bits.total_cmp(&b.h_bits));
        dflash_print_table("## ENTROPY", &entropy_rows);

        let mut context_rows = Vec::new();
        for &(label, prompt) in &[
            ("context multiplication", MULT_TABLES),
            ("context story", STORY),
        ] {
            for target_tokens in [512_usize, 4096, 16_384] {
                let padded = dflash_repeat_prompt_to_chat_tokens(&engine, prompt, target_tokens);
                context_rows.push(dflash_sweep_row(
                    &engine,
                    format!("{label}-{target_tokens}"),
                    &padded,
                    MAX_TOKENS,
                    effective_block,
                    &greedy,
                ));
            }
        }
        dflash_print_table("## CONTEXT", &context_rows);

        let sort_ar = dflash_ar_entropy_pass(&engine, SORT_ALGORITHM, MAX_TOKENS);
        drop(engine);

        let mut block_rows = Vec::new();
        let block_sizes = if is_dspark {
            // dSpark's log-SNR/Markov schedule is trained for one fixed block.
            // Pretending HIGGS_DFLASH_BLOCK_SIZE changed it produced duplicate
            // runs with false 8/16 labels and wrong utilization denominators.
            vec![effective_block]
        } else {
            vec![4_u32, 8, 16]
        };
        for block_size in block_sizes {
            let block_engine = load_engine(block_size);
            let actual_block = block_engine
                .dflash
                .as_ref()
                .and_then(|state| u32::try_from(state.block_size).ok())
                .expect("loaded DFlash block state");
            let df = dflash_generation_pass(
                &block_engine,
                SORT_ALGORITHM,
                MAX_TOKENS,
                actual_block,
                &greedy,
            );
            block_rows.push(dflash_row_from_metrics(
                format!("iterative sort block {actual_block}"),
                &sort_ar,
                df,
            ));
        }
        dflash_print_table("## BLOCK", &block_rows);
    }

    /// Gemma chat models stop on `<end_of_turn>`, which their `config.json` often
    /// omits from `eos_token_id`. It must be resolved from the tokenizer and added.
    #[test]
    fn extract_eos_tokens_adds_gemma_end_of_turn() {
        let dir = tempfile::tempdir().unwrap();
        write_config(
            dir.path(),
            r#"{"model_type":"gemma3_text","eos_token_id":1}"#,
        );
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"106":{"content":"<end_of_turn>"}}}"#,
        )
        .unwrap();
        let ids = extract_eos_tokens(dir.path());
        assert!(ids.contains(&1), "base eos retained: {ids:?}");
        assert!(ids.contains(&106), "gemma <end_of_turn> added: {ids:?}");
    }

    /// `generation_config.json`'s `eos_token_id` (used by HF at inference) is unioned in.
    #[test]
    fn extract_eos_tokens_unions_generation_config() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type":"llama","eos_token_id":2}"#);
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"eos_token_id":[2,7]}"#,
        )
        .unwrap();
        let ids = extract_eos_tokens(dir.path());
        assert!(
            ids.contains(&2) && ids.contains(&7),
            "union with generation_config: {ids:?}"
        );
    }

    /// Non-Gemma models must not pull in `<end_of_turn>`.
    #[test]
    fn extract_eos_tokens_non_gemma_ignores_end_of_turn() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type":"llama","eos_token_id":2}"#);
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"106":{"content":"<end_of_turn>"}}}"#,
        )
        .unwrap();
        let ids = extract_eos_tokens(dir.path());
        assert_eq!(ids, vec![2], "non-gemma must not add end_of_turn: {ids:?}");
    }

    /// When config.json omits `eos_token_id`, harvest the EOS from
    /// `tokenizer_config.json`'s standard `eos_token` field. Without this,
    /// generation can only stop at `max_tokens`, pegging the GPU indefinitely.
    #[test]
    fn extract_eos_tokens_harvests_eos_token_field() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type":"llama"}"#); // no eos_token_id
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"eos_token":"<|end_of_text|>","added_tokens_decoder":{"2":{"content":"<|end_of_text|>"}}}"#,
        )
        .unwrap();
        let ids = extract_eos_tokens(dir.path());
        assert!(
            ids.contains(&2),
            "harvested eos_token from tokenizer_config: {ids:?}"
        );
    }

    /// When there is no explicit `eos_token` field, fall back to scanning the
    /// added special tokens for a known end-of-sequence signature, and never
    /// mistake a begin-of-sequence token for EOS.
    #[test]
    fn extract_eos_tokens_scans_added_tokens_for_eos_signature() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type":"llama"}"#); // no eos_token_id
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"2":{"content":"<|end_of_text|>"},"1":{"content":"<s>"}}}"#,
        )
        .unwrap();
        let ids = extract_eos_tokens(dir.path());
        assert!(ids.contains(&2), "scanned EOS signature added: {ids:?}");
        assert!(!ids.contains(&1), "BOS must not be treated as EOS: {ids:?}");
    }

    // --- detect_thinking_support tests ---

    /// MiniCPM5-style: a non-reasoning `model_type` (llama) but a chat template
    /// that exposes the `enable_thinking` switch ⇒ thinking-capable.
    #[test]
    fn detect_thinking_from_template_marker() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type": "llama"}"#);
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{%- if enable_thinking %}<think>\n{%- endif %}",
        )
        .unwrap();
        assert!(detect_thinking_support(dir.path()));
    }

    /// Qwen3.5 reasoning `model_type` is detected even without a template file.
    #[test]
    fn detect_thinking_from_model_type() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type": "qwen3_5_moe"}"#);
        assert!(detect_thinking_support(dir.path()));
    }

    // --- MTP gate ---

    /// A request carrying images must NEVER take the MTP/speculative-decode
    /// path, even on an MTP-enabled model: draft logits at image positions are
    /// meaningless. The gate predicate must reject any request with an image
    /// batch while still admitting otherwise-identical text requests.
    #[test]
    fn image_request_disables_mtp() {
        // Same request twice — with and without an image batch.
        assert!(
            mtp_allowed(true, true, false, false, false, 0.0),
            "text-only greedy request is MTP-eligible"
        );
        assert!(
            !mtp_allowed(true, true, true, false, false, 0.0),
            "image request must never take the MTP path"
        );
    }

    /// The other MTP preconditions stay enforced by the same predicate.
    #[test]
    fn mtp_allowed_keeps_existing_preconditions() {
        // MTP disabled in runtime tuning.
        assert!(!mtp_allowed(false, true, false, false, false, 0.0));
        // Model without MTP heads.
        assert!(!mtp_allowed(true, false, false, false, false, 0.0));
        // Constrained decoding.
        assert!(!mtp_allowed(true, true, false, true, false, 0.0));
        // Logprobs requested.
        assert!(!mtp_allowed(true, true, false, false, true, 0.0));
        // Non-greedy sampling.
        assert!(!mtp_allowed(true, true, false, false, false, 0.7));
    }

    /// A plain Llama (no reasoning `model_type`, no `enable_thinking` in the
    /// template) must NOT be treated as a thinking model.
    #[test]
    fn no_thinking_for_plain_llama() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type": "llama"}"#);
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{%- for m in messages %}{{ m.content }}{%- endfor %}",
        )
        .unwrap();
        assert!(!detect_thinking_support(dir.path()));
    }

    // --- derive_model_name tests ---

    #[test]
    fn test_derive_model_name_plain_directory() {
        let name = derive_model_name(Path::new("/home/user/models/Llama-3.2-1B"));
        assert_eq!(name, "Llama-3.2-1B");
    }

    #[test]
    fn test_derive_model_name_hf_cache_path() {
        let path = "/Users/me/.cache/huggingface/hub/models--mlx-community--Qwen3-Coder-Next-4bit/snapshots/7b9321eabb85ce79625cac3f61ea691e4ea984b5";
        let name = derive_model_name(Path::new(path));
        assert_eq!(name, "mlx-community/Qwen3-Coder-Next-4bit");
    }

    #[test]
    fn test_derive_model_name_hf_cache_no_org() {
        let path = "/cache/models--MyModel/snapshots/abc123";
        let name = derive_model_name(Path::new(path));
        assert_eq!(name, "MyModel");
    }

    #[test]
    fn test_derive_model_name_relative_path() {
        let name = derive_model_name(Path::new("./my-model"));
        assert_eq!(name, "my-model");
    }

    #[test]
    fn adaptive_draft_depth_respects_configured_cap() {
        let mut depth = adaptive_draft_depth_for_cap(1);

        depth.observe(1, 1);

        assert_eq!(depth.current(), 1);
    }

    /// Create a temp dir, write config.json with the given content, and return
    /// the result of `extract_eos_tokens`.
    fn eos_from_config(json: &str) -> Vec<u32> {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), json);
        super::extract_eos_tokens(dir.path())
    }

    #[test]
    fn test_with_chat_terminator() {
        // VibeThinker case: config lists only <|endoftext|>; tokenizer adds <|im_end|>.
        assert_eq!(
            with_chat_terminator(vec![151643], Some(151645)),
            vec![151643, 151645]
        );
        // Already present (Qwen3.5/3.6): no duplicate.
        assert_eq!(
            with_chat_terminator(vec![151643, 151645], Some(151645)),
            vec![151643, 151645]
        );
        // Non-Qwen model with no <|im_end|>: unchanged.
        assert_eq!(with_chat_terminator(vec![2], None), vec![2]);
    }

    #[test]
    fn test_single_stop_sequence_found() {
        let result = check_stop_sequences("Hello world, goodbye!", &["goodbye".to_owned()]);
        assert_eq!(result, Some("Hello world, ".to_owned()));
    }

    #[test]
    fn test_no_stop_sequence_match() {
        let stops = vec!["goodbye".to_owned(), "farewell".to_owned()];
        assert!(check_stop_sequences("Hello world", &stops).is_none());
    }

    #[test]
    fn test_empty_stop_sequences_list() {
        assert!(check_stop_sequences("Hello world", &[]).is_none());
    }

    #[test]
    fn test_empty_text() {
        assert!(check_stop_sequences("", &["hello".to_owned()]).is_none());
    }

    #[test]
    fn test_stop_sequence_at_beginning() {
        let result = check_stop_sequences("STOP rest of text", &["STOP".to_owned()]);
        assert_eq!(result, Some(String::new()));
    }

    #[test]
    fn test_stop_sequence_at_end() {
        let result = check_stop_sequences("Hello world END", &["END".to_owned()]);
        assert_eq!(result, Some("Hello world ".to_owned()));
    }

    fn assert_stop_sequence(text: &str, stops: &[&str], expected: &str) {
        let owned_stops: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
        let result = check_stop_sequences(text, &owned_stops);
        assert_eq!(result, Some(expected.to_owned()));
    }

    #[test]
    fn test_multiple_stop_sequences_earliest_wins() {
        assert_stop_sequence("aaa bbb ccc ddd", &["ccc", "bbb"], "aaa ");
    }

    #[test]
    fn test_multiple_stop_sequences_earliest_wins_reverse_order() {
        assert_stop_sequence("aaa bbb ccc ddd", &["bbb", "ccc"], "aaa ");
    }

    #[test]
    fn test_overlapping_stop_sequences_prefix() {
        // "ab" is a prefix of "abc". "ab" appears first at position 0.
        let stops = vec!["abc".to_owned(), "ab".to_owned()];
        assert_eq!(check_stop_sequences("abc def", &stops), Some(String::new()));
    }

    #[test]
    fn test_stop_sequence_appears_multiple_times() {
        let result = check_stop_sequences("before stop middle stop after", &["stop".to_owned()]);
        assert_eq!(result, Some("before ".to_owned()));
    }

    #[test]
    fn test_stop_sequence_is_entire_text() {
        assert_eq!(
            check_stop_sequences("STOP", &["STOP".to_owned()]),
            Some(String::new())
        );
    }

    #[test]
    fn test_stop_sequence_with_newlines() {
        let result = check_stop_sequences("line one\nline two\nline three", &["\n".to_owned()]);
        assert_eq!(result, Some("line one".to_owned()));
    }

    #[test]
    fn test_extract_eos_tokens_single_number() {
        assert_eq!(
            eos_from_config(r#"{"eos_token_id": 151643}"#),
            vec![151_643]
        );
    }

    #[test]
    fn test_extract_eos_tokens_array() {
        assert_eq!(
            eos_from_config(r#"{"eos_token_id": [151643, 151645]}"#),
            vec![151_643, 151_645]
        );
    }

    #[test]
    fn test_extract_eos_tokens_missing_field() {
        assert!(eos_from_config(r#"{"model_type": "qwen2"}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_unexpected_type() {
        assert!(eos_from_config(r#"{"eos_token_id": "string"}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_missing_config_file() {
        let dir = tempfile::tempdir().unwrap();
        assert!(super::extract_eos_tokens(dir.path()).is_empty());
    }

    // -- Additional check_stop_sequences edge cases --

    #[test]
    fn test_stop_sequence_substring_of_another() {
        assert_stop_sequence("Hello stop_now world", &["stop_now", "stop"], "Hello ");
    }

    #[test]
    fn test_stop_sequence_unicode() {
        let stops = vec!["\u{1F600}".to_owned()];
        assert!(check_stop_sequences("Hello world, a]b stop here", &stops).is_none());

        let result = check_stop_sequences("Hello \u{1F600} world", &stops);
        assert_eq!(result, Some("Hello ".to_owned()));
    }

    #[test]
    fn test_stop_sequence_unicode_multibyte() {
        let stops = vec!["arr\u{00EA}t".to_owned()];
        let result = check_stop_sequences("Bonjour le monde, arr\u{00EA}t ici", &stops);
        assert_eq!(result, Some("Bonjour le monde, ".to_owned()));
    }

    #[test]
    fn test_stop_sequence_very_long_text_short_stop() {
        let long_text = format!("{}STOP{}", "a".repeat(10_000), "b".repeat(5_000));
        let result = check_stop_sequences(&long_text, &["STOP".to_owned()]);
        assert_eq!(result, Some("a".repeat(10_000)));
    }

    // -- Additional extract_eos_tokens edge cases --

    #[test]
    fn test_extract_eos_tokens_float_value() {
        // serde_json parses 151643.0 as a float, and as_u64() returns None for floats
        assert!(eos_from_config(r#"{"eos_token_id": 151643.0}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_string_value() {
        assert!(eos_from_config(r#"{"eos_token_id": "not_a_number"}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_nested_array() {
        // Inner arrays are not numbers, so as_u64() returns None for them
        assert!(eos_from_config(r#"{"eos_token_id": [[1, 2], [3, 4]]}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_negative_number() {
        // as_u64() returns None for negative numbers
        assert!(eos_from_config(r#"{"eos_token_id": -1}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_very_large_number() {
        // u32::MAX is 4294967295; as_u64() succeeds but u32::try_from fails
        assert!(eos_from_config(r#"{"eos_token_id": 4294967296}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_empty_array() {
        assert!(eos_from_config(r#"{"eos_token_id": []}"#).is_empty());
    }

    #[test]
    fn test_extract_eos_tokens_mixed_types_in_array() {
        // Only numeric entries are extracted; "two" is skipped
        assert_eq!(
            eos_from_config(r#"{"eos_token_id": [1, "two", 3]}"#),
            vec![1, 3]
        );
    }

    #[test]
    fn test_estimate_paged_kv_blocks_clamps_to_minimum() {
        assert_eq!(estimate_paged_kv_blocks(512, 512, 512, 64), 256);
    }

    #[test]
    fn test_estimate_paged_kv_blocks_clamps_to_maximum() {
        assert_eq!(estimate_paged_kv_blocks(usize::MAX, 1, 1, 1), 4096);
    }

    #[test]
    fn test_estimate_paged_kv_blocks_scales_with_geometry() {
        assert_eq!(
            estimate_paged_kv_blocks(512 * 1024 * 1024, 8, 128, 64),
            2048
        );
    }

    #[test]
    fn test_parse_enabled_flag_accepts_common_truthy_values() {
        assert_eq!(parse_enabled_flag(Some("1")), Some(true));
        assert_eq!(parse_enabled_flag(Some("true")), Some(true));
        assert_eq!(parse_enabled_flag(Some("On")), Some(true));
        assert_eq!(parse_enabled_flag(Some("yes")), Some(true));
        assert_eq!(parse_enabled_flag(None), None);
        assert_eq!(parse_enabled_flag(Some("0")), Some(false));
        assert_eq!(parse_enabled_flag(Some("false")), Some(false));
        assert_eq!(parse_enabled_flag(Some("off")), Some(false));
        assert_eq!(parse_enabled_flag(Some("no")), Some(false));
        assert_eq!(parse_enabled_flag(Some("unexpected")), None);
    }

    // -----------------------------------------------------------------------
    // find_stop_in_tail
    // -----------------------------------------------------------------------

    #[test]
    fn find_stop_in_tail_empty_stops_returns_none() {
        assert_eq!(find_stop_in_tail("hello world", 5, &[]), None);
    }

    #[test]
    fn find_stop_in_tail_finds_stop_in_new_text() {
        let stops = vec!["</s>".to_owned()];
        // "hello</s>" with the last 4 bytes new
        assert_eq!(find_stop_in_tail("hello</s>", 4, &stops), Some(5));
    }

    #[test]
    fn find_stop_in_tail_finds_stop_spanning_boundary() {
        let stops = vec!["STOP".to_owned()];
        // "abcSTOP" where only "OP" is new; "ST" was emitted previously
        assert_eq!(find_stop_in_tail("abcSTOP", 2, &stops), Some(3));
    }

    #[test]
    fn find_stop_in_tail_ignores_stop_fully_in_old_text() {
        let stops = vec!["XY".to_owned()];
        // "XYabcdefgh" with 2 new bytes: the scan window covers the last
        // 2 + (2 - 1) = 3 bytes only, so the old "XY" is not rescanned.
        assert_eq!(find_stop_in_tail("XYabcdefgh", 2, &stops), None);
    }

    #[test]
    fn find_stop_in_tail_earliest_of_multiple() {
        let stops = vec!["BBB".to_owned(), "AAA".to_owned()];
        assert_eq!(find_stop_in_tail("xAAAyBBBz", 9, &stops), Some(1));
    }

    #[test]
    fn find_stop_in_tail_handles_multibyte_boundary() {
        let stops = vec!["端".to_owned()];
        // The tail start can land mid-codepoint; it must back up to a
        // char boundary instead of panicking. "日本語端" = 4 chars, 12 bytes.
        assert_eq!(find_stop_in_tail("日本語端", 3, &stops), Some(9));
    }

    // -----------------------------------------------------------------------
    // IncrementalDetok
    // -----------------------------------------------------------------------

    /// Minimal word-level tokenizer with a byte-level decoder for detok tests.
    fn word_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "WordLevel",
                "vocab": {"Hello": 0, "Ġworld": 1, "!": 2, "ðŁĺ": 3, "Ģ": 4},
                "unk_token": "Hello"
            }
        }"#;
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    /// Empty skip-id set for detok tests that exercise plain (non-special)
    /// tokens, where `skip_special_tokens` makes no difference.
    fn no_skip() -> std::sync::Arc<std::collections::HashSet<u32>> {
        std::sync::Arc::new(std::collections::HashSet::new())
    }

    /// `content_preserving_skip_ids` strips control tokens (chat delimiters,
    /// sentinels, the explicit EOS list) but keeps content-bearing special
    /// tokens so tool-call markup reaches the parser.
    #[test]
    fn skip_ids_strip_control_but_keep_content_special_tokens() {
        let mut tok = Tokenizer::new(tokenizers::models::bpe::BPE::default());
        let _ = tok.add_special_tokens([
            tokenizers::AddedToken::from("<|im_end|>", true),
            tokenizers::AddedToken::from("</s>", true),
            tokenizers::AddedToken::from("<function>", true),
            tokenizers::AddedToken::from("<tool_call>", true),
        ]);
        let _ = tok.add_tokens([tokenizers::AddedToken::from("<|tool_call_start|>", false)]);
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let skip = super::content_preserving_skip_ids(&tok, &[im_end, 7]);

        // Stripped: <|…|> delimiter, the </s> sentinel, and the explicit eos id.
        assert!(skip.contains(&im_end), "<|…|> delimiter is a control token");
        assert!(
            skip.contains(&tok.token_to_id("</s>").unwrap()),
            "</s> sentinel stripped"
        );
        assert!(skip.contains(&7), "explicit eos id retained");
        // Preserved: content-bearing tool-call markup the parser depends on.
        assert!(
            !skip.contains(&tok.token_to_id("<function>").unwrap()),
            "<function> preserved for the tool-call parser"
        );
        assert!(
            !skip.contains(&tok.token_to_id("<tool_call>").unwrap()),
            "<tool_call> preserved"
        );
        assert!(
            !skip.contains(&tok.token_to_id("<|tool_call_start|>").unwrap()),
            "non-special <|…|> markup (LFM2 tool calls) preserved"
        );
    }

    #[test]
    fn incremental_detok_emits_per_token_diffs() {
        let tokenizer = word_tokenizer();
        let mut tokens: Vec<u32> = vec![0];
        let first = tokenizer.decode(&tokens, true).unwrap();
        let mut detok = IncrementalDetok::new(first.clone(), tokens.len(), no_skip());

        tokens.push(1);
        let second = detok.append(&tokenizer, &tokens).unwrap();
        tokens.push(2);
        let third = detok.append(&tokenizer, &tokens).unwrap();

        let full = tokenizer.decode(&tokens, true).unwrap();
        assert_eq!(format!("{first}{second}{third}"), full);
        assert_eq!(detok.text, full);
    }

    #[test]
    fn incremental_detok_flush_without_pending_is_empty() {
        let tokenizer = word_tokenizer();
        let mut tokens: Vec<u32> = vec![0];
        let first = tokenizer.decode(&tokens, true).unwrap();
        let mut detok = IncrementalDetok::new(first, tokens.len(), no_skip());

        tokens.push(1);
        detok.append(&tokenizer, &tokens).unwrap();
        assert_eq!(detok.flush(&tokenizer, &tokens).unwrap(), "");
    }

    // Tokens 3 and 4 are the byte-level pieces of 😀 (U+1F600).
    // Appending only token 3 must hold back the incomplete UTF-8 sequence
    // (return ""), and appending both tokens must emit the full emoji.
    #[test]
    fn incremental_detok_first_token_partial_utf8_held_back() {
        let tokenizer = word_tokenizer();
        let mut detok = IncrementalDetok::new(String::new(), 0, no_skip());

        // First partial piece: held back, no replacement char emitted
        let held = detok.append(&tokenizer, &[3]).unwrap();
        assert_eq!(held, "", "partial UTF-8 token must be held back");

        // Completing the sequence emits the full emoji
        let emitted = detok.append(&tokenizer, &[3, 4]).unwrap();
        assert_eq!(emitted, "😀", "completing UTF-8 should emit the emoji");

        let full = tokenizer.decode(&[3u32, 4], true).unwrap();
        assert_eq!(detok.text, full, "detok.text must equal full decode");
    }

    // flush() must emit any bytes held back by append(), and a second flush
    // on the same (now-fully-drained) detok must return "".
    #[test]
    fn incremental_detok_flush_emits_pending() {
        let tokenizer = word_tokenizer();
        let mut detok = IncrementalDetok::new(String::new(), 0, no_skip());

        // Partial piece held back
        let held = detok.append(&tokenizer, &[3]).unwrap();
        assert_eq!(held, "", "partial UTF-8 must be held back before flush");

        // flush must emit something (a replacement char is acceptable here)
        let flushed = detok.flush(&tokenizer, &[3]).unwrap();
        assert!(!flushed.is_empty(), "flush must emit held-back text");

        // A second flush on an already-drained detok returns ""
        let flushed2 = detok.flush(&tokenizer, &[3]).unwrap();
        assert_eq!(flushed2, "", "second flush must return empty string");
    }

    // find_stop_in_tail must identify a stop whose prefix was already emitted,
    // returning the byte position that lets the caller emit the prefix ("hi")
    // before the stop ("STOP") in the same new-text window.
    #[test]
    fn find_stop_in_tail_first_token_prefix_and_stop() {
        let stops = vec!["STOP".to_owned()];
        // "hiSTOP": all 6 bytes are new, stop starts at byte 2
        assert_eq!(
            find_stop_in_tail("hiSTOP", 6, &stops),
            Some(2),
            "stop at pos 2 so 'hi' can be emitted as prefix"
        );
    }
}

/// Clover self-speculation against the shared caches. The radix entry and the
/// retained session may hold stock prefill rows only (the fast-rows verify
/// rows are not append-stable), and reuse must not change the output. These
/// run on the 4-layer Clover slice (`HIGGS_CLOVER_FIXTURE_DIR`, built by
/// `examples/clover_reference_fixture.py`), so they are ignored by default.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod self_spec_cache_tests {
    use std::path::Path;

    use higgs_models::{
        AnyCache, SamplingParams, Speculation, cache::KvCacheView, qwen3_next::LayerCache,
        turboquant::KvCacheConfig,
    };
    use mlx_rs::{
        Array,
        ops::indexing::{IndexOp, NewAxis},
    };

    use super::{SessionOutcome, SimpleEngine, hybrid_checkpoint_boundary};
    use crate::chat_template::ChatMessage;
    use crate::mlx_tuning::{MlxRuntimeTuning, RequestedMlxProfile};

    const MAX_NEW: u32 = 24;

    fn slice_engine() -> Option<SimpleEngine> {
        let dir = std::env::var("HIGGS_CLOVER_FIXTURE_DIR").ok()?;
        let model_dir = Path::new(&dir).join("slice");
        let tuning = MlxRuntimeTuning::from_model_dir(&model_dir, RequestedMlxProfile::Baseline);
        let kv_cache_config = KvCacheConfig {
            max_retained_sessions: 2,
            retained_idle_secs: 0,
            kv_cache_bytes: 1 << 30,
            ..KvCacheConfig::default()
        };
        Some(
            SimpleEngine::load(&model_dir, kv_cache_config, tuning, false, None, 0, false)
                .expect("load the Clover slice"),
        )
    }

    fn user(content: &str) -> ChatMessage {
        ChatMessage {
            role: "user".to_owned(),
            content: content.to_owned(),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    fn self_spec_params() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            speculation: Speculation::SelfSpec,
            ..SamplingParams::default()
        }
    }

    /// A prompt whose conversation body spans several prefix-cache blocks.
    fn long_prompt(engine: &SimpleEngine) -> (Vec<u32>, Vec<u32>) {
        let text =
            "The ocean regulates the climate by storing heat and carbon dioxide. ".repeat(12);
        let prompt = engine
            .prepare_chat_prompt_with_thinking(&[user(&text)], None, false)
            .unwrap();
        let suffix = engine.gen_prompt_suffixes.for_request(false).to_vec();
        assert!(!suffix.is_empty() && prompt.ends_with(&suffix));
        assert!(prompt.len() - suffix.len() >= 64, "body spans two blocks");
        (prompt, suffix)
    }

    /// Stock chunked prefill on a fresh cache, one forward per segment of
    /// `segments` (a single segment is a cold one-shot prefill; a split
    /// reproduces a stock warm continuation). The reference every shared
    /// entry must match bit for bit.
    fn stock_prefill(engine: &SimpleEngine, segments: &[&[u32]]) -> AnyCache {
        let mut model = engine.model.lock().unwrap();
        let _exec = higgs_models::mlx_exec::acquire();
        let mut cache = model
            .make_cache_with_config(engine.kv_cache_config)
            .unwrap();
        for tokens in segments {
            let logits = model
                .forward_chunked(
                    &Array::from(*tokens).index(NewAxis),
                    &mut cache,
                    engine.tuning.chunked_prefill_chunk_size(),
                )
                .unwrap();
            let mut targets = vec![&logits];
            targets.extend(cache.eval_targets());
            higgs_models::mlx_exec::eval(targets).unwrap();
        }
        cache
    }

    /// The resident state arrays of a hybrid cache, layer by layer: the K/V
    /// rows actually written (not the stepped buffer) and the GDN states.
    fn resident_arrays(cache: &AnyCache) -> Vec<(String, Array)> {
        let AnyCache::Hybrid(layers) = cache else {
            panic!("the Clover slice uses a hybrid cache");
        };
        let mut out = Vec::new();
        for (layer, entry) in layers.iter().enumerate() {
            match entry {
                Some(LayerCache::KV(kv)) => {
                    let view = kv.peek_view().unwrap().expect("prefilled KV layer");
                    let KvCacheView::Dense { keys, values } = view else {
                        panic!("dense KV expected");
                    };
                    out.push((format!("layer {layer} keys"), keys));
                    out.push((format!("layer {layer} values"), values));
                }
                Some(LayerCache::Arrays(gdn)) => {
                    out.push((
                        format!("layer {layer} conv_state"),
                        gdn.conv_state.clone().expect("conv state"),
                    ));
                    out.push((
                        format!("layer {layer} ssm_state"),
                        gdn.ssm_state.clone().expect("ssm state"),
                    ));
                }
                None => {}
            }
        }
        out
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        a.as_dtype(mlx_rs::Dtype::Float32)
            .unwrap()
            .subtract(b.as_dtype(mlx_rs::Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item()
    }

    fn assert_bit_identical(actual: &AnyCache, expected: &AnyCache, what: &str) {
        let _exec = higgs_models::mlx_exec::acquire();
        assert_eq!(
            actual.resident_len(),
            expected.resident_len(),
            "{what}: resident length"
        );
        let actual = resident_arrays(actual);
        let expected = resident_arrays(expected);
        assert_eq!(actual.len(), expected.len(), "{what}: state array count");
        for ((name, a), (_, e)) in actual.iter().zip(&expected) {
            assert_eq!(a.shape(), e.shape(), "{what}: {name} shape");
            assert_eq!(a.dtype(), e.dtype(), "{what}: {name} dtype");
            let equal: bool = a.eq(e).unwrap().all(None).unwrap().item();
            assert!(
                equal,
                "{what}: {name} differs from the stock prefill (max abs diff {})",
                max_abs_diff(a, e)
            );
        }
    }

    fn radix_entry(engine: &SimpleEngine, prompt: &[u32]) -> (usize, AnyCache) {
        let _exec = higgs_models::mlx_exec::acquire();
        let hit = engine
            .prefix_cache
            .lock()
            .unwrap()
            .find_memory_prefix(prompt)
            .expect("radix entry for the prompt");
        (hit.prefix_len, hit.cache)
    }

    fn retained_session(engine: &SimpleEngine, session_id: u64) -> (Vec<u32>, AnyCache) {
        let exec = higgs_models::mlx_exec::acquire();
        let retained = engine.retained.lock().unwrap();
        let state = &retained.get(&session_id).expect("retained session").state;
        let cache = state.fork_target_cache_for_session(&exec).unwrap();
        (state.tokens().to_vec(), cache)
    }

    #[test]
    #[ignore = "needs HIGGS_CLOVER_FIXTURE_DIR (loads the 4-layer Clover slice)"]
    fn self_spec_radix_entry_is_stock_prefill_and_reuse_keeps_output() {
        let Some(engine) = slice_engine() else {
            return;
        };
        let (prompt, suffix) = long_prompt(&engine);
        let run = || {
            engine
                .generate_with_thinking(
                    &prompt,
                    MAX_NEW,
                    &self_spec_params(),
                    &[],
                    false,
                    None,
                    false,
                    None,
                    None,
                    None,
                )
                .unwrap()
                .text
        };
        engine.clear_prefix_cache();
        let cold = run();
        assert_eq!(
            engine.prefix_cache_len(),
            1,
            "self_spec stores the stock prefix"
        );

        let expected_len = hybrid_checkpoint_boundary(prompt.len() - suffix.len());
        let (stored_len, stored) = radix_entry(&engine, &prompt);
        assert_eq!(
            stored_len, expected_len,
            "entry ends at the block-aligned body"
        );
        let reference = stock_prefill(&engine, &[&prompt[..expected_len]]);
        assert_bit_identical(
            &stored,
            &reference,
            "radix entry after a cold self_spec request",
        );

        let warm = run();
        assert_eq!(
            warm, cold,
            "self_spec with a cached prefix must reproduce the cold output"
        );
        let (_, stored) = radix_entry(&engine, &prompt);
        assert_bit_identical(
            &stored,
            &reference,
            "radix entry after a warm self_spec request",
        );
    }

    /// A new conversation that repeats an earlier one's system prompt reuses
    /// it from the shared-preamble checkpoint, on the AR and self-spec routes
    /// alike: the checkpoint is the stock prefill of the preamble, and the
    /// warm output equals the same request with an empty cache.
    #[test]
    #[ignore = "needs HIGGS_CLOVER_FIXTURE_DIR (loads the 4-layer Clover slice)"]
    fn new_conversation_reuses_the_shared_system_preamble() {
        let Some(engine) = slice_engine() else {
            return;
        };
        let system = ChatMessage {
            role: "system".to_owned(),
            content: "You are a careful coding agent. Read files before editing them, \
                      run the tests after every change, and report what you verified. "
                .repeat(24),
            reasoning_content: None,
            tool_calls: None,
        };
        let prompt = |question: &str| {
            engine
                .prepare_chat_prompt_with_thinking(&[system.clone(), user(question)], None, false)
                .unwrap()
        };
        let first = prompt("Summarize the ocean's role in the climate.");
        let second = prompt("List three rivers in Europe and their lengths, as a table.");
        let preamble_end = engine.system_preamble_end(&first).expect("system preamble");
        let checkpoint = preamble_end / 32 * 32;
        assert!(checkpoint >= super::PREAMBLE_CHECKPOINT_MIN_TOKENS);
        assert_eq!(first[..checkpoint], second[..checkpoint]);

        for params in [
            self_spec_params(),
            SamplingParams {
                temperature: 0.0,
                speculation: Speculation::None,
                ..SamplingParams::default()
            },
        ] {
            let run = |prompt: &[u32]| {
                engine
                    .generate_with_thinking(
                        prompt,
                        MAX_NEW,
                        &params,
                        &[],
                        false,
                        None,
                        false,
                        None,
                        None,
                        None,
                    )
                    .unwrap()
            };
            engine.clear_prefix_cache();
            let cold_second = run(&second).text;

            engine.clear_prefix_cache();
            run(&first);
            let (stored_len, stored) = radix_entry(&engine, &second);
            assert_eq!(
                stored_len, checkpoint,
                "{:?}: preamble entry",
                params.speculation
            );
            assert_bit_identical(
                &stored,
                &stock_prefill(&engine, &[&first[..checkpoint]]),
                "shared-preamble checkpoint",
            );
            let warm = run(&second);
            assert_eq!(
                warm.cached_prompt_tokens,
                u32::try_from(checkpoint).unwrap(),
                "{:?}: the second conversation starts from the preamble",
                params.speculation
            );
            assert_eq!(
                warm.text, cold_second,
                "{:?}: reuse must not change the output",
                params.speculation
            );
        }
    }

    #[test]
    #[ignore = "needs HIGGS_CLOVER_FIXTURE_DIR (loads the 4-layer Clover slice)"]
    fn self_spec_session_retains_stock_prompt_state_and_continues_exactly() {
        let Some(engine) = slice_engine() else {
            return;
        };
        let (prompt1, suffix) = long_prompt(&engine);
        let params = self_spec_params();
        engine.clear_prefix_cache();
        let turn1 = engine
            .generate_continued_with_thinking(7, &prompt1, MAX_NEW, &params, false)
            .unwrap();
        assert_eq!(turn1.outcome, SessionOutcome::ExactBootstrap);
        let (retained_tokens, retained) = retained_session(&engine, 7);
        assert_eq!(
            retained_tokens, prompt1,
            "the session retains the prompt boundary only"
        );
        assert_bit_identical(
            &retained,
            &stock_prefill(&engine, &[&prompt1]),
            "retained session after turn 1",
        );

        // Turn 2 extends turn 1's prompt exactly, as a rendered history does.
        // The suffix spans more than 17 rows: the stock prefill of a shorter
        // tail takes a different kernel path and is not bit-identical to the
        // same rows inside a one-shot prefill (measured on this slice: tails
        // of 1-17 rows differ, 18-40 match), on the AR session path as well.
        let mut prompt2 = prompt1.clone();
        prompt2.extend(
            engine
                .tokenizer()
                .encode(
                    "Tell me more about how the ocean stores heat, and why the deep water matters.",
                    false,
                )
                .unwrap()
                .get_ids(),
        );
        prompt2.extend(&suffix);
        assert!(
            prompt2.len() - prompt1.len() >= 18,
            "suffix spans at least 18 rows"
        );
        let turn2 = engine
            .generate_continued_with_thinking(7, &prompt2, MAX_NEW, &params, false)
            .unwrap();
        assert_eq!(turn2.outcome, SessionOutcome::Continued);
        assert_eq!(
            usize::try_from(turn2.prefilled_tokens).unwrap(),
            prompt2.len() - prompt1.len(),
            "a continued turn prefills only the new suffix"
        );
        let (retained_tokens, retained) = retained_session(&engine, 7);
        assert_eq!(retained_tokens, prompt2);
        // The continuation stock-prefills the suffix onto the retained prompt
        // state, so the reference is the same stock split (a one-shot prefill
        // of the whole prompt differs by kernel tiling, as on the AR path).
        assert_bit_identical(
            &retained,
            &stock_prefill(&engine, &[&prompt1, &prompt2[prompt1.len()..]]),
            "retained session after turn 2",
        );

        // Cold restart of turn 2: a new session with the radix cleared.
        engine.clear_prefix_cache();
        let cold = engine
            .generate_continued_with_thinking(8, &prompt2, MAX_NEW, &params, false)
            .unwrap();
        assert_eq!(cold.outcome, SessionOutcome::ExactBootstrap);
        assert_eq!(
            turn2.text, cold.text,
            "a continued self_spec turn must match a cold restart"
        );
    }
}
