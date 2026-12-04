//! Opt-in prompt-lookup verification experiment for Qwen4.
//!
//! Usage:
//! `cargo run --release -p higgs-models --example qwen4_lookup_bench -- <model_dir> <ids.txt> [min_suffix]`
//!
//! `ids.txt` is a required whitespace-separated stream of token IDs. The
//! optional minimum lookup suffix defaults to five tokens. This tool performs
//! one warm AR/lookup pair followed by five alternating ABBA pairs. It aborts
//! if any lookup completion differs from the AR control.
#![allow(clippy::unwrap_used, clippy::print_stdout, clippy::indexing_slicing)]

use std::{env, fs, path::Path, time::Instant};

use higgs_models::qwen4::{self, Qwen4Cache, Qwen4Model};
use mlx_rs::{Array, error::Exception, ops::indexing::argmax_axis};

const COMPLETION_TOKENS: usize = 128;
const DRAFT_TOKENS: usize = 3;
const MAX_SUFFIX: usize = 12;

#[derive(Clone, Copy, Debug, Default)]
struct Stats {
    seconds: f64,
    drafts: usize,
    accepted: usize,
    repairs: usize,
    ar_calls: usize,
}

fn argmax(logits: &Array) -> Result<Vec<u32>, Exception> {
    let tokens = argmax_axis(logits, -1, None)?;
    tokens.eval()?;
    Ok(tokens.as_slice::<u32>().to_vec())
}

fn proposal(history: &[u32], min_suffix: usize) -> Option<[u32; DRAFT_TOKENS]> {
    let max_suffix = MAX_SUFFIX.min(history.len().saturating_sub(DRAFT_TOKENS));
    for suffix in (min_suffix..=max_suffix).rev() {
        let query = &history[history.len() - suffix..];
        if let Some(position) = history[..history.len() - DRAFT_TOKENS]
            .windows(suffix)
            .rposition(|window| window == query)
        {
            return history[position + suffix..position + suffix + DRAFT_TOKENS]
                .try_into()
                .ok();
        }
    }
    None
}

fn token_input(tokens: &[u32]) -> Array {
    Array::from_slice(tokens, &[1, i32::try_from(tokens.len()).unwrap()])
}

fn prefill(model: &Qwen4Model, prompt: &[u32]) -> Result<(Qwen4Cache, u32), Exception> {
    let mut cache = model.make_cache();
    let mut next = None;
    for chunk in prompt.chunks(128) {
        next = Some(argmax(&model.forward(&token_input(chunk), &mut cache)?)?[0]);
    }
    Ok((cache, next.expect("prompt must contain at least one token")))
}

fn replay(
    model: &Qwen4Model,
    cache: &mut Qwen4Cache,
    tokens: impl IntoIterator<Item = u32>,
) -> Result<(), Exception> {
    for token in tokens {
        model
            .forward_hidden(&token_input(&[token]), cache)?
            .eval()?;
    }
    Ok(())
}

fn generate(
    model: &Qwen4Model,
    seed: &Qwen4Cache,
    prompt: &[u32],
    first: u32,
    lookup: bool,
    min_suffix: usize,
) -> Result<(Vec<u32>, Stats), Exception> {
    let mut cache = seed.clone();
    let mut history = prompt.to_vec();
    history.push(first);
    let mut emitted = vec![first];
    let mut stats = Stats::default();
    let started = Instant::now();

    while emitted.len() < COMPLETION_TOKENS {
        let previous = *history.last().expect("generation history is nonempty");
        let draft = lookup
            .then(|| proposal(&history, min_suffix))
            .flatten()
            .filter(|_| COMPLETION_TOKENS - emitted.len() >= DRAFT_TOKENS + 1);

        if let Some(draft) = draft {
            stats.drafts += 1;
            let saved = cache.clone();
            let verification = token_input(&[previous, draft[0], draft[1], draft[2]]);
            let targets = argmax(&model.forward_all_logits(&verification, &mut cache)?)?;
            let matched = draft
                .iter()
                .zip(&targets)
                .take_while(|(proposal, target)| proposal == target)
                .count();
            stats.accepted += matched;

            if matched < DRAFT_TOKENS {
                stats.repairs += 1;
                cache = saved;
                replay(
                    model,
                    &mut cache,
                    std::iter::once(previous).chain(draft[..matched].iter().copied()),
                )?;
            }
            emitted.extend_from_slice(&targets[..matched + 1]);
            history.extend_from_slice(&targets[..matched + 1]);
        } else {
            stats.ar_calls += 1;
            let next = argmax(&model.forward(&token_input(&[previous]), &mut cache)?)?[0];
            emitted.push(next);
            history.push(next);
        }
    }
    stats.seconds = started.elapsed().as_secs_f64();
    Ok((emitted, stats))
}

fn print_run(label: &str, lookup: bool, stats: Stats) {
    let emitted = COMPLETION_TOKENS - 1;
    println!(
        "{label:>8} lookup={lookup:<5} emitted={emitted:3} tok/s={:.2} accepted={} repairs={} drafts={} ar_calls={}",
        emitted as f64 / stats.seconds,
        stats.accepted,
        stats.repairs,
        stats.drafts,
        stats.ar_calls,
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let (model_dir, ids_file, min_suffix) = match args.as_slice() {
        [_, model_dir, ids_file] => (model_dir, ids_file, 5),
        [_, model_dir, ids_file, min_suffix] => (model_dir, ids_file, min_suffix.parse()?),
        _ => panic!("usage: qwen4_lookup_bench <model_dir> <whitespace_ids.txt> [min_suffix]"),
    };
    assert!(
        (1..=MAX_SUFFIX).contains(&min_suffix),
        "min_suffix must be in 1..={MAX_SUFFIX}"
    );
    let prompt: Vec<u32> = fs::read_to_string(ids_file)?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    assert!(
        !prompt.is_empty(),
        "IDs file must contain at least one token"
    );

    let model = qwen4::load(Path::new(model_dir))?;
    let vocab_size = u32::try_from(model.config.vocab_size).expect("validated positive vocab size");
    if let Some((position, token)) = prompt
        .iter()
        .copied()
        .enumerate()
        .find(|(_, token)| *token >= vocab_size)
    {
        panic!("token ID {token} at position {position} is outside vocab size {vocab_size}");
    }
    let (seed, first) = prefill(&model, &prompt)?;
    println!(
        "prompt_tokens={} completion_tokens={COMPLETION_TOKENS} min_suffix={min_suffix}",
        prompt.len()
    );

    // The first AR/lookup pair is a warm-up. The five measured pairs alternate
    // ABBA ordering so a monotonic thermal/cache drift cannot favor one mode.
    let modes = [
        false, true, false, true, true, false, false, true, true, false, false, true,
    ];
    let mut control: Option<Vec<u32>> = None;
    for (run, lookup) in modes.into_iter().enumerate() {
        let (emitted, stats) = generate(&model, &seed, &prompt, first, lookup, min_suffix)?;
        if let Some(expected) = &control {
            assert_eq!(
                &emitted,
                expected,
                "greedy divergence in {} run {}",
                if lookup { "lookup" } else { "AR" },
                run + 1
            );
        } else {
            control = Some(emitted);
        }
        let label = if run < 2 {
            format!("warm-{}", run + 1)
        } else {
            format!("pair-{}", (run - 2) / 2 + 1)
        };
        print_run(&label, lookup, stats);
    }
    Ok(())
}
