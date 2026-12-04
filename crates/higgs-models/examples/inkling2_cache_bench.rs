//! Compare per-loop and last-loop KV with HIGGS_INKLING_LAST_LOOP_KV=0 or 1.
//! Usage: inkling2_cache_bench MODEL IDS_JSON [DECODE_TOKENS]

use std::{collections::BTreeMap, time::Instant};

use higgs_models::{AnyCache, inkling2::load_inkling2_model};
use mlx_rs::Array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let [_, model_path, prompt_path, options @ ..] = args.as_slice() else {
        return Err("usage: inkling2_cache_bench MODEL IDS_JSON [DECODE_TOKENS]".into());
    };
    let count: usize = options
        .first()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(48);
    if count < 2 {
        return Err("DECODE_TOKENS must be at least two".into());
    }
    let prompts: BTreeMap<String, Vec<u32>> = serde_json::from_slice(&std::fs::read(prompt_path)?)?;
    let mut model = load_inkling2_model(model_path)?;
    let select = |logits: &Array| -> Result<u32, mlx_rs::error::Exception> {
        mlx_rs::argmax_axis!(logits, -1).and_then(|row| row.try_item())
    };
    for (label, prompt) in prompts {
        if prompt.is_empty() {
            return Err(format!("empty prompt: {label}").into());
        }
        let mut cache = model.make_cache();
        let prefill_start = Instant::now();
        let mut next = 0;
        for chunk in prompt.chunks(1024) {
            let logits = model.forward(
                &Array::from_slice(chunk, &[1, i32::try_from(chunk.len())?]),
                None,
                &mut cache,
            )?;
            next = select(&logits)?;
        }
        let prefill_s = prefill_start.elapsed().as_secs_f64();
        let mut tokens = vec![next];
        let decode_start = Instant::now();
        for _ in 1..count {
            let logits = model.forward(&Array::from_slice(&[next], &[1, 1]), None, &mut cache)?;
            next = select(&logits)?;
            tokens.push(next);
        }
        let decode_s = decode_start.elapsed().as_secs_f64();
        let cache_bytes = AnyCache::Inkling(cache).approx_bytes();
        println!(
            "{}",
            serde_json::json!({
                "prompt": label,
                "prompt_tokens": prompt.len(),
                "prefill_seconds": prefill_s,
                "decode_tps": (count - 1) as f64 / decode_s,
                "cache_bytes": cache_bytes,
                "tokens": tokens,
            })
        );
    }
    Ok(())
}
