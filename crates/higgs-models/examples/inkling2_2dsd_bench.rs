//! Compare greedy decode with the VarLoop 2DSD drafter.
//! Usage: inkling2_2dsd_bench TARGET DRAFTER IDS_JSON [TOKENS] [grouped]

use std::{collections::BTreeMap, path::Path, time::Instant};

use higgs_models::{
    inkling2::load_inkling2_model, inkling2_2dsd::load_inkling2_2dsd_drafter,
    inkling2_2dsd_decode::Inkling2DsdDecode,
};
use mlx_rs::Array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let [_, target, draft, prompt_path, options @ ..] = args.as_slice() else {
        return Err("usage: inkling2_2dsd_bench TARGET DRAFTER IDS_JSON [TOKENS] [grouped]".into());
    };
    let count: usize = options
        .first()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(32);
    if count < 2 {
        return Err("TOKENS must be at least two".into());
    }
    let grouped = options.get(1).is_some_and(|mode| mode == "grouped");
    let prompts: BTreeMap<String, Vec<u32>> = serde_json::from_slice(&std::fs::read(prompt_path)?)?;
    let mut model = load_inkling2_model(target)?;
    let mut drafter = load_inkling2_2dsd_drafter(Path::new(draft))?;
    let select = |logits: &Array| mlx_rs::argmax_axis!(logits, -1)?.try_item::<u32>();
    for (label, prompt) in prompts {
        if prompt.is_empty() {
            return Err(format!("empty prompt: {label}").into());
        }
        let mut cache = model.make_cache();
        let mut next = 0;
        for chunk in prompt.chunks(1024) {
            let input = Array::from_slice(chunk, &[1, i32::try_from(chunk.len())?]);
            next = select(&model.forward(&input, None, &mut cache)?)?;
        }
        let mut baseline = vec![next];
        let start = Instant::now();
        for _ in 1..count {
            let input = Array::from_slice(&[next], &[1, 1]);
            next = select(&model.forward(&input, None, &mut cache)?)?;
            baseline.push(next);
        }
        let plain_tps = (count - 1) as f64 / start.elapsed().as_secs_f64();
        drop(cache);

        let (mut state, first) =
            Inkling2DsdDecode::prefill(&mut model, &mut drafter, &prompt, 1024)?;
        let mut actual = vec![first];
        let (mut accepted, mut proposed) = (0, 0);
        let start = Instant::now();
        while let Some(&pending) = actual.last().filter(|_| actual.len() < count) {
            let cap = 3.min(count - actual.len() - 1);
            let round = if grouped {
                state.step_grouped(&mut model, &mut drafter, pending, cap)?
            } else {
                state.step(&mut model, &mut drafter, pending, cap)?
            };
            proposed += round.proposed;
            accepted += round.accepted;
            actual.extend(round.tokens);
        }
        let spec_tps = (count - 1) as f64 / start.elapsed().as_secs_f64();
        let first_mismatch = baseline.iter().zip(&actual).position(|(a, b)| a != b);
        println!(
            "{}",
            serde_json::json!({
                "prompt": label,
                "prompt_tokens": prompt.len(),
                "output_tokens": count,
                "grouped": grouped,
                "plain_tps": plain_tps,
                "spec_tps": spec_tps,
                "proposed": proposed,
                "accepted": accepted,
                "first_mismatch": first_mismatch,
            })
        );
    }
    Ok(())
}
