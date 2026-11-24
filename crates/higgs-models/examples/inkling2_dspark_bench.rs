//! Greedy target-versus-DSpark decode on identical prompt token IDs.
//! inkling2_dspark_bench MODEL DRAFT_DIR IDS_JSON [CAP] [TOKENS] [ceiling]

use std::{collections::BTreeMap, path::Path, time::Instant};

use higgs_models::inkling2::load_inkling2_model;
use higgs_models::inkling2_dspark::{InklingSpecDecode, load_inkling2_dspark_drafter};
use mlx_rs::Array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let [_, model_dir, draft_dir, ids_path, options @ ..] = args.as_slice() else {
        return Err(
            "usage: inkling2_dspark_bench MODEL DRAFT_DIR IDS_JSON [CAP] [TOKENS] [ceiling]".into(),
        );
    };
    let cap = options.first().map(|v| v.parse()).transpose()?.unwrap_or(3);
    let count: usize = options.get(1).map(|v| v.parse()).transpose()?.unwrap_or(64);
    if count < 2 {
        return Err("TOKENS must be at least two".into());
    }
    let prompts: BTreeMap<String, Vec<u32>> = serde_json::from_slice(&std::fs::read(ids_path)?)?;
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(Path::new(model_dir).join("config.json"))?)?;
    let eos = config["eos_token_id"].as_u64();
    let mut model = load_inkling2_model(model_dir)?;
    let mut draft = load_inkling2_dspark_drafter(
        Path::new(draft_dir),
        model.args.text_config.final_logit_softcapping,
    )?;
    draft.fold_head(|x| model.lm_head_raw(x))?;
    eprintln!("draft and folded head loaded");
    for (name, ids) in prompts {
        let mut target = model.make_cache();
        let input = Array::from_slice(&ids, &[1, i32::try_from(ids.len())?]);
        let logits = model.forward(&input, None, &mut target)?;
        let greedy = |logits: &Array| -> Result<u32, Box<dyn std::error::Error>> {
            Ok(mlx_rs::argmax_axis!(logits, -1)?.item::<u32>())
        };
        let mut baseline = vec![greedy(&logits)?];
        let start = Instant::now();
        for _ in 1..count {
            let pending = baseline[baseline.len() - 1];
            let logits =
                model.forward(&Array::from_slice(&[pending], &[1, 1]), None, &mut target)?;
            baseline.push(greedy(&logits)?);
        }
        let baseline_rate = (count - 1) as f64 / start.elapsed().as_secs_f64();
        drop(target);

        let (mut state, first) = InklingSpecDecode::prefill(&mut model, &mut draft, &ids, 1024)?;
        let mut generated = vec![first];
        let (mut proposed, mut accepted, mut rounds) = (0, 0, 0);
        let start = Instant::now();
        while generated.len() < count {
            let pending = generated[generated.len() - 1];
            let result = state.step(
                &mut model,
                &mut draft,
                pending,
                cap.min(count - generated.len() - 1),
            )?;
            proposed += result.proposed;
            accepted += result.accepted;
            rounds += 1;
            generated.extend(result.tokens);
        }
        let spec_rate = (count - 1) as f64 / start.elapsed().as_secs_f64();
        let equal_prefix = baseline
            .iter()
            .zip(&generated)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "{}",
            serde_json::json!({
                "prompt": name, "prompt_tokens": ids.len(), "output_tokens": count, "cap": cap,
                "plain_tps": baseline_rate, "spec_tps": spec_rate, "first_mismatch": (equal_prefix < count).then_some(equal_prefix),
                "proposed": proposed, "accepted": accepted, "rounds": rounds,
                "first_greedy_eos": baseline.iter().position(|&id| Some(u64::from(id)) == eos),
                "first_speculative_eos": generated.iter().position(|&id| Some(u64::from(id)) == eos),
                "greedy_at_mismatch": baseline.get(equal_prefix),
                "speculative_at_mismatch": generated.get(equal_prefix),
            })
        );

        if options.get(2).is_some_and(|value| value == "ceiling") {
            for width in [2, 3, 4, 8] {
                let mut cache = model.make_cache();
                model.forward(&input, None, &mut cache)?.eval()?;
                let start = Instant::now();
                for ids in baseline[..count - 1].chunks(width) {
                    let input = Array::from_slice(ids, &[1, i32::try_from(ids.len())?]);
                    let logits = model.forward_all_logits(&input, None, &mut cache)?;
                    mlx_rs::argmax_axis!(&logits, -1)?.eval()?;
                }
                println!(
                    "{}",
                    serde_json::json!({
                        "prompt": name, "verify_width": width,
                        "oracle_tps": (count - 1) as f64 / start.elapsed().as_secs_f64(),
                    })
                );
            }
        }
    }
    Ok(())
}
