//! Dump Inkling-2 logits for the mlx-lm parity check (`scripts/inkling2_parity.py`).
//!
//! Usage: `inkling2_logits <model_dir> <ids.json> <out_dir> [f32]`
//!
//! `f32` casts every bf16 parameter to f32 first (quantized weights untouched)
//! so all activations run in f32, isolating porting bugs from bf16 rounding.
//!
//! Writes `<out_dir>/<name>.safetensors` with `oneshot` (`[T, V]` prefill
//! logits over the whole sequence) and `stepped` (`[tail, V]`: two prefill
//! chunks then one token at a time — exercises rotating KV, conv windows,
//! per-visit loop caches).

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]

use std::collections::{BTreeMap, HashMap};

use higgs_models::inkling2::load_inkling2_model;
use mlx_rs::{Array, Dtype, module::Module as _, module::ModuleParameters, ops, ops::indexing::IndexOp};

const TAIL: i32 = 12;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (model_dir, ids_path, out_dir, f32) = match args.as_slice() {
        [_, m, i, o] => (m, i, o, false),
        [_, m, i, o, mode] if mode == "f32" => (m, i, o, true),
        _ => panic!("usage: inkling2_logits <model_dir> <ids.json> <out_dir> [f32]"),
    };
    let seqs: BTreeMap<String, Vec<i32>> =
        serde_json::from_str(&std::fs::read_to_string(ids_path).unwrap()).unwrap();
    std::fs::create_dir_all(out_dir).unwrap();

    let mut model = load_inkling2_model(model_dir).unwrap();
    if f32 {
        for p in model.parameters_mut().flatten().into_values() {
            if p.dtype() == Dtype::Bfloat16 {
                *p = p.as_dtype(Dtype::Float32).unwrap();
            }
            p.eval().unwrap();
        }
    }

    for (name, ids) in &seqs {
        let len = ids.len() as i32;
        let tokens = Array::from_slice(
            &ids.iter().map(|&t| t as u32).collect::<Vec<_>>(),
            &[len],
        )
        .reshape(&[1, len])
        .unwrap();

        // Oneshot: full prefill, every position.
        let mut cache = model.make_cache();
        let oneshot = model
            .forward_all_logits(&tokens, None, &mut cache)
            .unwrap()
            .index(0);

        // Stepped: two prefill chunks, then single tokens for the tail.
        let head = (len - TAIL).max(1);
        let first = (head / 2).max(1);
        let chunk = tokens.index((.., 0..first));
        let mut cache = model.make_cache();
        model
            .forward_all_logits(&chunk, None, &mut cache)
            .unwrap();
        if first < head {
            model
                .forward_all_logits(&tokens.index((.., first..head)), None, &mut cache)
                .unwrap();
        }
        let mut rows = Vec::new();
        for i in head..len {
            rows.push(
                model
                    .forward(&tokens.index((.., i..i + 1)), None, &mut cache)
                    .unwrap(),
            );
        }
        // Each step returns `[1, V]` for the last token; stack to `[tail, V]`.
        let stepped = ops::concatenate_axis(&rows.iter().collect::<Vec<_>>(), 1)
            .unwrap()
            .index(0);

        let out = HashMap::from([
            ("oneshot".to_owned(), oneshot),
            ("stepped".to_owned(), stepped),
        ]);
        Array::save_safetensors(&out, None, format!("{out_dir}/{name}.safetensors")).unwrap();
        println!("{name}: {len} tokens, tail starts at {head}");
    }
}
