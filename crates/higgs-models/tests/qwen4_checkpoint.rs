//! Full-device Qwen4 verification. Generate the oracle with `scripts/qwen4_checkpoint_reference.py`,
//! exit MLX-LM, then run `cargo test --release -p higgs-models --test qwen4_checkpoint -- --ignored --nocapture`.
use std::{
    env, fs,
    path::{Path, PathBuf},
};

use higgs_models::qwen4;
use mlx_rs::{Array, Dtype, ops::indexing::IndexOp};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const CHECKPOINT_REV: &str = "4516e87f30a760cf71d80a71b3f36fbdd866242a";
const MLX_LM_REV: &str = "7b35ab57159442082a64f0a8282ea61b4940cd17";
const CONFIG_SHA: &str = "e7551a460f9366fbd5d82979ee526b128f782df7a529d1da90e1f0d0dc4fe649";
const INDEX_SHA: &str = "402330fa301d03cff0964b2eec05c3fadabc6596a97a5cbed7ee0f62c7f8eca5";
// Initial full-checkpoint acceptance bounds in logit units. Check both the
// worst vocabulary position and the error across all positions at every step.
const MAX_ABS_LOGIT_ERROR: f32 = 0.25;
const MAX_RMS_LOGIT_ERROR: f64 = 0.03125;

#[derive(Deserialize)]
struct Oracle {
    snapshot_revision: String,
    mlx_lm_revision: String,
    mlx_version: String,
    prefill_chunk: usize,
    prompt_ids: Vec<i32>,
    greedy_ids: Vec<i32>,
    output_vocab: i32,
}

fn artifact_path(key: &str) -> PathBuf {
    env::var_os(key)
        .unwrap_or_else(|| panic!("set {key} for the full checkpoint test"))
        .into()
}

fn require_digest(path: &Path, digest: &str) {
    let data = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        format!("{:x}", Sha256::digest(data)),
        digest,
        "{}",
        path.display()
    );
}

#[test]
#[ignore = "requires the 22.65 GiB 3-bit checkpoint and a pinned MLX-LM oracle"]
fn quantized_checkpoint_matches_pinned_mlx() {
    let checkpoint = artifact_path("HIGGS_QWEN4_CHECKPOINT");
    let exact = env::var("HIGGS_QWEN4_EXACT_LOGITS").as_deref() == Ok("1");
    let json = artifact_path("HIGGS_QWEN4_REFERENCE");
    let oracle: Oracle = serde_json::from_slice(&fs::read(&json).unwrap()).unwrap();
    assert_eq!(oracle.snapshot_revision, CHECKPOINT_REV);
    assert_eq!(oracle.mlx_lm_revision, MLX_LM_REV);
    assert_eq!(oracle.mlx_version, "0.32.5");
    require_digest(&checkpoint.join("config.json"), CONFIG_SHA);
    require_digest(&checkpoint.join("model.safetensors.index.json"), INDEX_SHA);
    let reference = Array::load_safetensors(json.with_extension("safetensors"))
        .unwrap()
        .remove("last_logits")
        .unwrap();
    assert!(
        !oracle.prompt_ids.is_empty() && !oracle.greedy_ids.is_empty() && oracle.prefill_chunk > 0
    );
    assert_eq!(
        reference.shape(),
        &[oracle.greedy_ids.len() as i32, oracle.output_vocab]
    );
    assert_eq!(reference.dtype(), Dtype::Float32);
    assert!(
        oracle
            .prompt_ids
            .iter()
            .chain(&oracle.greedy_ids)
            .all(|&id| (0..oracle.output_vocab).contains(&id))
    );

    let model = qwen4::load(checkpoint).unwrap();
    assert_eq!(model.config.vocab_size, oracle.output_vocab);
    let mut cache = model.make_cache();
    let mut logits = None;
    for chunk in oracle.prompt_ids.chunks(oracle.prefill_chunk) {
        let ids = Array::from_slice(chunk, &[1, chunk.len() as i32]);
        let next = model.forward(&ids, &mut cache).unwrap();
        next.eval().unwrap();
        logits = Some(next);
    }
    let mut logits = logits.unwrap();
    for (step, &expected_id) in oracle.greedy_ids.iter().enumerate() {
        assert_eq!(cache.offset() as usize, oracle.prompt_ids.len() + step);
        assert_eq!(logits.shape(), &[1, 1, oracle.output_vocab]);
        let actual = logits.as_type::<f32>().unwrap();
        let expected = reference.index(step as i32);
        let (mut max_error, mut sum_sq) = (0_f32, 0_f64);
        let mut best = (0, f32::NEG_INFINITY);
        let mut expected_best = (0, f32::NEG_INFINITY);
        for (i, (&a, &b)) in actual
            .as_slice::<f32>()
            .iter()
            .zip(expected.as_slice::<f32>())
            .enumerate()
        {
            assert!(
                a.is_finite() && b.is_finite(),
                "nonfinite logit at step {step}, token {i}"
            );
            if a > best.1 {
                best = (i as i32, a);
            }
            if b > expected_best.1 {
                expected_best = (i as i32, b);
            }
            let err = (a - b).abs();
            max_error = max_error.max(err);
            sum_sq += f64::from(err).powi(2);
        }
        let rms = (sum_sq / f64::from(oracle.output_vocab)).sqrt();
        eprintln!(
            "step {step}: Higgs token {}, reference token {expected_id}, max abs {max_error:.6}, RMS {rms:.6}",
            best.0
        );
        assert_eq!(
            expected_best.0, expected_id,
            "reference logits and greedy token disagree at step {step}"
        );
        assert_eq!(best.0, expected_id, "greedy token mismatch at step {step}");
        if exact {
            assert_eq!(max_error, 0.0, "unequal checkpoint logits at step {step}");
        }
        assert!(
            max_error <= MAX_ABS_LOGIT_ERROR && rms <= MAX_RMS_LOGIT_ERROR,
            "step {step}: max abs {max_error}, RMS {rms}"
        );
        if step + 1 < oracle.greedy_ids.len() {
            logits = model
                .forward(&Array::from_slice(&[expected_id], &[1, 1]), &mut cache)
                .unwrap();
        }
    }
}
