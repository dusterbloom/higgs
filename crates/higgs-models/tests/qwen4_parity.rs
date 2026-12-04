//! Pinned eager Transformers BF16 reference. See scripts/qwen4_parity.py.
use higgs_models::qwen4;
use mlx_rs::{Array, Dtype, ops::indexing::IndexOp};
use serde_json::Value;
use std::path::Path;

#[test]
fn rejects_unknown_qwen4_layouts_before_reading_weights() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4/mini-mlx/config.json");
    let source: Value = serde_json::from_slice(&std::fs::read(fixture).unwrap()).unwrap();
    let folder = tempfile::tempdir().unwrap();
    for (field, value) in [
        ("hidden_act", serde_json::json!("relu")),
        ("attention_bias", serde_json::json!(true)),
        ("hc_count", serde_json::json!(2147483647)),
        (
            "layer_types",
            serde_json::json!([
                "linear_attention",
                "unknown",
                "linear_attention",
                "full_attention"
            ]),
        ),
    ] {
        let mut bad = source.clone();
        bad["text_config"][field] = value;
        std::fs::write(folder.path().join("config.json"), bad.to_string()).unwrap();
        assert!(
            qwen4::load(folder.path())
                .err()
                .unwrap()
                .to_string()
                .contains("Qwen4"),
            "{field}"
        );
    }
    let mut bad = source.clone();
    bad["quantization"] = serde_json::json!({"group_size":64, "bits":4, "mode":"mxfp4"});
    assert!(
        serde_json::from_value::<qwen4::Config>(bad)
            .unwrap_err()
            .to_string()
            .contains("affine")
    );
    std::fs::write(folder.path().join("config.json"), source.to_string()).unwrap();
    // The FP8 manifest uses different tensor prefixes. Reject it before
    // requesting the shard, which deliberately does not exist in this test.
    std::fs::write(
        folder.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.language_model.embed_tokens.weight":"model-1.safetensors"}}"#,
    )
    .unwrap();
    assert!(
        qwen4::load(folder.path())
            .err()
            .unwrap()
            .to_string()
            .contains("MLX text export")
    );
}

#[test]
fn eager_reference_prefill_and_cached_decode() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4");
    let case: Value =
        serde_json::from_slice(&std::fs::read(dir.join("mini.json")).unwrap()).unwrap();
    let ids: Vec<i32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
    let greedy: Vec<i32> = serde_json::from_value(case["greedy_ids"].clone()).unwrap();
    let model = qwen4::load(dir.join("mini-mlx")).unwrap();
    let reference = |name: &str| {
        Array::load_safetensors(dir.join(format!("mini-{name}.safetensors"))).unwrap()["logits"]
            .index((.., -1.., ..))
    };
    let expected = reference("prefill");
    let following = reference("append");
    // Upstream eager BF16 vs FP32 max logit delta is 0.00054 for this seed.
    // Allow four such deltas across independent backend reductions.
    let check = |tag: &str, out: &Array, want: &Array, id: i32| {
        assert_eq!(out.shape(), want.shape());
        let delta = out
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(want.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        let token = mlx_rs::ops::indexing::argmax(out, None)
            .unwrap()
            .item::<u32>();
        assert!(
            delta <= 0.0022 && token == id as u32,
            "{tag}: max diff {delta}, top1 {token} expected {id}"
        );
    };
    for chunk in [ids.len(), 4, 1] {
        let mut cache = model.make_cache();
        let mut out = None;
        for span in ids.chunks(chunk) {
            out = Some(
                model
                    .forward(
                        &Array::from_slice(span, &[1, span.len() as i32]),
                        &mut cache,
                    )
                    .unwrap(),
            );
        }
        check("prefill", &out.unwrap(), &expected, greedy[0]);
        assert_eq!(cache.offset(), ids.len() as i32);
        let y = model
            .forward(&Array::from_slice(&greedy[..1], &[1, 1]), &mut cache)
            .unwrap();
        check("append", &y, &following, greedy[1]);
        assert_eq!(cache.offset(), ids.len() as i32 + 1);
    }
}
