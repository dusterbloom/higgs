use super::*;
use serde_json::Value;

#[test]
fn eager_reference_cache_contents() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4");
    let model = load(dir.join("mini-mlx")).unwrap();
    let case: Value = serde_json::from_reader(File::open(dir.join("mini.json")).unwrap()).unwrap();
    let ids: Vec<i32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
    let greedy: Vec<i32> = serde_json::from_value(case["greedy_ids"].clone()).unwrap();
    let mut cache = model.make_cache();
    for (phase, span) in [("prefill", &ids[..]), ("append", &greedy[..1])] {
        model
            .forward(
                &Array::from_slice(span, &[1, span.len() as i32]),
                &mut cache,
            )
            .unwrap();
        let expected =
            Array::load_safetensors(dir.join(format!("mini-{phase}.safetensors"))).unwrap();
        for (i, layer) in cache.layers.iter().enumerate() {
            // Pinned MLX vs eager maxima: conv 0.00049, recurrent 9.4e-6,
            // PLE conv 0.01172, index/raw V 0.00049, rotated K 0.01563.
            let compare = |suffix: &str, a: &Array, roundoff: f32, trim: bool| {
                let key = format!("cache.{i}.{suffix}");
                let mut reference = expected[&key].clone();
                if trim {
                    // Transformers includes the newest convolution slot, while
                    // MLX retains the K-1 history required for the next input.
                    reference = reference.index((.., .., -a.dim(-1)..));
                }
                assert_eq!(a.shape(), reference.shape(), "{key}");
                let error = a
                    .as_dtype(Dtype::Float32)
                    .unwrap()
                    .subtract(reference.as_dtype(Dtype::Float32).unwrap())
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max(None)
                    .unwrap()
                    .item::<f32>();
                assert!(
                    error <= roundoff,
                    "{phase} {key}: {error} (limit {roundoff})"
                );
            };
            if let Some(ids) = &layer.ple.previous_ids {
                compare("conv_states.2", ids, 0.0, false);
            }
            if let Some(h) = &layer.ple.convolution {
                compare("conv_states.1", &h.swap_axes(1, 2).unwrap(), 0.025, true);
            }
            match &layer.attention {
                AttentionState::Linear(g) => {
                    compare(
                        "conv_states.0",
                        &g.conv.as_ref().unwrap().swap_axes(1, 2).unwrap(),
                        0.0015,
                        true,
                    );
                    compare(
                        "recurrent_states.0",
                        &g.state.as_ref().unwrap().swap_axes(-1, -2).unwrap(),
                        0.000035,
                        false,
                    );
                }
                AttentionState::Full(g) => {
                    compare("keys", &g.keys().unwrap(), 0.047, false);
                    compare("values", &g.values().unwrap(), 0.0015, false);
                    compare("indexer_keys", &g.index_keys().unwrap(), 0.0015, false);
                }
            }
        }
    }
}
