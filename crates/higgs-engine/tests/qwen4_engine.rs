//! Native loader and cache/AR entry points on the reproducible miniature checkpoint.
#![allow(clippy::unwrap_used)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use higgs_engine::{
    mlx_tuning::{MlxRuntimeTuning, RequestedMlxProfile},
    model_loader,
    paged_prefix_cache::PagedPrefixCache,
    simple::SimpleEngine,
};
use higgs_models::{
    AnyCache, AnyModel, SamplingParams,
    turboquant::{KvCacheConfig, KvCacheMode},
};
use mlx_rs::Array;

const PROMPT: [u32; 11] = [3, 11, 15, 2, 7, 9, 10, 12, 8, 2, 17];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../higgs-models/tests/fixtures/qwen4/mini-mlx")
}

#[test]
fn qwen4_exact_prefix_checkpoint_restores_all_states() {
    let _gate = higgs_models::mlx_exec::acquire();
    let mut model = model_loader::load_model(fixture()).unwrap();
    assert!(matches!(model, AnyModel::Qwen4(_)));
    assert!(!model.is_vlm());
    assert!(model.make_mtp_cache().is_none());
    assert!(
        model
            .make_cache_with_config(KvCacheConfig {
                mode: KvCacheMode::Turboquant,
                ..Default::default()
            })
            .is_err()
    );
    let mut cache = model.make_cache().unwrap();
    assert!(matches!(cache, AnyCache::Qwen4(_)));
    let prompt = Array::from_slice(&PROMPT, &[1, 11]);
    model
        .forward(&prompt, None, &mut cache)
        .unwrap()
        .eval()
        .unwrap();
    let bytes = cache
        .eval_targets()
        .iter()
        .map(|a| a.nbytes())
        .sum::<usize>();
    assert!(bytes > 0);
    assert_eq!(bytes, cache.estimated_bytes());
    assert_eq!(bytes, cache.approx_bytes());
    let mut radix = PagedPrefixCache::new(4, 4);
    radix.store(&PROMPT, &cache);
    let mut extended = PROMPT.to_vec();
    extended.push(7);
    let mut stored = radix.find_longest_prefix(&extended).unwrap();
    assert_eq!(stored.prefix_len, PROMPT.len());
    assert!(radix.find_longest_prefix(&PROMPT[..8]).is_none());
    let checkpoint = cache.checkpoint_for_rollback();
    let next = Array::from_slice(&[7u32], &[1, 1]);
    let direct = model.forward(&next, None, &mut cache).unwrap();
    cache.validate_absolute_boundary(12).unwrap();
    let restored = model.forward(&next, None, &mut stored.cache).unwrap();
    cache.rollback(checkpoint, 1);
    cache.validate_absolute_boundary(11).unwrap();
    let replayed = model.forward(&next, None, &mut cache).unwrap();
    for result in [restored, replayed] {
        assert!(
            direct
                .array_eq(result, None)
                .unwrap()
                .all(None)
                .unwrap()
                .item::<bool>()
        );
    }
}

#[test]
fn qwen4_simple_engine_streaming_length_eos_and_repeated_requests() {
    let model_dir = tempfile::tempdir().unwrap();
    let path = model_dir.path();
    for name in ["config.json", "model.safetensors"] {
        fs::copy(fixture().join(name), path.join(name)).unwrap();
    }
    let vocab: BTreeMap<_, _> = (0..64).map(|id| (format!("t{id}"), id)).collect();
    let tokenizer = serde_json::json!({"version":"1.0", "model":{"type":"WordLevel","vocab":vocab,"unk_token":"t0"}});
    fs::write(path.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    // The pinned oracle's two greedy tokens are 7 and 47. Configure the latter
    // as a generation EOS so the same model exercises both stopping conditions.
    fs::write(
        path.join("generation_config.json"),
        r#"{"eos_token_id":47}"#,
    )
    .unwrap();
    let disk_dir = path.join("disk-prefix");
    let tuning = MlxRuntimeTuning::from_model_dir(path, RequestedMlxProfile::Auto);
    let engine = SimpleEngine::load(
        path,
        KvCacheConfig::default(),
        tuning,
        false,
        Some(&disk_dir),
        1 << 20,
        false,
    )
    .unwrap();
    let params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    for _ in 0..2 {
        let answer = engine
            .generate(&PROMPT, 1, &params, &[], false, None, None, None, None)
            .unwrap();
        assert_eq!(answer.finish_reason, "length");
        assert_eq!(answer.completion_tokens, 1);
        assert_eq!(answer.text, "t7");
    }
    let answer = engine
        .generate(&PROMPT, 5, &params, &[], false, None, None, None, None)
        .unwrap();
    assert_eq!(answer.finish_reason, "stop");
    assert_eq!(answer.text, "t7");
    let (sender, mut stream) = tokio::sync::mpsc::channel(16);
    engine
        .generate_streaming(
            &PROMPT,
            5,
            &params,
            &[],
            false,
            None,
            &sender,
            None,
            None,
            None,
        )
        .unwrap();
    drop(sender);
    let mut text = String::new();
    let mut finish = None;
    while let Ok(event) = stream.try_recv() {
        text.push_str(&event.new_text);
        if event.finished {
            finish = event.finish_reason;
        }
    }
    assert_eq!(text, answer.text);
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(!disk_dir.exists());
}

#[test]
fn qwen4_admission_precedes_each_physical_shard_read() {
    use higgs_engine::{LoaderWorkspaceKind, model_load_estimate};
    use higgs_models::{
        error::ModelError,
        progress::{LoadBoundary, install_load_boundary_sink},
    };
    use std::{
        cell::RefCell,
        io::{Read, Seek, SeekFrom, Write},
        rc::Rc,
    };

    let dir = tempfile::tempdir().unwrap();
    fs::copy(
        fixture().join("config.json"),
        dir.path().join("config.json"),
    )
    .unwrap();
    let mut weights = Array::load_safetensors(fixture().join("model.safetensors")).unwrap();
    let head = weights.remove("lm_head.weight").unwrap();
    let head_file = dir.path().join("b.safetensors");
    let metadata = std::collections::HashMap::from([("format".to_owned(), "mlx".to_owned())]);
    Array::save_safetensors(&weights, &metadata, dir.path().join("a.safetensors")).unwrap();
    Array::save_safetensors([("lm_head.weight", &head)], &metadata, &head_file).unwrap();
    let mut index: BTreeMap<_, _> = weights
        .keys()
        .map(|k| (k.as_str(), "a.safetensors"))
        .collect();
    index.insert("lm_head.weight", "b.safetensors");
    fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::json!({"metadata": {}, "weight_map": index}).to_string(),
    )
    .unwrap();
    let estimate = model_load_estimate(dir.path(), "qwen4_moe").unwrap();
    assert_eq!(estimate.workspace_kind, LoaderWorkspaceKind::StandardStream);
    // The mini checkpoint's four PLE embedding tables occupy 704 bytes. The
    // loader reads their selected rows on demand, while the LM head is resident.
    let first_file = fs::metadata(dir.path().join("a.safetensors"))
        .unwrap()
        .len();
    let first_payload: u64 = weights.values().map(|a| a.nbytes() as u64).sum();
    assert_eq!(estimate.workspace_upper_bound_bytes, first_file - 704);
    assert_eq!(
        estimate.required_process_bytes,
        estimate.artifact_bytes - 704 + estimate.workspace_upper_bound_bytes,
    );

    let events = Rc::new(RefCell::new(Vec::new()));
    let recorded = Rc::clone(&events);
    let gate = install_load_boundary_sink(Box::new(move |boundary| {
        recorded.borrow_mut().push(boundary);
        if matches!(boundary, LoadBoundary::BeforeShard { index: 1, .. }) {
            return Err(ModelError::LoadCapacity("refused second shard".into()));
        }
        Ok(())
    }));
    let rejected = model_loader::load_model(dir.path());
    assert!(matches!(
        rejected,
        Err(higgs_engine::error::EngineError::Model(
            ModelError::LoadCapacity(_)
        ))
    ));
    assert_eq!(
        events.borrow().as_slice(),
        &[
            LoadBoundary::BeforeShard {
                index: 0,
                bytes: first_payload - 704
            },
            LoadBoundary::AfterShard { index: 0 },
            LoadBoundary::BeforeShard {
                index: 1,
                bytes: head.nbytes() as u64
            }
        ]
    );
    drop(gate);

    // Materialization is synchronous. Overwriting the on-disk LM head *after*
    // its reported read must not change the loaded model's next token.
    let _gate = install_load_boundary_sink(Box::new(move |boundary| {
        if boundary == (LoadBoundary::AfterShard { index: 1 }) {
            let mut file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&head_file)?;
            let mut header_len = [0; 8];
            file.read_exact(&mut header_len)?;
            let start = 8 + u64::from_le_bytes(header_len);
            let bytes = (file.metadata()?.len() - start) as usize;
            file.seek(SeekFrom::Start(start))?;
            file.write_all(&vec![0; bytes])?;
        }
        Ok(())
    }));
    let mut model = model_loader::load_model(dir.path()).unwrap();
    let mut cache = model.make_cache().unwrap();
    let output = model
        .forward(&Array::from_slice(&PROMPT, &[1, 11]), None, &mut cache)
        .unwrap();
    assert_eq!(
        mlx_rs::ops::indexing::argmax(output, None)
            .unwrap()
            .item::<u32>(),
        7
    );
}
