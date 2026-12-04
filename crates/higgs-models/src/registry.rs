use std::path::Path;

use crate::error::ModelError;

/// Maximum config.json size (10 MiB) — prevents `DoS` from symlinked large files.
const MAX_CONFIG_SIZE: u64 = 10 * 1024 * 1024;

/// Detect the model architecture from config.json's `model_type` field.
pub fn detect_model_type<P: AsRef<Path>>(model_dir: P) -> Result<String, ModelError> {
    let config_path = model_dir.as_ref().join("config.json");
    let file = std::fs::File::open(&config_path)?;
    let file_size = file.metadata()?.len();
    if file_size > MAX_CONFIG_SIZE {
        return Err(ModelError::UnsupportedModel(format!(
            "config.json too large ({file_size} bytes, max {MAX_CONFIG_SIZE})"
        )));
    }
    let config: serde_json::Value = serde_json::from_reader(file)?;

    if let Some(family) = vl_checkpoint_family(&config) {
        return Ok(family.to_owned());
    }

    config
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(|model_type| runtime_family(model_type).to_owned())
        .ok_or_else(|| ModelError::UnsupportedModel("missing model_type in config.json".into()))
}

/// Map a checkpoint `model_type` onto the runtime family that loads it.
///
/// `clover_moe` (DiffuSpace Clover, a block-diffusion fine-tune) is a
/// Qwen3.6-MoE backbone with extra preview-mode tensors; its causal path is
/// `qwen3_5_moe`. Every other type maps to itself.
pub fn runtime_family(model_type: &str) -> &str {
    match model_type {
        "clover_moe" => "qwen3_5_moe",
        // The looped Inkling-2-Mini checkpoint shares the `inkling2` runtime
        // (the loop schedule comes from `loop_config`, not the model type).
        "inkling2_loop" => "inkling2",
        other => other,
    }
}

/// Detect a Qwen-VL checkpoint from its `architectures` entry and
/// `vision_config`, independent of `model_type`.
///
/// MLX Qwen-VL releases declare their *backbone* family as the top-level
/// `model_type` (`qwen3_5`, `qwen3_5_moe`, …) and mark the multimodal shape
/// only through the `architectures` class plus a `vision_config` node — there
/// is no `*_vl` model type to match on. Returns the loader family label so
/// both the engine loader and the adapter registry claim these checkpoints
/// for the Qwen-VL pipeline instead of silently dropping the vision tower.
/// Text-only releases strip `vision_config` and stay on their backbone loader.
#[must_use]
pub fn vl_checkpoint_family(raw: &serde_json::Value) -> Option<&'static str> {
    if raw.get("vision_config").is_none() {
        return None;
    }
    raw.get("architectures")
        .and_then(|v| v.as_array())
        .and_then(|archs| archs.iter().find_map(|a| a.as_str()))
        .and_then(|arch| match arch {
            "Qwen2_5VLForConditionalGeneration" => Some("qwen2_5_vl"),
            "Qwen3VLForConditionalGeneration" => Some("qwen3_vl"),
            "Qwen3_5ForConditionalGeneration"
            | "Qwen3_5MoeForConditionalGeneration"
            | "Qwen3_5VLForConditionalGeneration" => Some("qwen3_5_vl"),
            _ => None,
        })
}

/// Supported model architectures.
pub fn is_supported(model_type: &str) -> bool {
    matches!(
        model_type,
        "qwen2"
            | "qwen3"
            | "llama"
            | "mistral"
            | "qwen3_next"
            | "qwen4_moe"
            | "qwen3_moe"
            | "qwen3_5"
            | "qwen3_5_moe"
            | "prism_hadamard_qwen35"
            | "minicpmv4_7"
            | "qwen3_5_vl"
            | "qwen3_vl"
            | "qwen2_5_vl"
            | "nanbeige"
            | "gemma2"
            | "gemma3"
            | "gemma3_text"
            | "gemma4"
            | "gemma4_text"
            | "gemma4_unified"
            | "phi3"
            | "starcoder2"
            | "llava-qwen2"
            | "deepseek_v2"
            | "lfm2_moe"
            | "lfm3"
            | "inkling2"
            | "inkling2_loop"
    )
}

#[allow(clippy::panic, clippy::unwrap_used)]
#[cfg(test)]
mod tests {
    use super::*;

    /// Write a config.json with the given raw JSON content and return the tempdir.
    fn write_config(json: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), json).unwrap();
        dir
    }

    /// Write a config.json containing only `{"model_type": "<value>"}`.
    fn write_model_type_config(model_type: &str) -> tempfile::TempDir {
        write_config(&format!(r#"{{"model_type": "{model_type}"}}"#))
    }

    #[test]
    fn is_supported_qwen2() {
        assert!(is_supported("qwen2"));
    }

    #[test]
    fn qwen4_text_export_is_recognized() {
        let dir = write_config(
            r#"{"model_type":"qwen4_moe","vision_config":{},"architectures":["Qwen4MoeForConditionalGeneration"]}"#,
        );
        assert_eq!(detect_model_type(dir.path()).unwrap(), "qwen4_moe");
        assert!(is_supported("qwen4_moe"));
    }

    #[test]
    fn is_supported_qwen3() {
        assert!(is_supported("qwen3"));
    }

    #[test]
    fn is_supported_llama() {
        assert!(is_supported("llama"));
    }

    #[test]
    fn is_supported_mistral() {
        assert!(is_supported("mistral"));
    }

    #[test]
    fn is_supported_gpt2_unsupported() {
        assert!(!is_supported("gpt2"));
    }

    #[test]
    fn is_supported_unknown_unsupported() {
        assert!(!is_supported("unknown"));
    }

    #[test]
    fn test_detect_model_type_missing_config_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let result = detect_model_type(dir.path());
        assert!(result.is_err());
    }

    #[test]
    fn test_detect_model_type_missing_model_type_field() {
        let dir = write_config(r#"{"vocab_size": 32000}"#);
        let err = detect_model_type(dir.path()).unwrap_err();
        assert!(err.to_string().contains("Unsupported model"));
    }

    #[test]
    fn test_detect_model_type_valid_config() {
        let dir = write_model_type_config("qwen2");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "qwen2");
    }

    #[test]
    fn test_is_supported_empty_string() {
        assert!(!is_supported(""));
    }

    #[test]
    fn test_is_supported_case_sensitive() {
        assert!(!is_supported("Qwen2"));
        assert!(!is_supported("LLAMA"));
    }

    #[test]
    fn test_is_supported_qwen3_next() {
        assert!(is_supported("qwen3_next"));
    }

    #[test]
    fn test_detect_model_type_qwen3() {
        let dir = write_model_type_config("qwen3");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "qwen3");
    }

    #[test]
    fn test_detect_model_type_llama() {
        let dir = write_model_type_config("llama");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "llama");
    }

    #[test]
    fn test_detect_model_type_mistral() {
        let dir = write_model_type_config("mistral");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "mistral");
    }

    #[test]
    fn test_detect_model_type_qwen3_next() {
        let dir = write_model_type_config("qwen3_next");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "qwen3_next");
    }

    #[test]
    fn test_is_supported_qwen3_moe() {
        assert!(is_supported("qwen3_moe"));
    }

    #[test]
    fn test_is_supported_nanbeige() {
        assert!(is_supported("nanbeige"));
    }

    #[test]
    fn test_detect_model_type_qwen3_moe() {
        let dir = write_model_type_config("qwen3_moe");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "qwen3_moe");
    }

    #[test]
    fn test_is_supported_qwen3_5() {
        assert!(is_supported("qwen3_5"));
    }

    #[test]
    fn test_is_supported_qwen3_5_moe() {
        assert!(is_supported("qwen3_5_moe"));
    }

    #[test]
    fn test_is_supported_prism_hadamard_qwen35() {
        assert!(is_supported("prism_hadamard_qwen35"));
    }

    #[test]
    fn test_is_supported_minicpmv4_7() {
        assert!(is_supported("minicpmv4_7"));
    }

    #[test]
    fn test_detect_model_type_prism_hadamard_qwen35() {
        let dir = write_model_type_config("prism_hadamard_qwen35");
        assert_eq!(
            detect_model_type(dir.path()).unwrap(),
            "prism_hadamard_qwen35"
        );
    }

    #[test]
    fn test_detect_model_type_qwen3_5_moe() {
        let dir = write_model_type_config("qwen3_5_moe");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "qwen3_5_moe");
    }

    #[test]
    fn test_is_supported_gemma2() {
        assert!(is_supported("gemma2"));
    }

    #[test]
    fn test_detect_model_type_gemma2() {
        let dir = write_model_type_config("gemma2");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "gemma2");
    }

    #[test]
    fn test_is_supported_gemma3() {
        assert!(is_supported("gemma3"));
    }

    #[test]
    fn test_is_supported_gemma3_text() {
        assert!(is_supported("gemma3_text"));
    }

    #[test]
    fn test_detect_model_type_gemma3() {
        let dir = write_model_type_config("gemma3");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "gemma3");
    }

    #[test]
    fn test_detect_model_type_gemma3_text() {
        let dir = write_model_type_config("gemma3_text");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "gemma3_text");
    }

    #[test]
    fn test_is_supported_gemma4() {
        assert!(is_supported("gemma4"));
    }

    #[test]
    fn test_is_supported_gemma4_text() {
        assert!(is_supported("gemma4_text"));
    }

    #[test]
    fn test_is_supported_gemma4_unified() {
        assert!(is_supported("gemma4_unified"));
    }

    #[test]
    fn test_detect_model_type_gemma4() {
        let dir = write_model_type_config("gemma4");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "gemma4");
    }

    #[test]
    fn test_detect_model_type_gemma4_text() {
        let dir = write_model_type_config("gemma4_text");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "gemma4_text");
    }

    #[test]
    fn test_is_supported_phi3() {
        assert!(is_supported("phi3"));
    }

    #[test]
    fn test_detect_model_type_phi3() {
        let dir = write_model_type_config("phi3");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "phi3");
    }

    #[test]
    fn test_is_supported_starcoder2() {
        assert!(is_supported("starcoder2"));
    }

    #[test]
    fn test_detect_model_type_starcoder2() {
        let dir = write_model_type_config("starcoder2");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "starcoder2");
    }

    #[test]
    fn test_is_supported_deepseek_v2() {
        assert!(is_supported("deepseek_v2"));
    }

    #[test]
    fn test_is_supported_lfm3() {
        assert!(is_supported("lfm3"));
    }

    #[test]
    fn test_detect_model_type_lfm3() {
        let dir = write_model_type_config("lfm3");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "lfm3");
    }

    #[test]
    fn test_detect_model_type_deepseek_v2() {
        let dir = write_model_type_config("deepseek_v2");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "deepseek_v2");
    }

    #[test]
    fn test_detect_model_type_null_value() {
        let dir = write_config(r#"{"model_type": null}"#);
        let err = detect_model_type(dir.path()).unwrap_err();
        assert!(err.to_string().contains("Unsupported model"));
    }

    #[test]
    fn test_detect_model_type_number_value() {
        let dir = write_config(r#"{"model_type": 42}"#);
        let err = detect_model_type(dir.path()).unwrap_err();
        assert!(err.to_string().contains("Unsupported model"));
    }

    #[test]
    fn test_detect_model_type_empty_string_value() {
        let dir = write_model_type_config("");
        assert_eq!(detect_model_type(dir.path()).unwrap(), "");
    }

    #[test]
    fn test_detect_model_type_empty_json_object() {
        let dir = write_config(r"{}");
        let err = detect_model_type(dir.path()).unwrap_err();
        assert!(err.to_string().contains("Unsupported model"));
    }

    #[test]
    fn test_detect_model_type_invalid_json() {
        let dir = write_config("not json at all");
        assert!(detect_model_type(dir.path()).is_err());
    }
}
