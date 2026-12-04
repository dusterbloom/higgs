//! Qwen4 encodes protocol markers and ordinary text as separate BPE segments.
//! Keep the rendered representation readable for retained-session matching,
//! quoting only ambiguous delimiters in data. Encoding always consumes the
//! entire ordinary segment, including whitespace beside a quoted delimiter.

use std::borrow::Cow;
use std::path::Path;

use serde_json::Value;
use tokenizers::Tokenizer;

use super::ChatMessage;
use crate::error::EngineError;

const ESC: char = '\u{fdd2}';
const START: &str = "<|im_start|>";
const END: &str = "<|im_end|>";
const MARKERS: [&str; 6] = [
    START,
    END,
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
];

pub(super) struct Qwen4Codec {
    plain: Tokenizer,
    controls: Vec<(u32, &'static str)>,
}

impl Qwen4Codec {
    pub(super) fn from_dir(dir: &Path) -> Result<Option<Self>, EngineError> {
        let is_qwen4 = std::fs::read(dir.join("config.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .is_some_and(|config| config["model_type"] == "qwen4_moe");
        if !is_qwen4 {
            return Ok(None);
        }
        let tok = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| EngineError::Tokenization(e.to_string()))?;
        Self::new(&tok).map(Some)
    }

    fn new(tokenizer: &Tokenizer) -> Result<Self, EngineError> {
        let controls = MARKERS
            .into_iter()
            .map(|text| {
                tokenizer
                    .token_to_id(text)
                    .map(|id| (id, text))
                    .ok_or_else(|| {
                        EngineError::Tokenization(format!("missing Qwen4 protocol token {text}"))
                    })
            })
            .collect::<Result<_, _>>()?;
        // Six FIM/repository added tokens are marked non-special in the MLX
        // tokenizer. A BPE with no added vocabulary treats those as data too.
        let mut plain = Tokenizer::new(tokenizer.get_model().clone());
        plain
            .with_normalizer(tokenizer.get_normalizer().cloned())
            .map_err(|e| EngineError::Tokenization(e.to_string()))?;
        plain.with_pre_tokenizer(tokenizer.get_pre_tokenizer().cloned());
        Ok(Self { plain, controls })
    }

    pub(super) fn encode(
        &self,
        tokenizer: &Tokenizer,
        text: &str,
    ) -> Result<Vec<u32>, EngineError> {
        let mut ids = Vec::new();
        let mut rest = text;
        let mut tool_result = false;
        while let Some((pos, marker)) = next_marker(rest) {
            let (before, after) = rest.split_at(pos);
            let mut scaffold = marker.len();
            if marker == END && tool_result && before.ends_with('\n') {
                self.encode_data(&before[..before.len() - 1], &mut ids)?;
                extend(tokenizer, "\n", &mut ids)?;
            } else {
                self.encode_data(before, &mut ids)?;
            }
            if marker == START {
                let header = &after[scaffold..];
                if let Some((role, _)) = header.split_once('\n')
                    && matches!(role, "system" | "user" | "assistant" | "tool")
                {
                    scaffold += role.len() + 1;
                    tool_result = role == "tool";
                }
            } else if marker == END || marker == "<tool_call>" {
                if after[scaffold..].starts_with('\n') {
                    scaffold += 1;
                }
                tool_result = false;
            }
            extend(tokenizer, &after[..scaffold], &mut ids)?;
            rest = &after[scaffold..];
        }
        self.encode_data(rest, &mut ids)?;
        Ok(ids)
    }

    fn encode_data(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), EngineError> {
        if !text.contains(ESC) {
            return extend(&self.plain, text, ids);
        }
        let mut raw = String::with_capacity(text.len());
        let mut chars = text.chars();
        while let Some(ch) = chars.next() {
            raw.push(if ch == ESC {
                chars.next().unwrap_or(ch)
            } else {
                ch
            });
        }
        extend(&self.plain, &raw, ids)
    }

    pub(super) fn decode(&self, tok: &Tokenizer, ids: &[u32]) -> Result<String, EngineError> {
        let mut text = String::new();
        let mut start = 0;
        for (i, id) in ids.iter().enumerate() {
            if let Some((_, marker)) = self.controls.iter().find(|(ctrl, _)| ctrl == id) {
                decode_data(tok, &ids[start..i], &mut text)?;
                text.push_str(marker);
                start = i + 1;
            }
        }
        decode_data(tok, &ids[start..], &mut text)?;
        Ok(text)
    }
}

fn next_marker(text: &str) -> Option<(usize, &'static str)> {
    let mut chars = text.char_indices();
    while let Some((pos, ch)) = chars.next() {
        if ch == ESC {
            chars.next();
        } else if ch == '<'
            && let Some(marker) = MARKERS.iter().find(|m| text[pos..].starts_with(**m))
        {
            return Some((pos, marker));
        }
    }
    None
}

fn extend(tok: &Tokenizer, text: &str, ids: &mut Vec<u32>) -> Result<(), EngineError> {
    if !text.is_empty() {
        let encoded = tok
            .encode(text, false)
            .map_err(|e| EngineError::Tokenization(e.to_string()))?;
        ids.extend_from_slice(encoded.get_ids());
    }
    Ok(())
}
fn decode_data(tok: &Tokenizer, ids: &[u32], out: &mut String) -> Result<(), EngineError> {
    if !ids.is_empty() {
        let raw = tok
            .decode(ids, false)
            .map_err(|e| EngineError::Tokenization(e.to_string()))?;
        out.push_str(&escape(&raw));
    }
    Ok(())
}
fn escape(text: &str) -> Cow<'_, str> {
    if !text.contains(ESC) && !MARKERS.iter().any(|m| text.contains(m)) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    for (pos, ch) in text.char_indices() {
        if ch == ESC || (ch == '<' && MARKERS.iter().any(|m| text[pos..].starts_with(m))) {
            out.push(ESC);
        }
        out.push(ch);
    }
    Cow::Owned(out)
}

pub(super) fn messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    messages
        .iter()
        .map(|m| ChatMessage {
            role: m.role.clone(),
            content: escape(&m.content).into_owned(),
            reasoning_content: m
                .reasoning_content
                .as_deref()
                .map(|r| escape(r).into_owned()),
            tool_calls: m.tool_calls.as_deref().map(json_values),
        })
        .collect()
}
pub(super) fn json_values(items: &[Value]) -> Vec<Value> {
    items.iter().map(json_value).collect()
}
fn json_value(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(escape(s).into_owned()),
        Value::Array(a) => Value::Array(json_values(a)),
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, v)| (escape(k).into_owned(), json_value(v)))
                .collect(),
        ),
        v => v.clone(),
    }
}

#[allow(clippy::unwrap_used)]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::ChatTemplateRenderer;
    use tokenizers::{
        AddedToken,
        models::bpe::{BPE, Vocab},
        pre_tokenizers::byte_level::ByteLevel,
    };

    #[test]
    fn quoted_control_merges_with_neighbor_and_survives_retained_round_trip() {
        let mut vocab: Vocab = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), u32::try_from(i).unwrap()))
            .collect();
        let merged = u32::try_from(vocab.len()).unwrap();
        vocab.insert("Ġ<".into(), merged);
        let mut tok = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![("Ġ".into(), "<".into())])
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        tok.with_decoder(Some(ByteLevel::default().add_prefix_space(false)));
        tok.add_special_tokens(MARKERS.map(|m| AddedToken::from(m, true)))
            .unwrap();
        tok.add_tokens([AddedToken::from("<|fim_suffix|>", false)])
            .unwrap();
        let codec = Qwen4Codec::new(&tok).unwrap();
        let input = format!("quote <think> and {ESC}<|im_end|> and <|fim_suffix|>\n");
        let rendered = format!("{START}tool\n{}\n{END}\n", escape(&input));
        let ids = codec.encode(&tok, &rendered).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == merged).count(), 2);
        assert!(!ids.contains(&tok.token_to_id("<think>").unwrap()));
        assert!(!ids.contains(&tok.token_to_id("<|fim_suffix|>").unwrap()));
        assert_eq!(
            ids.iter()
                .filter(|&&id| id == tok.token_to_id(END).unwrap())
                .count(),
            1
        );
        assert_eq!(codec.decode(&tok, &ids).unwrap(), rendered);
    }

    /// The published tokenizer and template are external to the numerical fixture.
    #[test]
    fn published_tokenizer_matches_official_qwen4_python_encoder() {
        let Some(snapshot) = std::env::var_os("HIGGS_QWEN4_TOKENIZER_DIR") else {
            eprintln!("Set HIGGS_QWEN4_TOKENIZER_DIR to check the published Qwen4 tokenizer.");
            return;
        };
        let dir = std::path::PathBuf::from(snapshot);
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let renderer = ChatTemplateRenderer::from_model_dir(&dir).unwrap();
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../higgs-models/tests/fixtures/qwen4/tokens.json"
        ))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let opts = &case["options"];
            let messages: Vec<_> = case["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| ChatMessage {
                    role: m["role"].as_str().unwrap().into(),
                    content: m["content"].as_str().unwrap().into(),
                    reasoning_content: m["reasoning_content"].as_str().map(str::to_owned),
                    tool_calls: m["tool_calls"].as_array().cloned(),
                })
                .collect();
            let tools = opts["tools"].as_array().map(Vec::as_slice);
            let generation = opts["add_generation_prompt"].as_bool().unwrap();
            let effort = opts["reasoning_effort"].as_str().unwrap_or("high");
            let rendered = renderer
                .apply_qwen4_with_options(
                    &messages,
                    tools,
                    generation,
                    effort,
                    opts["preserve_thinking"].as_bool().unwrap_or(true),
                )
                .unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["official_ids"].clone()).unwrap();
            assert_eq!(
                renderer.encode_prompt(&tok, &rendered).unwrap(),
                expected,
                "{}",
                case["name"]
            );
            assert_eq!(
                renderer.decode_prompt(&tok, &expected).unwrap(),
                rendered,
                "{}",
                case["name"]
            );
            if matches!(effort, "high" | "off") {
                assert_eq!(
                    renderer
                        .apply_with_thinking(&messages, tools, generation, effort == "high")
                        .unwrap(),
                    rendered
                );
            }
        }
    }
}
