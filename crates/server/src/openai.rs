//! OpenAI-compatible REST API request/response types.
//!
//! Only the fields tezllm can honour are parsed; unknown fields (logprobs,
//! penalties, tools, …) are ignored so existing OpenAI clients keep working.
//! Streaming (`stream: true`) is served as server-sent events
//! (`chat.completion.chunk` frames ending in `data: [DONE]`).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Shared enums
// ---------------------------------------------------------------------------

/// Message content: either a plain string or a list of content parts.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Content {
    /// Flatten to a single string. Non-text parts (images, …) are an error.
    pub fn as_text(&self) -> Result<String, String> {
        match self {
            Content::Text(s) => Ok(s.clone()),
            Content::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    match p.kind.as_str() {
                        "text" => {
                            if let Some(t) = &p.text {
                                out.push_str(t);
                            }
                        }
                        other => {
                            return Err(format!("unsupported content part type '{other}'"))
                        }
                    }
                }
                Ok(out)
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

/// `stop`: a single string or a list of strings.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Stop {
    pub fn as_vec(&self) -> Vec<String> {
        match self {
            Stop::One(s) => vec![s.clone()],
            Stop::Many(v) => v.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// /v1/chat/completions
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    /// Accepted for API compatibility; a single-model server serves its loaded
    /// model regardless, so this is parsed but not otherwise used.
    #[allow(dead_code)]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Min-p threshold (0 = disabled; keep tokens with prob >= min_p * p_max).
    #[serde(default)]
    pub min_p: Option<f32>,
    /// llama.cpp-style repetition penalty (1.0 = disabled).
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    /// OpenAI frequency penalty, scaled by token count (0.0 = disabled).
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// OpenAI presence penalty, flat per token (0.0 = disabled).
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Stop>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Return per-token log-probabilities (OpenAI `logprobs`). Non-streaming
    /// only for now.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// Return the top-N candidates per token (OpenAI `top_logprobs`, 0-20;
    /// implies `logprobs`).
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    /// Additive per-token logit biases: token id (as a string) → bias.
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    /// Number of completions to generate per input (clamped to `[1, 16]`).
    /// Sample *i* uses `seed + i`, so samples differ but stay reproducible.
    /// Not supported with `stream: true`.
    #[serde(default)]
    pub n: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Content,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: AssistantMessage,
    pub finish_reason: &'static str,
    /// Per-token log-probabilities; present only when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
}

/// OpenAI-shaped `logprobs` object: one entry per generated token.
#[derive(Debug, Serialize)]
pub struct Logprobs {
    pub content: Option<Vec<LogprobEntry>>,
}

/// One token's log-probability, optionally with its top-N candidates.
#[derive(Debug, Serialize)]
pub struct LogprobEntry {
    /// The token's text as decoded by the model's tokenizer.
    pub token: String,
    pub logprob: f32,
    /// Top-N candidates (descending), present only when `top_logprobs` > 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<Vec<LogprobEntry>>,
}

#[derive(Debug, Serialize)]
pub struct AssistantMessage {
    pub role: &'static str,
    pub content: String,
}

// ---------------------------------------------------------------------------
// /v1/chat/completions — streaming chunks (stream: true)
// ---------------------------------------------------------------------------

/// One server-sent `chat.completion.chunk`. The `delta` carries the new text
/// (or the leading `role`); the final chunk has an empty delta and a
/// `finish_reason`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChunkChoice {
    pub index: usize,
    pub delta: ChunkDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

impl ChatCompletionChunk {
    /// The leading chunk that announces the assistant role.
    pub fn role_chunk(id: &str, model: &str, created: i64) -> Self {
        Self::new(id, model, created, ChunkDelta { role: Some("assistant"), content: None }, None)
    }

    /// A content chunk carrying newly decoded text.
    pub fn content_chunk(id: &str, model: &str, created: i64, text: &str) -> Self {
        Self::new(
            id,
            model,
            created,
            ChunkDelta { role: None, content: Some(text.to_string()) },
            None,
        )
    }

    /// The terminal chunk: empty delta plus the finish reason.
    pub fn finish_chunk(id: &str, model: &str, created: i64, finish_reason: &'static str) -> Self {
        Self::new(id, model, created, ChunkDelta { role: None, content: None }, Some(finish_reason))
    }

    fn new(
        id: &str,
        model: &str,
        created: i64,
        delta: ChunkDelta,
        finish_reason: Option<&'static str>,
    ) -> Self {
        Self {
            id: id.to_string(),
            object: "chat.completion.chunk",
            created,
            model: model.to_string(),
            choices: vec![ChunkChoice { index: 0, delta, finish_reason }],
        }
    }
}

// ---------------------------------------------------------------------------
// /v1/completions — streaming chunks (stream: true)
// ---------------------------------------------------------------------------

/// One server-sent `text_completion` chunk. `text` carries the newly decoded
/// text; the final chunk has empty text and a `finish_reason`.
#[derive(Debug, Clone, Serialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChunkChoice>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChunkChoice {
    pub index: usize,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<&'static str>,
}

impl CompletionChunk {
    /// A chunk carrying newly decoded text.
    pub fn text_chunk(id: &str, model: &str, created: i64, text: &str) -> Self {
        Self::new(id, model, created, text.to_string(), None)
    }

    /// The terminal chunk: empty text plus the finish reason.
    pub fn finish_chunk(id: &str, model: &str, created: i64, finish_reason: &'static str) -> Self {
        Self::new(id, model, created, String::new(), Some(finish_reason))
    }

    fn new(id: &str, model: &str, created: i64, text: String, finish_reason: Option<&'static str>) -> Self {
        Self {
            id: id.to_string(),
            object: "text_completion",
            created,
            model: model.to_string(),
            choices: vec![CompletionChunkChoice { index: 0, text, finish_reason }],
        }
    }
}

// ---------------------------------------------------------------------------
// /v1/completions (legacy)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    /// Accepted for API compatibility; see [`ChatCompletionRequest::model`].
    #[allow(dead_code)]
    pub model: String,
    pub prompt: Prompt,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Min-p threshold (0 = disabled; keep tokens with prob >= min_p * p_max).
    #[serde(default)]
    pub min_p: Option<f32>,
    /// llama.cpp-style repetition penalty (1.0 = disabled).
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    /// OpenAI frequency penalty, scaled by token count (0.0 = disabled).
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// OpenAI presence penalty, flat per token (0.0 = disabled).
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Stop>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Return per-token log-probabilities (OpenAI `logprobs`).
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// Return the top-N candidates per token (OpenAI `top_logprobs`, 0-20;
    /// implies `logprobs`).
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    /// Number of completions to generate per prompt (clamped to `[1, 16]`).
    /// Sample *i* uses `seed + i`, so samples differ but stay reproducible.
    /// Choice indices run `prompt_index * n + sample`.
    #[serde(default)]
    pub n: Option<usize>,
    /// Additive per-token logit biases: token id (as a string) → bias.
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    /// Also return the prompt as the first part of the completion text
    /// (OpenAI `echo`). The echoed prompt counts toward `completion_tokens`
    /// in `usage`, as OpenAI does. Note: `logprobs` still cover only the
    /// generated tokens.
    #[serde(default)]
    pub echo: Option<bool>,
}

/// Legacy-completions prompt: a string or a list of strings. (Token-id prompts
/// are not supported yet.)
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    Str(String),
    Strs(Vec<String>),
}

impl Prompt {
    pub fn as_vec(&self) -> Vec<String> {
        match self {
            Prompt::Str(s) => vec![s.clone()],
            Prompt::Strs(v) => v.clone(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: &'static str,
    /// Per-token log-probabilities; present only when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
}

// ---------------------------------------------------------------------------
// /v1/embeddings
// ---------------------------------------------------------------------------

/// Embedding request. `input` accepts a string or a list of strings (token-id
/// inputs are not supported). Only `encoding_format: "float"` is honoured.
#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: Prompt,
    /// Only `"float"` is supported; anything else is a 400.
    #[serde(default)]
    pub encoding_format: Option<String>,
    /// Truncate the embedding to this many dimensions, then L2-renormalise
    /// (Matryoshka-style, as OpenAI does). Must be in `1..=hidden_size`.
    #[serde(default)]
    pub dimensions: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingData {
    pub object: &'static str,
    pub index: usize,
    pub embedding: Vec<f32>,
}

/// OpenAI's embeddings `usage` carries only prompt/total tokens.
#[derive(Debug, Serialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

// ---------------------------------------------------------------------------
// /v1/models
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<Model>,
}

#[derive(Debug, Serialize)]
pub struct Model {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: &'static str,
}

// ---------------------------------------------------------------------------
// Shared response pieces
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// OpenAI-style error envelope: `{ "error": { message, type, code } }`.
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl ErrorResponse {
    pub fn new(message: impl Into<String>, kind: impl Into<String>) -> Self {
        Self {
            error: ErrorBody { message: message.into(), kind: kind.into(), code: None },
        }
    }
}

// ---------------------------------------------------------------------------
// Tests (pure, no GPU)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_request_minimal() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "test");
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, "user");
        assert!(matches!(req.messages[0].content, Content::Text(ref s) if s == "hi"));
        assert!(req.temperature.is_none());
        assert!(req.stream.is_none());
    }

    #[test]
    fn chat_request_full_fields() {
        let json = r#"{
            "model": "m", "messages": [], "temperature": 0.7, "top_p": 0.9,
            "max_completion_tokens": 128, "stream": false, "seed": 42, "n": 1,
            "stop": "END", "logprobs": true
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.temperature, Some(0.7));
        assert_eq!(req.top_p, Some(0.9));
        assert_eq!(req.max_tokens, Some(128));
        assert_eq!(req.stream, Some(false));
        assert_eq!(req.seed, Some(42));
        assert_eq!(req.n, Some(1));
        assert_eq!(req.stop.unwrap().as_vec(), vec!["END".to_string()]);
    }

    #[test]
    fn content_parts_text() {
        let json = r#"{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}"#;
        let m: ChatMessage = serde_json::from_str(json).unwrap();
        assert_eq!(m.content.as_text().unwrap(), "ab");
    }

    #[test]
    fn content_parts_reject_image() {
        let json = r#"{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}"#;
        let m: ChatMessage = serde_json::from_str(json).unwrap();
        assert!(m.content.as_text().is_err());
    }

    #[test]
    fn stop_single_and_many() {
        let one: Stop = serde_json::from_str(r#""A""#).unwrap();
        assert_eq!(one.as_vec(), vec!["A".to_string()]);
        let many: Stop = serde_json::from_str(r#"["A","B"]"#).unwrap();
        assert_eq!(many.as_vec(), vec!["A".to_string(), "B".to_string()]);
    }

    #[test]
    fn prompt_string_and_list() {
        let p: Prompt = serde_json::from_str(r#""hello""#).unwrap();
        assert_eq!(p.as_vec(), vec!["hello".to_string()]);
        let p2: Prompt = serde_json::from_str(r#"["a","b"]"#).unwrap();
        assert_eq!(p2.as_vec(), vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn response_serializes_with_expected_shape() {
        let resp = ChatCompletionResponse {
            id: "chatcmpl-x".into(),
            object: "chat.completion",
            created: 1,
            model: "m".into(),
            choices: vec![ChatChoice {
                index: 0,
                message: AssistantMessage { role: "assistant", content: "hi".into() },
                finish_reason: "stop",
                logprobs: None,
            }],
            usage: Usage { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
        };
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["role"], "assistant");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["total_tokens"], 3);
        // No logprobs requested => the key is absent entirely.
        assert!(v["choices"][0].get("logprobs").is_none());
    }

    #[test]
    fn logprobs_serializes_with_expected_shape() {
        let resp = ChatCompletionResponse {
            id: "chatcmpl-x".into(),
            object: "chat.completion",
            created: 1,
            model: "m".into(),
            choices: vec![ChatChoice {
                index: 0,
                message: AssistantMessage { role: "assistant", content: "hi".into() },
                finish_reason: "stop",
                logprobs: Some(Logprobs {
                    content: Some(vec![LogprobEntry {
                        token: "hi".into(),
                        logprob: -0.25,
                        top_logprobs: Some(vec![LogprobEntry {
                            token: "hi".into(),
                            logprob: -0.25,
                            top_logprobs: None,
                        }]),
                    }]),
                }),
            }],
            usage: Usage { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
        };
        let v = serde_json::to_value(&resp).unwrap();
        let lp = &v["choices"][0]["logprobs"];
        assert_eq!(lp["content"][0]["token"], "hi");
        assert_eq!(lp["content"][0]["logprob"], -0.25);
        assert_eq!(lp["content"][0]["top_logprobs"][0]["token"], "hi");
    }

    #[test]
    fn embedding_request_and_response_shapes() {
        // String input.
        let r: EmbeddingRequest =
            serde_json::from_str(r#"{"model":"e","input":"hello"}"#).unwrap();
        assert_eq!(r.input.as_vec(), vec!["hello".to_string()]);
        assert_eq!(r.encoding_format, None);
        assert_eq!(r.dimensions, None);

        // Array input + options.
        let r: EmbeddingRequest = serde_json::from_str(
            r#"{"input":["a","b"],"encoding_format":"float","dimensions":64}"#,
        )
        .unwrap();
        assert_eq!(r.input.as_vec(), vec!["a".to_string(), "b".to_string()]);
        assert_eq!(r.dimensions, Some(64));

        // Response shape: object list, per-item embedding, usage.
        let resp = EmbeddingResponse {
            object: "list",
            data: vec![EmbeddingData {
                object: "embedding",
                index: 0,
                embedding: vec![0.5, -0.5],
            }],
            model: "m".to_string(),
            usage: EmbeddingUsage { prompt_tokens: 3, total_tokens: 3 },
        };
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["object"], "embedding");
        assert_eq!(v["data"][0]["index"], 0);
        assert_eq!(v["usage"]["total_tokens"], 3);
        assert!(v["usage"].get("completion_tokens").is_none());
    }

    #[test]
    fn completion_chunk_serializes_with_expected_shape() {
        let c = CompletionChunk::text_chunk("cmpl-x", "m", 1, "Hello");
        let v = serde_json::to_value(&c).unwrap();
        assert_eq!(v["object"], "text_completion");
        assert_eq!(v["choices"][0]["text"], "Hello");
        assert!(v["choices"][0].get("finish_reason").is_none());

        let f = CompletionChunk::finish_chunk("cmpl-x", "m", 1, "stop");
        let v = serde_json::to_value(&f).unwrap();
        assert_eq!(v["choices"][0]["text"], "");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn error_envelope_shape() {
        let e = ErrorResponse::new("boom", "invalid_request_error");
        let v = serde_json::to_value(&e).unwrap();
        assert_eq!(v["error"]["message"], "boom");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["code"].is_null());
    }

    #[test]
    fn streaming_chunk_shapes() {
        // Role chunk: delta has role, no content, no finish_reason.
        let v = serde_json::to_value(ChatCompletionChunk::role_chunk("c", "m", 1)).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
        assert!(v["choices"][0]["delta"].get("content").is_none());
        assert!(v["choices"][0].get("finish_reason").is_none());

        // Content chunk: delta has content, no role.
        let v = serde_json::to_value(ChatCompletionChunk::content_chunk("c", "m", 1, "hi")).unwrap();
        assert_eq!(v["choices"][0]["delta"]["content"], "hi");
        assert!(v["choices"][0]["delta"].get("role").is_none());

        // Finish chunk: empty delta + finish_reason.
        let v =
            serde_json::to_value(ChatCompletionChunk::finish_chunk("c", "m", 1, "stop")).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert!(v["choices"][0]["delta"].get("content").is_none());
        assert!(v["choices"][0]["delta"].get("role").is_none());
    }
}