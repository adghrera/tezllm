//! Hardcoded Qwen3 instruct chat template (P0).
//!
//! Matches the no-tools branch of the GGUF `tokenizer.chat_template`:
//!
//! ```text
//! [<|im_start|>system\n{system}<|im_end|>\n]
//! <|im_start|>user\n{u1}<|im_end|>\n
//! <|im_start|>assistant\n{a1}<|im_end|>\n
//! ...
//! <|im_start|>assistant\n          <- generation prompt (when last is user)
//! ```
//!
//! The `<|...|>` control tokens are assembled character-by-character so no
//! source file ever contains a literal control-token sequence (which can be
//! mangled by some tooling). Jinja templating is deferred to P1.

/// Build `<|name|>` without a literal in the source.
fn ctl(name: &str) -> String {
    let mut s = String::with_capacity(name.len() + 4);
    s.push('<');
    s.push('|');
    s.push_str(name);
    s.push('|');
    s.push('>');
    s
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: Role::User, content: content.into() }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: content.into() }
    }
}

/// Append one `<|im_start|>role\n content <|im_end|>\n` block.
fn push_block(s: &mut String, role: Role, content: &str) {
    let role_name = match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    s.push_str(&ctl("im_start"));
    s.push_str(role_name);
    s.push('\n');
    s.push_str(content);
    s.push_str(&ctl("im_end"));
    s.push('\n');
}

/// Render a full conversation (optional system + messages) plus, when the last
/// message is not an assistant turn, the `<|im_start|>assistant\n` generation
/// prompt that cues the model to respond.
pub fn render(system: Option<&str>, messages: &[Message]) -> String {
    let mut s = String::new();
    if let Some(sys) = system {
        push_block(&mut s, Role::System, sys);
    }
    for m in messages {
        push_block(&mut s, m.role, &m.content);
    }
    let needs_generation_prompt =
        messages.last().map_or(true, |m| m.role != Role::Assistant);
    if needs_generation_prompt {
        s.push_str(&ctl("im_start"));
        s.push_str("assistant\n");
    }
    s
}

/// Convenience: single-turn prompt (system optional + one user message).
pub fn qwen3_chat_prompt(system: Option<&str>, user: &str) -> String {
    render(system, &[Message::user(user)])
}

/// Stop token ids for chat generation.
///
/// Matches the model's `params` file (stop on `<|im_start|>` and
/// `<|im_end|>`) plus `<|endoftext|>` as a hard stop. `eos` (which *is*
/// `<|im_end|>` for Qwen3) is included defensively in case a re-export
/// numbers the special tokens differently.
pub fn stop_token_ids(eos: Option<i32>) -> Vec<i32> {
    let mut v = vec![IM_START, IM_END, ENDOFTTEXT];
    if let Some(e) = eos {
        if !v.contains(&e) {
            v.push(e);
        }
    }
    v
}

/// Qwen3 special-token ids (stable across Qwen3 GGUF exports).
pub const ENDOFTTEXT: i32 = 151643;
pub const IM_START: i32 = 151644;
pub const IM_END: i32 = 151645;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctl_builds_control_token() {
        assert_eq!(ctl("im_start"), "<|im_start|>");
        assert_eq!(ctl("endoftext"), "<|endoftext|>");
    }

    #[test]
    fn single_turn_structure() {
        let p = qwen3_chat_prompt(None, "Hi");
        assert!(p.starts_with("<|im_start|>user\n"));
        assert!(p.contains("Hi<|im_end|>"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
        assert!(!p.contains("system"));

        let p2 = qwen3_chat_prompt(Some("You are helpful."), "Hi");
        assert!(p2.starts_with("<|im_start|>system\n"));
        assert!(p2.contains("You are helpful.<|im_end|>"));
        assert!(p2.contains("<|im_start|>user\nHi<|im_end|>"));
        assert!(p2.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn multi_turn_no_trailing_generation_prompt_after_assistant() {
        let msgs = vec![
            Message::user("q1"),
            Message::assistant("a1"),
            Message::user("q2"),
        ];
        let p = render(None, &msgs);
        // user q1, assistant a1 (closed), user q2, then generation prompt.
        assert!(p.contains("<|im_start|>user\nq1<|im_end|>"));
        assert!(p.contains("<|im_start|>assistant\na1<|im_end|>"));
        assert!(p.contains("<|im_start|>user\nq2<|im_end|>"));
        assert!(p.ends_with("<|im_start|>assistant\n"));

        // If the conversation ends with an assistant turn, no generation prompt.
        let msgs2 = vec![Message::user("q1"), Message::assistant("a1")];
        let p2 = render(None, &msgs2);
        assert!(p2.ends_with("a1<|im_end|>\n"));
        assert!(!p2.ends_with("<|im_start|>assistant\n"));
    }
}