//! Chat rendering: the model-supplied Jinja template when the GGUF has one,
//! with a hardcoded Qwen3 instruct template as the fallback.
//!
//! The hardcoded fallback matches the no-tools branch of the Qwen3
//! `tokenizer.chat_template`:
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
//! mangled by some tooling). When a Jinja template is used, those tokens come
//! from the (data) template string, not the source.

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
    /// Reasoning text generated inside a `<think>…</think>` block, when the
    /// model produced one. Templates that support `reasoning_content`
    /// (Qwen4's) re-render it inside the think block; other templates
    /// ignore it.
    pub reasoning: Option<String>,
}

impl Message {
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: Role::User, content: content.into(), reasoning: None }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: content.into(), reasoning: None }
    }
    /// Assistant message split at the think/answer boundary: `content` is
    /// the visible answer, `reasoning` the text generated inside
    /// `<think>…</think>`.
    pub fn assistant_with_reasoning(
        content: impl Into<String>,
        reasoning: impl Into<String>,
    ) -> Self {
        Self { role: Role::Assistant, content: content.into(), reasoning: Some(reasoning.into()) }
    }
}

/// Append one `<|im_start|>role\n content <|im_end|>\n` block.
fn push_block(s: &mut String, role: Role, content: &str) {
    let role_name = role_name(role);
    s.push_str(&ctl("im_start"));
    s.push_str(role_name);
    s.push('\n');
    s.push_str(content);
    s.push_str(&ctl("im_end"));
    s.push('\n');
}

/// The wire name of a role (what chat templates and the OpenAI API use).
fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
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

/// Drop `{% generation %} … {% endgeneration %}` markers from a template,
/// keeping the inner content. These blocks (llama.cpp / HF) only mark which
/// tokens belong to the generated assistant turn; for plain text rendering
/// they are no-ops. Whitespace-control dashes (`{%-` / `-%}`) on the removed
/// markers are honoured so the surrounding text is unchanged.
fn strip_generation_blocks(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find("{%") {
        let after_open = &rest[open + 2..];
        let Some(close_rel) = after_open.find("%}") else {
            break;
        };
        let tag = &after_open[..close_rel];
        let trim_left = tag.starts_with('-');
        let trim_right = tag.ends_with('-');
        let inner = tag.trim_matches('-').trim();
        let first_word = inner.split_whitespace().next().unwrap_or("");
        if first_word == "generation" || first_word == "endgeneration" {
            out.push_str(&rest[..open]);
            if trim_left {
                let trimmed = out.trim_end().to_owned();
                out.clear();
                out.push_str(&trimmed);
            }
            rest = &after_open[close_rel + 2..];
            if trim_right {
                rest = rest.trim_start();
            }
        } else {
            out.push_str(&rest[..open + 2 + close_rel + 2]);
            rest = &after_open[close_rel + 2..];
        }
    }
    out.push_str(rest);
    out
}

/// Render a conversation with a model-supplied Jinja chat template (the GGUF
/// `tokenizer.chat_template`), the way llama.cpp does.
///
/// The template receives `messages` (system first, if any, then the
/// conversation), `tools` (empty — tool/function-call rendering is a
/// follow-on) and `add_generation_prompt` (true when the model should respond,
/// i.e. the last message is not an assistant turn). Python-style string
/// methods the templates use (`.startswith`, `.split`, …) are provided by
/// `minijinja-contrib`'s `pycompat`.
pub fn render_jinja(
    template: &str,
    system: Option<&str>,
    messages: &[Message],
) -> crate::Result<String> {
    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);

    // Build the `messages` list the template expects: system first (templates
    // commonly check `messages[0].role == 'system'`), then the conversation.
    let mut msgs = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        msgs.push(serde_json::json!({ "role": "system", "content": sys }));
    }
    for m in messages {
        let mut entry = serde_json::json!({ "role": role_name(m.role), "content": m.content });
        if let Some(reasoning) = &m.reasoning {
            entry["reasoning_content"] = serde_json::json!(reasoning);
        }
        msgs.push(entry);
    }

    let add_generation_prompt = messages.last().map_or(true, |m| m.role != Role::Assistant);

    let ctx = serde_json::json!({
        "messages": msgs,
        "tools": [],
        "add_generation_prompt": add_generation_prompt,
    });

    // Some templates (Qwen4) use the llama.cpp/HF `{% generation %} …
    // {% endgeneration %}` blocks, which only mark which tokens should be
    // generated — they carry no rendering content. minijinja does not know
    // the statement, so drop the markers (keeping the inner content).
    let template = strip_generation_blocks(template);
    env.add_template("chat", &template)
        .map_err(|e| crate::CoreError::ChatTemplate(format!("parse: {e}")))?;
    let t = env
        .get_template("chat")
        .map_err(|e| crate::CoreError::ChatTemplate(format!("lookup: {e}")))?;
    t.render(ctx).map_err(|e| crate::CoreError::ChatTemplate(format!("render: {e}")))
}

/// Render with the model's Jinja template when the GGUF supplied one, else fall
/// back to the hardcoded Qwen3 template. This is the single entry point the
/// engine and the server use, so both paths pick the template consistently.
pub fn render_auto(
    template: Option<&str>,
    system: Option<&str>,
    messages: &[Message],
) -> crate::Result<String> {
    match template {
        Some(t) => render_jinja(t, system, messages),
        None => Ok(render(system, messages)),
    }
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

    #[test]
    fn render_auto_falls_back_to_hardcoded_without_template() {
        let msgs = vec![Message::user("Hi"), Message::assistant("Hello")];
        assert_eq!(render_auto(None, Some("sys"), &msgs).unwrap(), render(Some("sys"), &msgs));
    }

    #[test]
    fn render_jinja_messages_and_generation_prompt() {
        // Plain-text template (no control tokens) exercising messages + the
        // generation-prompt flag.
        let template = "\
{%- for m in messages %}[{{ m.role }}:{{ m.content }}]{%- endfor %}\
{%- if add_generation_prompt %}<GEN>{% endif %}";

        let msgs = vec![Message::user("Hi")];
        assert_eq!(render_jinja(template, None, &msgs).unwrap(), "[user:Hi]<GEN>");

        // A system message is passed to the template as the first message.
        assert_eq!(render_jinja(template, Some("sys"), &msgs).unwrap(), "[system:sys][user:Hi]<GEN>");

        // No generation prompt when the conversation ends with an assistant turn.
        let msgs2 = vec![Message::user("q"), Message::assistant("a")];
        assert_eq!(render_jinja(template, None, &msgs2).unwrap(), "[user:q][assistant:a]");
    }

    #[test]
    fn render_jinja_pycompat_string_methods() {
        // `.startswith` is a Python method minijinja lacks natively; pycompat
        // provides it.
        let template = "\
{%- if messages[0].content.startswith('Hello') %}GREETING{% else %}OTHER{% endif %}";
        let hi = vec![Message::user("Hello there")];
        assert_eq!(render_jinja(template, None, &hi).unwrap(), "GREETING");
        let bye = vec![Message::user("Bye")];
        assert_eq!(render_jinja(template, None, &bye).unwrap(), "OTHER");
    }

    #[test]
    fn strip_generation_blocks_keeps_inner_content() {
        let t = "A{%- generation -%}\nB{%- endgeneration -%}\nC";
        assert_eq!(strip_generation_blocks(t), "ABC");
        // Plain markers without whitespace control keep surrounding text.
        let t2 = "A{% generation %}B{% endgeneration %}C";
        assert_eq!(strip_generation_blocks(t2), "ABC");
        // Other statements are left untouched.
        let t3 = "{% if x %}yes{% endif %}";
        assert_eq!(strip_generation_blocks(t3), t3);
    }

    #[test]
    fn render_jinja_generation_block_renders_inner() {
        let template = "\
{%- for m in messages %}[{{ m.role }}:{{ m.content }}]{% generation %}({{ m.content }}){% endgeneration %}{%- endfor %}{% if add_generation_prompt %}<GEN>{% endif %}";
        let msgs = vec![Message::user("Hi")];
        assert_eq!(
            render_jinja(template, None, &msgs).unwrap(),
            "[user:Hi](Hi)<GEN>"
        );
    }

    #[test]
    fn render_jinja_invalid_template_is_an_error() {
        let msgs = vec![Message::user("Hi")];
        assert!(render_jinja("{% for %}", None, &msgs).is_err());
    }
}