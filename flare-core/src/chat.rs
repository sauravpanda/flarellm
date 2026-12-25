//! Chat template formatting for instruction-tuned models.
//!
//! Converts a list of chat messages (system/user/assistant) into the
//! prompt format expected by each model architecture.

use serde::{Deserialize, Serialize};

/// A single message in a chat conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

/// The role of a message sender.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

/// Known chat template formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// Llama 3 / 3.1 / 3.2 instruct format
    Llama3,
    /// ChatML format (Qwen, Mistral, many others)
    ChatML,
    /// Qwen2.5 instruct: ChatML that inserts the official default system
    /// prompt when the conversation has none.
    Qwen2,
    /// Qwen3 text-only template with enable_thinking=false.
    Qwen3,
    /// Qwen3.5 text-only template without thinking (its default).
    Qwen35,
    /// Phi-3 / Phi-3.5 instruct format (`<|user|>...<|end|>`)
    Phi3,
    /// Gemma 2 instruct format (`<start_of_turn>...<end_of_turn>`)
    Gemma,
    /// Granite 4.2 text-only template with enable_thinking=false.
    Granite,
    /// Gemma 4 text-only template with thinking disabled (`<|turn>...<turn|>`).
    Gemma4,
    /// LFM3 text-only template with enable_thinking=false.
    Lfm3,
    /// Nanbeige 4.3 text-only template with enable_thinking=false.
    Nanbeige,
    /// Alpaca-style format
    Alpaca,
    /// Raw — no formatting, just concatenate content
    Raw,
}

impl ChatTemplate {
    /// Auto-detect template from model architecture name.
    /// Prefer `from_gguf_template()` when the Jinja template string is available.
    ///
    /// # Examples
    ///
    /// ```
    /// use flare_core::chat::ChatTemplate;
    ///
    /// assert_eq!(ChatTemplate::from_architecture("llama"), ChatTemplate::Llama3);
    /// assert_eq!(ChatTemplate::from_architecture("qwen2"), ChatTemplate::ChatML);
    /// assert_eq!(ChatTemplate::from_architecture("phi3"),  ChatTemplate::Phi3);
    /// assert_eq!(ChatTemplate::from_architecture("gemma2"), ChatTemplate::Gemma);
    /// // Unknown architecture falls back to ChatML
    /// assert_eq!(ChatTemplate::from_architecture("unknown"), ChatTemplate::ChatML);
    /// ```
    pub fn from_architecture(arch: &str) -> Self {
        match arch.to_lowercase().as_str() {
            "llama" => ChatTemplate::Llama3,
            "qwen3" => ChatTemplate::Qwen3,
            "qwen35" => ChatTemplate::Qwen35,
            "qwen2" | "mistral" => ChatTemplate::ChatML,
            "phi3" => ChatTemplate::Phi3,
            "gemma2" => ChatTemplate::Gemma,
            "gemma4" => ChatTemplate::Gemma4,
            "granite" => ChatTemplate::Granite,
            "lfm3" => ChatTemplate::Lfm3,
            "nanbeige" => ChatTemplate::Nanbeige,
            _ => ChatTemplate::ChatML,
        }
    }

    /// Detect template from the GGUF `tokenizer.chat_template` Jinja string.
    /// Falls back to architecture-based detection if the template is unrecognized.
    pub fn from_gguf_template(template_str: &str, arch: &str) -> Self {
        if arch.eq_ignore_ascii_case("qwen3") {
            ChatTemplate::Qwen3
        } else if arch.eq_ignore_ascii_case("gemma4") {
            ChatTemplate::Gemma4
        } else if arch.eq_ignore_ascii_case("qwen35") {
            ChatTemplate::Qwen35
        } else if arch.eq_ignore_ascii_case("granite") && template_str.contains("<|im_start|>") {
            ChatTemplate::Granite
        } else if arch.eq_ignore_ascii_case("lfm3") && template_str.contains("<|im_start|>") {
            ChatTemplate::Lfm3
        } else if arch.eq_ignore_ascii_case("nanbeige") && template_str.contains("<|im_start|>") {
            ChatTemplate::Nanbeige
        } else if template_str.contains("<|im_start|>") && template_str.contains(QWEN25_SYSTEM) {
            ChatTemplate::Qwen2
        } else if template_str.contains("<|im_start|>") {
            ChatTemplate::ChatML
        } else if template_str.contains("<|start_header_id|>") {
            ChatTemplate::Llama3
        } else if template_str.contains("<|user|>") || template_str.contains("<|end|>") {
            ChatTemplate::Phi3
        } else if template_str.contains("<start_of_turn>") {
            ChatTemplate::Gemma
        } else if template_str.contains("### Instruction") {
            ChatTemplate::Alpaca
        } else {
            // Unrecognized template, fall back to architecture
            Self::from_architecture(arch)
        }
    }

    /// Format a conversation into a prompt string.
    pub fn apply(&self, messages: &[ChatMessage]) -> String {
        match self {
            ChatTemplate::Llama3 => format_llama3(messages),
            ChatTemplate::ChatML => format_chatml(messages),
            ChatTemplate::Qwen2 => format_qwen2(messages),
            ChatTemplate::Qwen3 => format_qwen3(messages),
            ChatTemplate::Qwen35 => format_qwen35(messages),
            ChatTemplate::Phi3 => format_phi3(messages),
            ChatTemplate::Gemma => format_gemma(messages),
            ChatTemplate::Granite => format_granite(messages),
            ChatTemplate::Gemma4 => crate::arch::gemma4::format_gemma4(messages),
            ChatTemplate::Lfm3 => format_lfm3(messages),
            ChatTemplate::Nanbeige => crate::arch::nanbeige::chat_prompt(messages),
            ChatTemplate::Alpaca => format_alpaca(messages),
            ChatTemplate::Raw => format_raw(messages),
        }
    }
}

/// Implements the official text-message subset, without tools or Jinja evaluation.
fn format_qwen3(messages: &[ChatMessage]) -> String {
    let last_query = messages
        .iter()
        .rposition(|m| {
            m.role == Role::User
                && !(m.content.starts_with("<tool_response>")
                    && m.content.ends_with("</tool_response>"))
        })
        .unwrap_or(messages.len().saturating_sub(1));
    let mut out = String::new();
    for (index, message) in messages.iter().enumerate() {
        let role = match message.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!("<|im_start|>{role}\n"));
        if message.role == Role::Assistant {
            let (reasoning, content) = if message.content.contains("</think>") {
                let first = message.content.split("</think>").next().unwrap_or("");
                (
                    first
                        .trim_end_matches('\n')
                        .rsplit("<think>")
                        .next()
                        .unwrap_or("")
                        .trim_start_matches('\n'),
                    message
                        .content
                        .rsplit("</think>")
                        .next()
                        .unwrap_or("")
                        .trim_start_matches('\n'),
                )
            } else {
                ("", message.content.as_str())
            };
            if index > last_query && (index + 1 == messages.len() || !reasoning.is_empty()) {
                out.push_str(&format!(
                    "<think>\n{}\n</think>\n\n{}",
                    reasoning.trim_matches('\n'),
                    content.trim_start_matches('\n')
                ));
            } else {
                out.push_str(content);
            }
        } else {
            out.push_str(&message.content);
        }
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    out
}

/// The official Qwen3.5 template for text messages, without tools. Unlike
/// Qwen3's, it trims every message and always writes a think block for
/// assistant turns after the last user query. The official template refuses
/// conversations without a user query; this renders them as if the last
/// message were one.
fn format_qwen35(messages: &[ChatMessage]) -> String {
    let last_query = messages
        .iter()
        .rposition(|m| {
            let content = m.content.trim();
            m.role == Role::User
                && !(content.starts_with("<tool_response>")
                    && content.ends_with("</tool_response>"))
        })
        .unwrap_or(messages.len().saturating_sub(1));
    let mut out = String::new();
    for (index, message) in messages.iter().enumerate() {
        let content = message.content.trim();
        let role = match message.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => {
                let first = content.split("</think>").next().unwrap_or("");
                let last = content.rsplit("</think>").next().unwrap_or("");
                let (reasoning, answer) = if content.contains("</think>") {
                    let reasoning = first.rsplit("<think>").next().unwrap_or("");
                    (reasoning.trim(), last.trim_start_matches('\n'))
                } else {
                    ("", content)
                };
                out.push_str("<|im_start|>assistant\n");
                if index > last_query {
                    out.push_str(&format!("<think>\n{reasoning}\n</think>\n\n"));
                }
                out.push_str(&format!("{answer}<|im_end|>\n"));
                continue;
            }
        };
        out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    out
}

/// Llama 3 instruct format:
/// ```text
/// <|begin_of_text|><|start_header_id|>system<|end_header_id|>
///
/// {system}<|eot_id|><|start_header_id|>user<|end_header_id|>
///
/// {user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
///
/// ```
fn format_llama3(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!(
            "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
            msg.content
        ));
    }
    // Add generation prompt
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

/// Default system prompt of the official Qwen2.5 instruct template.
const QWEN25_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Text-message subset of the official Qwen2.5 template (no tools): ChatML
/// with the default system turn when the first message is not a system one.
fn format_qwen2(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    if messages.first().map(|m| m.role) != Some(Role::System) {
        out.push_str(&format!("<|im_start|>system\n{QWEN25_SYSTEM}<|im_end|>\n"));
    }
    out.push_str(&format_chatml(messages));
    out
}

/// ChatML format (used by Qwen, Mistral, and many others):
/// ```text
/// <|im_start|>system
/// {system}<|im_end|>
/// <|im_start|>user
/// {user}<|im_end|>
/// <|im_start|>assistant
/// ```
/// Granite 4.2's official template for text messages without tools, with
/// `enable_thinking=false` and the default `truncate_history_thinking`: an
/// always-present (possibly empty) system turn, trimmed assistant turns whose
/// reasoning is dropped before the last user turn, and an empty think block in
/// the generation prompt.
fn format_granite(messages: &[ChatMessage]) -> String {
    let (system, rest) = match messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (first.content.as_str(), rest),
        _ => ("", messages),
    };
    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    let mut out = format!("<|im_start|>system\n{system}<|im_end|>\n");
    for (index, message) in rest.iter().enumerate() {
        match message.role {
            Role::Assistant => {
                let mut content = message.content.clone();
                if last_user.is_some_and(|last| index < last)
                    && content.contains("<think>")
                    && content.contains("</think>")
                {
                    let answer = content.rsplit("</think>").next().unwrap_or("");
                    content = format!("<think></think>{answer}");
                }
                out.push_str(&format!(
                    "<|im_start|>assistant\n{}<|im_end|>\n",
                    content.trim()
                ));
            }
            Role::User => out.push_str(&format!(
                "<|im_start|>user\n{}<|im_end|>\n",
                message.content
            )),
            Role::System => out.push_str(&format!(
                "<|im_start|>system\n{}<|im_end|>\n",
                message.content
            )),
        }
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    out
}

/// Text-message subset of the official LFM3 template (no tools or media) with
/// `enable_thinking=false`: every reply starts with a think
/// block, empty unless it belongs to the turn being answered.
fn format_lfm3(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|startoftext|>");
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    for (index, message) in messages.iter().enumerate() {
        let mut content = message.content.as_str();
        let (role, think) = match message.role {
            // An empty system prompt at the start is left out.
            Role::System if index == 0 && content.is_empty() => continue,
            Role::System => ("system", ""),
            Role::User => ("user", ""),
            Role::Assistant => {
                let current = last_user.is_none_or(|last| index > last);
                let think = match content.rsplit_once("</think>") {
                    Some(_) if current => "",
                    Some((_, answer)) => {
                        content = answer.trim();
                        "<think></think>"
                    }
                    None => "<think></think>",
                };
                ("assistant", think)
            }
        };
        out.push_str(&format!("<|im_start|>{role}\n{think}{content}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    out
}

fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", msg.content));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Alpaca format:
/// ```text
/// ### Instruction:
/// {user}
///
/// ### Response:
/// ```
fn format_alpaca(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        match msg.role {
            Role::System => {
                out.push_str(&msg.content);
                out.push_str("\n\n");
            }
            Role::User => {
                out.push_str("### Instruction:\n");
                out.push_str(&msg.content);
                out.push_str("\n\n");
            }
            Role::Assistant => {
                out.push_str("### Response:\n");
                out.push_str(&msg.content);
                out.push_str("\n\n");
            }
        }
    }
    out.push_str("### Response:\n");
    out
}

/// Phi-3 / Phi-3.5 instruct format:
/// ```text
/// <|system|>
/// {system}<|end|>
/// <|user|>
/// {user}<|end|>
/// <|assistant|>
/// ```
fn format_phi3(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role_tag = match msg.role {
            Role::System => "<|system|>",
            Role::User => "<|user|>",
            Role::Assistant => "<|assistant|>",
        };
        out.push_str(&format!("{role_tag}\n{}<|end|>\n", msg.content));
    }
    out.push_str("<|assistant|>\n");
    out
}

/// Gemma 2 instruct format:
/// ```text
/// <start_of_turn>user
/// {user}<end_of_turn>
/// <start_of_turn>model
/// {assistant}<end_of_turn>
/// <start_of_turn>model
/// ```
fn format_gemma(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role_tag = match msg.role {
            Role::System | Role::User => "user",
            Role::Assistant => "model",
        };
        out.push_str(&format!(
            "<start_of_turn>{role_tag}\n{}<end_of_turn>\n",
            msg.content
        ));
    }
    out.push_str("<start_of_turn>model\n");
    out
}

/// Raw format — just concatenate all content.
fn format_raw(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: Role::System,
                content: "You are a helpful assistant.".into(),
            },
            ChatMessage {
                role: Role::User,
                content: "What is Rust?".into(),
            },
        ]
    }

    /// Expected strings: the official `chat_template.jinja` of
    /// LiquidAI/LFM3-1.7B@f72dfe95, rendered with `enable_thinking=False`.
    #[test]
    fn lfm3_matches_the_official_template() {
        use Role::{Assistant as A, System as S, User as U};
        let end = "<|im_start|>assistant\n<think></think>";
        let cases: [(&[(Role, &str)], &str); 7] = [
            (&[(U, "Hi")], "<|im_start|>user\nHi<|im_end|>\n"),
            (
                &[(S, "Be brief."), (U, "Hi")],
                "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n",
            ),
            (&[(S, ""), (U, "Hi")], "<|im_start|>user\nHi<|im_end|>\n"),
            (
                &[(U, "A"), (A, "<think>hm</think>\n\nB "), (U, "C"), (A, "D"), (U, " E ")],
                "<|im_start|>user\nA<|im_end|>\n<|im_start|>assistant\n<think></think>B<|im_end|>\n<|im_start|>user\nC<|im_end|>\n<|im_start|>assistant\n<think></think>D<|im_end|>\n<|im_start|>user\n E <|im_end|>\n",
            ),
            (
                &[(U, "A"), (A, "<think>hm</think>B")],
                "<|im_start|>user\nA<|im_end|>\n<|im_start|>assistant\n<think>hm</think>B<|im_end|>\n",
            ),
            (
                &[(U, "A"), (A, "B")],
                "<|im_start|>user\nA<|im_end|>\n<|im_start|>assistant\n<think></think>B<|im_end|>\n",
            ),
            (
                &[(U, "A"), (S, "S"), (U, "C")],
                "<|im_start|>user\nA<|im_end|>\n<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nC<|im_end|>\n",
            ),
        ];
        for (turns, expected) in cases {
            let messages: Vec<ChatMessage> = turns
                .iter()
                .map(|&(role, content)| ChatMessage {
                    role,
                    content: content.into(),
                })
                .collect();
            assert_eq!(
                ChatTemplate::Lfm3.apply(&messages),
                format!("<|startoftext|>{expected}{end}")
            );
        }
        for template in ["<|im_start|>", ""] {
            assert_eq!(
                ChatTemplate::from_gguf_template(template, "lfm3"),
                ChatTemplate::Lfm3
            );
        }
    }

    #[test]
    fn test_llama3_format() {
        let result = ChatTemplate::Llama3.apply(&sample_messages());
        assert!(result.starts_with("<|begin_of_text|>"));
        assert!(result.contains("<|start_header_id|>system<|end_header_id|>"));
        assert!(result.contains("You are a helpful assistant."));
        assert!(result.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(result.contains("What is Rust?"));
        assert!(result.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn test_chatml_format() {
        let result = ChatTemplate::ChatML.apply(&sample_messages());
        assert!(result.contains("<|im_start|>system\n"));
        assert!(result.contains("<|im_end|>"));
        assert!(result.contains("<|im_start|>user\n"));
        assert!(result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_alpaca_format() {
        let result = ChatTemplate::Alpaca.apply(&sample_messages());
        assert!(result.contains("### Instruction:"));
        assert!(result.ends_with("### Response:\n"));
    }

    #[test]
    fn test_auto_detect() {
        assert_eq!(
            ChatTemplate::from_architecture("llama"),
            ChatTemplate::Llama3
        );
        assert_eq!(
            ChatTemplate::from_architecture("qwen2"),
            ChatTemplate::ChatML
        );
        assert_eq!(
            ChatTemplate::from_architecture("mistral"),
            ChatTemplate::ChatML
        );
        assert_eq!(ChatTemplate::from_architecture("phi3"), ChatTemplate::Phi3);
        assert_eq!(
            ChatTemplate::from_architecture("gemma2"),
            ChatTemplate::Gemma
        );
    }

    #[test]
    fn test_phi3_format() {
        let result = ChatTemplate::Phi3.apply(&sample_messages());
        assert!(result.contains("<|system|>"));
        assert!(result.contains("You are a helpful assistant."));
        assert!(result.contains("<|end|>"));
        assert!(result.contains("<|user|>"));
        assert!(result.contains("What is Rust?"));
        assert!(result.ends_with("<|assistant|>\n"));
    }

    #[test]
    fn test_gemma_format() {
        let result = ChatTemplate::Gemma.apply(&sample_messages());
        assert!(result.contains("<start_of_turn>user\n"));
        assert!(result.contains("<end_of_turn>"));
        assert!(result.contains("What is Rust?"));
        assert!(result.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn test_from_gguf_template_phi3() {
        let jinja = "{% for msg in messages %}{{ '<|' + msg['role'] + '|>' }}\n{{ msg['content'] }}<|end|>\n{% endfor %}<|assistant|>";
        assert_eq!(
            ChatTemplate::from_gguf_template(jinja, "phi3"),
            ChatTemplate::Phi3
        );
    }

    #[test]
    fn test_from_gguf_template_gemma() {
        let jinja = "{% for message in messages %}<start_of_turn>{{ message.role }}\n{{ message.content }}<end_of_turn>\n{% endfor %}";
        assert_eq!(
            ChatTemplate::from_gguf_template(jinja, "gemma2"),
            ChatTemplate::Gemma
        );
    }

    #[test]
    fn test_with_assistant_message() {
        let msgs = vec![
            ChatMessage {
                role: Role::User,
                content: "Hi".into(),
            },
            ChatMessage {
                role: Role::Assistant,
                content: "Hello!".into(),
            },
            ChatMessage {
                role: Role::User,
                content: "How are you?".into(),
            },
        ];
        let result = ChatTemplate::ChatML.apply(&msgs);
        assert!(result.contains("Hello!<|im_end|>"));
        assert!(result.contains("How are you?<|im_end|>"));
    }

    #[test]
    fn test_raw_format() {
        let result = ChatTemplate::Raw.apply(&sample_messages());
        assert_eq!(result, "You are a helpful assistant.\nWhat is Rust?");
    }

    #[test]
    fn test_serde_role() {
        let json = r#"{"role":"user","content":"hello"}"#;
        let msg: ChatMessage = serde_json::from_str(json).unwrap();
        assert_eq!(msg.role, Role::User);
    }

    #[test]
    fn test_from_gguf_template_chatml() {
        let jinja = "{% for message in messages %}{{'<|im_start|>' + message['role']}}{% endfor %}";
        assert_eq!(
            ChatTemplate::from_gguf_template(jinja, "llama"),
            ChatTemplate::ChatML
        );
    }

    #[test]
    fn test_from_gguf_template_llama3() {
        let jinja = "{% for message in messages %}<|start_header_id|>{{ message.role }}<|end_header_id|>{% endfor %}";
        assert_eq!(
            ChatTemplate::from_gguf_template(jinja, "qwen2"),
            ChatTemplate::Llama3
        );
    }

    #[test]
    fn test_from_gguf_template_alpaca() {
        let jinja = "### Instruction:\n{{ prompt }}\n### Response:";
        assert_eq!(
            ChatTemplate::from_gguf_template(jinja, "llama"),
            ChatTemplate::Alpaca
        );
    }

    #[test]
    fn test_from_gguf_template_unknown_falls_back() {
        let jinja = "some unknown template format";
        // Should fall back to architecture detection
        assert_eq!(
            ChatTemplate::from_gguf_template(jinja, "qwen2"),
            ChatTemplate::ChatML
        );
    }

    #[test]
    fn test_apply_empty_messages() {
        // Templates always append a generation prompt even with no messages
        let llama = ChatTemplate::Llama3.apply(&[]);
        assert!(llama.contains("<|begin_of_text|>"));
        assert!(llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        let chatml = ChatTemplate::ChatML.apply(&[]);
        assert!(chatml.ends_with("<|im_start|>assistant\n"));

        // Raw format returns empty string for empty input
        assert_eq!(ChatTemplate::Raw.apply(&[]), "");
    }

    #[test]
    fn test_apply_system_only() {
        let msgs = vec![ChatMessage {
            role: Role::System,
            content: "You are an AI.".into(),
        }];
        let result = ChatTemplate::ChatML.apply(&msgs);
        assert!(result.contains("<|im_start|>system\n"));
        assert!(result.contains("You are an AI."));
        assert!(result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_from_architecture_unknown_fallback() {
        // Unrecognized architecture falls back to ChatML
        assert_eq!(
            ChatTemplate::from_architecture("gpt4"),
            ChatTemplate::ChatML
        );
        assert_eq!(ChatTemplate::from_architecture(""), ChatTemplate::ChatML);
    }

    #[test]
    fn test_from_architecture_case_insensitive() {
        // from_architecture lowercases the input before matching
        assert_eq!(
            ChatTemplate::from_architecture("LLAMA"),
            ChatTemplate::Llama3
        );
        assert_eq!(
            ChatTemplate::from_architecture("Qwen2"),
            ChatTemplate::ChatML
        );
    }

    #[test]
    fn test_serde_role_all_variants() {
        for (json, expected) in [
            (r#"{"role":"system","content":"hi"}"#, Role::System),
            (r#"{"role":"user","content":"hi"}"#, Role::User),
            (r#"{"role":"assistant","content":"hi"}"#, Role::Assistant),
        ] {
            let msg: ChatMessage = serde_json::from_str(json).unwrap();
            assert_eq!(msg.role, expected);
        }
    }

    #[test]
    fn test_gemma_system_treated_as_user_role() {
        // Gemma maps both System and User → "user" turn, not "model"
        let msgs = vec![ChatMessage {
            role: Role::System,
            content: "Be concise.".into(),
        }];
        let result = ChatTemplate::Gemma.apply(&msgs);
        assert!(
            result.contains("<start_of_turn>user\nBe concise.<end_of_turn>"),
            "Gemma should map System → user turn: {result}"
        );
        assert!(
            !result.contains("<start_of_turn>system"),
            "Gemma has no system turn tag: {result}"
        );
    }

    #[test]
    fn test_phi3_system_wrapped_with_end_tag() {
        // Phi-3 wraps system content with <|system|>...<|end|>
        let msgs = vec![ChatMessage {
            role: Role::System,
            content: "You are concise.".into(),
        }];
        let result = ChatTemplate::Phi3.apply(&msgs);
        assert!(
            result.contains("<|system|>\nYou are concise.<|end|>"),
            "Phi-3 system wrapping incorrect: {result}"
        );
    }

    #[test]
    fn test_llama3_begin_of_text_appears_once() {
        // No matter how many messages, BOS should appear exactly once
        let msgs: Vec<ChatMessage> = (0..5)
            .map(|i| ChatMessage {
                role: if i % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                },
                content: format!("turn {i}"),
            })
            .collect();
        let result = ChatTemplate::Llama3.apply(&msgs);
        let count = result.matches("<|begin_of_text|>").count();
        assert_eq!(
            count, 1,
            "<|begin_of_text|> must appear exactly once, found {count}"
        );
    }

    #[test]
    fn test_alpaca_system_not_wrapped_in_instruction() {
        // Alpaca inlines the system message without "### Instruction:" header
        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "Preamble.".into(),
            },
            ChatMessage {
                role: Role::User,
                content: "Question?".into(),
            },
        ];
        let result = ChatTemplate::Alpaca.apply(&msgs);
        // System content appears before the instruction block, not inside it
        let sys_pos = result.find("Preamble.").unwrap();
        let inst_pos = result.find("### Instruction:").unwrap();
        assert!(
            sys_pos < inst_pos,
            "System content must come before ### Instruction:"
        );
    }

    #[test]
    fn test_chatml_role_order_preserved() {
        // ChatML output must keep system < user < assistant order
        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "SYS".into(),
            },
            ChatMessage {
                role: Role::User,
                content: "USR".into(),
            },
            ChatMessage {
                role: Role::Assistant,
                content: "AST".into(),
            },
        ];
        let result = ChatTemplate::ChatML.apply(&msgs);
        let sys_pos = result.find("SYS").unwrap();
        let usr_pos = result.find("USR").unwrap();
        let ast_pos = result.find("AST").unwrap();
        assert!(sys_pos < usr_pos, "system must appear before user");
        assert!(usr_pos < ast_pos, "user must appear before assistant");
    }
}
