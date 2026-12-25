//! The text-only subset of Gemma 4's official chat template (published
//! 2026-07-09), with thinking disabled and no tools.

use crate::chat::{ChatMessage, Role};

/// Render `messages` and open the model's turn. The result starts with
/// `<bos>`, as the template does, so do not add it again when encoding.
pub fn format_gemma4(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<bos>");
    let mut previous = None;
    for (index, message) in messages.iter().enumerate() {
        let assistant = message.role == Role::Assistant;
        // Consecutive assistant messages form one model turn.
        if !(assistant && previous == Some(Role::Assistant)) {
            let role = match message.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "model",
            };
            out.push_str(&format!("<|turn>{role}\n"));
        }
        if assistant {
            out.push_str(strip_thinking(&message.content).trim());
        } else {
            out.push_str(message.content.trim());
        }
        let continues = assistant
            && messages
                .get(index + 1)
                .is_some_and(|next| next.role == Role::Assistant);
        if !continues {
            out.push_str("<turn|>\n");
        }
        previous = Some(message.role);
    }
    out.push_str("<|turn>model\n");
    out
}

/// Remove `<|channel>...<channel|>` sections from an earlier answer.
fn strip_thinking(text: &str) -> String {
    text.split("<channel|>")
        .map(|part| part.split("<|channel>").next().unwrap_or_default())
        .collect()
}
