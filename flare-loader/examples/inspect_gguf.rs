//! Print the preflight report for a GGUF file or a downloaded header prefix.
//!
//! `cargo run -p flarellm-loader --example inspect_gguf -- PREFIX.gguf [FILE_SIZE] [browser|native]`
//!
//! `FILE_SIZE` is the full file size when only a prefix was downloaded
//! (for example with an HTTP `Range: bytes=0-16777215` request).
use flare_loader::inspect::{inspect_gguf_prefix, InspectOptions, InspectStatus, Target};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .ok_or("usage: inspect_gguf PREFIX.gguf [FILE_SIZE] [browser|native]")?;
    let bytes = std::fs::read(path)?;
    let file_size = match args.get(2) {
        Some(s) => Some(s.parse::<u64>()?),
        None => Some(bytes.len() as u64),
    };
    let target = match args.get(3).map(String::as_str) {
        Some("browser") => Target::Browser,
        _ => Target::Native,
    };
    let options = InspectOptions {
        target,
        ..InspectOptions::default()
    };
    match inspect_gguf_prefix(&bytes, file_size, &options)? {
        InspectStatus::Complete { report } => {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        InspectStatus::NeedMoreData { min_bytes } => {
            return Err(format!("prefix too short: need at least {min_bytes} bytes").into());
        }
    }
    Ok(())
}
