#![forbid(unsafe_code)]
//! JSON-over-stdio worker binary for `monosteer`.

use std::io::{self, BufRead, Write};

use monosteer_core::handle_json_line;

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let reply = handle_json_line(trimmed);
        if writeln!(out, "{reply}").is_err() || out.flush().is_err() {
            break;
        }
    }
}
