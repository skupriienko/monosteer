#![forbid(unsafe_code)]
//! Pure Safe Rust mathematical core and JSON-over-stdio dispatcher for `monosteer`.

use std::fmt::Write as _;

/// Compute L2 norm of a slice.
pub fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Apply Top-K ReLU clamping and L2 normalization.
///
/// Negative or zero entries are clamped to `0.0`. At most `k` largest positive
/// entries are retained (ties broken deterministically by lower index).
pub fn top_k_relu(scores: &[f64], k: usize) -> Vec<f64> {
    if scores.is_empty() || k == 0 {
        return vec![0.0; scores.len()];
    }
    let mut positives: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .filter_map(|(idx, &val)| if val > 0.0 && val.is_finite() { Some((idx, val)) } else { None })
        .collect();

    positives.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut out = vec![0.0; scores.len()];
    for (idx, val) in positives.into_iter().take(k) {
        out[idx] = val;
    }

    let norm = l2_norm(&out);
    if norm > 0.0 {
        for x in &mut out {
            *x /= norm;
        }
    }
    out
}

/// Compute cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0)
}

/// Compute cosine drift (`1.0 - cosine_similarity`), clamped to `[0.0, 2.0]`.
pub fn cosine_drift(a: &[f64], b: &[f64]) -> f64 {
    (1.0 - cosine_similarity(a, b)).clamp(0.0, 2.0)
}

/// Apply Modified Gram-Schmidt orthogonalization across ordered candidate vectors.
///
/// Returns `(orthogonal_vector, novelty_ratio)` for each input vector.
pub fn gram_schmidt_orthogonalize(vectors: &[Vec<f64>]) -> Vec<(Vec<f64>, f64)> {
    let dim = vectors.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut results: Vec<(Vec<f64>, f64)> = Vec::with_capacity(vectors.len());

    for raw in vectors {
        let mut v = vec![0.0; dim];
        for (i, &val) in raw.iter().enumerate() {
            v[i] = if val.is_finite() { val } else { 0.0 };
        }
        let orig_norm = l2_norm(&v);
        if orig_norm <= 1e-12 {
            results.push((vec![0.0; dim], 0.0));
            continue;
        }

        let mut orth = v.clone();
        for u in &basis {
            let proj: f64 = orth.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
            for (o, &ui) in orth.iter_mut().zip(u.iter()) {
                *o -= proj * ui;
            }
        }

        let orth_norm = l2_norm(&orth);
        let novelty = (orth_norm / orig_norm).clamp(0.0, 1.0);
        if orth_norm > 1e-9 {
            let unit: Vec<f64> = orth.iter().map(|x| x / orth_norm).collect();
            basis.push(unit);
        }
        results.push((orth, novelty));
    }

    results
}

/// Compute Minimum Description Length functional density.
pub fn mdl_density(functional: usize, structural: usize, branches: usize) -> f64 {
    let denom = functional + structural + branches.saturating_mul(2);
    if denom == 0 {
        return 0.0;
    }
    functional as f64 / denom as f64
}

fn extract_json_str<'a>(input: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let idx = input.find(&needle)?;
    let rest = &input[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let body = &after_colon[1..];
    let end = body.find('"')?;
    Some(&body[..end])
}

fn extract_json_usize(input: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{key}\"");
    let idx = input.find(&needle)?;
    let rest = &input[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    let digits: String = after_colon.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<usize>().ok()
}

fn parse_f64_list(raw: &str) -> Vec<f64> {
    raw.split(',')
        .filter_map(|tok| tok.trim().parse::<f64>().ok())
        .collect()
}

fn extract_json_f64_array(input: &str, key: &str) -> Option<Vec<f64>> {
    let needle = format!("\"{key}\"");
    let idx = input.find(&needle)?;
    let rest = &input[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('[') {
        return None;
    }
    let end = after_colon.find(']')?;
    Some(parse_f64_list(&after_colon[1..end]))
}

fn extract_json_nested_arrays(input: &str, key: &str) -> Option<Vec<Vec<f64>>> {
    let needle = format!("\"{key}\"");
    let idx = input.find(&needle)?;
    let rest = &input[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('[') {
        return None;
    }
    let mut depth = 0usize;
    let mut end_idx = None;
    for (i, ch) in after_colon.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let inner = &after_colon[1..end_idx?];
    let mut out = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (i, ch) in inner.char_indices() {
        if ch == '[' {
            cur_start = Some(i + 1);
        } else if ch == ']' {
            if let Some(s) = cur_start {
                out.push(parse_f64_list(&inner[s..i]));
                cur_start = None;
            }
        }
    }
    Some(out)
}

fn format_f64_array(vals: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{v:.12}");
    }
    s.push(']');
    s
}

/// Handle a single JSON-over-stdio line and return a JSON response line.
pub fn handle_json_line(line: &str) -> String {
    let op = match extract_json_str(line, "op") {
        Some(op) => op,
        None => return String::from("{\"ok\":false,\"error\":\"missing op\"}"),
    };

    match op {
        "ping" => String::from("{\"ok\":true,\"worker\":\"monosteer-worker\",\"version\":\"0.1.0\"}"),
        "top_k_relu" => {
            let scores = extract_json_f64_array(line, "scores").unwrap_or_default();
            let k = extract_json_usize(line, "k").unwrap_or(3);
            let clamped = top_k_relu(&scores, k);
            format!("{{\"ok\":true,\"clamped\":{}}}", format_f64_array(&clamped))
        }
        "cosine_drift" => {
            let a = extract_json_f64_array(line, "a").unwrap_or_default();
            let b = extract_json_f64_array(line, "b").unwrap_or_default();
            let sim = cosine_similarity(&a, &b);
            let drift = cosine_drift(&a, &b);
            format!("{{\"ok\":true,\"similarity\":{sim:.12},\"drift\":{drift:.12}}}")
        }
        "gram_schmidt" => {
            let vecs = extract_json_nested_arrays(line, "vectors").unwrap_or_default();
            let res = gram_schmidt_orthogonalize(&vecs);
            let mut orth_str = String::from("[");
            let mut nov_vals = Vec::with_capacity(res.len());
            for (i, (v, nov)) in res.iter().enumerate() {
                if i > 0 {
                    orth_str.push(',');
                }
                orth_str.push_str(&format_f64_array(v));
                nov_vals.push(*nov);
            }
            orth_str.push(']');
            format!(
                "{{\"ok\":true,\"orthogonal\":{orth_str},\"novelties\":{}}}",
                format_f64_array(&nov_vals)
            )
        }
        "mdl_density" => {
            let functional = extract_json_usize(line, "functional").unwrap_or(0);
            let structural = extract_json_usize(line, "structural").unwrap_or(0);
            let branches = extract_json_usize(line, "branches").unwrap_or(0);
            let density = mdl_density(functional, structural, branches);
            format!("{{\"ok\":true,\"density\":{density:.12}}}")
        }
        _ => format!("{{\"ok\":false,\"error\":\"unknown op: {op}\"}}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_top_k_relu_clamps_and_normalizes() {
        let out = top_k_relu(&[-1.0, 3.0, 0.0, 4.0, 1.0], 2);
        assert_eq!(out.len(), 5);
        assert!((out[0] - 0.0).abs() < 1e-9);
        assert!((out[1] - 0.6).abs() < 1e-9);
        assert!((out[2] - 0.0).abs() < 1e-9);
        assert!((out[3] - 0.8).abs() < 1e-9);
        assert!((out[4] - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_cosine_drift_identical_and_orthogonal() {
        assert!(cosine_drift(&[1.0, 0.0], &[1.0, 0.0]).abs() < 1e-9);
        assert!((cosine_drift(&[1.0, 0.0], &[0.0, 1.0]) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_gram_schmidt_strips_duplicate() {
        let vecs = vec![vec![1.0, 0.0], vec![1.0, 0.0], vec![1.0, 1.0]];
        let res = gram_schmidt_orthogonalize(&vecs);
        assert!((res[0].1 - 1.0).abs() < 1e-9);
        assert!(res[1].1.abs() < 1e-9);
        assert!((res[2].1 - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
    }

    #[test]
    fn test_mdl_density_and_json_dispatch() {
        assert!((mdl_density(10, 6, 2) - 0.5).abs() < 1e-9);
        let ping = handle_json_line("{\"op\":\"ping\"}");
        assert!(ping.contains("\"ok\":true"));
        let err = handle_json_line("{\"op\":\"unknown\"}");
        assert!(err.contains("\"ok\":false"));
    }
}
