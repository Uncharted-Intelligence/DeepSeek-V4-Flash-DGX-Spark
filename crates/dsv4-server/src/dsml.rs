// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use serde_json::{json, Value};

// DeepSeek V4 DSML tool-call tag format (Copyright (c) 2023 DeepSeek, MIT;
// `../../../third_party/LICENSES/deepseek-MIT.txt`).
const DSML_V4_CALLS_OPEN: &str = "<｜DSML｜tool_calls>";
const DSML_V4_CALLS_CLOSE: &str = "</｜DSML｜tool_calls>";
const DSML_FUNC_CALLS_OPEN: &str = "<｜DSML｜function_calls>";
const DSML_FUNC_CALLS_CLOSE: &str = "</｜DSML｜function_calls>";

const DSML_CALLS_PAIRS: &[(&str, &str)] = &[
    (DSML_V4_CALLS_OPEN, DSML_V4_CALLS_CLOSE),
    (DSML_FUNC_CALLS_OPEN, DSML_FUNC_CALLS_CLOSE),
];

const DSML_INVOKE_OPEN: &str = "<｜DSML｜invoke";
const DSML_INVOKE_CLOSE: &str = "</｜DSML｜invoke>";

const DSML_PARAM_OPEN: &str = "<｜DSML｜parameter";
const DSML_PARAM_CLOSE: &str = "</｜DSML｜parameter>";

const DSML_TRIGGER_MARKERS: &[&str] = &[
    "\n\n<｜DSML｜tool_calls>",
    "\n<｜DSML｜tool_calls>",
    "<｜DSML｜tool_calls>",
    "\n\n<｜DSML｜function_calls>",
    "\n<｜DSML｜function_calls>",
    "<｜DSML｜function_calls>",
];

fn extract_xml_attr<'a>(header: &'a str, attr: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        let mut search = header;
        while let Some(pos) = search.find(&needle) {
            let boundary_ok = pos == 0
                || search[..pos]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_whitespace());
            let rest = &search[pos + needle.len()..];
            if boundary_ok {
                if let Some(end) = rest.find(quote) {
                    return Some(&rest[..end]);
                }
                return None;
            }
            search = rest;
        }
    }
    None
}

fn find_earliest_tag_pair<'a>(
    haystack: &str,
    pairs: &[(&'a str, &'a str)],
) -> Option<(usize, &'a str, &'a str)> {
    let mut best: Option<(usize, &'a str, &'a str)> = None;
    for &(open, close) in pairs {
        if let Some(pos) = haystack.find(open) {
            if best.is_none_or(|(bpos, _, _)| pos < bpos) {
                best = Some((pos, open, close));
            }
        }
    }
    best
}

fn encode_dsml_param_value(raw_val: &str, string_attr: Option<&str>) -> String {
    if string_attr == Some("true") {
        return serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_owned());
    }
    let trimmed = raw_val.trim();
    if !trimmed.is_empty() {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if let Ok(compact) = serde_json::to_string(&parsed) {
                return compact;
            }
        }
    }
    serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_owned())
}

fn parse_dsml_params(inner: &str) -> String {
    let mut arg_pairs = Vec::new();
    let mut pcur = inner;
    while let Some(ppos) = pcur.find(DSML_PARAM_OPEN) {
        let p_after_open = &pcur[ppos + DSML_PARAM_OPEN.len()..];
        let Some(p_hdr_end) = p_after_open.find('>') else {
            break;
        };
        let p_hdr = &p_after_open[..p_hdr_end];
        let p_after_hdr = &p_after_open[p_hdr_end + 1..];
        let Some(p_close_pos) = p_after_hdr.find(DSML_PARAM_CLOSE) else {
            break;
        };
        let raw_val = &p_after_hdr[..p_close_pos];
        pcur = &p_after_hdr[p_close_pos + DSML_PARAM_CLOSE.len()..];

        let Some(param_name) = extract_xml_attr(p_hdr, "name") else {
            continue;
        };
        let string_attr = extract_xml_attr(p_hdr, "string");
        let key_json = serde_json::to_string(param_name).unwrap_or_else(|_| "\"\"".to_owned());
        let val_json = encode_dsml_param_value(raw_val, string_attr);
        arg_pairs.push(format!("{key_json}: {val_json}"));
    }
    format!("{{{}}}", arg_pairs.join(", "))
}

fn parse_dsml_invoke_body(
    body: &str,
    call_id_prefix: &str,
    index_offset: usize,
) -> Vec<Value> {
    let mut calls = Vec::new();
    let mut cur = body;

    while let Some(inv_pos) = cur.find(DSML_INVOKE_OPEN) {
        let after_open = &cur[inv_pos + DSML_INVOKE_OPEN.len()..];
        let Some(hdr_end) = after_open.find('>') else {
            break;
        };
        let header = &after_open[..hdr_end];
        let after_hdr = &after_open[hdr_end + 1..];
        let Some(close_pos) = after_hdr.find(DSML_INVOKE_CLOSE) else {
            break;
        };
        let inner = &after_hdr[..close_pos];
        cur = &after_hdr[close_pos + DSML_INVOKE_CLOSE.len()..];

        let Some(raw_name) = extract_xml_attr(header, "name") else {
            continue;
        };
        let (ns, bare_name) = match raw_name.split_once("::") {
            Some((prefix, bare)) => (Some(prefix), bare),
            None => (None, raw_name),
        };

        let args_json = parse_dsml_params(inner);
        let idx = index_offset + calls.len();
        let mut call_obj = json!({
            "id": format!("call_{call_id_prefix}_{idx}"),
            "type": "function",
            "function": {
                "name": bare_name,
                "arguments": args_json,
            }
        });
        if let Some(ns_str) = ns {
            if let Some(map) = call_obj.as_object_mut() {
                map.insert("namespace".to_owned(), Value::String(ns_str.to_owned()));
            }
        }
        calls.push(call_obj);
    }

    calls
}

/// Parse DeepSeek V4 DSML tool calls (`<｜DSML｜tool_calls> ... </｜DSML｜tool_calls>`) out of
/// assistant completion text.
///
/// Returns `Some((clean_content, openai_tool_calls))` when at least one valid tool call is found;
/// returns `None` if no complete DSML tool call is present (leaving plain text untouched).
pub fn parse_dsv4_dsml_tool_calls(text: &str, call_id_prefix: &str) -> Option<(String, Vec<Value>)> {
    parse_dsv4_dsml_tool_calls_with_offset(text, call_id_prefix, 0)
}

fn parse_dsv4_dsml_tool_calls_with_offset(
    text: &str,
    call_id_prefix: &str,
    index_offset: usize,
) -> Option<(String, Vec<Value>)> {
    let mut clean_content = String::new();
    let mut all_calls: Vec<Value> = Vec::new();
    let mut cur = text;

    while let Some((open_pos, open_tag, close_tag)) =
        find_earliest_tag_pair(cur, DSML_CALLS_PAIRS)
    {
        let after_open = &cur[open_pos + open_tag.len()..];
        let (body, rest) = match after_open.find(close_tag) {
            Some(end) => (&after_open[..end], &after_open[end + close_tag.len()..]),
            None => (after_open, ""),
        };
        let block_calls =
            parse_dsml_invoke_body(body, call_id_prefix, index_offset + all_calls.len());
        if block_calls.is_empty() {
            // Preserve unparseable block verbatim and continue scanning after it.
            let consumed_len = cur.len() - rest.len();
            clean_content.push_str(&cur[..consumed_len]);
            cur = rest;
            continue;
        }

        let raw_before = &cur[..open_pos];
        let before_clean = raw_before
            .strip_suffix("\n\n")
            .or_else(|| raw_before.strip_suffix('\n'))
            .unwrap_or(raw_before);
        let before_piece = if clean_content.is_empty() {
            before_clean
        } else {
            before_clean.trim_start_matches('\n')
        };
        if !before_piece.is_empty() {
            if !clean_content.is_empty() && !clean_content.ends_with('\n') {
                clean_content.push('\n');
            }
            clean_content.push_str(before_piece);
        }
        all_calls.extend(block_calls);
        cur = rest;
    }

    if all_calls.is_empty() {
        return None;
    }

    let trailing_trimmed = cur.trim();
    if !trailing_trimmed.is_empty() {
        if !clean_content.is_empty() {
            clean_content.push('\n');
        }
        clean_content.push_str(trailing_trimmed);
    }
    Some((clean_content, all_calls))
}

fn trailing_dsml_prefix_len(s: &str) -> usize {
    let max_marker = DSML_TRIGGER_MARKERS
        .iter()
        .map(|m| m.len())
        .max()
        .unwrap_or(0);
    let mut best = 0usize;
    for (idx, _) in s.char_indices().rev() {
        let suf = &s[idx..];
        if suf.len() > max_marker {
            break;
        }
        if DSML_TRIGGER_MARKERS.iter().any(|m| m.starts_with(suf)) {
            best = suf.len();
        }
    }
    best
}

pub(crate) struct ToolCallStreamFilter {
    enabled: bool,
    in_calls_block: bool,
    pending: String,
    call_id_prefix: String,
    emitted_calls: usize,
}

impl ToolCallStreamFilter {
    pub(crate) fn new(enabled: bool, call_id_prefix: String) -> Self {
        Self {
            enabled,
            in_calls_block: false,
            pending: String::new(),
            call_id_prefix,
            emitted_calls: 0,
        }
    }

    pub(crate) fn emitted_calls(&self) -> usize {
        self.emitted_calls
    }

    pub(crate) fn push(&mut self, piece: &str) -> (String, Vec<Value>) {
        if !self.enabled {
            return (piece.to_owned(), Vec::new());
        }
        if piece.is_empty() {
            return (String::new(), Vec::new());
        }
        self.pending.push_str(piece);
        let mut out_content = String::new();
        let mut out_calls = Vec::new();

        loop {
            if !self.in_calls_block {
                if let Some((open_pos, _open_tag, _close_tag)) =
                    find_earliest_tag_pair(&self.pending, DSML_CALLS_PAIRS)
                {
                    let before = &self.pending[..open_pos];
                    let before_clean = before
                        .strip_suffix("\n\n")
                        .or_else(|| before.strip_suffix('\n'))
                        .unwrap_or(before);
                    out_content.push_str(before_clean);
                    let rest = self.pending[open_pos..].to_owned();
                    self.pending = rest;
                    self.in_calls_block = true;
                    continue;
                }
                let hold = trailing_dsml_prefix_len(&self.pending);
                let emit_len = self.pending.len() - hold;
                if emit_len > 0 {
                    out_content.push_str(&self.pending[..emit_len]);
                    self.pending.drain(..emit_len);
                }
                break;
            } else {
                let close_hit = find_earliest_tag_pair(
                    &self.pending,
                    &[
                        (DSML_V4_CALLS_CLOSE, DSML_V4_CALLS_CLOSE),
                        (DSML_FUNC_CALLS_CLOSE, DSML_FUNC_CALLS_CLOSE),
                    ],
                );
                let Some((close_pos, close_tag, _)) = close_hit else {
                    break;
                };
                let block_end = close_pos + close_tag.len();
                let block_str = self.pending[..block_end].to_owned();
                self.pending.drain(..block_end);
                self.in_calls_block = false;

                if let Some((_, calls)) = parse_dsv4_dsml_tool_calls_with_offset(
                    &block_str,
                    &self.call_id_prefix,
                    self.emitted_calls,
                ) {
                    self.emitted_calls += calls.len();
                    out_calls.extend(calls);
                } else {
                    out_content.push_str(&block_str);
                }
            }
        }

        (out_content, out_calls)
    }

    pub(crate) fn finish(&mut self) -> (String, Vec<Value>) {
        if !self.enabled || self.pending.is_empty() {
            return (String::new(), Vec::new());
        }
        let leftover = std::mem::take(&mut self.pending);
        if self.in_calls_block {
            self.in_calls_block = false;
            if let Some((_, calls)) = parse_dsv4_dsml_tool_calls_with_offset(
                &leftover,
                &self.call_id_prefix,
                self.emitted_calls,
            ) {
                self.emitted_calls += calls.len();
                return (String::new(), calls);
            }
        }
        (leftover, Vec::new())
    }
}

pub(crate) fn format_stream_tool_calls(calls: Vec<Value>, base_index: usize) -> Vec<Value> {
    calls
        .into_iter()
        .enumerate()
        .map(|(offset, mut call)| {
            if let Some(obj) = call.as_object_mut() {
                obj.insert("index".to_owned(), json!(base_index + offset));
            }
            call
        })
        .collect()
}
