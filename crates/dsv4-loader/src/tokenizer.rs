// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::ChatTokenizer;
use dsv4_core::{EngineError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;

// DeepSeek V4 special tokens & DSML tags (ported from encoding/encoding_dsv4.py at
// DeepSeek-V4-Flash-0731 revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062,
// Copyright (c) 2023 DeepSeek, MIT).
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const PAD_TOKEN: &str = "<｜▁pad▁｜>";
pub const SYSTEM_SP_TOKEN: &str = "<｜System｜>";
pub const USER_SP_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_SP_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_SP_TOKEN: &str = "<｜latest_reminder｜>";
pub const THINKING_START_TOKEN: &str = "<think>";
pub const THINKING_END_TOKEN: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

pub const TOOL_CALLS_BLOCK_NAME: &str = "tool_calls";
pub const TOOL_CALL_TAG_NAME: &str = "invoke";
pub const TOOL_PARAMETER_TAG_NAME: &str = "parameter";

pub const REASONING_EFFORT_HIGH: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n\
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n\
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

pub const REASONING_EFFORT_MAX: &str = "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n\
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n\
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

pub const DEFAULT_BOS_TOKEN_ID: u32 = 0;
pub const DEFAULT_EOS_TOKEN_ID: u32 = 1;
pub const DEFAULT_THINK_START_ID: u32 = 128_821;
pub const DEFAULT_THINK_END_ID: u32 = 128_822;

/// DeepSeek V4 reasoning effort (`"low"`, `"high"`, `"max"`, or numeric `1..=100`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
    Numeric(u8),
}

impl Default for ReasoningEffort {
    fn default() -> Self {
        Self::High
    }
}

impl ReasoningEffort {
    pub fn parse_value(v: &Value) -> Result<Option<Self>> {
        match v {
            Value::Null => Ok(None),
            Value::Number(n) => {
                let raw = n.as_u64().ok_or_else(|| EngineError::Config {
                    field: "reasoning_effort".to_owned(),
                    reason: format!("expected integer in 1..=100, got {n}"),
                })?;
                if !(1..=100).contains(&raw) {
                    return Err(EngineError::Config {
                        field: "reasoning_effort".to_owned(),
                        reason: format!("numeric reasoning effort {raw} must be in 1..=100"),
                    });
                }
                Ok(Some(Self::Numeric(raw as u8)))
            }
            Value::String(s) => match s.as_str() {
                "none" | "off" => Ok(None),
                "low" => Ok(Some(Self::Low)),
                "high" => Ok(Some(Self::High)),
                "max" => Ok(Some(Self::Max)),
                other => {
                    if let Ok(num) = other.parse::<u8>() {
                        if (1..=100).contains(&num) {
                            return Ok(Some(Self::Numeric(num)));
                        }
                    }
                    Err(EngineError::Config {
                        field: "reasoning_effort".to_owned(),
                        reason: format!(
                            "invalid reasoning_effort {other:?}: expected 'none', 'low', 'high', 'max', or 1..=100"
                        ),
                    })
                }
            },
            other => Err(EngineError::Config {
                field: "reasoning_effort".to_owned(),
                reason: format!("unsupported reasoning_effort type: {other}"),
            }),
        }
    }
}

/// Full formatting options for `render_dsv4_chat_prompt`.
#[derive(Debug, Clone)]
pub struct ChatFormatOptions {
    pub enable_thinking: bool,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub add_generation_prompt: bool,
    pub drop_thinking: bool,
    pub add_bos_token: bool,
}

impl Default for ChatFormatOptions {
    fn default() -> Self {
        Self {
            enable_thinking: false,
            reasoning_effort: None,
            add_generation_prompt: true,
            drop_thinking: true,
            add_bos_token: true,
        }
    }
}

/// Parsed assistant completion output from DeepSeek V4 text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedCompletion {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<Value>,
}

/// DeepSeek V4 tokenizer wrapping HuggingFace `tokenizers::Tokenizer` + V4 chat renderer.
pub struct Dsv4ChatTokenizer {
    inner: tokenizers::Tokenizer,
    vocab_size: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    think_start_token_id: Option<u32>,
    think_end_token_id: Option<u32>,
}

impl Dsv4ChatTokenizer {
    /// Loads `tokenizer.json` from `model_dir` (or direct path to `tokenizer.json`).
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let tok_path = if model_dir.is_file() {
            model_dir.to_path_buf()
        } else {
            model_dir.join("tokenizer.json")
        };
        let inner = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| EngineError::Io {
            path: tok_path.display().to_string(),
            reason: format!("failed to load tokenizer.json: {e}"),
        })?;
        Ok(Self::from_hf_tokenizer(inner))
    }

    pub fn from_hf_tokenizer(inner: tokenizers::Tokenizer) -> Self {
        let vocab_size = inner.get_vocab_size(true);
        let bos_token_id = inner
            .token_to_id(BOS_TOKEN)
            .unwrap_or(DEFAULT_BOS_TOKEN_ID);
        let eos_token_id = inner
            .token_to_id(EOS_TOKEN)
            .unwrap_or(DEFAULT_EOS_TOKEN_ID);
        let think_start_token_id = inner.token_to_id(THINKING_START_TOKEN);
        let think_end_token_id = inner.token_to_id(THINKING_END_TOKEN);
        Self {
            inner,
            vocab_size,
            bos_token_id,
            eos_token_id,
            think_start_token_id,
            think_end_token_id,
        }
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    pub fn think_start_token_id(&self) -> Option<u32> {
        self.think_start_token_id
    }

    pub fn think_end_token_id(&self) -> Option<u32> {
        self.think_end_token_id
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    pub fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(tokens, skip_special_tokens)
            .map_err(|e| EngineError::Io {
                path: "<tokenizer::decode>".to_owned(),
                reason: e.to_string(),
            })
    }

    /// Decodes token IDs while preserving special tokens (`skip_special_tokens = false`).
    pub fn decode_tokens_with_specials(&self, tokens: &[u32]) -> Result<String> {
        self.decode_raw(tokens, false)
    }

    pub fn encode_raw(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| EngineError::Io {
                path: "<tokenizer::encode>".to_owned(),
                reason: e.to_string(),
            })?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encodes OpenAI-style chat messages with full V4 options (thinking mode, reasoning effort,
    /// tools, mid-conversation system turns).
    pub fn encode_chat_with_options(
        &self,
        messages_json: &[Value],
        opts: &ChatFormatOptions,
    ) -> Result<Vec<u32>> {
        let prompt = render_dsv4_chat_prompt(messages_json, opts)?;
        // Special tokens embedded verbatim in `prompt` (`<｜begin▁of▁sentence｜>`, `<｜User｜>`,
        // `<｜Assistant｜>`, `<｜System｜>`, `<think>`, `</think>`, `｜DSML｜`) are matched by the
        // added-tokens trie even when `add_special_tokens = false`, avoiding duplicate BOS injection.
        self.encode_raw(&prompt, false)
    }

    pub fn encode_chat_with_effort(
        &self,
        messages_json: &[Value],
        enable_thinking: bool,
        reasoning_effort: Option<ReasoningEffort>,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let opts = ChatFormatOptions {
            enable_thinking,
            reasoning_effort,
            add_generation_prompt,
            drop_thinking: true,
            add_bos_token: true,
        };
        self.encode_chat_with_options(messages_json, &opts)
    }

    /// Returns true if a generated completion token sequence leaks `<think>` or `</think>` tokens.
    pub fn has_thinking_token_leak(&self, completion_tokens: &[u32]) -> bool {
        let ts = self.think_start_token_id.unwrap_or(DEFAULT_THINK_START_ID);
        let te = self.think_end_token_id.unwrap_or(DEFAULT_THINK_END_ID);
        completion_tokens.iter().any(|&t| t == ts || t == te)
    }

    /// Verifies the strict non-thinking contract on generated completion tokens & decoded text:
    /// zero `<think>`/`</think>` tokens and zero literal tags in the output.
    pub fn verify_non_thinking_output(&self, completion_tokens: &[u32]) -> Result<String> {
        if self.has_thinking_token_leak(completion_tokens) {
            return Err(EngineError::Config {
                field: "enable_thinking=false".to_owned(),
                reason: "generated completion leaked <think> or </think> token".to_owned(),
            });
        }
        let text = self.decode_raw(completion_tokens, true)?;
        if text.contains(THINKING_START_TOKEN) || text.contains(THINKING_END_TOKEN) {
            return Err(EngineError::Config {
                field: "enable_thinking=false".to_owned(),
                reason: "decoded completion contains <think> or </think> tag".to_owned(),
            });
        }
        Ok(text)
    }
}

impl ChatTokenizer for Dsv4ChatTokenizer {
    fn encode_chat(
        &self,
        messages_json: &[Value],
        enable_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let opts = ChatFormatOptions {
            enable_thinking,
            reasoning_effort: None,
            add_generation_prompt,
            drop_thinking: true,
            add_bos_token: true,
        };
        self.encode_chat_with_options(messages_json, &opts)
    }

    fn encode_chat_with_effort(
        &self,
        messages_json: &[Value],
        enable_thinking: bool,
        reasoning_effort: Option<ReasoningEffort>,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        Dsv4ChatTokenizer::encode_chat_with_effort(
            self,
            messages_json,
            enable_thinking,
            reasoning_effort,
            add_generation_prompt,
        )
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        self.decode_raw(tokens, true)
    }

    fn decode_tokens_with_specials(&self, tokens: &[u32]) -> Result<String> {
        self.decode_raw(tokens, false)
    }

    fn think_start_token_id(&self) -> Option<u32> {
        self.think_start_token_id
    }

    fn think_end_token_id(&self) -> Option<u32> {
        self.think_end_token_id
    }

    fn encode_raw(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        Dsv4ChatTokenizer::encode_raw(self, text, add_special_tokens)
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }
}

/// Renders OpenAI-style chat messages to the DeepSeek V4 prompt string.
pub fn render_dsv4_chat_prompt(messages: &[Value], opts: &ChatFormatOptions) -> Result<String> {
    for msg in messages {
        validate_no_image_sp_tokens(msg)?;
    }
    let merged = merge_tool_messages(messages)?;
    let sorted = sort_tool_results_by_call_order(merged);
    let mut full_messages = process_image_messages(sorted)?;

    let effective_drop_thinking = if full_messages.iter().any(|m| {
        m.get("tools")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
    }) {
        false
    } else {
        opts.drop_thinking
    };

    if opts.enable_thinking && effective_drop_thinking {
        full_messages = drop_thinking_messages(full_messages);
    }

    let mut prompt = String::new();
    if opts.add_bos_token {
        prompt.push_str(BOS_TOKEN);
    }

    let last_user_idx = find_last_user_index(&full_messages);
    for idx in 0..full_messages.len() {
        let piece = render_message(
            idx,
            &full_messages,
            last_user_idx,
            opts.enable_thinking,
            effective_drop_thinking,
            opts.reasoning_effort,
            opts.add_generation_prompt,
        )?;
        prompt.push_str(&piece);
    }

    // Strict guard: when thinking is disabled, never emit `<｜Assistant｜><think>` transition.
    if !opts.enable_thinking
        && prompt.contains(&format!("{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"))
    {
        return Err(EngineError::Config {
            field: "enable_thinking=false".to_owned(),
            reason: "rendered prompt unexpectedly contains <｜Assistant｜><think>".to_owned(),
        });
    }

    Ok(prompt)
}

/// Renders OpenAI-style chat messages from raw JSON text while preserving key insertion order.
///
/// Accepts either a JSON array of messages or an object `{"messages": [...], "tools": [...]}`.
pub fn render_dsv4_chat_prompt_from_json(
    messages_json: &str,
    opts: &ChatFormatOptions,
) -> Result<String> {
    let parsed: Value = serde_json::from_str(messages_json).map_err(|e| EngineError::Config {
        field: "messages_json".to_owned(),
        reason: format!("invalid JSON: {e}"),
    })?;
    let messages = match parsed {
        Value::Array(arr) => arr,
        Value::Object(mut obj) => {
            let mut msgs = match obj.shift_remove("messages") {
                Some(Value::Array(arr)) => arr,
                Some(_) => {
                    return Err(EngineError::Config {
                        field: "messages".to_owned(),
                        reason: "`messages` must be a JSON array".to_owned(),
                    });
                }
                None => {
                    return Err(EngineError::MissingField {
                        field: "messages".to_owned(),
                    });
                }
            };
            if let Some(Value::Array(tools)) = obj.shift_remove("tools") {
                if !tools.is_empty()
                    && !msgs.iter().any(|m| {
                        m.get("tools")
                            .and_then(Value::as_array)
                            .is_some_and(|a| !a.is_empty())
                    })
                {
                    if let Some(first_sys) = msgs
                        .first_mut()
                        .and_then(Value::as_object_mut)
                        .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
                    {
                        first_sys.insert("tools".to_owned(), Value::Array(tools));
                    } else {
                        msgs.insert(
                            0,
                            json!({
                                "role": "system",
                                "content": "",
                                "tools": tools,
                            }),
                        );
                    }
                }
            }
            msgs
        }
        _ => {
            return Err(EngineError::Config {
                field: "messages".to_owned(),
                reason: "expected JSON array of messages or object with `messages`".to_owned(),
            });
        }
    };
    render_dsv4_chat_prompt(&messages, opts)
}

/// Parses raw completion text in DeepSeek V4 format into content, reasoning, and OpenAI tool calls.
pub fn parse_dsv4_completion(text: &str, enable_thinking: bool) -> Result<ParsedCompletion> {
    let mut idx = 0usize;
    let mut reasoning_content = String::new();
    let tc_start = format!("\n\n<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}");

    if enable_thinking {
        if let Some(rel) = text.find(THINKING_END_TOKEN) {
            reasoning_content = text[..rel].to_owned();
            idx = rel + THINKING_END_TOKEN.len();
        } else {
            return Err(EngineError::Config {
                field: "completion".to_owned(),
                reason: "thinking mode completion missing </think>".to_owned(),
            });
        }
    } else if text.contains(THINKING_START_TOKEN) || text.contains(THINKING_END_TOKEN) {
        return Err(EngineError::Config {
            field: "enable_thinking=false".to_owned(),
            reason: "non-thinking completion leaked <think> or </think>".to_owned(),
        });
    }

    let rest = &text[idx..];
    let rest_trimmed = rest.strip_suffix(EOS_TOKEN).unwrap_or(rest);

    let (content, tool_calls) = if let Some(tc_pos) = rest_trimmed.find(&tc_start) {
        let content_str = rest_trimmed[..tc_pos].to_owned();
        let after = &rest_trimmed[tc_pos + tc_start.len()..];
        let parsed = parse_dsml_tool_calls(after)?;
        (content_str, parsed)
    } else {
        (rest_trimmed.to_owned(), Vec::new())
    };

    Ok(ParsedCompletion {
        content,
        reasoning_content,
        tool_calls,
    })
}

fn render_reasoning_effort(
    index: usize,
    enable_thinking: bool,
    effort: Option<ReasoningEffort>,
) -> String {
    if !enable_thinking || index != 0 {
        return String::new();
    }
    match effort {
        Some(ReasoningEffort::High) => REASONING_EFFORT_HIGH.to_owned(),
        Some(ReasoningEffort::Max) => REASONING_EFFORT_MAX.to_owned(),
        _ => String::new(),
    }
}

fn render_tools(tools: &[Value]) -> Result<String> {
    let mut schemas = Vec::with_capacity(tools.len());
    for tool in tools {
        let f = normalize_openai_tool(tool)?;
        schemas.push(to_json_str(&f));
    }
    let tool_schemas = schemas.join("\n");
    Ok(format!(
        "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>\" block like the following:\n\n\
<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>\n\
<{DSML_TOKEN}{TOOL_CALL_TAG_NAME} name=\"$TOOL_NAME\">\n\
<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}>\n\
...\n\
</{DSML_TOKEN}{TOOL_CALL_TAG_NAME}>\n\
<{DSML_TOKEN}{TOOL_CALL_TAG_NAME} name=\"$TOOL_NAME2\">\n\
...\n\
</{DSML_TOKEN}{TOOL_CALL_TAG_NAME}>\n\
</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {THINKING_START_TOKEN}), you MUST output your complete reasoning inside {THINKING_START_TOKEN}...{THINKING_END_TOKEN} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {THINKING_END_TOKEN} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{tool_schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    ))
}

fn normalize_openai_tool(tool: &Value) -> Result<Value> {
    let obj = tool.as_object().ok_or_else(|| EngineError::Config {
        field: "tools".to_owned(),
        reason: "expected JSON object for tool entry".to_owned(),
    })?;
    let mut func = obj
        .get("function")
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| EngineError::MissingField {
            field: "tools[].function".to_owned(),
        })?;
    if let Some(ns) = obj.get("namespace") {
        if !ns.is_null() {
            func.insert("namespace".to_owned(), ns.clone());
        }
    }
    let encoded_name = tool_name_for_encoding(&func)?;
    func.insert("name".to_owned(), Value::String(encoded_name));
    if let Some(ns_val) = func.shift_remove("namespace") {
        if let Some(ns_desc) = ns_val
            .as_object()
            .and_then(|m| m.get("description"))
            .and_then(Value::as_str)
        {
            if !ns_desc.is_empty() {
                let existing = func
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                func.insert(
                    "description".to_owned(),
                    Value::String(format!("{ns_desc}\n{existing}")),
                );
            }
        }
    }
    Ok(Value::Object(func))
}

fn split_tool_name(name: &str, namespace: Option<&str>) -> Result<(Option<String>, String)> {
    let (ns, bare) = if let Some((prefix, rest)) = name.split_once("::") {
        if let Some(explicit) = namespace {
            if explicit != prefix {
                return Err(EngineError::Config {
                    field: "tool.namespace".to_owned(),
                    reason: format!("conflicting tool namespaces: {explicit} != {prefix}"),
                });
            }
        }
        (Some(prefix.to_owned()), rest.to_owned())
    } else {
        (namespace.map(ToOwned::to_owned), name.to_owned())
    };
    if bare.contains("::") {
        return Err(EngineError::Config {
            field: "tool.name".to_owned(),
            reason: format!("tool name must not contain '::': {bare}"),
        });
    }
    if let Some(ref n) = ns {
        if n.contains("::") {
            return Err(EngineError::Config {
                field: "tool.namespace".to_owned(),
                reason: format!("tool namespace must not contain '::': {n}"),
            });
        }
    }
    Ok((ns, bare))
}

fn tool_name_for_encoding(tool: &Map<String, Value>) -> Result<String> {
    let raw_name = tool
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::MissingField {
            field: "tool.name".to_owned(),
        })?;
    let ns = tool.get("namespace").and_then(|v| match v {
        Value::String(s) => Some(s.as_str()),
        Value::Object(m) => m.get("name").and_then(Value::as_str),
        _ => None,
    });
    let (resolved_ns, bare) = split_tool_name(raw_name, ns)?;
    Ok(match resolved_ns {
        Some(n) => format!("{n}::{bare}"),
        None => bare,
    })
}

fn encode_arguments_to_dsml(arguments_val: &Value) -> String {
    let mut cur = arguments_val.clone();
    if !cur.is_object() {
        for _ in 0..2 {
            if let Some(s) = cur.as_str() {
                match serde_json::from_str::<Value>(s) {
                    Ok(parsed) => cur = parsed,
                    Err(_) => break,
                }
            } else {
                break;
            }
        }
    }
    let map = match cur {
        Value::Object(m) => m,
        _ => {
            let mut m = Map::new();
            m.insert("arguments".to_owned(), arguments_val.clone());
            m
        }
    };

    let mut lines = Vec::with_capacity(map.len());
    for (k, v) in map {
        let (is_str, rendered) = match v {
            Value::String(s) => ("true", s),
            other => ("false", to_json_str(&other)),
        };
        lines.push(format!(
            "<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME} name=\"{k}\" string=\"{is_str}\">{rendered}</{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}>"
        ));
    }
    lines.join("\n")
}

fn render_message(
    index: usize,
    messages: &[Value],
    last_user_idx: isize,
    enable_thinking: bool,
    drop_thinking: bool,
    reasoning_effort: Option<ReasoningEffort>,
    add_generation_prompt: bool,
) -> Result<String> {
    let msg = messages[index]
        .as_object()
        .ok_or_else(|| EngineError::Config {
            field: format!("messages[{index}]"),
            reason: "expected JSON object".to_owned(),
        })?;
    let role = msg
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::MissingField {
            field: format!("messages[{index}].role"),
        })?;

    let effort_prompt = render_reasoning_effort(index, enable_thinking, reasoning_effort);
    let mut prompt = String::new();
    prompt.push_str(&effort_prompt);

    match role {
        "system" => {
            if let Some(c) = msg.get("content").and_then(Value::as_str) {
                prompt.push_str(c);
            }
            if let Some(tools) = msg.get("tools").and_then(Value::as_array) {
                if !tools.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools(tools)?);
                }
            }
            if let Some(rf) = msg.get("response_format") {
                if !rf.is_null() {
                    prompt.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                    prompt.push_str(&to_json_str(rf));
                }
            }
        }
        "developer" => {
            let c = msg.get("content").and_then(Value::as_str).unwrap_or("");
            if c.is_empty() {
                return Err(EngineError::Config {
                    field: format!("messages[{index}].content"),
                    reason: "developer message must have non-empty string `content`".to_owned(),
                });
            }
            prompt.push_str(USER_SP_TOKEN);
            prompt.push_str(c);
            if let Some(tools) = msg.get("tools").and_then(Value::as_array) {
                if !tools.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools(tools)?);
                }
            }
            if let Some(rf) = msg.get("response_format") {
                if !rf.is_null() {
                    prompt.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                    prompt.push_str(&to_json_str(rf));
                }
            }
        }
        "user" => {
            prompt.push_str(USER_SP_TOKEN);
            if let Some(blocks) = msg.get("content_blocks").and_then(Value::as_array) {
                let mut parts = Vec::with_capacity(blocks.len());
                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            parts.push(
                                block
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned(),
                            );
                        }
                        "tool_result" => {
                            let content_str = match block.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(arr)) => arr
                                    .iter()
                                    .map(|b| {
                                        if b.get("type").and_then(Value::as_str) == Some("text") {
                                            b.get("text")
                                                .and_then(Value::as_str)
                                                .unwrap_or("")
                                                .to_owned()
                                        } else {
                                            format!(
                                                "[Unsupported {}]",
                                                b.get("type")
                                                    .and_then(Value::as_str)
                                                    .unwrap_or("unknown")
                                            )
                                        }
                                    })
                                    .collect::<Vec<_>>()
                                    .join("\n\n"),
                                Some(other) if !other.is_null() => to_json_str(other),
                                _ => String::new(),
                            };
                            parts.push(format!("<tool_result>{content_str}</tool_result>"));
                        }
                        other => parts.push(format!("[Unsupported {other}]")),
                    }
                }
                prompt.push_str(&parts.join("\n\n"));
            } else if let Some(c) = msg.get("content").and_then(Value::as_str) {
                prompt.push_str(c);
            }
        }
        "latest_reminder" => {
            prompt.push_str(LATEST_REMINDER_SP_TOKEN);
            if let Some(c) = msg.get("content").and_then(Value::as_str) {
                prompt.push_str(c);
            }
        }
        "assistant" => {
            let mut tc_content = String::new();
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                if !tcs.is_empty() {
                    let mut rendered_calls = Vec::with_capacity(tcs.len());
                    for tc in tcs {
                        let func = tc
                            .get("function")
                            .and_then(Value::as_object)
                            .ok_or_else(|| EngineError::MissingField {
                                field: "tool_calls[].function".to_owned(),
                            })?;
                        let raw_name = func
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or_else(|| EngineError::MissingField {
                                field: "tool_calls[].function.name".to_owned(),
                            })?;
                        let ns = tc
                            .get("namespace")
                            .or_else(|| func.get("namespace"))
                            .and_then(Value::as_str);
                        let (resolved_ns, bare) = split_tool_name(raw_name, ns)?;
                        let call_name = match resolved_ns {
                            Some(n) => format!("{n}::{bare}"),
                            None => bare,
                        };
                        let args_val = func.get("arguments").unwrap_or(&Value::Null);
                        let encoded_args = encode_arguments_to_dsml(args_val);
                        rendered_calls.push(format!(
                            "<{DSML_TOKEN}{TOOL_CALL_TAG_NAME} name=\"{call_name}\">\n{encoded_args}\n</{DSML_TOKEN}{TOOL_CALL_TAG_NAME}>"
                        ));
                    }
                    tc_content.push_str(&format!(
                        "\n\n<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>\n{}\n</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>",
                        rendered_calls.join("\n")
                    ));
                }
            }

            let summary = msg.get("content").and_then(Value::as_str).unwrap_or("");
            let rc = msg
                .get("reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let wo_eos = msg
                .get("wo_eos")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let prev_has_task =
                index > 0 && messages[index - 1].get("task").is_some_and(|v| !v.is_null());

            let thinking_part = if enable_thinking && !prev_has_task {
                if !drop_thinking || (index as isize) > last_user_idx {
                    format!("{rc}{THINKING_END_TOKEN}")
                } else {
                    String::new()
                }
            } else {
                String::new()
            };

            prompt.push_str(&thinking_part);
            prompt.push_str(summary);
            prompt.push_str(&tc_content);
            if !wo_eos {
                prompt.push_str(EOS_TOKEN);
            }
        }
        other => {
            return Err(EngineError::Config {
                field: format!("messages[{index}].role"),
                reason: format!("unknown role {other:?}"),
            });
        }
    }

    // Transition tokens after message `index`.
    if index + 1 < messages.len() {
        let next_role = messages[index + 1]
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("");
        if next_role != "assistant" && next_role != "latest_reminder" {
            return Ok(prompt);
        }
    } else if !add_generation_prompt {
        return Ok(prompt);
    }

    if let Some(task) = msg.get("task").and_then(Value::as_str) {
        let sp = task_special_token(task).ok_or_else(|| EngineError::Config {
            field: format!("messages[{index}].task"),
            reason: format!("invalid task {task:?}"),
        })?;
        if task != "action" {
            prompt.push_str(sp);
        } else {
            prompt.push_str(ASSISTANT_SP_TOKEN);
            prompt.push_str(if enable_thinking {
                THINKING_START_TOKEN
            } else {
                THINKING_END_TOKEN
            });
            prompt.push_str(sp);
        }
    } else if role == "user" || role == "developer" {
        prompt.push_str(ASSISTANT_SP_TOKEN);
        if (!drop_thinking && enable_thinking)
            || (drop_thinking && enable_thinking && (index as isize) >= last_user_idx)
        {
            prompt.push_str(THINKING_START_TOKEN);
        } else {
            prompt.push_str(THINKING_END_TOKEN);
        }
    }

    Ok(prompt)
}

fn task_special_token(task: &str) -> Option<&'static str> {
    match task {
        "action" => Some("<｜action｜>"),
        "query" => Some("<｜query｜>"),
        "authority" => Some("<｜authority｜>"),
        "domain" => Some("<｜domain｜>"),
        "title" => Some("<｜title｜>"),
        "read_url" => Some("<｜read_url｜>"),
        _ => None,
    }
}

fn validate_no_image_sp_tokens(msg: &Value) -> Result<()> {
    if let Some(c) = msg.get("content").and_then(Value::as_str) {
        if c.contains(IMAGE_PLACEHOLDER) {
            return Err(EngineError::Config {
                field: "messages[].content".to_owned(),
                reason: format!("message content must not contain raw {IMAGE_PLACEHOLDER}"),
            });
        }
    }
    if let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) {
        if rc.contains(IMAGE_PLACEHOLDER) {
            return Err(EngineError::Config {
                field: "messages[].reasoning_content".to_owned(),
                reason: format!("reasoning_content must not contain raw {IMAGE_PLACEHOLDER}"),
            });
        }
    }
    Ok(())
}

fn merge_tool_messages(messages: &[Value]) -> Result<Vec<Value>> {
    let mut merged: Vec<Value> = Vec::with_capacity(messages.len());
    for raw in messages {
        let mut msg = raw.clone();
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if role == "tool" {
            let content = if msg.get("content_blocks").is_some()
                && !msg.get("content").is_some_and(Value::is_string)
            {
                msg.get("content_blocks").cloned().unwrap_or(Value::Null)
            } else {
                msg.get("content")
                    .cloned()
                    .unwrap_or_else(|| Value::String(String::new()))
            };
            let tool_block = json!({
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id").and_then(Value::as_str).unwrap_or(""),
                "content": content,
            });
            let merged_into_prev = if let Some(prev) = merged.last_mut() {
                if prev.get("role").and_then(Value::as_str) == Some("user") {
                    if let Some(arr) = prev.get_mut("content_blocks").and_then(Value::as_array_mut) {
                        arr.push(tool_block.clone());
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !merged_into_prev {
                merged.push(json!({
                    "role": "user",
                    "content_blocks": [tool_block],
                }));
            }
        } else if role == "user" {
            let blocks: Vec<Value> = if let Some(cb) = msg.get("content_blocks").and_then(Value::as_array) {
                cb.clone()
            } else {
                match msg.get("content") {
                    Some(Value::Array(arr)) => arr.clone(),
                    Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
                    _ => vec![json!({"type": "text", "text": ""})],
                }
            };
            let merged_into_prev = if let Some(prev) = merged.last_mut() {
                if prev.get("role").and_then(Value::as_str) == Some("user")
                    && prev.get("task").is_none_or(Value::is_null)
                {
                    if let Some(arr) = prev.get_mut("content_blocks").and_then(Value::as_array_mut) {
                        arr.extend(blocks.clone());
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !merged_into_prev {
                if let Some(obj) = msg.as_object_mut() {
                    obj.insert("content_blocks".to_owned(), Value::Array(blocks));
                }
                merged.push(msg);
            }
        } else {
            merged.push(msg);
        }
    }
    Ok(merged)
}

fn sort_tool_results_by_call_order(mut messages: Vec<Value>) -> Vec<Value> {
    let mut last_order: HashMap<String, usize> = HashMap::new();
    for msg in &mut messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                last_order.clear();
                for (i, tc) in tcs.iter().enumerate() {
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            tc.get("function")
                                .and_then(|f| f.get("id"))
                                .and_then(Value::as_str)
                        })
                        .unwrap_or("");
                    if !id.is_empty() {
                        last_order.insert(id.to_owned(), i);
                    }
                }
            }
        } else if role == "user" && !last_order.is_empty() {
            if let Some(blocks) = msg.get_mut("content_blocks").and_then(Value::as_array_mut) {
                let mut tool_blocks: Vec<Value> = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                    .cloned()
                    .collect();
                if tool_blocks.len() > 1 {
                    tool_blocks.sort_by_key(|b| {
                        let id = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                        *last_order.get(id).unwrap_or(&0)
                    });
                    let mut ti = 0usize;
                    for slot in blocks.iter_mut() {
                        if slot.get("type").and_then(Value::as_str) == Some("tool_result") {
                            *slot = tool_blocks[ti].clone();
                            ti += 1;
                        }
                    }
                }
            }
        }
    }
    messages
}

fn process_image_messages(mut messages: Vec<Value>) -> Result<Vec<Value>> {
    for msg in &mut messages {
        if let Some(obj) = msg.as_object_mut() {
            if obj.get("content").is_some_and(Value::is_array) && !obj.contains_key("content_blocks")
            {
                if let Some(arr) = obj.shift_remove("content") {
                    obj.insert("content_blocks".to_owned(), arr);
                }
            }
            if let Some(Value::Array(blocks)) = obj.get_mut("content_blocks") {
                replace_image_blocks(blocks)?;
            }
        }
    }
    Ok(messages)
}

fn replace_image_blocks(blocks: &mut [Value]) -> Result<()> {
    for block in blocks.iter_mut() {
        let Some(obj) = block.as_object_mut() else {
            continue;
        };
        let btype = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if btype == "image" || btype == "image_url" {
            *block = json!({"type": "text", "text": IMAGE_PLACEHOLDER});
        } else if btype == "tool_result" {
            if let Some(Value::Array(nested)) = obj.get_mut("content") {
                replace_image_blocks(nested)?;
            }
        } else if btype == "text" {
            if let Some(t) = obj.get("text").and_then(Value::as_str) {
                if t.contains(IMAGE_PLACEHOLDER) {
                    return Err(EngineError::Config {
                        field: "content_blocks[].text".to_owned(),
                        reason: format!("text block must not contain raw {IMAGE_PLACEHOLDER}"),
                    });
                }
            }
        }
    }
    Ok(())
}

fn find_last_user_index(messages: &[Value]) -> isize {
    for idx in (0..messages.len()).rev() {
        let role = messages[idx].get("role").and_then(Value::as_str).unwrap_or("");
        if role == "user" || role == "developer" {
            if let Some(blocks) = messages[idx]
                .get("content_blocks")
                .and_then(Value::as_array)
            {
                let has_user_content = blocks.iter().any(|b| {
                    matches!(
                        b.get("type").and_then(Value::as_str),
                        Some("text" | "image" | "image_url")
                    )
                });
                if !blocks.is_empty() && !has_user_content {
                    continue;
                }
            }
            return idx as isize;
        }
    }
    -1
}

fn drop_thinking_messages(messages: Vec<Value>) -> Vec<Value> {
    let last_user_idx = find_last_user_index(&messages);
    let mut out = Vec::with_capacity(messages.len());
    for (idx, mut msg) in messages.into_iter().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if matches!(
            role,
            "user" | "system" | "tool" | "latest_reminder" | "direct_search_results"
        ) || (idx as isize) >= last_user_idx
        {
            out.push(msg);
        } else if role == "assistant" {
            if let Some(obj) = msg.as_object_mut() {
                obj.shift_remove("reasoning_content");
            }
            out.push(msg);
        }
    }
    out
}

fn parse_dsml_tool_calls(mut rest: &str) -> Result<Vec<Value>> {
    let calls_end = format!("</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>");
    let invoke_open = format!("<{DSML_TOKEN}{TOOL_CALL_TAG_NAME} name=\"");
    let invoke_close = format!("</{DSML_TOKEN}{TOOL_CALL_TAG_NAME}>");
    let param_open = format!("<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME} name=\"");
    let param_close = format!("</{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}>");

    rest = rest.strip_prefix(">\n").ok_or_else(|| EngineError::Config {
        field: "dsml.calls".to_owned(),
        reason: "expected '>\\n' after DSML calls header".to_owned(),
    })?;

    let end_pos = rest.find(&calls_end).ok_or_else(|| EngineError::Config {
        field: "dsml.calls".to_owned(),
        reason: "missing closing DSML calls tag".to_owned(),
    })?;
    let mut body = &rest[..end_pos];
    let mut calls = Vec::new();

    while !body.is_empty() {
        body = body.trim_start_matches('\n');
        if body.is_empty() {
            break;
        }
        let after_open = body.strip_prefix(&invoke_open).ok_or_else(|| {
            let snippet: String = body.chars().take(32).collect();
            EngineError::Config {
                field: "dsml.invoke".to_owned(),
                reason: format!("expected DSML invoke tag at {snippet:?}"),
            }
        })?;
        let name_end = after_open.find("\">\n").ok_or_else(|| EngineError::Config {
            field: "dsml.invoke".to_owned(),
            reason: "malformed DSML invoke name attribute".to_owned(),
        })?;
        let raw_tool_name = &after_open[..name_end];
        let inner = &after_open[name_end + 3..];
        let close_pos = inner.find(&invoke_close).ok_or_else(|| EngineError::Config {
            field: "dsml.invoke".to_owned(),
            reason: "missing closing DSML invoke tag".to_owned(),
        })?;
        let mut params_str = &inner[..close_pos];
        body = &inner[close_pos + invoke_close.len()..];

        let mut arg_pairs = Vec::new();
        while !params_str.is_empty() {
            params_str = params_str.trim_start_matches('\n');
            if params_str.is_empty() {
                break;
            }
            let p = params_str
                .strip_prefix(&param_open)
                .ok_or_else(|| EngineError::Config {
                    field: "dsml.parameter".to_owned(),
                    reason: "expected DSML parameter tag".to_owned(),
                })?;
            let q1 = p.find("\" string=\"").ok_or_else(|| EngineError::Config {
                field: "dsml.parameter".to_owned(),
                reason: "missing string attribute in DSML parameter".to_owned(),
            })?;
            let key = &p[..q1];
            let p2 = &p[q1 + 10..];
            let q2 = p2.find("\">").ok_or_else(|| EngineError::Config {
                field: "dsml.parameter".to_owned(),
                reason: "malformed string attribute in DSML parameter".to_owned(),
            })?;
            let is_str = &p2[..q2];
            let p3 = &p2[q2 + 2..];
            let pend = p3.find(&param_close).ok_or_else(|| EngineError::Config {
                field: "dsml.parameter".to_owned(),
                reason: "missing closing DSML parameter tag".to_owned(),
            })?;
            let val = &p3[..pend];
            params_str = &p3[pend + param_close.len()..];

            let encoded_val = if is_str == "true" {
                to_json_str(&Value::String(val.to_owned()))
            } else {
                val.to_owned()
            };
            arg_pairs.push(format!(
                "{}: {encoded_val}",
                to_json_str(&Value::String(key.to_owned()))
            ));
        }
        let args_json = format!("{{{}}}", arg_pairs.join(", "));
        let (ns, bare) = split_tool_name(raw_tool_name, None)?;
        let mut call_obj = json!({
            "type": "function",
            "function": {
                "name": bare,
                "arguments": args_json,
            }
        });
        if let Some(n) = ns {
            call_obj
                .as_object_mut()
                .unwrap()
                .insert("namespace".to_owned(), Value::String(n));
        }
        calls.push(call_obj);
    }

    Ok(calls)
}

fn to_json_str(v: &Value) -> String {
    let mut out = String::new();
    write_python_json_value(v, &mut out);
    out
}

fn write_python_number(n: &serde_json::Number, out: &mut String) {
    if n.is_u64() || n.is_i64() {
        if let Ok(s) = serde_json::to_string(n) {
            out.push_str(&s);
        } else {
            out.push_str("null");
        }
    } else if let Some(f) = n.as_f64() {
        format_python_float(n, f, out);
    } else {
        out.push_str("null");
    }
}

/// Formats a finite `f64` matching CPython `json.dumps` (`_PyOS_double_to_string` `'r'` +
/// `ADD_DOT_0` using `serde_json::to_string`'s shortest decimal digits): fixed-point with `.0`
/// for integer-valued floats when `-4 <= exp10 < 16`, and scientific `d[.digits]e[+-]XX`
/// outside that range.
fn format_python_float(n: &serde_json::Number, f: f64, out: &mut String) {
    if !f.is_finite() {
        out.push_str("null");
        return;
    }
    if f == 0.0 {
        out.push_str(if f.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    let Ok(raw) = serde_json::to_string(n) else {
        out.push_str("null");
        return;
    };
    let (sign, unsigned) = match raw.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", raw.as_str()),
    };
    let (mantissa, exp_base) = match unsigned.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
        None => (unsigned, 0),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all_digits = format!("{int_part}{frac_part}");
    let Some(first_nz) = all_digits.bytes().position(|b| b != b'0') else {
        out.push_str(if f.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    };
    let exp10 = (int_part.len() as i32) - 1 - (first_nz as i32) + exp_base;
    let sig = all_digits[first_nz..].trim_end_matches('0');

    out.push_str(sign);
    if (-4..16).contains(&exp10) {
        if exp10 < 0 {
            out.push_str("0.");
            for _ in 0..(-exp10 - 1) {
                out.push('0');
            }
            out.push_str(sig);
        } else {
            let int_digits = (exp10 + 1) as usize;
            if int_digits >= sig.len() {
                out.push_str(sig);
                for _ in 0..(int_digits - sig.len()) {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&sig[..int_digits]);
                out.push('.');
                out.push_str(&sig[int_digits..]);
            }
        }
    } else {
        let mut chars = sig.chars();
        if let Some(first) = chars.next() {
            out.push(first);
        }
        let rest = chars.as_str();
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        out.push('e');
        out.push(if exp10 >= 0 { '+' } else { '-' });
        let abs_exp = exp10.unsigned_abs();
        if abs_exp < 10 {
            out.push('0');
        }
        use std::fmt::Write;
        let _ = write!(out, "{abs_exp}");
    }
}

fn write_python_json_value(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => write_python_number(n, out),
        Value::String(s) => {
            if let Ok(escaped) = serde_json::to_string(s) {
                out.push_str(&escaped);
            } else {
                out.push_str("\"\"");
            }
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if let Ok(escaped_k) = serde_json::to_string(k) {
                    out.push_str(&escaped_k);
                } else {
                    out.push_str("\"\"");
                }
                out.push_str(": ");
                write_python_json_value(val, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn single_turn_non_thinking_v4() {
        let msgs = vec![json!({"role": "user", "content": "Hello"})];
        let v4 = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            v4,
            "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>"
        );
    }

    #[test]
    fn v4_omits_system_token_at_index_zero() {
        let msgs = vec![
            json!({"role": "system", "content": "You are helpful."}),
            json!({"role": "user", "content": "Hi"}),
        ];
        let v4 = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            v4,
            "<｜begin▁of▁sentence｜>You are helpful.<｜User｜>Hi<｜Assistant｜></think>"
        );
    }

    #[test]
    fn v4_reasoning_effort_distinguishes_high_and_max_without_system_prefix() {
        let msgs = vec![json!({"role": "user", "content": "Solve 2+2"})];

        let v4_low = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::Low),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            v4_low,
            "<｜begin▁of▁sentence｜><｜User｜>Solve 2+2<｜Assistant｜><think>"
        );
        assert!(!v4_low.contains("Reasoning Effort:"));

        let v4_high = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::High),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            v4_high,
            format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}Solve 2+2{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
        );
        assert!(!v4_high.contains(SYSTEM_SP_TOKEN));

        let v4_max = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::Max),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            v4_max,
            format!("{BOS_TOKEN}{REASONING_EFFORT_MAX}{USER_SP_TOKEN}Solve 2+2{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
        );
        assert!(!v4_max.contains(SYSTEM_SP_TOKEN));
        assert_ne!(v4_high, v4_max);
    }

    #[test]
    fn ordered_json_preserves_key_order_and_developer_role() {
        let raw = r#"[
            {"role": "system", "content": "Sys"},
            {"role": "developer", "content": "Dev prompt", "tools": [{
                "type": "function",
                "function": {
                    "name": "z_tool",
                    "description": "Desc",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "zeta": {"type": "string", "description": "last alpha"},
                            "alpha": {"description": "first alpha", "type": "integer", "default": -1}
                        },
                        "required": ["zeta"]
                    }
                }
            }]}
        ]"#;
        let rendered = render_dsv4_chat_prompt_from_json(
            raw,
            &ChatFormatOptions {
                enable_thinking: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rendered.contains(
            r#"{"name": "z_tool", "description": "Desc", "parameters": {"type": "object", "properties": {"zeta": {"type": "string", "description": "last alpha"}, "alpha": {"description": "first alpha", "type": "integer", "default": -1}}, "required": ["zeta"]}}"#
        ));
        assert!(rendered.contains(&format!("{USER_SP_TOKEN}Dev prompt\n\n## Tools")));
        assert!(rendered.ends_with(&format!("{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")));
    }

    #[test]
    fn official_flash_0731_fixtures_match_byte_for_byte() {
        let cases = [
            (
                1,
                include_str!("../tests/fixtures/test_input_1.json"),
                include_str!("../tests/fixtures/test_output_1.txt"),
                true,
            ),
            (
                2,
                include_str!("../tests/fixtures/test_input_2.json"),
                include_str!("../tests/fixtures/test_output_2.txt"),
                true,
            ),
            (
                3,
                include_str!("../tests/fixtures/test_input_3.json"),
                include_str!("../tests/fixtures/test_output_3.txt"),
                true,
            ),
            (
                4,
                include_str!("../tests/fixtures/test_input_4.json"),
                include_str!("../tests/fixtures/test_output_4.txt"),
                false,
            ),
        ];
        for (id, inp, expected, enable_thinking) in cases {
            let rendered = render_dsv4_chat_prompt_from_json(
                inp,
                &ChatFormatOptions {
                    enable_thinking,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("fixture {id} failed to render: {e}"));
            assert_eq!(rendered, expected, "fixture {id} byte mismatch");
        }
    }

    #[test]
    fn v4_uses_tool_calls_dsml_tags_and_parses_completion() {
        let msgs = vec![
            json!({
                "role": "system",
                "content": "Sys",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }]
            }),
            json!({"role": "user", "content": "Weather?"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\": \"NYC\"}"
                    }
                }]
            }),
        ];

        let v4 = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: false,
                add_generation_prompt: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(v4.contains("<｜DSML｜tool_calls>"));
        assert!(v4.contains("<｜DSML｜invoke name=\"get_weather\">"));
        assert!(v4.contains("<｜DSML｜parameter name=\"city\" string=\"true\">NYC</｜DSML｜parameter>"));
        assert!(!v4.contains("<｜DSML｜ calls>"));

        let completion = "<think>hmm</think>Checking\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">NYC</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>";
        let stripped = completion.strip_prefix("<think>").unwrap();
        let parsed = parse_dsv4_completion(stripped, true).unwrap();
        assert_eq!(parsed.reasoning_content, "hmm");
        assert_eq!(parsed.content, "Checking");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
    }

    #[test]
    fn trait_encode_chat_with_effort_v4() {
        let mut vocab = serde_json::Map::new();
        for (i, tok) in [
            BOS_TOKEN,
            EOS_TOKEN,
            PAD_TOKEN,
            USER_SP_TOKEN,
            ASSISTANT_SP_TOKEN,
            SYSTEM_SP_TOKEN,
            THINKING_START_TOKEN,
            THINKING_END_TOKEN,
            "Hello",
            "Reasoning",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*tok).to_owned(), json!(i));
        }
        let added_tokens: Vec<Value> = [
            BOS_TOKEN,
            EOS_TOKEN,
            PAD_TOKEN,
            USER_SP_TOKEN,
            ASSISTANT_SP_TOKEN,
            SYSTEM_SP_TOKEN,
            THINKING_START_TOKEN,
            THINKING_END_TOKEN,
        ]
        .iter()
        .enumerate()
        .map(|(id, content)| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": PAD_TOKEN
            }
        });
        let hf = tokenizers::Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();

        let msgs = vec![json!({"role": "user", "content": "Hello"})];
        let v4_tok: &dyn ChatTokenizer = &Dsv4ChatTokenizer::from_hf_tokenizer(hf);
        let v4_low = v4_tok
            .encode_chat_with_effort(&msgs, true, Some(ReasoningEffort::Low), true)
            .unwrap();
        let v4_default = v4_tok.encode_chat(&msgs, true, true).unwrap();
        assert_eq!(v4_low, v4_default);
        let v4_high = v4_tok
            .encode_chat_with_effort(&msgs, true, Some(ReasoningEffort::High), true)
            .unwrap();
        assert_ne!(v4_high, v4_low);
    }

    #[test]
    fn preceding_developer_turn_dropped_without_tools_in_thinking_mode() {
        let msgs = vec![
            json!({"role": "developer", "content": "Answer briefly."}),
            json!({"role": "user", "content": "Count three."}),
        ];

        // Thinking mode without tools drops preceding `developer`, preserving effort prefix at index 0.
        let p_think_high = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::High),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p_think_high,
            format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
        );

        let p_think_max = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::Max),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p_think_max,
            format!("{BOS_TOKEN}{REASONING_EFFORT_MAX}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
        );

        // Chat mode keeps preceding `developer`.
        let p_chat = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p_chat,
            format!("{BOS_TOKEN}{USER_SP_TOKEN}Answer briefly.{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}")
        );

        // Thinking mode WITH tools keeps preceding `developer` (effective_drop_thinking = false).
        let msgs_with_tools = vec![
            json!({
                "role": "system",
                "content": "",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "measure",
                        "description": "Return a length.",
                        "parameters": {"type": "object", "properties": {"length": {"type": "number"}}}
                    }
                }]
            }),
            json!({"role": "developer", "content": "Answer briefly."}),
            json!({"role": "user", "content": "Count three."}),
        ];
        let p_think_tools = render_dsv4_chat_prompt(
            &msgs_with_tools,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::High),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(p_think_tools.contains(&format!("{USER_SP_TOKEN}Answer briefly.{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")));
        assert!(p_think_tools.starts_with(&format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}")));
    }

    #[test]
    fn mid_conversation_system_turn_omits_system_token_and_assistant_transition() {
        let msgs = vec![
            json!({"role": "user", "content": "First."}),
            json!({"role": "assistant", "reasoning_content": "old thought", "content": "Reply."}),
            json!({"role": "system", "content": "Mid-turn rule."}),
            json!({"role": "user", "content": "Second."}),
        ];

        let p_think = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::High),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p_think,
            format!(
                "{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}First.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Reply.{EOS_TOKEN}Mid-turn rule.{USER_SP_TOKEN}Second.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
        assert!(!p_think.contains(SYSTEM_SP_TOKEN));

        let p_chat = render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p_chat,
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}First.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Reply.{EOS_TOKEN}Mid-turn rule.{USER_SP_TOKEN}Second.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
        assert!(!p_chat.contains(SYSTEM_SP_TOKEN));

        // Trailing system message does not become last_user_idx or emit <｜Assistant｜>.
        let trail = vec![
            json!({"role": "user", "content": "First."}),
            json!({"role": "assistant", "reasoning_content": "kept thought", "content": "Reply."}),
            json!({"role": "system", "content": "Trailing rule."}),
        ];
        let p_trail_think = render_dsv4_chat_prompt(
            &trail,
            &ChatFormatOptions {
                enable_thinking: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p_trail_think,
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}First.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}kept thought{THINKING_END_TOKEN}Reply.{EOS_TOKEN}Trailing rule."
            )
        );
    }

    #[test]
    fn python_json_float_formatting_matches_cpython_json_dumps() {
        let cases = [
            (0.25_f64, "0.25"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (1e-6, "1e-06"),
            (1e-7, "1e-07"),
            (1.5e-6, "1.5e-06"),
            (-1e-6, "-1e-06"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1e20, "1e+20"),
            (1e-100, "1e-100"),
            (123.0, "123.0"),
            (123.456, "123.456"),
            (9999999999999998.0, "9999999999999998.0"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (5e-324, "5e-324"),
        ];
        for (val, expected) in cases {
            let num = serde_json::Number::from_f64(val).unwrap();
            assert_eq!(to_json_str(&Value::Number(num)), expected, "mismatch for {val:?}");
        }
        assert_eq!(to_json_str(&json!(0)), "0");
        assert_eq!(to_json_str(&json!(100000)), "100000");
        assert_eq!(to_json_str(&json!(-42)), "-42");
    }
}
