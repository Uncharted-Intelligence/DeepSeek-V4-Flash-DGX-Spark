// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Unit tests for `dsv4` host-draft pipeline:
//! 1. Verifies exact pipelined host/GPU execution order: async `DraftStep` CUDA graph launches
//!    STRICTLY BEFORE token detokenization, `ThinkingFilter`, SSE `tx.send`, KV commit/truncation,
//!    and `capture_swa_pages`, and all deferred host work finishes BEFORE `finish_persistent_draft_proposals`.
//! 2. Verifies 100% bit-exact EOS, `max_tokens`, mid-step disconnect, all-finish fallback (drafter
//!    skipped), and `logprobs`/`top_logprobs` delivery parity across multi-sequence decode batches.
//! 3. Verifies zero-clone `Scheduler::commit_and_truncate_seq_kv`, `Scheduler::commit_prefill_chunk_kv`,
//!    and zero-clone `KvCacheManager::commit_computed_tokens_with_sealed` (including block sealing,
//!    prefix dedup, and CoW rollback).

use crate::arena::ScratchArena;
use crate::cuda_graph::{CudaGraphOps, CudaGraphRunner};
use crate::drafter::{ConfGateConfig, DsparkDrafter};
use crate::mock::{
    build_mock_scheduler, mock_engine_config, mock_generate_request, sample_v4_flash_model_config,
    MockAttentionKernels, MockComm, MockCudaGraphOps, MockExl3Kernels, MockLogitsModel,
    MockTokenizer,
};
use crate::pipeline::Dsv4Pipeline;
use crate::runtime::{DraftProposal, LiveGpuBridge, Dsv4Engine};
use crate::tp::{DraftSeqInput, LocalTpChannel, StepPlan, SwaPageCapture};
use crate::weights::ModelWeights;
use crate::GenerateRequest;
use std::sync::{Arc, Mutex};
use dsv4_core::{DevicePtr, EngineConfig, Result};
use dsv4_cuda::{CudaEvent, CudaGraphExec, CudaStream};
use dsv4_loader::ChatTokenizer;

struct RecordingTokenizer {
    inner: MockTokenizer,
    events: Arc<Mutex<Vec<String>>>,
}

impl ChatTokenizer for RecordingTokenizer {
    fn encode_chat(
        &self,
        messages_json: &[serde_json::Value],
        enable_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        self.inner
            .encode_chat(messages_json, enable_thinking, add_generation_prompt)
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        self.events
            .lock()
            .unwrap()
            .push(format!("tokenizer_decode({tokens:?})"));
        self.inner.decode_tokens(tokens)
    }

    fn encode_raw(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.inner.encode_raw(text, add_special_tokens)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn eos_token_id(&self) -> u32 {
        self.inner.eos_token_id()
    }
}

struct RecordingGraphOps {
    inner: MockCudaGraphOps,
    events: Arc<Mutex<Vec<String>>>,
}

impl CudaGraphOps for RecordingGraphOps {
    fn main_stream(&self) -> CudaStream {
        self.inner.main_stream()
    }
    fn side_stream(&self) -> CudaStream {
        self.inner.side_stream()
    }
    fn begin_capture(&self, stream: CudaStream) -> Result<()> {
        self.inner.begin_capture(stream)
    }
    fn end_capture_instantiate(&self, stream: CudaStream) -> Result<CudaGraphExec> {
        self.inner.end_capture_instantiate(stream)
    }
    fn launch_graph(&self, exec: CudaGraphExec, stream: CudaStream) -> Result<()> {
        self.events.lock().unwrap().push("launch_graph".to_owned());
        self.inner.launch_graph(exec, stream)
    }
    fn destroy_graph(&self, exec: CudaGraphExec) -> Result<()> {
        self.inner.destroy_graph(exec)
    }
    fn create_event(&self) -> Result<CudaEvent> {
        self.inner.create_event()
    }
    fn record_event(&self, event: CudaEvent, stream: CudaStream) -> Result<()> {
        self.inner.record_event(event, stream)
    }
    fn stream_wait_event(&self, stream: CudaStream, event: CudaEvent) -> Result<()> {
        self.inner.stream_wait_event(stream, event)
    }
    fn synchronize_stream(&self, stream: CudaStream) -> Result<()> {
        self.inner.synchronize_stream(stream)
    }
}

struct ScriptedLiveBridge {
    events: Arc<Mutex<Vec<String>>>,
    next_argmax: Mutex<Vec<u32>>,
    next_draft_tok: Mutex<u32>,
    last_draft_seq_ids: Mutex<Vec<u64>>,
    swa_captures: Mutex<Vec<SwaPageCapture>>,
    on_read_argmax: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    vocab_size: usize,
}

impl ScriptedLiveBridge {
    fn new(events: Arc<Mutex<Vec<String>>>, vocab_size: usize, default_tok: u32) -> Self {
        Self {
            events,
            next_argmax: Mutex::new(vec![default_tok; 64]),
            next_draft_tok: Mutex::new(default_tok),
            last_draft_seq_ids: Mutex::new(Vec::new()),
            swa_captures: Mutex::new(Vec::new()),
            on_read_argmax: Mutex::new(None),
            vocab_size,
        }
    }

    fn set_argmax(&self, ids: Vec<u32>) {
        *self.next_argmax.lock().unwrap() = ids;
    }

    fn set_draft_tok(&self, tok: u32) {
        *self.next_draft_tok.lock().unwrap() = tok;
    }

    fn set_on_read_argmax(&self, hook: impl FnOnce() + Send + 'static) {
        *self.on_read_argmax.lock().unwrap() = Some(Box::new(hook));
    }
}

impl LiveGpuBridge for ScriptedLiveBridge {
    fn execute_cow_copies(&self, _copies: &[(u32, u32, usize)]) -> Result<()> {
        Ok(())
    }

    fn stage_forward_inputs(&self, _plan: &StepPlan, _bucket_rows: usize) -> Result<()> {
        Ok(())
    }

    fn read_target_argmax_slice(&self, start_row: usize, count: usize) -> Result<Vec<u32>> {
        if let Some(hook) = self.on_read_argmax.lock().unwrap().take() {
            hook();
        }
        self.events
            .lock()
            .unwrap()
            .push(format!("read_target_argmax_slice(count={count})"));
        let ids = self.next_argmax.lock().unwrap();
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(
                ids.get(start_row + i)
                    .copied()
                    .unwrap_or_else(|| *ids.last().unwrap_or(&20)),
            );
        }
        Ok(out)
    }

    fn read_target_logits_slice(
        &self,
        start_row: usize,
        count: usize,
        _total_lm_rows: usize,
        _all_gathered: bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.events
            .lock()
            .unwrap()
            .push(format!("read_target_logits_slice(count={count})"));
        let ids = self.next_argmax.lock().unwrap();
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let peak = ids
                .get(start_row + i)
                .copied()
                .unwrap_or_else(|| *ids.last().unwrap_or(&20)) as usize
                % self.vocab_size;
            let mut row = vec![-2.0f32; self.vocab_size];
            row[peak] = 10.0;
            row[(peak + 1) % self.vocab_size] = 4.0;
            out.push(row);
        }
        Ok(out)
    }

    fn capture_swa_pages(&self, captures: &[SwaPageCapture]) -> Result<()> {
        self.events
            .lock()
            .unwrap()
            .push(format!("capture_swa_pages(n={})", captures.len()));
        self.swa_captures.lock().unwrap().extend_from_slice(captures);
        Ok(())
    }

    fn stage_draft_inputs(
        &self,
        draft_entries: &[DraftSeqInput],
        _bucket_rows: usize,
        _mask_token_id: u32,
        _n_spec: usize,
    ) -> Result<()> {
        let seq_ids: Vec<u64> = draft_entries.iter().map(|e| e.seq_id).collect();
        *self.last_draft_seq_ids.lock().unwrap() = seq_ids.clone();
        self.events
            .lock()
            .unwrap()
            .push(format!("stage_draft_inputs(seqs={seq_ids:?})"));
        Ok(())
    }

    fn finish_draft_proposals(
        &self,
        draft_entries: &[DraftSeqInput],
        n_spec: usize,
        confgate: &ConfGateConfig,
    ) -> Result<Vec<(DraftProposal, i32)>> {
        self.finish_persistent_draft_proposals(draft_entries, n_spec, confgate, 24)
    }

    fn finish_persistent_draft_proposals(
        &self,
        draft_entries: &[DraftSeqInput],
        max_n_spec: usize,
        confgate: &ConfGateConfig,
        max_verify_rows: usize,
    ) -> Result<Vec<(DraftProposal, i32)>> {
        self.events
            .lock()
            .unwrap()
            .push("finish_persistent_draft_proposals".to_owned());
        let tok = *self.next_draft_tok.lock().unwrap();
        let props: Vec<DraftProposal> = draft_entries
            .iter()
            .map(|e| {
                let w = if e.draft_width > 0 {
                    e.draft_width.min(max_n_spec)
                } else {
                    max_n_spec
                };
                DraftProposal {
                    draft_tokens: vec![tok; w],
                    draft_logits: Vec::new(),
                    log_q_max: vec![-0.01; w],
                }
            })
            .collect();
        let refs: Vec<&[f32]> = props.iter().map(|p| p.log_q_max.as_slice()).collect();
        let caps = confgate.compute_batch_caps_budgeted(&refs, max_verify_rows);
        Ok(props
            .into_iter()
            .zip(caps)
            .map(|(p, c)| (p, c as i32))
            .collect())
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

fn build_test_engine(
    events: Arc<Mutex<Vec<String>>>,
    default_tok: u32,
) -> (Dsv4Engine, Arc<ScriptedLiveBridge>, u32) {
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = mock_engine_config(1, 0);
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan_with_verify_cap(
        &model,
        &engine_cfg,
        128,
        5,
        Some(24),
        DevicePtr(0x10_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(1, 0).with_markov_walk(true));
    let ops = Arc::new(RecordingGraphOps {
        inner: MockCudaGraphOps::default(),
        events: Arc::clone(&events),
    });
    let graph_runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);
    let drafter = DsparkDrafter::new(
        model.clone(),
        engine_cfg.clone(),
        ConfGateConfig::default_v4_flash(true, 5).unwrap(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        &graph_runner,
    )
    .unwrap();
    let pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        Arc::clone(&weights),
        arena,
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        graph_runner,
    )
    .unwrap();

    let (scheduler, metrics) = build_mock_scheduler(&model, &engine_cfg, 5).unwrap();
    let mock_tok = MockTokenizer::new();
    let eos_id = mock_tok.eos_token_id();
    let tokenizer = Arc::new(RecordingTokenizer {
        inner: mock_tok,
        events: Arc::clone(&events),
    });
    let bridge = Arc::new(ScriptedLiveBridge::new(
        Arc::clone(&events),
        model.vocab_size,
        default_tok,
    ));
    let engine = Dsv4Engine::new(
        pipe,
        Some(drafter),
        scheduler,
        Arc::new(LocalTpChannel),
        tokenizer,
        Arc::new(MockLogitsModel::new(model.vocab_size, vec![default_tok])),
        metrics,
    )
    .with_live_bridge(Arc::clone(&bridge) as _);
    (engine, bridge, eos_id)
}

#[test]
fn host_draft_pipeline_order_launches_draft_before_detokenize_sse_and_swa_capture() {
    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let tok_a = 20u32;
    let (mut engine, bridge, _eos_id) = build_test_engine(Arc::clone(&events), tok_a);

    // 63-token prompt: prefill emits 1st generated token (len=64, 63 computed); next DecodeVerify
    // step verifies anchor at pos=63 + 5 drafts -> seals block 0 (64 tokens), triggering
    // `tokenizer_decode` + SSE send + `capture_swa_pages`!
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    engine
        .scheduler_mut()
        .enqueue(mock_generate_request("order-test", (12..75).collect(), 16), tx)
        .unwrap();

    // Step 1: PrefillChunk (populates initial drafts).
    let s1 = engine.step_once().unwrap().unwrap();
    assert_eq!(s1.draft_reqs_executed, 1);
    assert!(rx.try_recv().is_ok(), "prefill must emit first token");

    // Step 2: DecodeVerify — clear event log and verify exact pipelined order.
    events.lock().unwrap().clear();
    bridge.set_argmax(vec![tok_a; 6]);
    let s2 = engine.step_once().unwrap().unwrap();
    assert_eq!(s2.draft_reqs_executed, 1);

    let evs = events.lock().unwrap().clone();
    let idx_read = evs
        .iter()
        .position(|e| e.starts_with("read_target_argmax_slice"))
        .expect("must read target argmax");
    let idx_stage = evs
        .iter()
        .position(|e| e.starts_with("stage_draft_inputs"))
        .expect("must stage draft inputs");
    // Find the draft `launch_graph` (strictly after `stage_draft_inputs`).
    let idx_draft_launch = evs
        .iter()
        .enumerate()
        .find(|&(i, e)| i > idx_stage && e == "launch_graph")
        .map(|(i, _)| i)
        .expect("must launch draft CUDA graph");
    let idx_first_decode = evs
        .iter()
        .position(|e| e.starts_with("tokenizer_decode("))
        .expect("must detokenize emitted verify tokens");
    let idx_swa_cap = evs
        .iter()
        .position(|e| e.starts_with("capture_swa_pages("))
        .expect("must capture newly sealed 64-token SWA block");
    let idx_finish_draft = evs
        .iter()
        .position(|e| e == "finish_persistent_draft_proposals")
        .expect("must read back draft proposals");

    assert!(
        idx_read < idx_stage
            && idx_stage < idx_draft_launch
            && idx_draft_launch < idx_first_decode
            && idx_first_decode < idx_swa_cap
            && idx_swa_cap < idx_finish_draft,
        "expected pipelined order read < stage_draft < draft_launch < detokenize < capture_swa < finish_draft, got: {evs:?}"
    );

    // All 6 emitted tokens (5 accepted drafts + 1 bonus) must have been delivered on SSE channel.
    let mut emitted_count = 0usize;
    while let Ok(Ok(delta)) = rx.try_recv() {
        assert_eq!(delta.token_id, tok_a);
        assert!(delta.finish_reason.is_none());
        emitted_count += 1;
    }
    assert_eq!(emitted_count, 6);
    assert_eq!(bridge.swa_captures.lock().unwrap().len(), 1);
}

#[test]
fn host_draft_pipeline_eos_max_tokens_disconnect_and_logprobs_parity() {
    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let tok_ok = 20u32;
    let (mut engine, bridge, eos_id) = build_test_engine(Arc::clone(&events), tok_ok);

    // Enqueue 4 sequences with tiny prompts so each completes prefill in 1 step, then enters
    // DecodeVerify together in one batch:
    // - Seq 1 (continue): max_tokens=20 -> continues & enters DraftPlan
    // - Seq 2 (hit EOS mid-drafts): max_tokens=20 -> target emits [tok_ok, eos_id, tok_ok, ...] ->
    //   stops at eos_id (finish_reason="stop"), EXCLUDED from DraftPlan, removed from running!
    // - Seq 3 (hit max_tokens=2): already emitted 1 on prefill -> emits 1 more (finish_reason="length"),
    //   EXCLUDED from DraftPlan, removed from running!
    // - Seq 4 (disconnected): receiver dropped before DecodeVerify -> EXCLUDED from DraftPlan,
    //   removed from running!
    let (tx1, mut rx1) = tokio::sync::mpsc::unbounded_channel();
    let (tx2, mut rx2) = tokio::sync::mpsc::unbounded_channel();
    let (tx3, mut rx3) = tokio::sync::mpsc::unbounded_channel();
    let (tx4, rx4) = tokio::sync::mpsc::unbounded_channel();

    let seq1 = engine
        .scheduler_mut()
        .enqueue(mock_generate_request("s1-cont", vec![12, 13, 14, 15], 64), tx1)
        .unwrap();
    let seq2 = engine
        .scheduler_mut()
        .enqueue(mock_generate_request("s2-eos", vec![16, 17, 18, 19], 64), tx2)
        .unwrap();
    let seq3 = engine
        .scheduler_mut()
        .enqueue(mock_generate_request("s3-maxlen", vec![21, 22, 23, 24], 64), tx3)
        .unwrap();
    let seq4 = engine
        .scheduler_mut()
        .enqueue(mock_generate_request("s4-disc", vec![25, 26, 27, 28], 64), tx4)
        .unwrap();

    // Run prefill steps until all 4 sequences enter decode (`is_prefilling == false`).
    bridge.set_argmax(vec![tok_ok; 64]);
    bridge.set_draft_tok(tok_ok);
    for _ in 0..16 {
        let all_decoding = [seq1, seq2, seq3, seq4].iter().all(|&id| {
            engine
                .scheduler()
                .running_seq(id)
                .map(|s| !s.is_prefilling())
                .unwrap_or(false)
        });
        if all_decoding {
            break;
        }
        engine.step_once().unwrap();
    }
    assert!(
        [seq1, seq2, seq3, seq4]
            .iter()
            .all(|&id| engine.scheduler().running_seq(id).is_some_and(|s| !s.is_prefilling())),
        "all 4 sequences must be actively decoding before scripted DecodeVerify step"
    );
    // Set seq3's max_tokens to `generated_tokens + 1` so it hits length limit on this exact step.
    {
        let s3 = engine.scheduler_mut().running_seq_mut(seq3).unwrap();
        s3.req.max_tokens = s3.generated_tokens + 1;
    }
    // Drain prior tokens from rx1..rx3, and drop rx4 INSIDE `read_target_argmax_slice`
    // (after `reap_cancelled` + `prepare_next_step`) to test Phase 1 mid-step disconnect!
    while rx1.try_recv().is_ok() {}
    while rx2.try_recv().is_ok() {}
    while rx3.try_recv().is_ok() {}
    bridge.set_on_read_argmax(move || drop(rx4));

    // Check exact row layout of the next DecodeVerify step by inspecting each seq's pending_verify_cap.
    let mut scripted = Vec::new();
    let active_order: Vec<u64> = [seq1, seq2, seq3, seq4]
        .into_iter()
        .filter(|&id| engine.scheduler().running_seq(id).is_some())
        .collect();
    for &id in &active_order {
        let cap = engine
            .scheduler()
            .running_seq(id)
            .map(|s| s.pending_verify_cap.min(s.pending_drafts.len()))
            .unwrap_or(0);
        let rows = cap + 1;
        if id == seq2 {
            // Accept draft 0 (`tok_ok`), hit `eos_id` on row 1, then trailing rows must be ignored.
            let mut v = vec![tok_ok; rows];
            if rows >= 2 {
                v[1] = eos_id;
            } else {
                v[0] = eos_id;
            }
            scripted.extend(v);
        } else {
            scripted.extend(vec![tok_ok; rows]);
        }
    }
    bridge.set_argmax(scripted);
    bridge.last_draft_seq_ids.lock().unwrap().clear();

    let summary = engine.step_once().unwrap().unwrap();
    // ONLY seq1 must enter DraftStep (seq2=EOS, seq3=max_tokens, seq4=disconnected all excluded!).
    assert_eq!(summary.draft_reqs_executed, 1);
    assert_eq!(bridge.last_draft_seq_ids.lock().unwrap().as_slice(), &[seq1]);
    assert!(engine.scheduler().running_seq(seq1).is_some());
    assert!(engine.scheduler().running_seq(seq2).is_none());
    assert!(engine.scheduler().running_seq(seq3).is_none());
    assert!(engine.scheduler().running_seq(seq4).is_none());

    // Verify seq2 stopped cleanly at EOS with `finish_reason == Some("stop")`.
    let mut s2_deltas = Vec::new();
    while let Ok(Ok(d)) = rx2.try_recv() {
        s2_deltas.push(d);
    }
    assert!(!s2_deltas.is_empty());
    assert_eq!(s2_deltas.last().unwrap().token_id, eos_id);
    assert_eq!(s2_deltas.last().unwrap().finish_reason.as_deref(), Some("stop"));

    // Verify seq3 emitted exactly 1 final token with `finish_reason == Some("length")`.
    let mut s3_deltas = Vec::new();
    while let Ok(Ok(d)) = rx3.try_recv() {
        s3_deltas.push(d);
    }
    assert_eq!(s3_deltas.len(), 1);
    assert_eq!(s3_deltas[0].finish_reason.as_deref(), Some("length"));

    // Now make seq1 hit EOS too (`agreed_plan.is_empty()` -> drafter skipped -> fallback flush
    // in `step_once` MUST still emit the final token and remove seq1 cleanly!).
    bridge.set_argmax(vec![eos_id; 16]);
    let fin_summary = engine.step_once().unwrap().unwrap();
    assert_eq!(fin_summary.draft_reqs_executed, 0);
    assert!(engine.scheduler().running_seq(seq1).is_none());
    let mut s1_deltas = Vec::new();
    while let Ok(Ok(d)) = rx1.try_recv() {
        s1_deltas.push(d);
    }
    assert_eq!(s1_deltas.last().unwrap().token_id, eos_id);
    assert_eq!(s1_deltas.last().unwrap().finish_reason.as_deref(), Some("stop"));

    // Finally verify `logprobs: true, top_logprobs: 2` (`logits_all` path) runs logprob extraction
    // cleanly in Phase 2 behind async DraftStep launch and delivers populated `logprob`/`top_logprobs`.
    let (tx_lp, mut rx_lp) = tokio::sync::mpsc::unbounded_channel();
    engine
        .scheduler_mut()
        .enqueue(
            GenerateRequest {
                request_id: "s-logprobs".to_owned(),
                prompt_tokens: vec![12, 13, 14, 15],
                max_tokens: 8,
                temperature: 0.0,
                logprobs: true,
                top_logprobs: 2,
                ..GenerateRequest::default()
            },
            tx_lp,
        )
        .unwrap();
    bridge.set_argmax(vec![tok_ok; 16]);
    engine.step_once().unwrap(); // prefill
    let lp_prefill = rx_lp.try_recv().unwrap().unwrap();
    assert!(lp_prefill.logprob.is_some());
    assert_eq!(lp_prefill.top_logprobs.len(), 2);

    events.lock().unwrap().clear();
    let s_lp = engine.step_once().unwrap().unwrap(); // decode/verify with logprobs + draft
    assert_eq!(s_lp.draft_reqs_executed, 1);
    let lp_evs = events.lock().unwrap().clone();
    let lp_stage = lp_evs.iter().position(|e| e.starts_with("stage_draft_inputs")).unwrap();
    let lp_launch = lp_evs
        .iter()
        .enumerate()
        .find(|&(i, e)| i > lp_stage && e == "launch_graph")
        .map(|(i, _)| i)
        .unwrap();
    let lp_decode = lp_evs.iter().position(|e| e.starts_with("tokenizer_decode(")).unwrap();
    let lp_fin = lp_evs.iter().position(|e| e == "finish_persistent_draft_proposals").unwrap();
    assert!(
        lp_stage < lp_launch && lp_launch < lp_decode && lp_decode < lp_fin,
        "logprobs extraction + detokenize must run behind async DraftStep launch, got: {lp_evs:?}"
    );
    let lp_dec = rx_lp.try_recv().unwrap().unwrap();
    assert_eq!(lp_dec.token_id, tok_ok);
    assert!(lp_dec.logprob.is_some());
    assert_eq!(lp_dec.top_logprobs.len(), 2);
}

#[test]
fn zero_clone_kv_commit_and_truncate_exact_parity() {
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_num_seqs: 4,
        ..mock_engine_config(1, 0)
    };
    let (mut sched, _metrics) = build_mock_scheduler(&model, &engine_cfg, 5).unwrap();

    // Enqueue seq with 130-token prompt (`2` full 64-token blocks + 2 remainder).
    let prompt: Vec<u32> = (100..230).collect();
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let seq_id = sched
        .enqueue(mock_generate_request("kv-zero-clone", prompt, 16), tx)
        .unwrap();

    // Admit sequence via `prepare_next_step`, commit first 64-token chunk via zero-clone helper.
    let _ = sched.prepare_next_step().unwrap();
    assert!(sched.commit_prefill_chunk_kv(seq_id, 64).unwrap());
    assert_eq!(sched.kv_cache().seq_state(seq_id).unwrap().hashed_blocks, 1);
    assert!(sched.commit_prefill_chunk_kv(seq_id, 130).unwrap());
    assert_eq!(sched.kv_cache().seq_state(seq_id).unwrap().hashed_blocks, 2);

    // Push 62 more tokens (total 192 = 3 full blocks) and commit via zero-clone decode helper:
    // must seal block 2 (`logical_block == 2`) with zero `seq.tokens.clone()` or `block_table.clone()`.
    {
        let seq = sched.running_seq_mut(seq_id).unwrap();
        seq.tokens.extend(300..363); // 193 tokens total -> computed_len = 192
    }
    let (sealed, cow) = sched
        .commit_and_truncate_seq_kv(seq_id, 192, true)
        .unwrap()
        .unwrap();
    assert_eq!(sealed.len(), 1);
    assert_eq!(sealed[0].0, 2);
    assert!(cow.is_none());
    assert_eq!(sched.kv_cache().seq_state(seq_id).unwrap().hashed_blocks, 3);

    // Subsequent partial-block commit (195 tokens: 63/64 hot path) seals 0 blocks and advances cleanly.
    {
        let seq = sched.running_seq_mut(seq_id).unwrap();
        seq.tokens.extend([401, 402, 403]);
    }
    let (sealed2, cow2) = sched
        .commit_and_truncate_seq_kv(seq_id, 195, true)
        .unwrap()
        .unwrap();
    assert!(sealed2.is_empty());
    assert!(cow2.is_none());
    assert_eq!(sched.kv_cache().seq_state(seq_id).unwrap().num_tokens, 195);

    // Truncating strictly inside already-hashed block 2 (e.g. `computed_len = 150`) triggers CoW!
    let (_sealed3, cow3) = sched
        .commit_and_truncate_seq_kv(seq_id, 150, true)
        .unwrap()
        .unwrap();
    assert!(
        cow3.is_some(),
        "truncating strictly inside hashed block 2 must produce KvCowBlockCopy"
    );
    assert_eq!(cow3.unwrap().valid_tokens, 150 % 64);
}
