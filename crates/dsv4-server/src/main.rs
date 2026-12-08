// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use clap::Parser;
use dsv4_model::{boot_live_engine, Dsv4Runtime, InferenceRuntime, PmQosGuard, PmQosStatus};
use dsv4_server::{build_router_with_max_logprobs, ServeCli, ServerState};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            let _ = sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received; stopping dsv4-serve");
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(env_filter).init();

    let cli = ServeCli::parse();
    let live_opts = cli.into_live_options()?;
    let bind_addr = live_opts.engine_cfg.bind_addr.clone();
    let served_model_id = live_opts.engine_cfg.served_model_id.clone();
    let max_model_len = live_opts.engine_cfg.max_model_len;
    let tp_size = live_opts.engine_cfg.tp_size;
    let tp_rank = live_opts.engine_cfg.tp_rank;

    // Hold `/dev/cpu_dma_latency` PM QoS lock open for the entire engine lifetime on ALL TP ranks
    // (default `20 us < 42 us` GB10 LPI exit latency; graceful warn/no-op if unavailable or disabled).
    let _pm_qos_guard = PmQosGuard::from_env_or_cli(cli.pm_qos_us);
    match _pm_qos_guard.status() {
        PmQosStatus::Active { latency_us, path } => {
            tracing::info!(
                tp_rank,
                latency_us,
                path = %path.display(),
                "PM QoS CPU DMA latency lock active"
            );
        }
        PmQosStatus::Disabled => {
            tracing::info!(tp_rank, "PM QoS CPU DMA latency lock disabled");
        }
        PmQosStatus::Unavailable { reason } => {
            tracing::warn!(
                tp_rank,
                reason = %reason,
                "PM QoS CPU DMA latency lock unavailable; continuing without PM QoS"
            );
        }
    }

    let (mut engine, summary, metrics) =
        tokio::task::spawn_blocking(move || boot_live_engine(live_opts)).await??;

    if tp_rank > 0 {
        tracing::info!(
            tp_size,
            tp_rank,
            load_secs = format_args!("{:.2}", summary.load_secs),
            free_mem_gib = format_args!("{:.2}", summary.free_mem_gib),
            kv_tokens = summary.kv_token_capacity,
            "TP worker rank online; entering lockstep execution loop"
        );
        tokio::task::spawn_blocking(move || engine.run_tp_worker_loop()).await??;
        tracing::info!(tp_rank, "TP worker rank shut down cleanly");
        return Ok(());
    }

    let runtime = Arc::new(Dsv4Runtime::try_start(engine, cli.max_logprobs)?);
    let state = ServerState {
        model_id: served_model_id,
        max_model_len,
        metrics,
        runtime: Some(Arc::clone(&runtime) as Arc<dyn InferenceRuntime>),
    };

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    tracing::info!(
        bind = %bind_addr,
        tp_size,
        tp_rank,
        max_num_seqs = cli.max_num_seqs,
        max_verify_rows = cli.max_verify_rows,
        coschedule_side_stream = !cli.no_coschedule_side_stream,
        green_ctx_active = summary.green_ctx_active,
        green_ctx_sms = summary.green_ctx_sms,
        pm_qos_us = ?cli.pm_qos_us,
        max_model_len,
        prefill_chunk_size = summary.prefill_chunk_size,
        decode_yield_chunk_size = summary.decode_yield_chunk_size,
        arena_gib = format_args!("{:.3}", summary.arena_device_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
        max_logprobs = cli.max_logprobs,
        load_secs = format_args!("{:.2}", summary.load_secs),
        free_mem_gib = format_args!("{:.2}", summary.free_mem_gib),
        total_mem_gib = format_args!("{:.2}", summary.total_mem_gib),
        kv_blocks = summary.kv_num_blocks,
        kv_tokens = summary.kv_token_capacity,
        cuda_graphs = summary.enable_cuda_graphs,
        spec_decode = summary.enable_spec,
        "dsv4-serve live GPU server listening"
    );

    axum::serve(
        listener,
        build_router_with_max_logprobs(state, cli.max_logprobs),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;

    runtime.shutdown();
    Ok(())
}
