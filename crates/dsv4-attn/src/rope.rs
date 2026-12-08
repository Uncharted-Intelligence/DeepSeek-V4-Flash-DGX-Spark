// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::ModelConfig;
use std::f64::consts::PI;

pub const ROPE_HEAD_DIM: usize = 64;
pub const HALF_ROPE_DIM: usize = ROPE_HEAD_DIM / 2;

/// DeepSeek V4 Flash GPT-J / YaRN rotary embedding parameters (`is_neox_style = false`,
/// `mscale = 0`, `mscale_all_dim = 0`).
#[derive(Debug, Clone, Copy)]
pub struct RopeConfig {
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub factor: f64,
    pub orig_max_pos: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub apply_yarn: bool,
    pub apply_yarn_on_base: bool,
}

impl Default for RopeConfig {
    fn default() -> Self {
        Self {
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            factor: 16.0,
            orig_max_pos: 65_536,
            beta_fast: 32.0,
            beta_slow: 1.0,
            apply_yarn: true,
            apply_yarn_on_base: false,
        }
    }
}

impl RopeConfig {
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        let orig_max_pos = 65_536usize;
        let factor = if cfg.max_position_embeddings > orig_max_pos {
            (cfg.max_position_embeddings as f64) / (orig_max_pos as f64)
        } else {
            1.0
        };
        let apply_yarn = factor > 1.0;
        Self {
            rope_theta: cfg.rope_theta,
            compress_rope_theta: cfg.compress_rope_theta,
            factor,
            orig_max_pos,
            beta_fast: 32.0,
            beta_slow: 1.0,
            apply_yarn,
            apply_yarn_on_base: apply_yarn,
        }
    }

    /// Base RoPE frequencies (`rope_theta = 10000`, YaRN-scaled when `apply_yarn_on_base == true`
    /// on V4 Flash) used by pure SWA layers (`compress_ratio == 0`: L0, L1, and MTP drafter).
    pub fn base_inv_freqs(&self) -> [f64; HALF_ROPE_DIM] {
        compute_yarn_inv_freqs(
            ROPE_HEAD_DIM,
            self.rope_theta,
            self.apply_yarn_on_base,
            if self.apply_yarn_on_base {
                self.factor
            } else {
                1.0
            },
            if self.apply_yarn_on_base {
                self.orig_max_pos
            } else {
                0
            },
            self.beta_fast,
            self.beta_slow,
        )
    }

    /// YaRN RoPE frequencies (`compress_rope_theta = 160000`, `factor = 16`, `orig = 65536`,
    /// `mscale = 0`) used by all compressed/sparse layers (`compress_ratio > 0`: e.g. `cr == 4`
    /// and `cr == 128`).
    pub fn compress_inv_freqs(&self) -> [f64; HALF_ROPE_DIM] {
        compute_yarn_inv_freqs(
            ROPE_HEAD_DIM,
            self.compress_rope_theta,
            self.apply_yarn,
            self.factor,
            self.orig_max_pos,
            self.beta_fast,
            self.beta_slow,
        )
    }
}

fn find_correction_dim(num_rotations: f64, dim: usize, base: f64, orig_max_pos: usize) -> f64 {
    (dim as f64) * ((orig_max_pos as f64) / (num_rotations * 2.0 * PI)).ln()
        / (2.0 * base.ln())
}

/// Exact DeepSeek YaRN inverse frequencies (Peng et al., arXiv:2309.00071) matching
/// `inference/model.py::precompute_freqs_cis` at DeepSeek `7872f01b1d1fe23eabc4c98b48bffcef5a386062`
/// (Copyright (c) 2023 DeepSeek, MIT) and vLLM `deepseek_yarn` (`mscale = 0`, Apache-2.0).
pub fn compute_yarn_inv_freqs(
    dim: usize,
    base: f64,
    apply_yarn: bool,
    factor: f64,
    orig_max_pos: usize,
    beta_fast: f64,
    beta_slow: f64,
) -> [f64; HALF_ROPE_DIM] {
    assert_eq!(dim, ROPE_HEAD_DIM);
    let mut freqs = [0.0f64; HALF_ROPE_DIM];
    let (low, high) = if apply_yarn && orig_max_pos > 0 && factor > 1.0 {
        let l = find_correction_dim(beta_fast, dim, base, orig_max_pos)
            .floor()
            .max(0.0);
        let h = find_correction_dim(beta_slow, dim, base, orig_max_pos)
            .ceil()
            .min((dim - 1) as f64);
        let h = if (h - l).abs() < 1e-12 { l + 0.001 } else { h };
        (l, h)
    } else {
        (0.0, 1.0)
    };

    for (i, slot) in freqs.iter_mut().enumerate() {
        let base_freq = 1.0 / base.powf((2 * i) as f64 / (dim as f64));
        if apply_yarn && orig_max_pos > 0 && factor > 1.0 {
            let ramp = (((i as f64) - low) / (high - low)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *slot = (base_freq / factor) * (1.0 - smooth) + base_freq * smooth;
        } else {
            *slot = base_freq;
        }
    }
    freqs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v4_flash_applies_yarn_on_base_when_enabled() {
        let mut cfg = RopeConfig::default();
        assert!(!cfg.apply_yarn_on_base);
        let plain_base = cfg.base_inv_freqs();
        for (i, &got) in plain_base.iter().enumerate() {
            let want = 1.0 / 10_000.0f64.powf((2 * i) as f64 / 64.0);
            assert!((got - want).abs() < 1e-12, "plain base[{i}]={got} != {want}");
        }

        cfg.apply_yarn_on_base = true;
        let v4_base = cfg.base_inv_freqs();
        // Dims 0..=20 are above beta_fast=32 threshold -> unscaled; dims 21..32 -> YaRN-scaled.
        for i in 0..=20 {
            let want = 1.0 / 10_000.0f64.powf((2 * i) as f64 / 64.0);
            assert!((v4_base[i] - want).abs() < 1e-12, "v4 base[{i}]={0} != {want}", v4_base[i]);
        }
        assert!(v4_base[25] < plain_base[25] * 0.7, "v4 base[25] should be YaRN-interpolated");
        assert!(v4_base[31] < plain_base[31] * 0.25, "v4 base[31] should be YaRN-interpolated");
    }
}
