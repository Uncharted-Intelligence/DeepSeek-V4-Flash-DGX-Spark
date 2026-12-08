// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::error::{EngineError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const HAD_BLOCK: usize = 128;
pub const TILE_EDGE: usize = 16;
pub const ALIGN_WORDS: usize = 128;
pub const WORD_BYTES: usize = 2;
pub const FP16_BYTES: usize = 2;

// EXL3 `mcg` and `mul1` codebook constants match ExLlamaV3 (Copyright (c) 2025 Turboderp, MIT;
// see `../../../third_party/LICENSES/exllamav3-MIT.txt`).
pub const CODEBOOK_MCG: u32 = 0xCBAC_1FED;
pub const CODEBOOK_MUL1: u32 = 0x83DC_D12D;

/// EXL3 trellis quantization codebook variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Codebook {
    Mul1,
    Mcg,
}

impl Codebook {
    pub const fn marker(self) -> u32 {
        match self {
            Self::Mul1 => CODEBOOK_MUL1,
            Self::Mcg => CODEBOOK_MCG,
        }
    }

    pub const fn kernel_id(self) -> i32 {
        match self {
            Self::Mcg => 1,
            Self::Mul1 => 2,
        }
    }
}

/// EXL3 bitrate stored as twice the bit width so half-integer rates (`1.5`, `2.5`, `3.5`)
/// stay exact without floating-point equality issues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BitRate(u8);

impl BitRate {
    pub fn from_half_steps(twice_k: u8) -> Result<Self> {
        match twice_k {
            2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16 => Ok(Self(twice_k)),
            _ => Err(EngineError::Plan(format!(
                "unsupported EXL3 bitrate {} (allowed: 1..=8 integer, 1.5, 2.5, 3.5)",
                f32::from(twice_k) / 2.0
            ))),
        }
    }

    pub fn from_f64(k: f64) -> Result<Self> {
        let twice = (k * 2.0).round();
        if (k * 2.0 - twice).abs() > 1e-6 || twice < 2.0 || twice > 16.0 {
            return Err(EngineError::Plan(format!("unsupported EXL3 bitrate {k}")));
        }
        Self::from_half_steps(twice as u8)
    }

    pub fn from_code_char(c: char) -> Result<Self> {
        match c {
            '1'..='8' => Self::from_half_steps((c as u8 - b'0') * 2),
            'a' => Self::from_half_steps(3),
            'b' => Self::from_half_steps(5),
            'c' => Self::from_half_steps(7),
            _ => Err(EngineError::Plan(format!("bad EXL3 K code {c:?}"))),
        }
    }

    pub const fn is_integer(self) -> bool {
        self.0 % 2 == 0
    }

    pub const fn words_per_tile(self) -> usize {
        8 * (self.0 as usize)
    }

    pub fn as_f64(self) -> f64 {
        f64::from(self.0) / 2.0
    }

    pub const fn integer_k(self) -> Option<u8> {
        if self.is_integer() {
            Some(self.0 / 2)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExpertBits {
    pub k_gu: BitRate,
    pub k_d: BitRate,
}

impl ExpertBits {
    pub fn avg_bpw(self) -> f64 {
        (2.0 * self.k_gu.as_f64() + self.k_d.as_f64()) / 3.0
    }
}

/// Contiguous physical slot range `[lo, hi)` sharing `(k_gu, k_d)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KGroup {
    pub k_gu: BitRate,
    pub k_d: BitRate,
    pub lo: usize,
    pub hi: usize,
    pub experts: Vec<usize>,
}

impl KGroup {
    pub const fn len(&self) -> usize {
        self.hi - self.lo
    }

    pub const fn is_empty(&self) -> bool {
        self.hi == self.lo
    }
}

/// K-sorted permutation and K-group layout for one MoE layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerPlan {
    pub layer: usize,
    pub bits: Vec<ExpertBits>,
    pub groups: Vec<KGroup>,
    /// Logical expert id -> physical slot index.
    pub perm: Vec<usize>,
    /// Physical slot index -> logical expert id.
    pub inv_perm: Vec<usize>,
}

impl LayerPlan {
    pub fn build(layer: usize, bits: Vec<ExpertBits>) -> Self {
        let mut order: Vec<usize> = (0..bits.len()).collect();
        order.sort_by_key(|&e| (bits[e].k_gu, bits[e].k_d, e));

        let mut perm = vec![0usize; bits.len()];
        for (p, &e) in order.iter().enumerate() {
            perm[e] = p;
        }

        let mut groups = Vec::new();
        let mut start = 0usize;
        for p in 1..=order.len() {
            let boundary = p == order.len()
                || (bits[order[p]].k_gu, bits[order[p]].k_d)
                    != (bits[order[start]].k_gu, bits[order[start]].k_d);
            if boundary && !order.is_empty() {
                let b = bits[order[start]];
                groups.push(KGroup {
                    k_gu: b.k_gu,
                    k_d: b.k_d,
                    lo: start,
                    hi: p,
                    experts: order[start..p].to_vec(),
                });
                start = p;
            }
        }

        Self {
            layer,
            bits,
            groups,
            perm,
            inv_perm: order,
        }
    }

    pub fn num_experts(&self) -> usize {
        self.bits.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoEProj {
    Gate,
    Up,
    Down,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSlices {
    pub trellis_dim: usize,
    pub trellis_range: (usize, usize),
    pub suh_range: Option<(usize, usize)>,
    pub svh_range: Option<(usize, usize)>,
}

pub fn trellis_words(rows: usize, cols: usize, k: BitRate) -> Result<usize> {
    if rows % TILE_EDGE != 0 || cols % TILE_EDGE != 0 {
        return Err(EngineError::Plan(format!(
            "matrix {rows}x{cols} is not a multiple of tile edge {TILE_EDGE}"
        )));
    }
    Ok((rows / TILE_EDGE) * (cols / TILE_EDGE) * k.words_per_tile())
}

pub fn trellis_shape(rows: usize, cols: usize, k: BitRate) -> Result<[usize; 3]> {
    if rows % TILE_EDGE != 0 || cols % TILE_EDGE != 0 {
        return Err(EngineError::Plan(format!(
            "matrix {rows}x{cols} is not a multiple of tile edge {TILE_EDGE}"
        )));
    }
    Ok([rows / TILE_EDGE, cols / TILE_EDGE, k.words_per_tile()])
}

pub fn tp_shard(inter: usize, tp_size: usize, tp_rank: usize) -> Result<(usize, usize)> {
    if tp_size == 0 || tp_rank >= tp_size {
        return Err(EngineError::Topology {
            tp_size,
            tp_rank,
            reason: "invalid rank or zero world size".to_owned(),
        });
    }
    if inter % tp_size != 0 {
        return Err(EngineError::Topology {
            tp_size,
            tp_rank,
            reason: format!("intermediate {inter} not divisible by tp_size {tp_size}"),
        });
    }
    let loc = inter / tp_size;
    if loc % HAD_BLOCK != 0 {
        return Err(EngineError::Topology {
            tp_size,
            tp_rank,
            reason: format!(
                "local intermediate {loc} is not a multiple of {HAD_BLOCK}-wide Hadamard block"
            ),
        });
    }
    Ok((tp_rank * loc, (tp_rank + 1) * loc))
}

pub fn shard_slices(
    proj: MoEProj,
    inter: usize,
    tp_size: usize,
    tp_rank: usize,
) -> Result<ShardSlices> {
    let (i0, i1) = tp_shard(inter, tp_size, tp_rank)?;
    let t = (i0 / TILE_EDGE, i1 / TILE_EDGE);
    match proj {
        MoEProj::Gate | MoEProj::Up => Ok(ShardSlices {
            trellis_dim: 1,
            trellis_range: t,
            suh_range: None,
            svh_range: Some((i0, i1)),
        }),
        MoEProj::Down => Ok(ShardSlices {
            trellis_dim: 0,
            trellis_range: t,
            suh_range: Some((i0, i1)),
            svh_range: None,
        }),
    }
}

const fn align_words(n: usize) -> usize {
    (n + ALIGN_WORDS - 1) / ALIGN_WORDS * ALIGN_WORDS
}

/// Flat per-layer, per-rank trellis bank offsets (`int16` word units), indexed by physical slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankLayout {
    pub hidden: usize,
    pub inter_local: usize,
    pub words_w1: Vec<usize>,
    pub off_w1: Vec<usize>,
    pub off_w3: Vec<usize>,
    pub total13_words: usize,
    pub words_w2: Vec<usize>,
    pub off_w2: Vec<usize>,
    pub total2_words: usize,
}

impl BankLayout {
    pub fn build(lp: &LayerPlan, hidden: usize, inter_local: usize) -> Result<Self> {
        let n = lp.num_experts();
        let mut words_w1 = Vec::with_capacity(n);
        let mut off_w1 = Vec::with_capacity(n);
        let mut off_w3 = Vec::with_capacity(n);
        let mut words_w2 = Vec::with_capacity(n);
        let mut off_w2 = Vec::with_capacity(n);
        let mut c13 = 0usize;
        let mut c2 = 0usize;

        for p in 0..n {
            let b = lp.bits[lp.inv_perm[p]];
            let w1 = trellis_words(hidden, inter_local, b.k_gu)?;
            words_w1.push(w1);
            off_w1.push(c13);
            c13 = align_words(c13 + w1);
            off_w3.push(c13);
            c13 = align_words(c13 + w1);

            let w2 = trellis_words(inter_local, hidden, b.k_d)?;
            words_w2.push(w2);
            off_w2.push(c2);
            c2 = align_words(c2 + w2);
        }

        Ok(Self {
            hidden,
            inter_local,
            words_w1,
            off_w1,
            off_w3,
            total13_words: c13,
            words_w2,
            off_w2,
            total2_words: c2,
        })
    }

    pub const fn trellis_bytes(&self) -> usize {
        (self.total13_words + self.total2_words) * WORD_BYTES
    }

    pub const fn sign_bytes(&self, num_experts: usize) -> usize {
        num_experts * FP16_BYTES * (3 * self.hidden + 3 * self.inter_local)
    }
}

/// EXL3 MoE quantization plan for backbone + DSpark drafter layers (synthesized from `quantize_config.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3MoePlan {
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub codebook: Codebook,
    pub base_model: Option<String>,
    pub layers: BTreeMap<usize, LayerPlan>,
    pub drafter_num_experts: usize,
    pub drafter_layers: BTreeMap<usize, LayerPlan>,
}

impl Exl3MoePlan {
    pub fn layer(&self, layer: usize) -> Option<&LayerPlan> {
        self.layers
            .get(&layer)
            .or_else(|| self.drafter_layers.get(&layer))
    }

    pub fn bank_layout(&self, layer: usize, tp_size: usize) -> Result<BankLayout> {
        let lp = self.layer(layer).ok_or_else(|| {
            EngineError::Plan(format!("layer {layer} missing from EXL3 MoE plan"))
        })?;
        let (i0, i1) = tp_shard(self.moe_intermediate_size, tp_size, 0)?;
        BankLayout::build(lp, self.hidden_size, i1 - i0)
    }

    pub fn backbone_bytes_per_rank(&self, tp_size: usize) -> Result<usize> {
        let mut total = 0usize;
        for (&layer, lp) in &self.layers {
            let bl = self.bank_layout(layer, tp_size)?;
            total += bl.trellis_bytes() + bl.sign_bytes(lp.num_experts());
        }
        Ok(total)
    }
}
