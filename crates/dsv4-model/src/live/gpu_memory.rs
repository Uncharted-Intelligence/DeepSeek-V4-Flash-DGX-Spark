// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::weights::{
    Fp8Block128BatchedView, Fp8Block128View, LinearWeight, WfmtE2m3BatchedView, WfmtE2m3View,
};
use dsv4_core::{DevicePtr, Result};
use dsv4_cuda::DeviceBuffer;
use dsv4_exl3::MoeBankView;
use dsv4_loader::{Fp8Block128Weight, RoutedMoeBank, WfmtE2m3Weight};

/// RAII owner of every GPU `DeviceBuffer` backing `ModelWeights`, `ScratchArena`, SWA ring
/// caches, compressed KV / indexer K pools, and compressor state rings.
pub(super) struct OwnedGpuMemory {
    device_buffers: Vec<DeviceBuffer>,
}

impl OwnedGpuMemory {
    pub fn new() -> Self {
        Self {
            device_buffers: Vec::new(),
        }
    }

    pub fn push_dev(&mut self, buf: DeviceBuffer) -> DevicePtr {
        let ptr = buf.as_ptr();
        self.device_buffers.push(buf);
        ptr
    }

    pub fn upload_bytes(&mut self, data: &[u8]) -> Result<DevicePtr> {
        let buf = DeviceBuffer::from_bytes(data)?;
        Ok(self.push_dev(buf))
    }

    pub fn upload_slice<T: Copy>(&mut self, data: &[T]) -> Result<DevicePtr> {
        let buf = DeviceBuffer::from_slice(data)?;
        Ok(self.push_dev(buf))
    }

    pub fn alloc_zeroed(&mut self, bytes: usize) -> Result<DevicePtr> {
        let buf = DeviceBuffer::alloc_zeroed(bytes)?;
        Ok(self.push_dev(buf))
    }

    pub fn upload_fp8_block128(&mut self, w: &Fp8Block128Weight) -> Result<Fp8Block128View> {
        let wgemm_fp8 = if w.wgemm_fp8.is_empty() {
            DevicePtr::NULL
        } else {
            self.upload_bytes(&w.wgemm_fp8)?
        };
        let raw_fp8 = self.upload_bytes(&w.weight.data)?;
        let marlin_scales_bf16 = self.upload_slice(&w.marlin_scales_bf16)?;
        let raw_e8m0 = self.upload_bytes(&w.scale.data)?;
        Ok(Fp8Block128View {
            wgemm_fp8,
            raw_fp8,
            marlin_scales_bf16,
            raw_e8m0,
            in_features: w.weight.shape[1],
            out_features: w.weight.shape[0],
        })
    }

    pub fn upload_wfmt_e2m3(&mut self, w: &WfmtE2m3Weight) -> Result<WfmtE2m3View> {
        self.upload_wfmt_with_fmt(w, 1)
    }

    pub fn upload_wfmt_with_fmt(&mut self, w: &WfmtE2m3Weight, fmt: i32) -> Result<WfmtE2m3View> {
        let wgemm_codes = self.upload_bytes(&w.wgemm_codes)?;
        let wgemm_shifts = self.upload_bytes(&w.wgemm_shifts)?;
        let marlin_scales_bf16 = self.upload_slice(&w.marlin_scales_bf16)?;
        let raw_e8m0 = self.upload_bytes(&w.scale_e8m0.data)?;
        Ok(WfmtE2m3View {
            wgemm_codes,
            wgemm_shifts,
            marlin_scales_bf16,
            raw_e8m0,
            in_features: w.in_features,
            out_features: w.out_features,
            fmt,
        })
    }

    pub fn upload_fp8_block128_batched(
        &mut self,
        w: &Fp8Block128Weight,
        groups: usize,
        n_per_group: usize,
        k: usize,
    ) -> Result<Fp8Block128BatchedView> {
        let wgemm_fp8 = if w.wgemm_fp8.is_empty() {
            DevicePtr::NULL
        } else {
            self.upload_bytes(&w.wgemm_fp8)?
        };
        let raw_fp8 = self.upload_bytes(&w.weight.data)?;
        let marlin_scales_bf16 = self.upload_slice(&w.marlin_scales_bf16)?;
        let raw_e8m0 = self.upload_bytes(&w.scale.data)?;
        Ok(Fp8Block128BatchedView {
            wgemm_fp8,
            raw_fp8,
            marlin_scales_bf16,
            raw_e8m0,
            groups,
            n_per_group,
            k,
        })
    }

    pub fn upload_wfmt_e2m3_batched_with_fmt(
        &mut self,
        w: &WfmtE2m3Weight,
        groups: usize,
        n_per_group: usize,
        k: usize,
        fmt: i32,
    ) -> Result<WfmtE2m3BatchedView> {
        Ok(WfmtE2m3BatchedView {
            fmt,
            wgemm_codes: self.upload_bytes(&w.wgemm_codes)?,
            wgemm_shifts: self.upload_bytes(&w.wgemm_shifts)?,
            marlin_scales_bf16: self.upload_slice(&w.marlin_scales_bf16)?,
            raw_e8m0: self.upload_bytes(&w.scale_e8m0.data)?,
            groups,
            n_per_group,
            k,
        })
    }

    pub fn fuse_shared_w13_fp8(
        &mut self,
        w1: &Fp8Block128Weight,
        w3: &Fp8Block128Weight,
    ) -> Result<LinearWeight> {
        let mut wgemm = Vec::with_capacity(w1.wgemm_fp8.len() + w3.wgemm_fp8.len());
        wgemm.extend_from_slice(&w1.wgemm_fp8);
        wgemm.extend_from_slice(&w3.wgemm_fp8);
        let mut raw = Vec::with_capacity(w1.weight.data.len() + w3.weight.data.len());
        raw.extend_from_slice(&w1.weight.data);
        raw.extend_from_slice(&w3.weight.data);
        let mut marlin = Vec::with_capacity(w1.marlin_scales_bf16.len() + w3.marlin_scales_bf16.len());
        marlin.extend_from_slice(&w1.marlin_scales_bf16);
        marlin.extend_from_slice(&w3.marlin_scales_bf16);
        let mut e8m0 = Vec::with_capacity(w1.scale.data.len() + w3.scale.data.len());
        e8m0.extend_from_slice(&w1.scale.data);
        e8m0.extend_from_slice(&w3.scale.data);
        let wgemm_fp8 = if wgemm.is_empty() {
            DevicePtr::NULL
        } else {
            self.upload_bytes(&wgemm)?
        };
        Ok(LinearWeight::Fp8Block128(Fp8Block128View {
            wgemm_fp8,
            raw_fp8: self.upload_bytes(&raw)?,
            marlin_scales_bf16: self.upload_slice(&marlin)?,
            raw_e8m0: self.upload_bytes(&e8m0)?,
            in_features: w1.weight.shape[1],
            out_features: w1.weight.shape[0] + w3.weight.shape[0],
        }))
    }

    fn fuse_wfmt_parts_with_fmt(
        &mut self,
        parts: &[&WfmtE2m3Weight],
        fmt: i32,
    ) -> Result<LinearWeight> {
        let codes_cap: usize = parts.iter().map(|w| w.wgemm_codes.len()).sum();
        let shifts_cap: usize = parts.iter().map(|w| w.wgemm_shifts.len()).sum();
        let marlin_cap: usize = parts.iter().map(|w| w.marlin_scales_bf16.len()).sum();
        let e8m0_cap: usize = parts.iter().map(|w| w.scale_e8m0.data.len()).sum();
        let mut codes = Vec::with_capacity(codes_cap);
        let mut shifts = Vec::with_capacity(shifts_cap);
        let mut marlin = Vec::with_capacity(marlin_cap);
        let mut e8m0 = Vec::with_capacity(e8m0_cap);
        let mut out_features = 0usize;
        for w in parts {
            codes.extend_from_slice(&w.wgemm_codes);
            shifts.extend_from_slice(&w.wgemm_shifts);
            marlin.extend_from_slice(&w.marlin_scales_bf16);
            e8m0.extend_from_slice(&w.scale_e8m0.data);
            out_features += w.out_features;
        }
        Ok(LinearWeight::WfmtE2m3(WfmtE2m3View {
            wgemm_codes: self.upload_bytes(&codes)?,
            wgemm_shifts: self.upload_bytes(&shifts)?,
            marlin_scales_bf16: self.upload_slice(&marlin)?,
            raw_e8m0: self.upload_bytes(&e8m0)?,
            in_features: parts[0].in_features,
            out_features,
            fmt,
        }))
    }

    pub fn fuse_shared_w13_wfmt_with_fmt(
        &mut self,
        w1: &WfmtE2m3Weight,
        w3: &WfmtE2m3Weight,
        fmt: i32,
    ) -> Result<LinearWeight> {
        self.fuse_wfmt_parts_with_fmt(&[w1, w3], fmt)
    }

    pub fn fuse_three_wfmt_with_fmt(
        &mut self,
        w1: &WfmtE2m3Weight,
        w2: &WfmtE2m3Weight,
        w3: &WfmtE2m3Weight,
        fmt: i32,
    ) -> Result<LinearWeight> {
        self.fuse_wfmt_parts_with_fmt(&[w1, w2, w3], fmt)
    }

    pub fn upload_moe_bank(&mut self, b: &RoutedMoeBank) -> Result<MoeBankView> {
        let w13_trellis = self.upload_slice(&b.w13_trellis)?;
        let w2_trellis = self.upload_slice(&b.w2_trellis)?;
        let off1 = self.upload_slice(&b.off_w1_bytes)?;
        let off3 = self.upload_slice(&b.off_w3_bytes)?;
        let off2 = self.upload_slice(&b.off_w2_bytes)?;
        let k_gu = self.upload_slice(&b.k_gu)?;
        let k_d = self.upload_slice(&b.k_d)?;
        let gu_suh = self.upload_slice(&b.w13_suh)?;
        let gu_svh = self.upload_slice(&b.w13_svh)?;
        let d_suh = self.upload_slice(&b.w2_suh)?;
        let d_svh = self.upload_slice(&b.w2_svh)?;
        let perm_i64: Vec<i64> = b.perm.iter().map(|&p| p as i64).collect();
        let perm = self.upload_slice(&perm_i64)?;
        Ok(MoeBankView {
            w13_trellis,
            w2_trellis,
            off1,
            off3,
            off2,
            k_gu,
            k_d,
            gu_suh,
            gu_svh,
            d_suh,
            d_svh,
            perm,
            num_experts: b.num_experts,
            hidden: b.hidden,
            inter_local: b.inter_local,
            has_shared_slot: b.has_shared_slot,
        })
    }
}

/// Physical page layout of one KV-source layer (`L2, L8, L14, L20`) for GPU CoW block copies.
#[derive(Debug, Clone, Copy)]
pub(super) struct KvSourcePoolInfo {
    pub compressed_kv_base: DevicePtr,
    pub indexer_k_base: DevicePtr,
    pub kv_page_bytes: usize,
    pub idx_page_bytes: usize,
}
