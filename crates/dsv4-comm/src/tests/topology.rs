// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::*;

#[test]
fn hca_discovery_and_proxy_cpu_selection() {
    let cpu = pick_proxy_cpu(None).expect("proxy CPU auto-selection");
    let allowed = allowed_cpus().unwrap();
    assert!(allowed.contains(&cpu));
    let Ok(hcas) = discover_hcas(&[]) else {
        eprintln!("skipping HCA discovery assertion (no active RoCE HCAs)");
        return;
    };
    assert!(!hcas.is_empty());
    let gid = select_roce_v2_gid(&hcas, None).expect("RoCEv2 GID auto-selection");
    assert!(gid < 16);
}

#[test]
fn roce_layout_geometry_checks() {
    let l = RoceLayout::compute(2, 4096).unwrap();
    assert_eq!(l.recv_off, 0);
    assert_eq!(l.flag_off, 2 * 4 * 4096);
    assert_eq!(l.flag_stride, 128);
    assert_eq!(l.slots, 4);
    assert!(RoceLayout::compute(1, 4096).is_err());
    assert!(RoceLayout::compute(2, 100).is_err());
}
