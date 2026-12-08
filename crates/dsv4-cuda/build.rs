// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_home() -> PathBuf {
    for key in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] {
        if let Ok(val) = env::var(key) {
            let p = PathBuf::from(val);
            if p.join("bin/nvcc").exists() {
                return p;
            }
        }
    }
    PathBuf::from("/usr/local/cuda")
}

fn find_host_cxx() -> String {
    if let Ok(cxx) = env::var("CXX") {
        if !cxx.is_empty() && Path::new(&cxx).exists() {
            return cxx;
        }
    }
    if Path::new("/usr/bin/g++").exists() {
        return "/usr/bin/g++".to_owned();
    }
    "g++".to_owned()
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/dsv4_cuda_shims.cu");
    println!("cargo:rerun-if-env-changed=DSV4_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CXX");

    let cuda_home = find_cuda_home();
    let nvcc = cuda_home.join("bin/nvcc");
    assert!(
        nvcc.exists(),
        "nvcc not found at {} (set CUDA_HOME or build on a Spark with CUDA installed)",
        nvcc.display()
    );

    let cuda_arch = env::var("DSV4_CUDA_ARCH").unwrap_or_else(|_| "sm_121a".to_owned());
    let compute_arch = cuda_arch
        .strip_prefix("sm_")
        .map(|s| format!("compute_{s}"))
        .unwrap_or_else(|| cuda_arch.clone());
    let gencode = format!("arch={compute_arch},code={cuda_arch}");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let obj = out_dir.join("dsv4_cuda_shims.o");
    let lib = out_dir.join("libdsv4_cuda_shims.a");
    let host_cxx = find_host_cxx();

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-std=c++17",
            "-gencode",
            &gencode,
            "-ccbin",
            &host_cxx,
            "-Xcompiler",
            "-fPIC",
            "-c",
            "csrc/dsv4_cuda_shims.cu",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("failed to execute nvcc");
    assert!(status.success(), "nvcc failed compiling dsv4_cuda_shims.cu");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to execute ar");
    assert!(ar_status.success(), "ar failed archiving libdsv4_cuda_shims.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dsv4_cuda_shims");

    for sub in ["lib64", "lib", "targets/sbsa-linux/lib", "targets/x86_64-linux/lib"] {
        let dir = cuda_home.join(sub);
        if dir.exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            let stubs = dir.join("stubs");
            if stubs.exists() {
                println!("cargo:rustc-link-search=native={}", stubs.display());
            }
        }
    }
    // Runtime driver libcuda.so lives under system lib directories on Linux.
    for sys_dir in [
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
    ] {
        if Path::new(sys_dir).exists() {
            println!("cargo:rustc-link-search=native={sys_dir}");
        }
    }

    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
