// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run_checked(cmd: &mut Command, label: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("{label}: failed to spawn {:?}: {e}", cmd.get_program()));
    if !status.success() {
        panic!("{label}: command failed with status {status}");
    }
}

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

fn find_host_cc() -> String {
    if let Ok(cc) = env::var("CC") {
        if !cc.is_empty() && Path::new(&cc).exists() {
            return cc;
        }
    }
    if Path::new("/usr/bin/gcc").exists() {
        return "/usr/bin/gcc".to_owned();
    }
    "gcc".to_owned()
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
    let cu_sources = [
        "roce_collectives",
        "roce_mhc",
        "roce_argmax",
        "comm_cuda_rt",
        "markov_walk",
    ];
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/roce_proxy.c");
    println!("cargo:rerun-if-changed=csrc/roce_device.cuh");
    println!("cargo:rerun-if-changed=csrc/roce_ptx.cuh");
    for name in &cu_sources {
        println!("cargo:rerun-if-changed=csrc/{name}.cu");
    }
    println!("cargo:rerun-if-env-changed=DSV4_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=CXX");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        panic!("dsv4-comm must be compiled on Linux with CUDA + libibverbs (DGX Spark), never on {target_os}");
    }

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

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let proxy_obj = out_dir.join("roce_proxy.o");
    let cu_objs: Vec<(&str, PathBuf)> = cu_sources
        .iter()
        .map(|&name| (name, out_dir.join(format!("{name}.o"))))
        .collect();
    let archive = out_dir.join("libdsv4_comm_native.a");

    let host_cc = find_host_cc();
    let host_cxx = find_host_cxx();

    std::thread::scope(|scope| {
        let h_proxy = scope.spawn(|| {
            run_checked(
                Command::new(&host_cc).args([
                    "-O3",
                    "-std=gnu11",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-c",
                    "csrc/roce_proxy.c",
                    "-o",
                    proxy_obj.to_str().unwrap(),
                ]),
                "compile roce_proxy.c",
            );
        });
        let cu_handles: Vec<_> = cu_objs
            .iter()
            .map(|(name, obj)| {
                let src = format!("csrc/{name}.cu");
                let nvcc = &nvcc;
                let gencode = &gencode;
                let host_cxx = &host_cxx;
                scope.spawn(move || {
                    run_checked(
                        Command::new(nvcc).args([
                            "-O3",
                            "-std=c++17",
                            "-gencode",
                            gencode,
                            "--expt-relaxed-constexpr",
                            "-ccbin",
                            host_cxx,
                            "-Icsrc",
                            "-Xcompiler",
                            "-fPIC",
                            "-c",
                            &src,
                            "-o",
                            obj.to_str().unwrap(),
                        ]),
                        &format!("compile {src}"),
                    );
                })
            })
            .collect();
        h_proxy.join().expect("roce_proxy compile thread panicked");
        for h in cu_handles {
            h.join().expect("CUDA compile thread panicked");
        }
    });

    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&archive).arg(&proxy_obj);
    for (_, obj) in &cu_objs {
        ar_cmd.arg(obj);
    }
    run_checked(&mut ar_cmd, "archive libdsv4_comm_native.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dsv4_comm_native");

    for sub in [
        "lib64",
        "lib",
        "targets/sbsa-linux/lib",
        "targets/x86_64-linux/lib",
    ] {
        let dir = cuda_home.join(sub);
        if dir.exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            let stubs = dir.join("stubs");
            if stubs.exists() {
                println!("cargo:rustc-link-search=native={}", stubs.display());
            }
        }
    }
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
    println!("cargo:rustc-link-lib=dylib=ibverbs");
    println!("cargo:rustc-link-lib=dylib=pthread");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
