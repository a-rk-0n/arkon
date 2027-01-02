use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const ALL_ZERO_FLOAT_C11_MODULES: &[(&str, &str, bool)] = &[
    ("hal_q14_18", "src/hal_q14_18.c", false),
    ("hal_openset_panel_q14_18", "src/hal_openset_panel_q14_18.c", false),
    ("hal_unhobblex_dag_q14_18", "src/hal_unhobblex_dag_q14_18.c", false),
    ("hal_hnet_dc_q14_18", "src/hal_hnet_dc_q14_18.c", false),
    ("hal_ternary_wval_sparse_q14_18", "src/hal_ternary_wval_sparse_q14_18.c", false),
    ("hal_int34_sym_bitplane_q14_18", "src/hal_int34_sym_bitplane_q14_18.c", false),
    ("hal_jacobi_unit_v12", "src/hal_jacobi_unit_v12.c", false),
    ("hal_diloco_moe_merge_q18", "src/hal_diloco_moe_merge_q18.c", false),
    ("hal_net2arkon_growth_q18", "src/hal_net2arkon_growth_q18.c", false),
    ("arkond_int34_ar", "src/arkond_int34_ar.c", true),
    ("arkond_mosaic_q18", "src/arkond_mosaic_q18.c", true),
];

fn tool_works(bin: &str, flag: &str) -> bool {
    Command::new(bin)
        .arg(flag)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn find_vcvarsall() -> Option<PathBuf> {
    let candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn build_with_msvc(out_dir: &Path, target_arch: &str) {
    let msvc_arch = if target_arch == "aarch64" {
        "arm64"
    } else if target_arch == "x86_64" {
        "x64"
    } else {
        "arm64"
    };

    let cl_in_path = Command::new("cl.exe").output().is_ok();
    let vcvars = if cl_in_path { None } else { find_vcvarsall() };
    if !cl_in_path && vcvars.is_none() {
        panic!("MSVC target selected, but neither `cl.exe` in PATH nor `vcvarsall.bat` was found.");
    }

    let want_x86_v3 = env::var("ARKON_X86_V3").ok().as_deref() == Some("1");
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let crt_static = target_features.split(',').any(|f| f.trim() == "crt-static");
    let crt_flag = if crt_static { "/MT" } else { "/MD" };
    let mut obj_paths: Vec<PathBuf> = Vec::new();
    let mut bat_lines: Vec<String> = vec!["@echo off".to_string()];
    if let Some(ref vc) = vcvars {
        bat_lines.push(format!("call \"{}\" {} >nul", vc.display(), msvc_arch));
        bat_lines.push("if errorlevel 1 exit /b 1".to_string());
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string()));
    for (stem, rel_src, need_lib_def) in ALL_ZERO_FLOAT_C11_MODULES {
        let src_p = manifest_dir.join(rel_src);
        if !src_p.is_file() {
            continue;
        }
        let obj_p = out_dir.join(format!("{}.obj", stem));
        let mut extra = String::new();
        if *need_lib_def {
            extra.push_str(" /DARKOND_LIB_BUILD=1");
        }
        if target_arch == "x86_64" && want_x86_v3 {
            extra.push_str(" /arch:AVX2");
        }
        bat_lines.push(format!(
            "cl.exe /nologo /c /std:c11 /O2 /Oi /Gy /fp:precise /W3 {} {} \"{}\" /Fo\"{}\"",
            crt_flag,
            extra,
            src_p.display(),
            obj_p.display()
        ));
        bat_lines.push("if errorlevel 1 exit /b 1".to_string());
        obj_paths.push(obj_p);
    }

    let lib_path = out_dir.join("arkon_hal_q14_18.lib");
    if lib_path.exists() {
        let _ = fs::remove_file(&lib_path);
    }
    let objs_quoted: Vec<String> = obj_paths.iter().map(|p| format!("\"{}\"", p.display())).collect();
    bat_lines.push(format!(
        "lib.exe /nologo /OUT:\"{}\" {}",
        lib_path.display(),
        objs_quoted.join(" ")
    ));
    bat_lines.push("if errorlevel 1 exit /b 1".to_string());

    let bat_path = out_dir.join("build_arkon_hal_msvc.cmd");
    fs::write(&bat_path, bat_lines.join("\r\n") + "\r\n").expect("Failed to write MSVC build batch script");

    let out = Command::new("cmd.exe")
        .arg("/d")
        .arg("/c")
        .arg(&bat_path)
        .output()
        .expect("Failed to spawn cmd.exe for MSVC C11 build");
    if !out.status.success() {
        panic!(
            "MSVC C11 build failed ({}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=arkon_hal_q14_18");
    println!("cargo:rustc-link-lib=psapi");
    println!("cargo:rustc-link-lib=ws2_32");
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
}

fn pick_gnu_compiler(target_arch: &str, host_arch: &str) -> String {
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if let Ok(triple) = env::var("TARGET") {
        let var_name = format!("CC_{}", triple.replace('-', "_"));
        if let Ok(cc_t) = env::var(&var_name) {
            let t = cc_t.trim();
            if !t.is_empty() && tool_works(t, "--version") {
                return t.to_string();
            }
        }
    }
    if target_arch == "aarch64" && host_arch != "aarch64" {
        if target_env == "musl" {
            for cand in ["aarch64-linux-musl-gcc", "aarch64-buildroot-linux-musl-gcc"] {
                if tool_works(cand, "--version") {
                    return cand.to_string();
                }
            }
        }
        if let Ok(cc_t) = env::var("CC_aarch64_unknown_linux_gnu") {
            let t = cc_t.trim();
            if !t.is_empty() && tool_works(t, "--version") {
                return t.to_string();
            }
        }
        if tool_works("aarch64-linux-gnu-gcc", "--version") {
            return "aarch64-linux-gnu-gcc".to_string();
        }
    }
    if target_arch == "riscv64" && host_arch != "riscv64" {
        if target_env == "musl" {
            for var_name in ["CC_riscv64gc_unknown_linux_musl", "CC_riscv64_unknown_linux_musl"] {
                if let Ok(cc_t) = env::var(var_name) {
                    let t = cc_t.trim();
                    if !t.is_empty() && tool_works(t, "--version") {
                        return t.to_string();
                    }
                }
            }
            for cand in ["riscv64-linux-musl-gcc", "riscv64-buildroot-linux-musl-gcc"] {
                if tool_works(cand, "--version") {
                    return cand.to_string();
                }
            }
        }
        for var_name in ["CC_riscv64gc_unknown_linux_gnu", "CC_riscv64_unknown_linux_gnu"] {
            if let Ok(cc_t) = env::var(var_name) {
                let t = cc_t.trim();
                if !t.is_empty() && tool_works(t, "--version") {
                    return t.to_string();
                }
            }
        }
        if tool_works("riscv64-linux-gnu-gcc", "--version") {
            return "riscv64-linux-gnu-gcc".to_string();
        }
    }
    if let Ok(cc) = env::var("CC") {
        let trimmed = cc.trim();
        if !trimmed.is_empty() && tool_works(trimmed, "--version") {
            return trimmed.to_string();
        }
    }
    for cand in ["gcc", "clang", "cc"] {
        if tool_works(cand, "--version") {
            return cand.to_string();
        }
    }
    panic!("No C11 compiler (gcc / clang / cc) found in PATH");
}

fn pick_gnu_archiver(target_arch: &str, host_arch: &str) -> String {
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if let Ok(triple) = env::var("TARGET") {
        let var_name = format!("AR_{}", triple.replace('-', "_"));
        if let Ok(ar_t) = env::var(&var_name) {
            let t = ar_t.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    if target_arch == "aarch64" && host_arch != "aarch64" {
        if target_env == "musl" {
            for cand in ["aarch64-linux-musl-ar", "aarch64-buildroot-linux-musl-ar"] {
                if tool_works(cand, "--version") {
                    return cand.to_string();
                }
            }
        }
        if let Ok(ar_t) = env::var("AR_aarch64_unknown_linux_gnu") {
            let t = ar_t.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
        if tool_works("aarch64-linux-gnu-ar", "--version") {
            return "aarch64-linux-gnu-ar".to_string();
        }
    }
    if target_arch == "riscv64" && host_arch != "riscv64" {
        if target_env == "musl" {
            for var_name in ["AR_riscv64gc_unknown_linux_musl", "AR_riscv64_unknown_linux_musl"] {
                if let Ok(ar_t) = env::var(var_name) {
                    let t = ar_t.trim();
                    if !t.is_empty() {
                        return t.to_string();
                    }
                }
            }
            for cand in ["riscv64-linux-musl-ar", "riscv64-buildroot-linux-musl-ar"] {
                if tool_works(cand, "--version") {
                    return cand.to_string();
                }
            }
        }
        for var_name in ["AR_riscv64gc_unknown_linux_gnu", "AR_riscv64_unknown_linux_gnu"] {
            if let Ok(ar_t) = env::var(var_name) {
                let t = ar_t.trim();
                if !t.is_empty() {
                    return t.to_string();
                }
            }
        }
        if tool_works("riscv64-linux-gnu-ar", "--version") {
            return "riscv64-linux-gnu-ar".to_string();
        }
    }
    if let Ok(ar) = env::var("AR") {
        let trimmed = ar.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    for cand in ["ar", "llvm-ar", "x86_64-linux-gnu-ar"] {
        if tool_works(cand, "--version") || Command::new(cand).arg("-V").output().is_ok() {
            return cand.to_string();
        }
    }
    "ar".to_string()
}

fn build_with_gnu(out_dir: &Path, target_arch: &str, target_os: &str, host_arch: &str) {
    let cc = pick_gnu_compiler(target_arch, host_arch);
    let ar = pick_gnu_archiver(target_arch, host_arch);
    let want_x86_v3 = env::var("ARKON_X86_V3").ok().as_deref() == Some("1");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string()));

    let mut flag_sets: Vec<Vec<&str>> = Vec::new();
    if target_arch == "x86_64" && want_x86_v3 {
        flag_sets.push(vec![
            "-O3",
            "-std=c11",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-march=x86-64-v3",
            "-Wall",
            "-Wextra",
        ]);
        flag_sets.push(vec![
            "-O3",
            "-std=c11",
            "-fno-fast-math",
            "-march=x86-64-v3",
            "-Wall",
            "-Wextra",
        ]);
    } else if target_arch == "riscv64" {
        // Universal RV64GC baseline (`TH1520 C910` / `U74` / `SpacemiT K1 X60`) with `-mstrict-align`
        // preventing M-mode SBI misaligned-load traps; ratified RVV 1.0 kernels use scoped `.option arch, +v`
        // behind runtime `riscv_hwprobe` (`RISCV_HWPROBE_IMA_V`) dispatch so `TH1520` (draft RVV 0.7.1) is 100% SIGILL-free.
        flag_sets.push(vec![
            "-O3",
            "-std=c11",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-march=rv64gc",
            "-mabi=lp64d",
            "-mstrict-align",
            "-Wall",
            "-Wextra",
        ]);
        flag_sets.push(vec![
            "-O3",
            "-std=c11",
            "-fno-fast-math",
            "-march=rv64gc",
            "-mabi=lp64d",
            "-Wall",
            "-Wextra",
        ]);
        flag_sets.push(vec!["-O3", "-std=c11", "-fno-fast-math", "-Wall", "-Wextra"]);
    } else {
        flag_sets.push(vec![
            "-O3",
            "-std=c11",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
        ]);
        flag_sets.push(vec!["-O3", "-std=c11", "-fno-fast-math", "-Wall", "-Wextra"]);
    }

    let mut obj_paths: Vec<PathBuf> = Vec::with_capacity(ALL_ZERO_FLOAT_C11_MODULES.len());
    for (stem, rel_src, need_lib_def) in ALL_ZERO_FLOAT_C11_MODULES {
        let src_c = manifest_dir.join(rel_src);
        if !src_c.is_file() {
            continue;
        }
        let obj_path = out_dir.join(format!("{}.o", stem));
        let mut compiled = false;
        let mut last_err = String::new();
        for flags in &flag_sets {
            let mut cmd = Command::new(&cc);
            for f in flags {
                cmd.arg(f);
            }
            if *need_lib_def {
                cmd.arg("-DARKOND_LIB_BUILD=1");
            }
            if target_os != "windows" {
                cmd.arg("-fPIC").arg("-pthread");
            }
            cmd.arg("-c").arg(&src_c).arg("-o").arg(&obj_path);
            match cmd.output() {
                Ok(out) if out.status.success() => {
                    compiled = true;
                    break;
                }
                Ok(out) => {
                    last_err = format!(
                        "status={} stderr={}",
                        out.status,
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
                Err(e) => {
                    last_err = format!("spawn error: {}", e);
                }
            }
        }
        if !compiled {
            panic!("Failed to compile {} with {}: {}", src_c.display(), cc, last_err);
        }
        obj_paths.push(obj_path);
    }

    let lib_path = out_dir.join("libarkon_hal_q14_18.a");
    if lib_path.exists() {
        let _ = fs::remove_file(&lib_path);
    }
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("crs").arg(&lib_path);
    for op in &obj_paths {
        ar_cmd.arg(op);
    }
    let ar_out = ar_cmd.output().expect("Failed to invoke archiver `ar`");
    if !ar_out.status.success() {
        panic!(
            "Failed to archive libarkon_hal_q14_18.a: {}",
            String::from_utf8_lossy(&ar_out.stderr)
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=arkon_hal_q14_18");
    if target_os != "windows" {
        println!("cargo:rustc-link-lib=pthread");
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=ARKON_X86_V3");
    for (_, rel_src, _) in ALL_ZERO_FLOAT_C11_MODULES {
        println!("cargo:rerun-if-changed={}", rel_src);
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let host_triple = env::var("HOST").unwrap_or_default();
    let host_arch = host_triple.split('-').next().unwrap_or("");

    if target_os == "windows" && target_env == "msvc" {
        build_with_msvc(&out_dir, &target_arch);
    } else {
        build_with_gnu(&out_dir, &target_arch, &target_os, host_arch);
    }
}
