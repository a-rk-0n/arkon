use std::env;
use std::path::PathBuf;
use std::process::Command;

fn tool_works(bin: &str, flag: &str) -> bool {
    Command::new(bin)
        .arg(flag)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn pick_compiler() -> String {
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
    panic!("No C11 compiler (gcc / clang / cc) found in PATH for building hal_q14_18.c");
}

fn pick_archiver() -> String {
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

fn pick_compiler_for_target(target_arch: &str, host_arch: &str) -> String {
    if target_arch == "aarch64" && host_arch != "aarch64" {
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
    pick_compiler()
}

fn pick_archiver_for_target(target_arch: &str, host_arch: &str) -> String {
    if target_arch == "aarch64" && host_arch != "aarch64" {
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
    pick_archiver()
}

fn main() {
    println!("cargo:rerun-if-changed=src/hal_q14_18.c");
    println!("cargo:rerun-if-changed=src/hal_openset_panel_q14_18.c");
    println!("cargo:rerun-if-changed=src/hal_unhobblex_dag_q14_18.c");
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let host_triple = env::var("HOST").unwrap_or_default();
    let host_arch = host_triple.split('-').next().unwrap_or("");

    let cc = pick_compiler_for_target(&target_arch, host_arch);
    let ar = pick_archiver_for_target(&target_arch, host_arch);
    let mut c_sources = vec![("hal_q14_18.o", PathBuf::from("src").join("hal_q14_18.c"))];
    let panel_c = PathBuf::from("src").join("hal_openset_panel_q14_18.c");
    if panel_c.is_file() {
        c_sources.push(("hal_openset_panel_q14_18.o", panel_c));
    }
    let uhx_c = PathBuf::from("src").join("hal_unhobblex_dag_q14_18.c");
    if uhx_c.is_file() {
        c_sources.push(("hal_unhobblex_dag_q14_18.o", uhx_c));
    }
    let lib_path = out_dir.join("libarkon_hal_q14_18.a");

    let mut flag_sets: Vec<Vec<&str>> = Vec::new();
    let want_x86_v3 = env::var("ARKON_X86_V3").ok().as_deref() == Some("1");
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
    }
    flag_sets.push(vec![
        "-O3",
        "-std=c11",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
    ]);
    flag_sets.push(vec!["-O3", "-std=c11", "-fno-fast-math", "-Wall", "-Wextra"]);

    let mut obj_paths: Vec<PathBuf> = Vec::with_capacity(c_sources.len());
    for (obj_name, src_c) in &c_sources {
        let obj_path = out_dir.join(obj_name);
        let mut compiled = false;
        let mut last_err = String::new();
        for flags in &flag_sets {
            let mut cmd = Command::new(&cc);
            for f in flags {
                cmd.arg(f);
            }
            if target_os != "windows" {
                cmd.arg("-fPIC").arg("-pthread");
            }
            cmd.arg("-c")
                .arg(src_c)
                .arg("-o")
                .arg(&obj_path);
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

    if lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
    }
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("crs").arg(&lib_path);
    for op in &obj_paths {
        ar_cmd.arg(op);
    }
    let ar_out = ar_cmd
        .output()
        .expect("Failed to invoke archiver `ar`");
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
