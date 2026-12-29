//! Builds the vendored ds4 (submodule `ds4/`, plus the patches of `patches/`
//! applied to a copy of it in `OUT_DIR`) the way its Makefile does:
//! `make cpu` sources and `-DDS4_NO_GPU` for the CPU build. The `metal`
//! feature builds ds4_metal.m with ARC on macOS. The `cuda`
//! feature mirrors `make cuda-spark` (CUDA_ARCH=sm_121 by default).
//!
//! Environment: `DS4_CUDA_ARCH` (default `sm_121`; `native` is accepted),
//! `CUDA_HOME` (default `/usr/local/cuda`), `DS4_SYS_NO_NATIVE=1` to drop
//! `-march=native`/`-mcpu=native` for a portable build.

use std::path::{Path, PathBuf};

mod build_patch;

const C_SOURCES: &[&str] = &[
    "ds4.c",
    "ds4_image.c",
    "ds4_distributed.c",
    "ds4_tp.c",
    "ds4_ssd.c",
    "ds4_layer_pack.c",
];
const GPU_ONLY_C: &[&str] = &["ds4_engram.c"];
const CUDA_SOURCES: &[&str] = &[
    "ds4_cuda.cu",
    "cuda/mmq/ds4_ggml_stubs.cu",
    "cuda/mmq/ds4_mmq.cu",
    "cuda/mmq/ds4_mmq_d2r.cu",
    "cuda/mmq/quantize.cu",
    "cuda/mmq/mmid.cu",
    "cuda/mmq/mmvq.cu",
    "cuda/mmq/ds4_repack.cu",
];
/// Functions and types that ds4's CUDA sources define and llama.cpp's CUDA backend
/// defines as well.
const GGML_CUDA_NAMES: &[&str] = &[
    "ggml_cuda_info",
    "ggml_cuda_get_device",
    "ggml_cuda_set_device",
    "ggml_cuda_error",
    "ggml_backend_cuda_context",
    "get_mmvq_mmid_max_batch",
];

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let submodule = root.join("ds4");
    assert!(
        submodule.join("ds4.c").exists(),
        "ds4-sys/ds4 is empty: run `git submodule update --init ds4-sys/ds4`"
    );
    let cuda = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    // Build from a patched COPY of the submodule sources; the checkout itself
    // is never modified. A patch that does not apply fails the build.
    let ds4 = out.join("ds4-patched");
    let applied = build_patch::stage_and_patch(&submodule, &ds4, &root.join("patches"))
        .unwrap_or_else(|e| {
            panic!(
                "

{e}
"
            )
        });
    for p in &applied {
        println!(
            "cargo:warning=ds4-sys: applied {}",
            p.file_name().unwrap().to_string_lossy()
        );
    }
    let native = std::env::var_os("DS4_SYS_NO_NATIVE").is_none();
    let apple = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|o| o == "macos");
    let metal = std::env::var_os("CARGO_FEATURE_METAL").is_some();
    assert!(!metal || apple, "ds4 Metal requires macOS");
    assert!(!cuda || !apple, "use the ds4 Metal backend on macOS");

    println!("cargo:rerun-if-changed=src/shim.c");
    println!("cargo:rerun-if-changed=build_patch.rs");
    println!("cargo:rerun-if-changed=patches");
    println!("cargo:rerun-if-changed=ds4");
    println!("cargo:rerun-if-changed=src/pd4_exit.h");
    println!("cargo:rerun-if-env-changed=DS4_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=DS4_SYS_NO_NATIVE");

    let mut c = cc::Build::new();
    c.include(&ds4)
        .flag("-include")
        .flag(root.join("src/pd4_exit.h").to_str().expect("utf-8 path"))
        .std("c99")
        .opt_level(3)
        .debug(true)
        .define("_GNU_SOURCE", None)
        .flag("-ffast-math")
        .flag("-fno-finite-math-only")
        .flag_if_supported("-Wno-unused-function")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-sign-compare")
        .warnings(false)
        .pic(true);
    if native {
        c.flag_if_supported(if apple { "-mcpu=native" } else { "-march=native" });
    }
    for f in C_SOURCES {
        c.file(ds4.join(f));
    }
    if cuda || metal {
        for f in GPU_ONLY_C {
            c.file(ds4.join(f));
        }
    } else {
        c.define("DS4_NO_GPU", None);
    }
    if metal {
        c.define("PD4_METAL", None);
    }
    c.file(root.join("src/shim.c"));
    let mut objects = c.compile_intermediates();

    if metal {
        embed_shaders(&ds4);
        let mut objc = cc::Build::new();
        objc.include(&ds4)
            .flag("-fobjc-arc")
            .flag("-ffast-math")
            .opt_level(3)
            .warnings(false)
            .file(ds4.join("ds4_metal.m"));
        if native {
            objc.flag_if_supported("-mcpu=native");
        }
        objects.extend(objc.compile_intermediates());
        for framework in ["Foundation", "Metal"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }

    if cuda {
        let home = PathBuf::from(
            std::env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()),
        );
        let arch = std::env::var("DS4_CUDA_ARCH").unwrap_or_else(|_| "sm_121".into());
        // The host crate may set C++ flags for its own C++ dependencies (a forced `-include cstdint`
        // for rocksdb under GCC 13, path maps). `cc` concatenates every matching variant onto the nvcc
        // command, and the forced include breaks nvcc's host pass over the CUDA headers
        // (redefinition of std::__terminate). The nvcc build is fully described here, so it takes none.
        for (key, _) in std::env::vars_os() {
            let k = key.to_string_lossy();
            if k.starts_with("CXXFLAGS")
                || k.starts_with("HOST_CXXFLAGS")
                || k.starts_with("TARGET_CXXFLAGS")
            {
                // SAFETY: a build script is single-threaded at this point.
                unsafe { std::env::remove_var(&key) };
            }
        }
        let mut nv = cc::Build::new();
        nv.cuda(true)
            .cudart("none")
            .include(&ds4)
            .include(ds4.join("cuda/mmq"))
            .flag("-std=c++17")
            .flag("-O3")
            .flag("-lineinfo")
            .flag("--use_fast_math")
            .flag("-Xcompiler")
            .flag("-pthread")
            .pic(true)
            .warnings(false);
        // ds4 carries its own copy of part of ggml's CUDA backend (cuda/mmq). A binary that
        // also links llama.cpp's CUDA backend would hold two definitions of these functions
        // and fail to link, so ds4's copies are compiled under ds4-prefixed names.
        for name in GGML_CUDA_NAMES {
            nv.define(name, Some(format!("ds4_{name}").as_str()));
        }
        match arch.as_str() {
            "sm_120" | "sm_120a" => {
                nv.flag("-gencode")
                    .flag("arch=compute_120a,code=sm_120a")
                    .flag("-DDS4_CUDA_HAVE_MXF4=1");
            }
            "sm_121" | "sm_121a" => {
                nv.flag("-gencode")
                    .flag("arch=compute_121a,code=sm_121a")
                    .flag("-DDS4_CUDA_HAVE_MXF4=1");
            }
            other => {
                nv.flag(format!("-arch={other}"));
            }
        }
        if native {
            nv.flag("-Xcompiler").flag("-march=native");
        }
        for f in CUDA_SOURCES {
            nv.file(ds4.join(f));
        }
        // cc compiles several CUDA files with -dc (relocatable device code),
        // and its own compile() would then device-link them; this build makes
        // one archive of everything itself, so it does that step too.
        let cuda_objects = nv.compile_intermediates();
        let dlink = out.join("ds4_dlink.o");
        let mut link = nv.get_compiler().to_command();
        link.arg("--device-link")
            .arg("-o")
            .arg(&dlink)
            .args(&cuda_objects);
        let status = link.status().expect("nvcc could not run");
        assert!(status.success(), "nvcc --device-link failed");
        objects.extend(cuda_objects);
        objects.push(dlink);
        for dir in [
            "lib64",
            "targets/sbsa-linux/lib",
            "targets/x86_64-linux/lib",
        ] {
            let p = home.join(dir);
            if p.exists() {
                println!("cargo:rustc-link-search=native={}", p.display());
            }
        }
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }

    archive(&out, &objects);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ds4");
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-link-lib=dylib=pthread");
}

/// The upstream loader assembles the shader library at runtime. Keep its
/// source order but remove the dependency on the caller's working directory.
fn embed_shaders(ds4: &Path) {
    let mut entries = Vec::new();
    for file in std::fs::read_dir(ds4.join("metal")).unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "metal") {
            let name = path.file_name().unwrap().to_str().unwrap();
            let src = std::fs::read_to_string(&path).unwrap();
            entries.push(format!("@\"metal/{name}\": @{src:?},"));
        }
    }
    entries.sort();
    std::fs::write(ds4.join("pd4_shaders.h"), entries.join("\n")).unwrap();
}

/// One archive for the C and GPU objects, so the order they are listed in
/// never matters to the linker (they call each other).
fn archive(out: &Path, objects: &[PathBuf]) {
    let lib = out.join("libds4.a");
    let _ = std::fs::remove_file(&lib);
    let mut ar = cc::Build::new().get_archiver();
    ar.arg("crs").arg(&lib).args(objects);
    let status = ar.status().expect("the archiver could not run");
    assert!(status.success(), "archiving ds4 failed");
}
