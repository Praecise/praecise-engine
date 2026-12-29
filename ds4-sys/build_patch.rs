//! Staging and patching of the ds4 sources. Shared by `build.rs` (which
//! builds from the patched copy) and `tests/patch_apply.rs`.
//!
//! The submodule checkout `ds4/` is never modified: the sources the build
//! needs are copied to a directory under `OUT_DIR` and every `patches/*.patch`
//! is applied there, in file name order, with `patch -p1`.
#![allow(dead_code)]

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Top-level files of ds4 with these extensions are copied.
const EXTENSIONS: &[&str] = &["c", "h", "inc", "cu", "cuh", "m"];
/// Directories copied whole.
const TREES: &[&str] = &["cuda", "third_party", "metal", "rocm"];
/// Other top-level files copied (patches may touch them).
const FILES: &[&str] = &["Makefile"];
/// Directories created empty, so a patch can add files to them.
const EMPTY_DIRS: &[&str] = &["tests"];

/// The `*.patch` files of `dir`, in name order; none when `dir` is absent.
pub fn list_patches(dir: &Path) -> io::Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "patch") {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

fn copy_tree(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// Copy what the build needs from the ds4 checkout `src` into `dst`
/// (replacing `dst`).
pub fn stage_sources(src: &Path, dst: &Path) -> io::Result<()> {
    if dst.exists() {
        fs::remove_dir_all(dst)?;
    }
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let wanted = if entry.file_type()?.is_file() {
            FILES.contains(&&*name)
                || Path::new(&*name)
                    .extension()
                    .is_some_and(|e| EXTENSIONS.iter().any(|x| e == *x))
        } else {
            false
        };
        if wanted {
            fs::copy(entry.path(), dst.join(&*name))?;
        }
    }
    for tree in TREES {
        copy_tree(&src.join(tree), &dst.join(tree))?;
    }
    for dir in EMPTY_DIRS {
        fs::create_dir_all(dst.join(dir))?;
    }
    Ok(())
}

/// Apply one patch to the staged tree. The error says which patch failed and
/// carries the output of `patch`.
pub fn apply_patch(tree: &Path, patch: &Path) -> Result<(), String> {
    let name = patch.file_name().map_or_else(
        || patch.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let output = Command::new("patch")
        .args([
            "-p1",
            "--batch",
            "--forward",
            "--no-backup-if-mismatch",
            "-d",
        ])
        .arg(tree)
        .arg("-i")
        .arg(patch)
        .output()
        .map_err(|e| {
            format!("ds4-sys: cannot run `patch` to apply {name}: {e} (install GNU patch)")
        })?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "ds4-sys: patch {name} does not apply to the ds4 sources ({}). The submodule ds4-sys/ds4 \
         must be at the commit the patches in ds4-sys/patches were made against.\n{}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

/// Stage `src` into `dst` and apply every patch of `patches_dir` there.
/// Returns the patches applied, in order.
pub fn stage_and_patch(src: &Path, dst: &Path, patches_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let patches = list_patches(patches_dir)
        .map_err(|e| format!("ds4-sys: cannot read {}: {e}", patches_dir.display()))?;
    stage_sources(src, dst).map_err(|e| {
        format!(
            "ds4-sys: cannot stage the ds4 sources into {}: {e}",
            dst.display()
        )
    })?;
    for patch in &patches {
        apply_patch(dst, patch)?;
    }
    Ok(patches)
}
