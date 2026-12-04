//! The patch-apply path of `build.rs` (`build_patch.rs`): the patches apply to
//! the pinned submodule, the submodule itself stays untouched, and a patch
//! that does not apply is an error that names it.

#[path = "../build_patch.rs"]
mod build_patch;

use std::fs;
use std::path::PathBuf;

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("patch-apply-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_patches_apply_to_the_pinned_submodule() {
    let dst = scratch("ok").join("src");
    let applied =
        build_patch::stage_and_patch(&manifest().join("ds4"), &dst, &manifest().join("patches"))
            .unwrap();
    assert!(!applied.is_empty(), "no patches found in ds4-sys/patches");
    let header = fs::read_to_string(dst.join("ds4.h")).unwrap();
    assert!(
        header.contains("ds4_stage_forward"),
        "the stage API is not in the patched header"
    );
    assert!(dst.join("tests/ds4_stage_check.c").exists());
    // sources the CUDA build includes by relative path
    assert!(dst.join("metal/ergo.metal").exists());
    assert!(dst.join("cuda/mmq/ds4_mmq.h").exists());
    // The submodule checkout is never modified.
    let original = fs::read_to_string(manifest().join("ds4/ds4.h")).unwrap();
    assert!(
        !original.contains("ds4_stage_forward"),
        "the submodule was modified"
    );
    assert!(!manifest().join("ds4/tests/ds4_stage_check.c").exists());
}

fn patch_file() -> PathBuf {
    build_patch::list_patches(&manifest().join("patches"))
        .unwrap()
        .remove(0)
}

fn with_patch(name: &str, text: &str) -> (PathBuf, PathBuf) {
    let root = scratch(name);
    let patches = root.join("patches");
    fs::create_dir_all(&patches).unwrap();
    fs::write(patches.join(patch_file().file_name().unwrap()), text).unwrap();
    (root.join("src"), patches)
}

#[test]
fn a_patch_with_a_changed_context_line_fails_and_is_named() {
    let text = fs::read_to_string(patch_file()).unwrap();
    let needle = "bool ds4_engine_is_ergo(ds4_engine *e);";
    assert!(text.contains(needle), "test needle is gone from the patch");
    let (dst, patches) = with_patch(
        "corrupt",
        &text.replacen(needle, "bool ds4_engine_is_ergo(ds4_engine *x);", 1),
    );
    let err = build_patch::stage_and_patch(&manifest().join("ds4"), &dst, &patches).unwrap_err();
    assert!(err.contains("0001-ergo-layer-range-stage.patch"), "{err}");
    assert!(err.contains("does not apply"), "{err}");
}

#[test]
fn a_patch_that_is_garbage_fails() {
    let (dst, patches) = with_patch("garbage", "this is not a patch\n");
    let err = build_patch::stage_and_patch(&manifest().join("ds4"), &dst, &patches).unwrap_err();
    assert!(err.contains("does not apply"), "{err}");
}

#[test]
fn no_patches_is_a_plain_copy() {
    let root = scratch("none");
    let applied = build_patch::stage_and_patch(
        &manifest().join("ds4"),
        &root.join("src"),
        &root.join("absent"),
    )
    .unwrap();
    assert!(applied.is_empty());
    assert!(root.join("src/ds4.c").exists());
}
