//! Media partitions share one release manifest. Walk the files that actually
//! exist on this worker. Never use a manifest entry as a path to open.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

type Files = BTreeMap<String, String>;

fn collect(root: &Path, current: &Path, files: &mut Files) -> Result<()> {
    for entry in fs::read_dir(current)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            collect(root, &path, files)?;
        } else {
            ensure!(kind.is_file(), "use materialized regular checkpoint files");
            let name = path
                .strip_prefix(root)?
                .to_str()
                .context("non-UTF8 checkpoint path")?;
            files.insert(
                name.to_owned(),
                super::ModelFingerprint::of_file(&path)?.to_hex(),
            );
        }
    }
    Ok(())
}

fn files(path: &Path) -> Result<Files> {
    let mut records = Files::new();
    if path.is_file() {
        records.insert(".".into(), super::ModelFingerprint::of_file(path)?.to_hex());
    } else {
        collect(path, path, &mut records)?;
    }
    ensure!(!records.is_empty(), "empty checkpoint");
    Ok(records)
}

pub(crate) fn build(path: &Path) -> Result<String> {
    Ok(serde_json::to_string(&files(path)?)?)
}

pub(super) fn check(p: &super::Profile) -> Result<()> {
    let path = p.manifest.as_deref().context("missing media manifest")?;
    ensure!(path.is_absolute(), "use an absolute manifest path");
    let bytes = fs::read(path)?;
    ensure!(
        hex::encode(Sha256::digest(&bytes)) == p.revision,
        "unexpected manifest"
    );
    let all: Files = serde_json::from_slice(&bytes)?;
    let local = files(&p.path)?;
    if !matches!(
        p.engine,
        super::Engine::WanText | super::Engine::WanDit | super::Engine::WanVae
    ) {
        ensure!(all.len() == local.len(), "incomplete checkpoint");
    }
    for (name, hash) in local {
        ensure!(
            all.get(&name) == Some(&hash),
            "checkpoint file missing or changed"
        );
    }
    Ok(())
}

#[test]
fn detects_replaced_checkpoint_components() -> Result<()> {
    let dir = std::env::temp_dir().join(crate::receipt::nonce()?);
    let weights = dir.join("model");
    fs::create_dir_all(&weights)?;
    let blob = weights.join("weights");
    fs::write(&blob, b"initial")?;
    let records = build(&weights)?;
    let manifest = dir.join("release.json");
    fs::write(&manifest, &records)?;
    let profile = serde_json::from_value(serde_json::json!({
        "engine":"wan_dit","device":"cpu","budget_mib":1024,"model":"test",
        "path":weights,"manifest":manifest,"revision":hex::encode(Sha256::digest(records.as_bytes()))
    }))?;
    check(&profile)?;
    fs::write(&blob, b"changed")?;
    assert!(check(&profile).is_err());
    fs::remove_dir_all(dir)?;
    Ok(())
}
