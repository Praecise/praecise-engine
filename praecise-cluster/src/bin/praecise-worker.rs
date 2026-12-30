//! One operator-provisioned worker. No network listener.
#[cfg(feature = "native")]
fn main() -> anyhow::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("usage: praecise-worker PROFILE"))?;
    if path == "--media-manifest" {
        let root = std::env::args_os()
            .nth(2)
            .ok_or_else(|| anyhow::anyhow!("missing checkpoint"))?;
        println!(
            "{}",
            praecise_cluster::media_manifest(std::path::Path::new(&root))?
        );
        return Ok(());
    }
    if path == "--generate-key" {
        let file = std::env::args_os()
            .nth(2)
            .ok_or_else(|| anyhow::anyhow!("missing key path"))?;
        println!(
            "{}",
            praecise_cluster::generate_key(std::path::Path::new(&file))?
        );
        return Ok(());
    }
    praecise_cluster::worker(std::path::Path::new(&path))
}
#[cfg(not(feature = "native"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("build workers with native, metal or cuda")
}
