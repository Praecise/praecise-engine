//! Signed stage records. A receipt authenticates a statement about a result.
//! Only a reference computation or separate verifier can validate the result itself.
use super::{Device, Engine, Hello, Phase, Task};
use anyhow::{Result, anyhow, ensure};
use ring::{
    rand::{SecureRandom, SystemRandom},
    signature::{self, Ed25519KeyPair, KeyPair},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{io::Write, path::Path};

/// Create a new, non-overwriting PKCS#8 worker identity. Returns only the public key.
///
/// # Errors
/// Failure to create the file or obtain secure randomness.
pub fn generate_key(path: &Path) -> Result<String> {
    let doc = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
        .map_err(|_| anyhow!("key generation failed"))?;
    let key = Ed25519KeyPair::from_pkcs8(doc.as_ref()).map_err(|_| anyhow!("invalid key"))?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)?.write_all(doc.as_ref())?;
    Ok(hex::encode(key.public_key().as_ref()))
}
pub(crate) fn load_key(path: &Path) -> Result<Ed25519KeyPair> {
    Ed25519KeyPair::from_pkcs8(&std::fs::read(path)?).map_err(|_| anyhow!("invalid signing key"))
}
pub(crate) fn nonce() -> Result<String> {
    let mut n = [0; 32];
    SystemRandom::new()
        .fill(&mut n)
        .map_err(|_| anyhow!("randomness unavailable"))?;
    Ok(hex::encode(n))
}

/// A worker's signed input/output statement. The controller pins the public
/// key independently of this record. The result value is hashed with its
/// binary attachment so neither needs to be included in a public receipt.
#[allow(missing_docs)]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub challenge: String,
    pub previous: String,
    pub revision: String,
    pub model: String,
    pub device: Device,
    pub engine: Engine,
    pub phase: Phase,
    pub task_hash: String,
    pub input_hash: String,
    pub output_hash: String,
    pub result_hash: String,
    pub stream_hash: String,
    pub compute_us: u64,
    pub signature: String,
}
pub(crate) fn hash(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}
impl Receipt {
    fn payload(&self) -> Result<Vec<u8>> {
        let mut v = self.clone();
        v.signature.clear();
        let mut bytes = b"praecise/worker/statement/v1\0".to_vec();
        serde_json::to_writer(&mut bytes, &v)?;
        Ok(bytes)
    }
    pub(crate) fn sign(&mut self, key: &Ed25519KeyPair) -> Result<()> {
        self.signature = hex::encode(key.sign(&self.payload()?).as_ref());
        Ok(())
    }
    /// Check the signature against the expected worker key.
    ///
    /// # Errors
    /// Malformed statement or signature mismatch.
    pub fn verify(&self, key: &str) -> Result<()> {
        let k = signature::UnparsedPublicKey::new(&signature::ED25519, hex::decode(key)?);
        k.verify(&self.payload()?, &hex::decode(&self.signature)?)
            .map_err(|_| anyhow!("invalid stage signature"))
    }
    /// Digest for the next stage.
    ///
    /// # Errors
    /// Serialization failed.
    pub fn digest(&self) -> Result<String> {
        Ok(hash(&serde_json::to_vec(self)?))
    }
    /// Check an ordered signed route against an independent challenge and
    /// list of worker keys. The application must retain the expected request
    /// and verify the initial and final hashes when using detached receipts.
    ///
    /// # Errors
    /// Empty, reordered, replayed, unsigned or disconnected chain.
    pub fn verify_chain(chain: &[Self], keys: &[String], challenge: &str) -> Result<()> {
        ensure!(
            !chain.is_empty() && chain.len() == keys.len(),
            "wrong chain length"
        );
        let phases: &[Phase] = match chain.len() {
            1 => &[Phase::Whole],
            2 => &[Phase::Prefill, Phase::Decode],
            3 => &[Phase::Encode, Phase::Denoise, Phase::Render],
            _ => anyhow::bail!("unsupported chain length"),
        };
        let mut prev = String::new();
        for (i, (r, key)) in chain.iter().zip(keys).enumerate() {
            r.verify(key)?;
            ensure!(r.phase == phases[i], "incorrect stage sequence");
            ensure!(
                r.challenge == challenge
                    && r.previous == prev
                    && r.task_hash == chain[0].task_hash
                    && r.revision == chain[0].revision
                    && r.model == chain[0].model,
                "incorrect stage binding"
            );
            if i > 0 {
                ensure!(
                    r.input_hash == chain[i - 1].output_hash,
                    "disconnected stage"
                );
            }
            prev = r.digest()?;
        }
        Ok(())
    }
    pub(crate) fn begin(
        hello: &Hello,
        phase: Phase,
        task: &Task,
        input: &[u8],
        challenge: String,
        previous: String,
    ) -> Result<Self> {
        Ok(Self {
            challenge,
            previous,
            revision: hello.revision.clone(),
            model: hello.model.clone(),
            device: hello.device,
            engine: hello.engine,
            phase,
            task_hash: hash(&serde_json::to_vec(task)?),
            input_hash: hash(input),
            output_hash: String::new(),
            result_hash: String::new(),
            stream_hash: String::new(),
            compute_us: 0,
            signature: String::new(),
        })
    }
    pub(crate) fn finish(
        &mut self,
        value: &serde_json::Value,
        bytes: &[u8],
        stream: Sha256,
        us: u64,
    ) -> Result<()> {
        self.output_hash = hash(bytes);
        self.result_hash = hash(&serde_json::to_vec(value)?);
        self.stream_hash = hex::encode(stream.finalize());
        self.compute_us = us;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_route_requires_complete_bound_results() -> Result<()> {
        let doc = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let k = Ed25519KeyPair::from_pkcs8(doc.as_ref()).unwrap();
        let keys = vec![hex::encode(k.public_key().as_ref()); 2];
        let h = Hello {
            model: "small".into(),
            revision: "a".repeat(64),
            engine: Engine::Gguf,
            device: Device::Cpu,
            resident_bytes: 0,
            context: 4096,
            public_key: None,
            available_bytes: 0,
        };
        let task = Task::Text {
            prompt: "one two".into(),
            tokens: 8,
            chat: false,
        };
        let challenge = nonce()?;
        let mut a = Receipt::begin(
            &h,
            Phase::Prefill,
            &task,
            &[],
            challenge.clone(),
            String::new(),
        )?;
        a.finish(&serde_json::Value::Null, b"kv", Sha256::new(), 1)?;
        a.sign(&k)?;
        let mut b = Receipt::begin(
            &h,
            Phase::Decode,
            &task,
            b"kv",
            challenge.clone(),
            a.digest()?,
        )?;
        b.finish(&serde_json::json!({"result":3.04}), b"", Sha256::new(), 2)?;
        b.sign(&k)?;
        let mut chain = [a, b];
        Receipt::verify_chain(&chain, &keys, &challenge)?;
        assert!(Receipt::verify_chain(&chain, &keys, &nonce()?).is_err());
        assert!(Receipt::verify_chain(&chain[..1], &keys[..1], &challenge).is_err());
        chain[1].compute_us += 1;
        assert!(Receipt::verify_chain(&chain, &keys, &challenge).is_err());
        chain[1].input_hash = hash(b"different");
        chain[1].sign(&k)?;
        assert!(Receipt::verify_chain(&chain, &keys, &challenge).is_err());
        Ok(())
    }
}
