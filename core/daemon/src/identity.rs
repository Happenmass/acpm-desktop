use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Serialize, Deserialize)]
struct PersistedHubIdentity {
    version: u32,
    hub_instance_id: String,
    server_privkey_seed_b64u: String,
}

#[derive(Clone)]
pub struct HubIdentity {
    pub hub_instance_id: String,
    signing_key: Arc<SigningKey>,
    pub server_pubkey: String,
    pub server_pubkey_fp: String,
}

impl HubIdentity {
    pub fn load_or_create(path: &Path) -> io::Result<Self> {
        if path.exists() {
            let raw = fs::read_to_string(path)?;
            let persisted: PersistedHubIdentity = serde_json::from_str(&raw)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if persisted.hub_instance_id.trim().is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "hub_instance_id must not be empty",
                ));
            }
            let seed = decode_b64u_32(&persisted.server_privkey_seed_b64u)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
            }
            return Ok(Self::from_parts(persisted.hub_instance_id, seed));
        }

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let hub_instance_id = Uuid::new_v4().hyphenated().to_string();
        let mut seed = [0u8; 32];
        OsRng.fill_bytes(&mut seed);

        let persisted = PersistedHubIdentity {
            version: 1,
            hub_instance_id: hub_instance_id.clone(),
            server_privkey_seed_b64u: URL_SAFE_NO_PAD.encode(seed),
        };
        let payload = serde_json::to_vec_pretty(&persisted)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let tmp_name = format!(
            "{}.tmp.{}",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("hub_identity.json"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        fs::write(&tmp_path, payload)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&tmp_path, path)?;

        Ok(Self::from_parts(hub_instance_id, seed))
    }

    fn from_parts(hub_instance_id: String, seed: [u8; 32]) -> Self {
        let signing_key = SigningKey::from_bytes(&seed);
        let pubkey_bytes = signing_key.verifying_key().to_bytes();
        let server_pubkey = URL_SAFE_NO_PAD.encode(pubkey_bytes);
        let digest = Sha256::digest(pubkey_bytes);
        let server_pubkey_fp = hex::encode(&digest[..8]);
        Self {
            hub_instance_id,
            signing_key: Arc::new(signing_key),
            server_pubkey,
            server_pubkey_fp,
        }
    }

    pub fn sign_b64u(&self, payload: &[u8]) -> String {
        let sig = self.signing_key.sign(payload);
        URL_SAFE_NO_PAD.encode(sig.to_bytes())
    }
}

pub fn decode_b64u_32(input: &str) -> Result<[u8; 32], String> {
    if input.contains('=') {
        return Err("base64url input must be unpadded".to_string());
    }
    let bytes = URL_SAFE_NO_PAD
        .decode(input)
        .map_err(|e| format!("invalid base64url: {e}"))?;
    bytes
        .try_into()
        .map_err(|v: Vec<u8>| format!("expected 32 bytes, got {}", v.len()))
}

pub fn decode_b64u_64(input: &str) -> Result<[u8; 64], String> {
    if input.contains('=') {
        return Err("base64url input must be unpadded".to_string());
    }
    let bytes = URL_SAFE_NO_PAD
        .decode(input)
        .map_err(|e| format!("invalid base64url: {e}"))?;
    bytes
        .try_into()
        .map_err(|v: Vec<u8>| format!("expected 64 bytes, got {}", v.len()))
}

pub fn verify_ed25519_b64u(
    pubkey_b64u: &str,
    message: &[u8],
    signature_b64u: &str,
) -> Result<(), String> {
    let pub_bytes = decode_b64u_32(pubkey_b64u)?;
    let sig_bytes = decode_b64u_64(signature_b64u)?;
    let verifying_key =
        VerifyingKey::from_bytes(&pub_bytes).map_err(|e| format!("invalid Ed25519 pubkey: {e}"))?;
    let signature = Signature::from_bytes(&sig_bytes);
    verifying_key
        .verify_strict(message, &signature)
        .map_err(|e| format!("Ed25519 verification failed: {e}"))
}

pub fn sha256_hex_lower(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_persists_and_reloads_hub_identity_with_0600_permissions() {
        let dir = std::env::temp_dir().join(format!("acpm-id-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let id_path = dir.join("hub_identity.json");

        let first = HubIdentity::load_or_create(&id_path).unwrap();
        assert_eq!(first.server_pubkey.len(), 43);
        assert!(!first.server_pubkey.contains('='));
        assert_eq!(first.server_pubkey_fp.len(), 16);
        assert!(first
            .server_pubkey_fp
            .chars()
            .all(|c| matches!(c, '0'..='9' | 'a'..='f')));

        let raw_pub = decode_b64u_32(&first.server_pubkey).unwrap();
        let expected_fp = hex::encode(&Sha256::digest(raw_pub)[..8]);
        assert_eq!(first.server_pubkey_fp, expected_fp);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&id_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let second = HubIdentity::load_or_create(&id_path).unwrap();
        assert_eq!(first.hub_instance_id, second.hub_instance_id);
        assert_eq!(first.server_pubkey, second.server_pubkey);
        assert_eq!(first.server_pubkey_fp, second.server_pubkey_fp);

        let msg = b"hello-acpm-sync";
        let sig = first.sign_b64u(msg);
        assert!(!sig.contains('='));
        verify_ed25519_b64u(&second.server_pubkey, msg, &sig).unwrap();
        assert!(verify_ed25519_b64u(&second.server_pubkey, b"tampered", &sig).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
