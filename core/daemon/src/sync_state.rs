use rand::rngs::OsRng;
use rand::{Rng, RngCore};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use subtle::ConstantTimeEq;

pub const PAIRING_SESSION_TTL_MS: i64 = 180_000;
pub const MAX_PAIRING_FAILED_ATTEMPTS: u32 = 5;
pub const NONCE_RETENTION_MS: i64 = 150_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PairingMode {
    Inviter,
    JoinWait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PairingStatus {
    Waiting,
    Fulfilled,
}

#[derive(Debug, Clone)]
struct PairingSession {
    session_id: String,
    mode: PairingMode,
    status: PairingStatus,
    acpm_pair_code: String,
    expires_at_ms: i64,
    failed_attempts: u32,
    scopes: Vec<String>,
    vault_id: Option<String>,
    encrypted_seed_box: Option<String>,
    joiner_eph_pubkey: Option<String>,
    sender_eph_pubkey: Option<String>,
}

impl PairingSession {
    fn snapshot(&self) -> PairingSessionSnapshot {
        PairingSessionSnapshot {
            session_id: self.session_id.clone(),
            mode: self.mode,
            status: self.status,
            expires_at_ms: self.expires_at_ms,
            scopes: if self.scopes.is_empty() {
                None
            } else {
                Some(self.scopes.clone())
            },
            vault_id: self.vault_id.clone(),
            joiner_eph_pubkey: self.joiner_eph_pubkey.clone(),
            sender_eph_pubkey: self.sender_eph_pubkey.clone(),
            encrypted_seed_box: self.encrypted_seed_box.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CreatedSession {
    pub session_id: String,
    pub acpm_pair_code: String,
    pub expires_at_ms: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PairingSessionSnapshot {
    pub session_id: String,
    pub mode: PairingMode,
    pub status: PairingStatus,
    pub expires_at_ms: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scopes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vault_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub joiner_eph_pubkey: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sender_eph_pubkey: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encrypted_seed_box: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RedeemOutcome {
    Inviter {
        encrypted_seed_box: Option<String>,
    },
    JoinWait,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairingError {
    NotFound,
    InvalidCode,
    AttemptsExceeded,
    InvalidPayload(String),
    Internal(String),
}

fn ct_eq_code(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

#[derive(Clone, Default)]
pub struct PairingSessionStore {
    sessions: Arc<Mutex<HashMap<String, PairingSession>>>,
}

impl PairingSessionStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create_inviter(
        &self,
        scopes: Vec<String>,
        vault_id: Option<String>,
        encrypted_seed_box: Option<String>,
        now_ms: i64,
    ) -> Result<CreatedSession, String> {
        let mut id_bytes = [0u8; 8];
        OsRng.fill_bytes(&mut id_bytes);
        let session_id = format!("pair_{}", hex::encode(id_bytes));
        let acpm_pair_code = format!("{:08}", OsRng.gen_range(0..100_000_000u32));
        let expires_at_ms = now_ms + PAIRING_SESSION_TTL_MS;

        let session = PairingSession {
            session_id: session_id.clone(),
            mode: PairingMode::Inviter,
            status: PairingStatus::Waiting,
            acpm_pair_code: acpm_pair_code.clone(),
            expires_at_ms,
            failed_attempts: 0,
            scopes,
            vault_id,
            encrypted_seed_box,
            joiner_eph_pubkey: None,
            sender_eph_pubkey: None,
        };

        let mut guard = self
            .sessions
            .lock()
            .map_err(|_| "pairing sessions mutex poisoned".to_string())?;
        purge_expired_locked(&mut guard, now_ms);
        guard.insert(session_id.clone(), session);
        Ok(CreatedSession {
            session_id,
            acpm_pair_code,
            expires_at_ms,
        })
    }

    pub fn create_join_wait(
        &self,
        joiner_eph_pubkey: String,
        now_ms: i64,
    ) -> Result<CreatedSession, String> {
        let mut id_bytes = [0u8; 8];
        OsRng.fill_bytes(&mut id_bytes);
        let session_id = format!("pair_{}", hex::encode(id_bytes));
        let acpm_pair_code = format!("{:08}", OsRng.gen_range(0..100_000_000u32));
        let expires_at_ms = now_ms + PAIRING_SESSION_TTL_MS;

        let session = PairingSession {
            session_id: session_id.clone(),
            mode: PairingMode::JoinWait,
            status: PairingStatus::Waiting,
            acpm_pair_code: acpm_pair_code.clone(),
            expires_at_ms,
            failed_attempts: 0,
            scopes: Vec::new(),
            vault_id: None,
            encrypted_seed_box: None,
            joiner_eph_pubkey: Some(joiner_eph_pubkey),
            sender_eph_pubkey: None,
        };

        let mut guard = self
            .sessions
            .lock()
            .map_err(|_| "pairing sessions mutex poisoned".to_string())?;
        purge_expired_locked(&mut guard, now_ms);
        guard.insert(session_id.clone(), session);
        Ok(CreatedSession {
            session_id,
            acpm_pair_code,
            expires_at_ms,
        })
    }

    /// Reads session state using `X-Acpm-Pair-Code`.
    /// Never deletes a valid session on read (used by existing phone reading `joiner_eph_pubkey`).
    pub fn read_with_pair_code(
        &self,
        session_id: &str,
        pair_code: &str,
        now_ms: i64,
    ) -> Result<PairingSessionSnapshot, PairingError> {
        let mut guard = self
            .sessions
            .lock()
            .map_err(|_| PairingError::Internal("pairing sessions mutex poisoned".to_string()))?;
        purge_expired_locked(&mut guard, now_ms);

        let Some(session) = guard.get_mut(session_id) else {
            return Err(PairingError::NotFound);
        };

        if !ct_eq_code(&session.acpm_pair_code, pair_code) {
            session.failed_attempts += 1;
            if session.failed_attempts >= MAX_PAIRING_FAILED_ATTEMPTS {
                guard.remove(session_id);
                return Err(PairingError::AttemptsExceeded);
            }
            return Err(PairingError::InvalidCode);
        }

        Ok(session.snapshot())
    }

    /// Reads session state via authenticated Bearer or PoP caller.
    /// Deletes the session immediately after reading when `mode == JoinWait && status == Fulfilled`.
    pub fn poll_authenticated(
        &self,
        session_id: &str,
        now_ms: i64,
    ) -> Result<PairingSessionSnapshot, PairingError> {
        let mut guard = self
            .sessions
            .lock()
            .map_err(|_| PairingError::Internal("pairing sessions mutex poisoned".to_string()))?;
        purge_expired_locked(&mut guard, now_ms);

        let Some(snapshot) = guard.get(session_id).map(PairingSession::snapshot) else {
            return Err(PairingError::NotFound);
        };

        if snapshot.mode == PairingMode::JoinWait && snapshot.status == PairingStatus::Fulfilled {
            guard.remove(session_id);
        }
        Ok(snapshot)
    }

    /// Redeems a pairing session using `session_id` and `acpm_pair_code`.
    /// Checks code first (so brute-force increments `failed_attempts`), validates join_wait fields,
    /// executes `on_verified` (e.g. SQLite device upsert), and then consumes (`inviter`) or marks
    /// `fulfilled` (`join_wait`).
    pub fn redeem<F>(
        &self,
        session_id: &str,
        pair_code: &str,
        sender_eph_pubkey: Option<String>,
        encrypted_seed_box: Option<String>,
        now_ms: i64,
        on_verified: F,
    ) -> Result<RedeemOutcome, PairingError>
    where
        F: FnOnce() -> Result<(), PairingError>,
    {
        let mut guard = self
            .sessions
            .lock()
            .map_err(|_| PairingError::Internal("pairing sessions mutex poisoned".to_string()))?;
        purge_expired_locked(&mut guard, now_ms);

        let Some(session) = guard.get_mut(session_id) else {
            return Err(PairingError::NotFound);
        };

        if !ct_eq_code(&session.acpm_pair_code, pair_code) {
            session.failed_attempts += 1;
            if session.failed_attempts >= MAX_PAIRING_FAILED_ATTEMPTS {
                guard.remove(session_id);
                return Err(PairingError::AttemptsExceeded);
            }
            return Err(PairingError::InvalidCode);
        }

        match session.mode {
            PairingMode::Inviter => {
                on_verified()?;
                let removed = guard.remove(session_id).ok_or(PairingError::NotFound)?;
                Ok(RedeemOutcome::Inviter {
                    encrypted_seed_box: removed.encrypted_seed_box,
                })
            }
            PairingMode::JoinWait => {
                if session.status == PairingStatus::Fulfilled {
                    return Err(PairingError::NotFound);
                }
                let sender_eph = sender_eph_pubkey
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        PairingError::InvalidPayload(
                            "sender_eph_pubkey is required for join_wait redeem".to_string(),
                        )
                    })?;
                let seed_box = encrypted_seed_box
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        PairingError::InvalidPayload(
                            "encrypted_seed_box is required for join_wait redeem".to_string(),
                        )
                    })?;
                on_verified()?;
                session.sender_eph_pubkey = Some(sender_eph);
                session.encrypted_seed_box = Some(seed_box);
                session.status = PairingStatus::Fulfilled;
                Ok(RedeemOutcome::JoinWait)
            }
        }
    }

    pub fn purge_expired(&self, now_ms: i64) {
        if let Ok(mut guard) = self.sessions.lock() {
            purge_expired_locked(&mut guard, now_ms);
        }
    }
}

fn purge_expired_locked(map: &mut HashMap<String, PairingSession>, now_ms: i64) {
    map.retain(|_, s| s.expires_at_ms > now_ms);
}

#[derive(Clone, Default)]
pub struct NonceCache {
    seen: Arc<Mutex<HashMap<(String, String), i64>>>,
}

impl NonceCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_seen(&self, device_id: &str, nonce: &str, now_ms: i64) -> bool {
        let Ok(mut guard) = self.seen.lock() else {
            return true;
        };
        if guard.len() > 2048 {
            guard.retain(|_, seen_at| now_ms.saturating_sub(*seen_at) <= NONCE_RETENTION_MS);
        }
        guard
            .get(&(device_id.to_string(), nonce.to_string()))
            .map(|seen_at| now_ms.saturating_sub(*seen_at) <= NONCE_RETENTION_MS)
            .unwrap_or(false)
    }

    pub fn record(&self, device_id: &str, nonce: &str, now_ms: i64) -> bool {
        let Ok(mut guard) = self.seen.lock() else {
            return false;
        };
        guard.retain(|_, seen_at| now_ms.saturating_sub(*seen_at) <= NONCE_RETENTION_MS);
        let key = (device_id.to_string(), nonce.to_string());
        if guard.contains_key(&key) {
            return false;
        }
        guard.insert(key, now_ms);
        true
    }

    pub fn purge_expired(&self, now_ms: i64) {
        if let Ok(mut guard) = self.seen.lock() {
            guard.retain(|_, seen_at| now_ms.saturating_sub(*seen_at) <= NONCE_RETENTION_MS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inviter_session_burns_on_redeem_and_deletes_after_five_wrong_codes() {
        let store = PairingSessionStore::new();
        let created = store
            .create_inviter(
                vec!["inference".to_string(), "yanmo.sync".to_string()],
                Some("vault-1".to_string()),
                Some("cipher-box".to_string()),
                1_000_000,
            )
            .unwrap();
        assert!(created.session_id.starts_with("pair_"));
        assert_eq!(created.acpm_pair_code.len(), 8);
        assert!(created.acpm_pair_code.chars().all(|c| c.is_ascii_digit()));

        for _ in 0..4 {
            let err = store
                .redeem(&created.session_id, "00000000", None, None, 1_001_000, || Ok(()))
                .unwrap_err();
            assert_eq!(err, PairingError::InvalidCode);
        }
        let fifth = store
            .redeem(&created.session_id, "00000000", None, None, 1_002_000, || Ok(()))
            .unwrap_err();
        assert_eq!(fifth, PairingError::AttemptsExceeded);
        assert_eq!(
            store
                .poll_authenticated(&created.session_id, 1_003_000)
                .unwrap_err(),
            PairingError::NotFound
        );

        let created2 = store
            .create_inviter(
                vec!["inference".to_string()],
                None,
                Some("box-2".to_string()),
                2_000_000,
            )
            .unwrap();
        let ok = store
            .redeem(
                &created2.session_id,
                &created2.acpm_pair_code,
                None,
                None,
                2_001_000,
                || Ok(()),
            )
            .unwrap();
        assert_eq!(
            ok,
            RedeemOutcome::Inviter {
                encrypted_seed_box: Some("box-2".to_string())
            }
        );
        assert_eq!(
            store
                .redeem(
                    &created2.session_id,
                    &created2.acpm_pair_code,
                    None,
                    None,
                    2_002_000,
                    || Ok(()),
                )
                .unwrap_err(),
            PairingError::NotFound
        );
    }

    #[test]
    fn join_wait_session_survives_pair_code_read_and_burns_on_authenticated_poll() {
        let store = PairingSessionStore::new();
        let created = store
            .create_join_wait("joiner-eph-1".to_string(), 1_000_000)
            .unwrap();

        let snap = store
            .read_with_pair_code(&created.session_id, &created.acpm_pair_code, 1_001_000)
            .unwrap();
        assert_eq!(snap.status, PairingStatus::Waiting);
        assert_eq!(snap.joiner_eph_pubkey.as_deref(), Some("joiner-eph-1"));

        // Waiting poll does not destroy session
        let waiting = store
            .poll_authenticated(&created.session_id, 1_002_000)
            .unwrap();
        assert_eq!(waiting.status, PairingStatus::Waiting);

        let outcome = store
            .redeem(
                &created.session_id,
                &created.acpm_pair_code,
                Some("sender-eph-1".to_string()),
                Some("sealed-box-1".to_string()),
                1_003_000,
                || Ok(()),
            )
            .unwrap();
        assert_eq!(outcome, RedeemOutcome::JoinWait);

        // Authenticated poll fetches fulfilled payload and burns session
        let fulfilled = store
            .poll_authenticated(&created.session_id, 1_004_000)
            .unwrap();
        assert_eq!(fulfilled.status, PairingStatus::Fulfilled);
        assert_eq!(fulfilled.sender_eph_pubkey.as_deref(), Some("sender-eph-1"));
        assert_eq!(fulfilled.encrypted_seed_box.as_deref(), Some("sealed-box-1"));

        assert_eq!(
            store
                .poll_authenticated(&created.session_id, 1_005_000)
                .unwrap_err(),
            PairingError::NotFound
        );
    }

    #[test]
    fn nonce_cache_rejects_replay_within_retention_window() {
        let cache = NonceCache::new();
        assert!(!cache.is_seen("dev-1", "n1", 100_000));
        assert!(cache.record("dev-1", "n1", 100_000));
        assert!(cache.is_seen("dev-1", "n1", 200_000));
        assert!(!cache.record("dev-1", "n1", 200_000));
        assert!(!cache.is_seen("dev-1", "n1", 260_000));
    }
}
