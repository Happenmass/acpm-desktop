use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairedDevice {
    pub device_id: String,
    pub device_pubkey: String,
    pub device_name: String,
    pub platform: String,
    pub scopes: Vec<String>,
    pub vault_id: Option<String>,
    pub membership_cert_json: Option<String>,
    pub paired_at_ms: i64,
    pub last_seen_at_ms: Option<i64>,
    pub revoked_at_ms: Option<i64>,
}

impl PairedDevice {
    pub fn has_scope(&self, scope: &str) -> bool {
        self.scopes.iter().any(|s| s == scope)
    }

    pub fn to_device_info(&self) -> DeviceInfo {
        DeviceInfo {
            device_id: self.device_id.clone(),
            device_pubkey: self.device_pubkey.clone(),
            device_name: self.device_name.clone(),
            platform: self.platform.clone(),
            scopes: self.scopes.clone(),
            vault_id: self.vault_id.clone(),
            paired_at_ms: self.paired_at_ms,
            last_seen_at_ms: self.last_seen_at_ms,
            revoked_at_ms: self.revoked_at_ms,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub device_id: String,
    pub device_pubkey: String,
    pub device_name: String,
    pub platform: String,
    pub scopes: Vec<String>,
    pub vault_id: Option<String>,
    pub paired_at_ms: i64,
    pub last_seen_at_ms: Option<i64>,
    pub revoked_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedMembershipCert {
    pub version: u32,
    pub vault_id: String,
    pub device_id: String,
    pub device_pubkey: String,
    pub platform: String,
    pub issued_at_ms: i64,
    pub owner_signature: String,
}

#[derive(Debug, Clone)]
pub struct IncomingSyncChange {
    pub collection: String,
    pub record_key: String,
    pub version_hlc: String,
    pub origin_device_id: String,
    pub deleted: bool,
    pub ciphertext: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SyncChangeRecord {
    pub seq: i64,
    pub collection: String,
    pub record_key: String,
    pub version_hlc: String,
    pub origin_device_id: String,
    pub deleted: bool,
    pub ciphertext: String,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SyncPushResult {
    pub collection: String,
    pub record_key: String,
    pub status: &'static str,
    pub seq: i64,
    pub version_hlc: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncStoreError {
    VaultOwnerMismatch,
    Internal(String),
}

impl From<String> for SyncStoreError {
    fn from(value: String) -> Self {
        Self::Internal(value)
    }
}

const MIGRATION_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS vault_owners (
  vault_id TEXT PRIMARY KEY,
  owner_pubkey TEXT NOT NULL,
  created_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS paired_devices (
  device_id TEXT PRIMARY KEY,
  device_pubkey TEXT NOT NULL,
  device_name TEXT NOT NULL,
  platform TEXT NOT NULL CHECK(platform IN ('macos', 'windows', 'android')),
  scopes_json TEXT NOT NULL,
  vault_id TEXT,
  membership_cert_json TEXT,
  paired_at_ms INTEGER NOT NULL,
  last_seen_at_ms INTEGER,
  revoked_at_ms INTEGER
);
CREATE INDEX IF NOT EXISTS idx_paired_devices_vault ON paired_devices(vault_id);

CREATE TABLE IF NOT EXISTS sync_records (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  collection TEXT NOT NULL CHECK(collection IN ('lexicon', 'manuscript')),
  record_key TEXT NOT NULL,
  version_hlc TEXT NOT NULL,
  origin_device_id TEXT NOT NULL,
  deleted INTEGER NOT NULL DEFAULT 0,
  ciphertext BLOB NOT NULL,
  updated_at_ms INTEGER NOT NULL,
  UNIQUE(vault_id, collection, record_key)
);
CREATE INDEX IF NOT EXISTS idx_sync_records_vault_seq ON sync_records(vault_id, seq);

CREATE TABLE IF NOT EXISTS sync_blobs (
  vault_id TEXT NOT NULL,
  blob_id TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  ciphertext BLOB NOT NULL,
  created_at_ms INTEGER NOT NULL,
  PRIMARY KEY (vault_id, blob_id)
);
"#;

#[derive(Clone)]
pub struct SyncStore {
    conn: Arc<Mutex<Connection>>,
}

impl SyncStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating sync db parent dir {}: {e}", parent.display()))?;
        }
        let conn = Connection::open(path)
            .map_err(|e| format!("failed opening sync sqlite db {}: {e}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Self::init_conn(conn)
    }

    fn init_conn(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;",
        )
        .map_err(|e| format!("failed configuring sqlite pragmas: {e}"))?;
        conn.execute_batch(MIGRATION_SQL)
            .map_err(|e| format!("failed running sync sqlite migrations: {e}"))?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn get_device(&self, device_id: &str) -> Result<Option<PairedDevice>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        query_device_row(&guard, device_id)
    }

    pub fn update_last_seen(&self, device_id: &str, now_ms: i64) -> Result<(), String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        guard
            .execute(
                "UPDATE paired_devices SET last_seen_at_ms = ?1 WHERE device_id = ?2",
                params![now_ms, device_id],
            )
            .map_err(|e| format!("failed updating last_seen_at_ms: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_vault_and_device(
        &self,
        vault_id: &str,
        owner_pubkey: &str,
        device_id: &str,
        device_pubkey: &str,
        device_name: &str,
        platform: &str,
        membership_cert_json: &str,
        now_ms: i64,
    ) -> Result<Vec<String>, SyncStoreError> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| SyncStoreError::Internal("sync store mutex poisoned".to_string()))?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| SyncStoreError::Internal(format!("failed starting tx: {e}")))?;

        let existing_owner: Option<String> = tx
            .query_row(
                "SELECT owner_pubkey FROM vault_owners WHERE vault_id = ?1",
                params![vault_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| SyncStoreError::Internal(format!("failed querying vault_owners: {e}")))?;

        if let Some(existing) = existing_owner {
            if existing != owner_pubkey {
                return Err(SyncStoreError::VaultOwnerMismatch);
            }
        }

        tx.execute(
            "INSERT OR IGNORE INTO vault_owners (vault_id, owner_pubkey, created_at_ms) VALUES (?1, ?2, ?3)",
            params![vault_id, owner_pubkey, now_ms],
        )
        .map_err(|e| SyncStoreError::Internal(format!("failed inserting vault_owners: {e}")))?;

        let existing_device = query_device_row(&tx, device_id)
            .map_err(SyncStoreError::Internal)?;

        let mut merged_scopes = Vec::new();
        if let Some(ref dev) = existing_device {
            if dev.revoked_at_ms.is_none() && dev.device_pubkey == device_pubkey {
                for scope in &dev.scopes {
                    if !merged_scopes.contains(scope) {
                        merged_scopes.push(scope.clone());
                    }
                }
            }
        }
        for required in ["inference", "yanmo.sync"] {
            if !merged_scopes.iter().any(|s| s == required) {
                merged_scopes.push(required.to_string());
            }
        }

        let paired_at_ms = existing_device
            .as_ref()
            .filter(|d| d.revoked_at_ms.is_none() && d.device_pubkey == device_pubkey)
            .map(|d| d.paired_at_ms)
            .unwrap_or(now_ms);

        let scopes_json = serde_json::to_string(&merged_scopes)
            .map_err(|e| SyncStoreError::Internal(format!("failed serializing scopes: {e}")))?;

        tx.execute(
            "INSERT INTO paired_devices (
                device_id, device_pubkey, device_name, platform, scopes_json,
                vault_id, membership_cert_json, paired_at_ms, last_seen_at_ms, revoked_at_ms
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, NULL)
             ON CONFLICT(device_id) DO UPDATE SET
                device_pubkey = excluded.device_pubkey,
                device_name = excluded.device_name,
                platform = excluded.platform,
                scopes_json = excluded.scopes_json,
                vault_id = excluded.vault_id,
                membership_cert_json = excluded.membership_cert_json,
                paired_at_ms = excluded.paired_at_ms,
                last_seen_at_ms = excluded.last_seen_at_ms,
                revoked_at_ms = NULL",
            params![
                device_id,
                device_pubkey,
                device_name,
                platform,
                scopes_json,
                vault_id,
                membership_cert_json,
                paired_at_ms,
                now_ms
            ],
        )
        .map_err(|e| SyncStoreError::Internal(format!("failed upserting paired_devices: {e}")))?;

        tx.commit()
            .map_err(|e| SyncStoreError::Internal(format!("failed committing vault register: {e}")))?;
        Ok(merged_scopes)
    }

    pub fn upsert_redeemed_device(
        &self,
        device_id: &str,
        device_pubkey: &str,
        device_name: &str,
        platform: &str,
        now_ms: i64,
    ) -> Result<Vec<String>, String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("failed starting redeem tx: {e}"))?;

        let existing = query_device_row(&tx, device_id)?;
        let preserve_existing = existing
            .as_ref()
            .filter(|d| d.revoked_at_ms.is_none() && d.device_pubkey == device_pubkey);

        let (scopes, vault_id, membership_cert_json, paired_at_ms) = if let Some(dev) = preserve_existing {
            let mut scopes = dev.scopes.clone();
            if !scopes.iter().any(|s| s == "inference") {
                scopes.insert(0, "inference".to_string());
            }
            (
                scopes,
                dev.vault_id.clone(),
                dev.membership_cert_json.clone(),
                dev.paired_at_ms,
            )
        } else {
            (vec!["inference".to_string()], None, None, now_ms)
        };

        let scopes_json =
            serde_json::to_string(&scopes).map_err(|e| format!("failed serializing scopes: {e}"))?;

        tx.execute(
            "INSERT INTO paired_devices (
                device_id, device_pubkey, device_name, platform, scopes_json,
                vault_id, membership_cert_json, paired_at_ms, last_seen_at_ms, revoked_at_ms
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, NULL)
             ON CONFLICT(device_id) DO UPDATE SET
                device_pubkey = excluded.device_pubkey,
                device_name = excluded.device_name,
                platform = excluded.platform,
                scopes_json = excluded.scopes_json,
                vault_id = excluded.vault_id,
                membership_cert_json = excluded.membership_cert_json,
                paired_at_ms = excluded.paired_at_ms,
                last_seen_at_ms = excluded.last_seen_at_ms,
                revoked_at_ms = NULL",
            params![
                device_id,
                device_pubkey,
                device_name,
                platform,
                scopes_json,
                vault_id,
                membership_cert_json,
                paired_at_ms,
                now_ms
            ],
        )
        .map_err(|e| format!("failed upserting redeemed device: {e}"))?;

        tx.commit()
            .map_err(|e| format!("failed committing redeemed device: {e}"))?;
        Ok(scopes)
    }

    pub fn list_devices(
        &self,
        filter_vault_id: Option<&str>,
        filter_device_id: Option<&str>,
    ) -> Result<Vec<PairedDevice>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;

        let (sql, bind_val): (&str, Option<&str>) = if let Some(vid) = filter_vault_id {
            (
                "SELECT device_id, device_pubkey, device_name, platform, scopes_json, vault_id,
                        membership_cert_json, paired_at_ms, last_seen_at_ms, revoked_at_ms
                 FROM paired_devices
                 WHERE vault_id = ?1
                 ORDER BY paired_at_ms ASC, device_id ASC",
                Some(vid),
            )
        } else if let Some(did) = filter_device_id {
            (
                "SELECT device_id, device_pubkey, device_name, platform, scopes_json, vault_id,
                        membership_cert_json, paired_at_ms, last_seen_at_ms, revoked_at_ms
                 FROM paired_devices
                 WHERE device_id = ?1
                 ORDER BY paired_at_ms ASC, device_id ASC",
                Some(did),
            )
        } else {
            (
                "SELECT device_id, device_pubkey, device_name, platform, scopes_json, vault_id,
                        membership_cert_json, paired_at_ms, last_seen_at_ms, revoked_at_ms
                 FROM paired_devices
                 ORDER BY paired_at_ms ASC, device_id ASC",
                None,
            )
        };

        let mut stmt = guard
            .prepare(sql)
            .map_err(|e| format!("failed preparing list_devices query: {e}"))?;

        let rows = if let Some(val) = bind_val {
            stmt.query_map(params![val], map_paired_device_row)
        } else {
            stmt.query_map([], map_paired_device_row)
        }
        .map_err(|e| format!("failed executing list_devices query: {e}"))?;

        let mut devices = Vec::new();
        for row in rows {
            devices.push(row.map_err(|e| format!("failed reading device row: {e}"))?);
        }
        Ok(devices)
    }

    pub fn patch_device(
        &self,
        device_id: &str,
        device_name: Option<&str>,
        scopes: Option<&[String]>,
    ) -> Result<Option<PairedDevice>, String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("failed starting patch_device tx: {e}"))?;

        let Some(existing) = query_device_row(&tx, device_id)? else {
            return Ok(None);
        };

        let next_name = device_name.unwrap_or(&existing.device_name);
        let next_scopes = scopes.unwrap_or(&existing.scopes);
        let next_scopes_json = serde_json::to_string(next_scopes)
            .map_err(|e| format!("failed serializing scopes: {e}"))?;

        tx.execute(
            "UPDATE paired_devices SET device_name = ?1, scopes_json = ?2 WHERE device_id = ?3",
            params![next_name, next_scopes_json, device_id],
        )
        .map_err(|e| format!("failed updating paired_devices: {e}"))?;

        let updated = query_device_row(&tx, device_id)?;
        tx.commit()
            .map_err(|e| format!("failed committing patch_device: {e}"))?;
        Ok(updated)
    }

    pub fn revoke_device(&self, device_id: &str, now_ms: i64) -> Result<Option<i64>, String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("failed starting revoke_device tx: {e}"))?;

        let Some(existing) = query_device_row(&tx, device_id)? else {
            return Ok(None);
        };
        let revoked_at = existing.revoked_at_ms.unwrap_or(now_ms);
        if existing.revoked_at_ms.is_none() {
            tx.execute(
                "UPDATE paired_devices SET revoked_at_ms = ?1 WHERE device_id = ?2",
                params![revoked_at, device_id],
            )
            .map_err(|e| format!("failed revoking device: {e}"))?;
        }
        tx.commit()
            .map_err(|e| format!("failed committing revoke_device: {e}"))?;
        Ok(Some(revoked_at))
    }

    pub fn get_changes(
        &self,
        vault_id: &str,
        since_seq: i64,
        limit: usize,
    ) -> Result<(Vec<SyncChangeRecord>, i64, bool), String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        let fetch_limit = (limit as i64).saturating_add(1);
        let mut stmt = guard
            .prepare(
                "SELECT seq, collection, record_key, version_hlc, origin_device_id, deleted, ciphertext, updated_at_ms
                 FROM sync_records
                 WHERE vault_id = ?1 AND seq > ?2
                 ORDER BY seq ASC
                 LIMIT ?3",
            )
            .map_err(|e| format!("failed preparing get_changes: {e}"))?;

        let rows = stmt
            .query_map(params![vault_id, since_seq, fetch_limit], |row| {
                let ciphertext_bytes: Vec<u8> = row.get(6)?;
                let deleted_int: i64 = row.get(5)?;
                Ok(SyncChangeRecord {
                    seq: row.get(0)?,
                    collection: row.get(1)?,
                    record_key: row.get(2)?,
                    version_hlc: row.get(3)?,
                    origin_device_id: row.get(4)?,
                    deleted: deleted_int != 0,
                    ciphertext: URL_SAFE_NO_PAD.encode(ciphertext_bytes),
                    updated_at_ms: row.get(7)?,
                })
            })
            .map_err(|e| format!("failed executing get_changes: {e}"))?;

        let mut records = Vec::new();
        for r in rows {
            records.push(r.map_err(|e| format!("failed reading sync_record row: {e}"))?);
        }
        let has_more = records.len() > limit;
        if has_more {
            records.truncate(limit);
        }

        let latest_seq: i64 = guard
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) FROM sync_records WHERE vault_id = ?1",
                params![vault_id],
                |row| row.get(0),
            )
            .map_err(|e| format!("failed querying latest_seq: {e}"))?;

        Ok((records, latest_seq, has_more))
    }

    pub fn push_changes(
        &self,
        vault_id: &str,
        items: &[IncomingSyncChange],
        now_ms: i64,
    ) -> Result<(Vec<SyncPushResult>, i64), String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("failed starting push_changes tx: {e}"))?;

        let mut results = Vec::with_capacity(items.len());
        for item in items {
            let existing: Option<(i64, String)> = tx
                .query_row(
                    "SELECT seq, version_hlc FROM sync_records
                     WHERE vault_id = ?1 AND collection = ?2 AND record_key = ?3",
                    params![vault_id, item.collection, item.record_key],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
                .map_err(|e| format!("failed querying existing sync_record: {e}"))?;

            match existing {
                Some((existing_seq, existing_hlc)) => {
                    match item.version_hlc.as_bytes().cmp(existing_hlc.as_bytes()) {
                        std::cmp::Ordering::Greater => {
                            tx.execute(
                                "DELETE FROM sync_records
                                 WHERE vault_id = ?1 AND collection = ?2 AND record_key = ?3",
                                params![vault_id, item.collection, item.record_key],
                            )
                            .map_err(|e| format!("failed deleting superseded sync_record: {e}"))?;

                            tx.execute(
                                "INSERT INTO sync_records (
                                    vault_id, collection, record_key, version_hlc,
                                    origin_device_id, deleted, ciphertext, updated_at_ms
                                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                                params![
                                    vault_id,
                                    item.collection,
                                    item.record_key,
                                    item.version_hlc,
                                    item.origin_device_id,
                                    if item.deleted { 1i64 } else { 0i64 },
                                    item.ciphertext,
                                    now_ms
                                ],
                            )
                            .map_err(|e| format!("failed inserting updated sync_record: {e}"))?;

                            let new_seq = tx.last_insert_rowid();
                            results.push(SyncPushResult {
                                collection: item.collection.clone(),
                                record_key: item.record_key.clone(),
                                status: "applied",
                                seq: new_seq,
                                version_hlc: item.version_hlc.clone(),
                            });
                        }
                        std::cmp::Ordering::Equal => {
                            results.push(SyncPushResult {
                                collection: item.collection.clone(),
                                record_key: item.record_key.clone(),
                                status: "noop",
                                seq: existing_seq,
                                version_hlc: existing_hlc,
                            });
                        }
                        std::cmp::Ordering::Less => {
                            results.push(SyncPushResult {
                                collection: item.collection.clone(),
                                record_key: item.record_key.clone(),
                                status: "stale",
                                seq: existing_seq,
                                version_hlc: existing_hlc,
                            });
                        }
                    }
                }
                None => {
                    tx.execute(
                        "INSERT INTO sync_records (
                            vault_id, collection, record_key, version_hlc,
                            origin_device_id, deleted, ciphertext, updated_at_ms
                         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                        params![
                            vault_id,
                            item.collection,
                            item.record_key,
                            item.version_hlc,
                            item.origin_device_id,
                            if item.deleted { 1i64 } else { 0i64 },
                            item.ciphertext,
                            now_ms
                        ],
                    )
                    .map_err(|e| format!("failed inserting new sync_record: {e}"))?;

                    let new_seq = tx.last_insert_rowid();
                    results.push(SyncPushResult {
                        collection: item.collection.clone(),
                        record_key: item.record_key.clone(),
                        status: "applied",
                        seq: new_seq,
                        version_hlc: item.version_hlc.clone(),
                    });
                }
            }
        }

        let latest_seq: i64 = tx
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) FROM sync_records WHERE vault_id = ?1",
                params![vault_id],
                |row| row.get(0),
            )
            .map_err(|e| format!("failed querying latest_seq: {e}"))?;

        tx.commit()
            .map_err(|e| format!("failed committing push_changes: {e}"))?;

        Ok((results, latest_seq))
    }

    pub fn head_blob(&self, vault_id: &str, blob_id: &str) -> Result<Option<i64>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        guard
            .query_row(
                "SELECT size_bytes FROM sync_blobs WHERE vault_id = ?1 AND blob_id = ?2",
                params![vault_id, blob_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| format!("failed querying sync_blob size: {e}"))
    }

    pub fn put_blob(
        &self,
        vault_id: &str,
        blob_id: &str,
        ciphertext: &[u8],
        now_ms: i64,
    ) -> Result<i64, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        let size_bytes = ciphertext.len() as i64;
        guard
            .execute(
                "INSERT INTO sync_blobs (vault_id, blob_id, size_bytes, ciphertext, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(vault_id, blob_id) DO UPDATE SET
                    size_bytes = excluded.size_bytes,
                    ciphertext = excluded.ciphertext,
                    created_at_ms = excluded.created_at_ms",
                params![vault_id, blob_id, size_bytes, ciphertext, now_ms],
            )
            .map_err(|e| format!("failed putting sync_blob: {e}"))?;
        Ok(size_bytes)
    }

    pub fn get_blob(&self, vault_id: &str, blob_id: &str) -> Result<Option<Vec<u8>>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "sync store mutex poisoned".to_string())?;
        guard
            .query_row(
                "SELECT ciphertext FROM sync_blobs WHERE vault_id = ?1 AND blob_id = ?2",
                params![vault_id, blob_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| format!("failed reading sync_blob: {e}"))
    }
}

fn query_device_row(conn: &Connection, device_id: &str) -> Result<Option<PairedDevice>, String> {
    conn.query_row(
        "SELECT device_id, device_pubkey, device_name, platform, scopes_json, vault_id,
                membership_cert_json, paired_at_ms, last_seen_at_ms, revoked_at_ms
         FROM paired_devices
         WHERE device_id = ?1",
        params![device_id],
        map_paired_device_row,
    )
    .optional()
    .map_err(|e| format!("failed querying paired_device: {e}"))
}

fn map_paired_device_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<PairedDevice> {
    let scopes_json: String = row.get(4)?;
    let scopes: Vec<String> = serde_json::from_str(&scopes_json).unwrap_or_default();
    Ok(PairedDevice {
        device_id: row.get(0)?,
        device_pubkey: row.get(1)?,
        device_name: row.get(2)?,
        platform: row.get(3)?,
        scopes,
        vault_id: row.get(5)?,
        membership_cert_json: row.get(6)?,
        paired_at_ms: row.get(7)?,
        last_seen_at_ms: row.get(8)?,
        revoked_at_ms: row.get(9)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn opens_sqlite_with_0600_and_enforces_vault_owner_and_hlc_seq() {
        let dir = std::env::temp_dir().join(format!("acpm-sync-store-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("sync.db");

        let store = SyncStore::open(&db_path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let scopes = store
            .register_vault_and_device(
                "vault-1",
                "owner-pub-1",
                "dev-1",
                "dev-pub-1",
                "MacBook",
                "macos",
                "{}",
                1000,
            )
            .unwrap();
        assert_eq!(scopes, vec!["inference", "yanmo.sync"]);

        let mismatch = store.register_vault_and_device(
            "vault-1",
            "owner-pub-OTHER",
            "dev-2",
            "dev-pub-2",
            "Pixel",
            "android",
            "{}",
            1001,
        );
        assert_eq!(mismatch, Err(SyncStoreError::VaultOwnerMismatch));

        let (res1, latest1) = store
            .push_changes(
                "vault-1",
                &[IncomingSyncChange {
                    collection: "lexicon".to_string(),
                    record_key: "entry-1".to_string(),
                    version_hlc: "0002-a".to_string(),
                    origin_device_id: "dev-1".to_string(),
                    deleted: false,
                    ciphertext: b"cipher-2".to_vec(),
                }],
                2000,
            )
            .unwrap();
        assert_eq!(res1[0].status, "applied");
        assert_eq!(latest1, 1);

        let (res2, latest2) = store
            .push_changes(
                "vault-1",
                &[
                    IncomingSyncChange {
                        collection: "lexicon".to_string(),
                        record_key: "entry-1".to_string(),
                        version_hlc: "0002-a".to_string(),
                        origin_device_id: "dev-1".to_string(),
                        deleted: false,
                        ciphertext: b"cipher-2".to_vec(),
                    },
                    IncomingSyncChange {
                        collection: "lexicon".to_string(),
                        record_key: "entry-1".to_string(),
                        version_hlc: "0001-a".to_string(),
                        origin_device_id: "dev-1".to_string(),
                        deleted: false,
                        ciphertext: b"cipher-1".to_vec(),
                    },
                ],
                2001,
            )
            .unwrap();
        assert_eq!(res2[0].status, "noop");
        assert_eq!(res2[1].status, "stale");
        assert_eq!(latest2, 1);

        let (res3, latest3) = store
            .push_changes(
                "vault-1",
                &[IncomingSyncChange {
                    collection: "lexicon".to_string(),
                    record_key: "entry-1".to_string(),
                    version_hlc: "0003-a".to_string(),
                    origin_device_id: "dev-1".to_string(),
                    deleted: false,
                    ciphertext: b"cipher-3".to_vec(),
                }],
                2002,
            )
            .unwrap();
        assert_eq!(res3[0].status, "applied");
        assert_eq!(res3[0].seq, 2);
        assert_eq!(latest3, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
