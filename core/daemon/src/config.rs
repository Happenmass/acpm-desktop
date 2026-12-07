use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use acpm_protocol::{BudgetTier, PinPolicy};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelOverrideConfig {
    #[serde(default)]
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_enabled: Option<bool>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub idle_timeout_sec: Option<u64>,
    #[serde(default)]
    pub pin_policy: Option<PinPolicy>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DaemonFileConfig {
    #[serde(default)]
    pub budget_tier: Option<BudgetTier>,
    #[serde(default)]
    pub budget_override_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_proxy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_check_model_updates: Option<bool>,
    #[serde(default)]
    pub runtime_overrides: BTreeMap<String, PathBuf>,
    #[serde(default)]
    pub model_overrides: BTreeMap<String, ModelOverrideConfig>,
    // Legacy fields kept readable for backward compatibility with older config.json files.
    #[serde(default, skip_serializing)]
    pub worker_mlx_bin: Option<PathBuf>,
    #[serde(default, skip_serializing)]
    pub worker_speech_bin: Option<PathBuf>,
    #[serde(default, skip_serializing)]
    pub worker_sam2_script: Option<PathBuf>,
    #[serde(default, skip_serializing)]
    pub sam2_python: Option<PathBuf>,
}

impl DaemonFileConfig {
    pub fn load_if_exists(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        let mut parsed: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse config {}: {e}", path.display()))?;
        parsed.fold_legacy_runtime_fields();
        Ok(parsed)
    }

    pub fn fold_legacy_runtime_fields(&mut self) {
        if let Some(p) = self.worker_mlx_bin.take() {
            self.runtime_overrides
                .entry("mlx-swift".to_string())
                .or_insert(p);
        }
        if let Some(p) = self.worker_speech_bin.take() {
            self.runtime_overrides
                .entry("onnx-cpu".to_string())
                .or_insert(p);
        }
        if let Some(p) = self.sam2_python.take() {
            self.runtime_overrides
                .entry("python-torch".to_string())
                .or_insert(p);
        }
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating config dir {}: {e}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        let payload = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("failed serializing config: {e}"))?;
        std::fs::write(&tmp, payload)
            .map_err(|e| format!("failed writing temp config {}: {e}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("failed replacing config {}: {e}", path.display()))?;
        Ok(())
    }
}

/// Parses `--model-path` arguments formatted as `<model_id>=<dir>` or `<model_id>:<quant>=<dir>`.
pub fn parse_model_path_arg(raw: &str) -> Result<(String, Option<String>, PathBuf), String> {
    let (lhs, rhs) = raw
        .split_once('=')
        .ok_or_else(|| format!("expected '<model_id>[:<quant>]=<path>', got '{raw}'"))?;
    let path_str = rhs.trim();
    if path_str.is_empty() {
        return Err(format!("empty model path in '{raw}'"));
    }
    let lhs_trimmed = lhs.trim();
    let (model_id, quant) = match lhs_trimmed.split_once(':') {
        Some((id, q)) => {
            let id = id.trim();
            let q = q.trim();
            if id.is_empty() || q.is_empty() {
                return Err(format!("invalid model selector '{lhs_trimmed}' in '{raw}'"));
            }
            (id.to_string(), Some(q.to_string()))
        }
        None => {
            if lhs_trimmed.is_empty() {
                return Err(format!("empty model_id in '{raw}'"));
            }
            (lhs_trimmed.to_string(), None)
        }
    };
    Ok((model_id, quant, PathBuf::from(path_str)))
}

/// Parses `--runtime-path` arguments formatted as `<runtime_id>=<path>`.
pub fn parse_runtime_path_arg(raw: &str) -> Result<(String, PathBuf), String> {
    let (lhs, rhs) = raw
        .split_once('=')
        .ok_or_else(|| format!("expected '<runtime_id>=<path>', got '{raw}'"))?;
    let id = lhs.trim();
    let path = rhs.trim();
    if id.is_empty() || path.is_empty() {
        return Err(format!("invalid runtime path override '{raw}'"));
    }
    Ok((id.to_string(), PathBuf::from(path)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_path_and_runtime_path_arguments() {
        let (id, q, p) = parse_model_path_arg("yanmo-correct-4b-cot=/tmp/llm").unwrap();
        assert_eq!(id, "yanmo-correct-4b-cot");
        assert_eq!(q, None);
        assert_eq!(p, PathBuf::from("/tmp/llm"));

        let (id2, q2, p2) = parse_model_path_arg("qwen3-tts-1.7b:bf16=/tmp/tts").unwrap();
        assert_eq!(id2, "qwen3-tts-1.7b");
        assert_eq!(q2.as_deref(), Some("bf16"));
        assert_eq!(p2, PathBuf::from("/tmp/tts"));

        let (rt_id, rt_p) = parse_runtime_path_arg("python-torch=/opt/torch/bin/python").unwrap();
        assert_eq!(rt_id, "python-torch");
        assert_eq!(rt_p, PathBuf::from("/opt/torch/bin/python"));

        assert!(parse_model_path_arg("broken").is_err());
        assert!(parse_model_path_arg("model:=").is_err());
        assert!(parse_runtime_path_arg("broken").is_err());
    }

    #[test]
    fn round_trips_model_override_mtp_path_in_daemon_config() {
        let mut cfg = DaemonFileConfig::default();
        cfg.model_overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            ModelOverrideConfig {
                quant: Some("8bit".to_string()),
                path: PathBuf::from("/tmp/style-v17-mlx8"),
                mtp_path: Some(PathBuf::from("/tmp/mtp-v17-bf16")),
                ..Default::default()
            },
        );
        let json = serde_json::to_string(&cfg).unwrap();
        let parsed: DaemonFileConfig = serde_json::from_str(&json).unwrap();
        let entry = parsed.model_overrides.get("yanmo-correct-4b-cot").unwrap();
        assert_eq!(entry.path, PathBuf::from("/tmp/style-v17-mlx8"));
        assert_eq!(entry.mtp_path.as_deref(), Some(Path::new("/tmp/mtp-v17-bf16")));
    }
}
