use acpm_protocol::{
    ModelVariant, RuntimeKind, RuntimeSetupPhase, RuntimeStatusInfo, UpdateRuntimeConfigRequest,
    WorkerMode,
};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::process::Command;

pub const RUNTIME_MLX_SWIFT: &str = "mlx-swift";
pub const RUNTIME_ONNX_CPU: &str = "onnx-cpu";
pub const RUNTIME_PYTHON_TORCH: &str = "python-torch";

#[derive(Debug, Clone)]
pub struct WorkerLaunchSpec {
    pub mode: WorkerMode,
    pub model_id: String,
    pub model_dir: PathBuf,
    pub mtp_dir: Option<PathBuf>,
    pub kv_cache_slots: Option<usize>,
    pub ipc_path: PathBuf,
    pub auth_token_env: String,
    pub auth_token: String,
    pub memory_limit_mb: u64,
    pub threads: usize,
}

#[derive(Debug, Clone)]
pub struct RuntimeLaunchError {
    pub code: &'static str,
    pub message: String,
}

#[derive(Debug, Default, Clone)]
struct SetupState {
    phase: RuntimeSetupPhase,
    message: Option<String>,
    error: Option<String>,
}

struct RuntimeRegistryInner {
    data_dir: PathBuf,
    cli_overrides: BTreeMap<String, PathBuf>,
    file_overrides: RwLock<BTreeMap<String, PathBuf>>,
    worker_sam2_script_override: Option<PathBuf>,
    setup_states: Mutex<HashMap<String, SetupState>>,
}

#[derive(Clone)]
pub struct RuntimeRegistry {
    inner: Arc<RuntimeRegistryInner>,
}

#[derive(Debug, Default, Deserialize)]
struct PythonProbePayload {
    #[serde(default)]
    torch: Option<String>,
    #[serde(default)]
    transformers: Option<String>,
    #[serde(default)]
    device: Option<String>,
}

struct PythonProbeOutcome {
    ready: bool,
    packages: BTreeMap<String, String>,
    device: Option<String>,
    error: Option<String>,
}

impl RuntimeRegistry {
    pub fn new(
        data_dir: PathBuf,
        cli_overrides: BTreeMap<String, PathBuf>,
        file_overrides: BTreeMap<String, PathBuf>,
        worker_sam2_script_override: Option<PathBuf>,
    ) -> Self {
        Self {
            inner: Arc::new(RuntimeRegistryInner {
                data_dir,
                cli_overrides,
                file_overrides: RwLock::new(file_overrides),
                worker_sam2_script_override,
                setup_states: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn file_overrides_snapshot(&self) -> BTreeMap<String, PathBuf> {
        self.inner.file_overrides.read().unwrap().clone()
    }

    pub fn supported_runtime_ids(&self) -> Vec<&'static str> {
        vec![RUNTIME_MLX_SWIFT, RUNTIME_ONNX_CPU, RUNTIME_PYTHON_TORCH]
    }

    pub fn resolve_executable(&self, runtime_id: &str) -> Option<PathBuf> {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        self.resolve_executable_with_home(runtime_id, home.as_deref())
    }

    pub fn resolve_executable_with_home(
        &self,
        runtime_id: &str,
        home_dir: Option<&Path>,
    ) -> Option<PathBuf> {
        let cli_ov = self.inner.cli_overrides.get(runtime_id).cloned();
        let file_ov = self
            .inner
            .file_overrides
            .read()
            .unwrap()
            .get(runtime_id)
            .cloned();

        match runtime_id {
            RUNTIME_MLX_SWIFT => find_binary_candidate(
                cli_ov,
                file_ov,
                &["ACPM_WORKER_MLX_BIN"],
                "acpm-worker-mlx",
                &[
                    "workers/macos-mlx/.build/release/acpm-worker-mlx",
                    "workers/macos-mlx/.build/arm64-apple-macosx/release/acpm-worker-mlx",
                    "workers/macos-mlx/.build/debug/acpm-worker-mlx",
                    "workers/macos-mlx/.build/arm64-apple-macosx/debug/acpm-worker-mlx",
                ],
            ),
            RUNTIME_ONNX_CPU => find_binary_candidate(
                cli_ov,
                file_ov,
                &["ACPM_WORKER_SPEECH_BIN"],
                "acpm-worker-speech",
                &[
                    "core/target/release/acpm-worker-speech",
                    "core/target/debug/acpm-worker-speech",
                    "target/release/acpm-worker-speech",
                    "target/debug/acpm-worker-speech",
                ],
            ),
            RUNTIME_PYTHON_TORCH => {
                if let Some(p) = cli_ov.filter(|p| p.is_file()) {
                    return Some(p);
                }
                for env_var in ["ACPM_RUNTIME_PYTHON_TORCH", "ACPM_SAM2_PYTHON"] {
                    if let Ok(raw) = std::env::var(env_var) {
                        let p = PathBuf::from(raw.trim());
                        if p.is_file() {
                            return Some(p);
                        }
                    }
                }
                if let Some(p) = file_ov.filter(|p| p.is_file()) {
                    return Some(p);
                }
                let managed_new = venv_python_path(&managed_venv_dir(&self.inner.data_dir, runtime_id));
                if managed_new.is_file() {
                    return Some(managed_new);
                }
                let managed_legacy = venv_python_path(&self.inner.data_dir.join("venvs").join("sam2"));
                if managed_legacy.is_file() {
                    return Some(managed_legacy);
                }
                if let Some(home) = home_dir {
                    let legacy_torch = venv_python_path(&home.join("uvenvs").join("torch"));
                    if legacy_torch.is_file() {
                        return Some(legacy_torch);
                    }
                }
                None
            }
            _ => cli_ov
                .filter(|p| p.is_file())
                .or_else(|| file_ov.filter(|p| p.is_file())),
        }
    }

    pub fn build_launch_command(
        &self,
        variant: &ModelVariant,
        spec: &WorkerLaunchSpec,
    ) -> Result<Command, RuntimeLaunchError> {
        let runtime_id = variant.effective_runtime_id();
        let mode_arg = match spec.mode {
            WorkerMode::Llm => "llm",
            WorkerMode::Asr => "asr",
            WorkerMode::Tts => "tts",
            WorkerMode::Speech => "speech",
            WorkerMode::Shot => "shot",
            WorkerMode::Segment => "segment",
        };

        let mut cmd = match runtime_id {
            RUNTIME_MLX_SWIFT => {
                let bin = self.resolve_executable(RUNTIME_MLX_SWIFT).ok_or_else(|| {
                    RuntimeLaunchError {
                        code: "WORKER_BINARY_NOT_FOUND",
                        message: "Could not locate acpm-worker-mlx executable.".to_string(),
                    }
                })?;
                Command::new(bin)
            }
            RUNTIME_ONNX_CPU => {
                let bin = self.resolve_executable(RUNTIME_ONNX_CPU).ok_or_else(|| {
                    RuntimeLaunchError {
                        code: "SPEECH_WORKER_BINARY_NOT_FOUND",
                        message: "Could not locate acpm-worker-speech executable.".to_string(),
                    }
                })?;
                let mut c = Command::new(bin);
                if let Some(lib_dir) = resolve_sherpa_lib_dir() {
                    c.env("ACPM_SHERPA_LIB_DIR", lib_dir);
                }
                c
            }
            RUNTIME_PYTHON_TORCH => {
                let script = self
                    .resolve_python_worker_script(spec.mode)
                    .ok_or_else(|| RuntimeLaunchError {
                        code: "RUNTIME_WORKER_SCRIPT_NOT_FOUND",
                        message: format!(
                            "Could not locate Python worker script for runtime '{runtime_id}' ({mode_arg})."
                        ),
                    })?;
                let python_bin = self.resolve_executable(RUNTIME_PYTHON_TORCH).ok_or_else(|| {
                    RuntimeLaunchError {
                        code: "RUNTIME_NOT_READY",
                        message: "Python PyTorch runtime is not configured or installed. Run POST /v1/system/runtimes/python-torch/setup or bind an interpreter path.".to_string(),
                    }
                })?;
                let mut c = Command::new(python_bin);
                c.arg("-u").arg(script);
                c
            }
            other => {
                let bin = self.resolve_executable(other).ok_or_else(|| RuntimeLaunchError {
                    code: "UNSUPPORTED_RUNTIME",
                    message: format!("Runtime '{other}' is not installed or supported on this host."),
                })?;
                Command::new(bin)
            }
        };

        cmd.arg("--mode")
            .arg(mode_arg)
            .arg("--model-id")
            .arg(&spec.model_id)
            .arg("--model-dir")
            .arg(&spec.model_dir);
        if spec.mode == WorkerMode::Llm && runtime_id == RUNTIME_MLX_SWIFT {
            if let Some(ref mtp_dir) = spec.mtp_dir {
                cmd.arg("--mtp-dir").arg(mtp_dir);
            }
            if let Some(slots) = spec.kv_cache_slots.filter(|&s| s > 0) {
                cmd.arg("--kv-cache-slots").arg(slots.to_string());
            }
        }
        cmd.arg("--ipc-path")
            .arg(&spec.ipc_path)
            .arg("--auth-token-env")
            .arg(&spec.auth_token_env)
            .arg("--memory-limit-mb")
            .arg(spec.memory_limit_mb.to_string())
            .arg("--threads")
            .arg(spec.threads.to_string())
            .env(&spec.auth_token_env, &spec.auth_token)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                Ok(())
            });
        }

        Ok(cmd)
    }

    pub async fn inspect_runtime(&self, runtime_id: &str) -> Option<RuntimeStatusInfo> {
        let exe = self.resolve_executable(runtime_id);
        let override_path = self
            .inner
            .file_overrides
            .read()
            .unwrap()
            .get(runtime_id)
            .map(|p| p.display().to_string());
        let setup_state = {
            let map = self.inner.setup_states.lock().unwrap();
            map.get(runtime_id).cloned().unwrap_or_default()
        };

        match runtime_id {
            RUNTIME_MLX_SWIFT => {
                let ready = exe.is_some();
                Some(RuntimeStatusInfo {
                    id: RUNTIME_MLX_SWIFT.to_string(),
                    display_name: "MLX Swift Native Worker (Apple Silicon)".to_string(),
                    kind: RuntimeKind::NativeBinary,
                    ready,
                    managed: true,
                    can_setup: false,
                    executable_path: exe.as_ref().map(|p| p.display().to_string()),
                    executable_override: override_path,
                    managed_dir: None,
                    uv_path: None,
                    device: Some("mlx".to_string()),
                    packages: BTreeMap::new(),
                    setup_phase: RuntimeSetupPhase::Idle,
                    setup_message: None,
                    error: if ready {
                        None
                    } else {
                        Some("未找到 acpm-worker-mlx 二进制".to_string())
                    },
                })
            }
            RUNTIME_ONNX_CPU => {
                let ort_dir = resolve_sherpa_lib_dir();
                let ready = exe.is_some() && ort_dir.is_some();
                let mut packages = BTreeMap::new();
                if let Some(ref d) = ort_dir {
                    packages.insert("onnxruntime".to_string(), d.display().to_string());
                }
                Some(RuntimeStatusInfo {
                    id: RUNTIME_ONNX_CPU.to_string(),
                    display_name: "ONNX Runtime CPU Worker (VAD / ASR / Shot)".to_string(),
                    kind: RuntimeKind::NativeBinary,
                    ready,
                    managed: true,
                    can_setup: false,
                    executable_path: exe.as_ref().map(|p| p.display().to_string()),
                    executable_override: override_path,
                    managed_dir: ort_dir.map(|d| d.display().to_string()),
                    uv_path: None,
                    device: Some("cpu".to_string()),
                    packages,
                    setup_phase: RuntimeSetupPhase::Idle,
                    setup_message: None,
                    error: if exe.is_none() {
                        Some("未找到 acpm-worker-speech 二进制".to_string())
                    } else if !ready {
                        Some("未找到 libonnxruntime 动态库".to_string())
                    } else {
                        None
                    },
                })
            }
            RUNTIME_PYTHON_TORCH => {
                let managed_dir = managed_venv_dir(&self.inner.data_dir, RUNTIME_PYTHON_TORCH);
                let managed_py = venv_python_path(&managed_dir);
                let legacy_managed_py =
                    venv_python_path(&self.inner.data_dir.join("venvs").join("sam2"));
                let managed = exe
                    .as_ref()
                    .map(|p| *p == managed_py || *p == legacy_managed_py)
                    .unwrap_or(false);
                let uv_path = resolve_uv_bin();
                let worker_script = self.resolve_python_worker_script(WorkerMode::Segment);

                let probe = match exe.as_ref() {
                    Some(py) => Some(probe_python_torch(py).await),
                    None => None,
                };
                let ready = probe.as_ref().map(|p| p.ready).unwrap_or(false)
                    && worker_script.is_some();
                let error = setup_state.error.or_else(|| {
                    if worker_script.is_none() {
                        Some("未找到 acpm_worker_sam2.py Worker 脚本".to_string())
                    } else if exe.is_none() {
                        Some("尚未配置或检测到 PyTorch Python 环境".to_string())
                    } else {
                        probe.as_ref().and_then(|p| p.error.clone())
                    }
                });

                Some(RuntimeStatusInfo {
                    id: RUNTIME_PYTHON_TORCH.to_string(),
                    display_name: "Python PyTorch Runtime (SAM 2.1 / MPS & CUDA)".to_string(),
                    kind: RuntimeKind::PythonVenv,
                    ready,
                    managed,
                    can_setup: true,
                    executable_path: exe.as_ref().map(|p| p.display().to_string()),
                    executable_override: override_path,
                    managed_dir: Some(managed_dir.display().to_string()),
                    uv_path: uv_path.map(|p| p.display().to_string()),
                    device: probe.as_ref().and_then(|p| p.device.clone()),
                    packages: probe.map(|p| p.packages).unwrap_or_default(),
                    setup_phase: setup_state.phase,
                    setup_message: setup_state.message,
                    error,
                })
            }
            _ => None,
        }
    }

    pub async fn list_runtimes(&self) -> Vec<RuntimeStatusInfo> {
        let mut out = Vec::new();
        for id in self.supported_runtime_ids() {
            if let Some(info) = self.inspect_runtime(id).await {
                out.push(info);
            }
        }
        out
    }

    pub async fn update_override(
        &self,
        runtime_id: &str,
        req: UpdateRuntimeConfigRequest,
    ) -> Result<RuntimeStatusInfo, String> {
        if !self.supported_runtime_ids().contains(&runtime_id) {
            return Err(format!("Unknown runtime '{runtime_id}'."));
        }

        if req.clear_override {
            self.inner.file_overrides.write().unwrap().remove(runtime_id);
        } else if let Some(raw_path) = req.executable_path {
            let trimmed = raw_path.trim();
            if trimmed.is_empty() {
                self.inner.file_overrides.write().unwrap().remove(runtime_id);
            } else {
                let path = PathBuf::from(trimmed);
                if !path.is_file() {
                    return Err(format!(
                        "Runtime executable '{trimmed}' does not exist or is not a file."
                    ));
                }
                self.inner
                    .file_overrides
                    .write()
                    .unwrap()
                    .insert(runtime_id.to_string(), path);
            }
        }

        self.inspect_runtime(runtime_id)
            .await
            .ok_or_else(|| format!("Unknown runtime '{runtime_id}'."))
    }

    pub async fn start_setup(&self, runtime_id: &str) -> Result<RuntimeStatusInfo, String> {
        if runtime_id != RUNTIME_PYTHON_TORCH {
            return Err(format!(
                "Runtime '{runtime_id}' is a native bundled runtime and does not support uv setup."
            ));
        }

        let already_installing = {
            let states = self.inner.setup_states.lock().unwrap();
            states
                .get(runtime_id)
                .map(|s| s.phase == RuntimeSetupPhase::Installing)
                .unwrap_or(false)
        };
        if already_installing {
            return self
                .inspect_runtime(runtime_id)
                .await
                .ok_or_else(|| format!("Unknown runtime '{runtime_id}'."));
        }

        let Some(uv_bin) = resolve_uv_bin() else {
            return Err(
                "Could not locate `uv` binary. Install `uv` (e.g. `brew install uv`) or bind an existing Python path."
                    .to_string(),
            );
        };

        let venv_dir = managed_venv_dir(&self.inner.data_dir, RUNTIME_PYTHON_TORCH);
        let req_path = self
            .resolve_python_worker_script(WorkerMode::Segment)
            .and_then(|s| s.parent().map(|p| p.join("requirements.txt")))
            .filter(|p| p.is_file());

        {
            let mut states = self.inner.setup_states.lock().unwrap();
            states.insert(
                runtime_id.to_string(),
                SetupState {
                    phase: RuntimeSetupPhase::Installing,
                    message: Some("正在创建托管 Python 环境并安装 PyTorch / Transformers…".to_string()),
                    error: None,
                },
            );
        }

        let inner = Arc::clone(&self.inner);
        let rt_id = runtime_id.to_string();
        tokio::spawn(async move {
            let res = run_uv_python_torch_setup(&uv_bin, &venv_dir, req_path.as_deref()).await;
            let mut states = inner.setup_states.lock().unwrap();
            let entry = states.entry(rt_id).or_default();
            match res {
                Ok(msg) => {
                    entry.phase = RuntimeSetupPhase::Ready;
                    entry.message = Some(msg);
                    entry.error = None;
                }
                Err(err) => {
                    entry.phase = RuntimeSetupPhase::Failed;
                    entry.message = Some("托管 Python 环境安装失败".to_string());
                    entry.error = Some(err);
                }
            }
        });

        self.inspect_runtime(runtime_id)
            .await
            .ok_or_else(|| format!("Unknown runtime '{runtime_id}'."))
    }

    pub fn resolve_python_worker_script(&self, mode: WorkerMode) -> Option<PathBuf> {
        match mode {
            WorkerMode::Segment => {
                if let Some(p) = self
                    .inner
                    .worker_sam2_script_override
                    .as_ref()
                    .filter(|p| p.is_file())
                {
                    return Some(p.clone());
                }
                find_binary_candidate(
                    None,
                    None,
                    &["ACPM_WORKER_SAM2_SCRIPT"],
                    "acpm_worker_sam2.py",
                    &[
                        "Contents/Resources/workers/sam2/acpm_worker_sam2.py",
                        "workers/python-sam2/acpm_worker_sam2.py",
                    ],
                )
                .or_else(find_bundled_sam2_script)
            }
            _ => None,
        }
    }
}

pub fn managed_venv_dir(data_dir: &Path, runtime_id: &str) -> PathBuf {
    data_dir.join("venvs").join(runtime_id)
}

pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(windows))]
    {
        venv_dir.join("bin").join("python")
    }
}

fn find_bundled_sam2_script() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let cand = exe
        .parent()?
        .parent()?
        .join("Resources/workers/sam2/acpm_worker_sam2.py");
    cand.is_file().then_some(cand)
}

fn find_binary_candidate(
    cli_override: Option<PathBuf>,
    file_override: Option<PathBuf>,
    env_vars: &[&str],
    exe_sibling_name: &str,
    rel_candidates: &[&str],
) -> Option<PathBuf> {
    if let Some(path) = cli_override.filter(|p| p.is_file()) {
        return Some(path);
    }
    for env_var in env_vars {
        if let Ok(env_path) = std::env::var(env_var) {
            let p = PathBuf::from(env_path.trim());
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Some(path) = file_override.filter(|p| p.is_file()) {
        return Some(path);
    }

    let mut search_roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let sibling = exe_dir.join(exe_sibling_name);
            if sibling.is_file() {
                return Some(sibling);
            }
            for ancestor in exe_dir.ancestors().take(6) {
                search_roots.push(ancestor.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(5) {
            search_roots.push(ancestor.to_path_buf());
        }
    }

    for root in search_roots {
        for rel in rel_candidates {
            let candidate = root.join(rel);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

pub fn resolve_sherpa_lib_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("ACPM_SHERPA_LIB_DIR") {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            return Some(p);
        }
    }

    let mut search_roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let bundled = exe_dir.join("../Frameworks");
            if bundled.join("libonnxruntime.dylib").is_file()
                || bundled.join("libonnxruntime.so").is_file()
            {
                return Some(bundled);
            }
        }
        for ancestor in exe.ancestors().take(6) {
            search_roots.push(ancestor.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(4) {
            search_roots.push(ancestor.to_path_buf());
        }
    }

    for root in search_roots {
        let cand = root.join(".cache/sherpa-onnx/v2.0.3/lib");
        if cand.join("libonnxruntime.dylib").is_file() || cand.join("libonnxruntime.so").is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn resolve_uv_bin() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("ACPM_UV_BIN") {
        let p = PathBuf::from(raw.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(if cfg!(windows) { "uv.exe" } else { "uv" });
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        for rel in [".local/bin/uv", ".cargo/bin/uv"] {
            let cand = home.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for sys_cand in ["/opt/homebrew/bin/uv", "/usr/local/bin/uv"] {
        let p = PathBuf::from(sys_cand);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

async fn probe_python_torch(python_path: &Path) -> PythonProbeOutcome {
    const PROBE_CODE: &str = r#"import json, numpy, torch, transformers; dev='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'); print(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, 'device': dev}))"#;

    let mut cmd = Command::new(python_path);
    cmd.arg("-c")
        .arg(PROBE_CODE)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = match tokio::time::timeout(Duration::from_secs(12), cmd.output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => {
            return PythonProbeOutcome {
                ready: false,
                packages: BTreeMap::new(),
                device: None,
                error: Some(format!("Failed executing {}: {err}", python_path.display())),
            };
        }
        Err(_) => {
            return PythonProbeOutcome {
                ready: false,
                packages: BTreeMap::new(),
                device: None,
                error: Some(format!(
                    "Timed out probing Python environment at {}",
                    python_path.display()
                )),
            };
        }
    };

    if !output.status.success() {
        let stderr_txt = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let tail = stderr_txt
            .lines()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        return PythonProbeOutcome {
            ready: false,
            packages: BTreeMap::new(),
            device: None,
            error: Some(if tail.is_empty() {
                format!("Python probe exited with {}", output.status)
            } else {
                tail
            }),
        };
    }

    let stdout_txt = String::from_utf8_lossy(&output.stdout);
    let last_line = stdout_txt.lines().last().unwrap_or("").trim();
    match serde_json::from_str::<PythonProbePayload>(last_line) {
        Ok(parsed) => {
            let mut packages = BTreeMap::new();
            if let Some(t) = parsed.torch {
                packages.insert("torch".to_string(), t);
            }
            if let Some(tr) = parsed.transformers {
                packages.insert("transformers".to_string(), tr);
            }
            PythonProbeOutcome {
                ready: true,
                packages,
                device: parsed.device,
                error: None,
            }
        }
        Err(err) => PythonProbeOutcome {
            ready: false,
            packages: BTreeMap::new(),
            device: None,
            error: Some(format!("Invalid probe JSON: {err}")),
        },
    }
}

async fn run_uv_python_torch_setup(
    uv_bin: &Path,
    venv_dir: &Path,
    requirements_path: Option<&Path>,
) -> Result<String, String> {
    if let Some(parent) = venv_dir.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating venv parent {}: {e}", parent.display()))?;
    }

    let venv_python = venv_python_path(venv_dir);
    if !venv_python.is_file() {
        let try_312 = Command::new(uv_bin)
            .arg("venv")
            .arg(venv_dir)
            .arg("--python")
            .arg("3.12")
            .output()
            .await
            .map_err(|e| format!("Failed invoking uv venv: {e}"))?;
        if !try_312.status.success() {
            let fallback = Command::new(uv_bin)
                .arg("venv")
                .arg(venv_dir)
                .output()
                .await
                .map_err(|e| format!("Failed invoking uv venv fallback: {e}"))?;
            if !fallback.status.success() {
                let err = String::from_utf8_lossy(&fallback.stderr).trim().to_string();
                return Err(format!("`uv venv` failed: {err}"));
            }
        }
    }

    let mut pip_cmd = Command::new(uv_bin);
    pip_cmd
        .arg("pip")
        .arg("install")
        .arg("--python")
        .arg(&venv_python);
    if let Some(req) = requirements_path.filter(|p| p.is_file()) {
        pip_cmd.arg("-r").arg(req);
    } else {
        pip_cmd.args(["torch>=2.5", "transformers>=4.56", "numpy>=1.26", "pillow>=10.0"]);
    }

    let pip_out = pip_cmd
        .output()
        .await
        .map_err(|e| format!("Failed running `uv pip install`: {e}"))?;
    if !pip_out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&pip_out.stderr).trim().to_string();
        let tail = stderr_txt
            .lines()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!("`uv pip install` failed:\n{tail}"));
    }

    let probe = probe_python_torch(&venv_python).await;
    if !probe.ready {
        return Err(probe
            .error
            .unwrap_or_else(|| "Environment verification failed after install.".to_string()));
    }

    Ok(format!(
        "Python PyTorch 环境就绪（torch {} / transformers {} / {}）",
        probe.packages.get("torch").map(String::as_str).unwrap_or("?"),
        probe
            .packages
            .get("transformers")
            .map(String::as_str)
            .unwrap_or("?"),
        probe.device.as_deref().unwrap_or("cpu"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use acpm_registry::ModelRegistry;
    use uuid::Uuid;

    #[test]
    fn resolves_python_torch_precedence_and_builds_launch_commands_by_runtime_id() {
        let root = std::env::temp_dir().join(format!("acpm-rt-test-{}", Uuid::new_v4()));
        let data_dir = root.join("data");
        let home_dir = root.join("home");
        let legacy_py = venv_python_path(&home_dir.join("uvenvs").join("torch"));
        let managed_py = venv_python_path(&managed_venv_dir(&data_dir, RUNTIME_PYTHON_TORCH));
        let override_py = root.join("override_python");
        let cli_py = root.join("cli_python");
        for p in [&legacy_py, &managed_py, &override_py, &cli_py] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"py").unwrap();
        }

        let reg_auto = RuntimeRegistry::new(data_dir.clone(), BTreeMap::new(), BTreeMap::new(), None);
        assert_eq!(
            reg_auto.resolve_executable_with_home(RUNTIME_PYTHON_TORCH, Some(&home_dir)),
            Some(managed_py.clone())
        );
        std::fs::remove_file(&managed_py).unwrap();
        assert_eq!(
            reg_auto.resolve_executable_with_home(RUNTIME_PYTHON_TORCH, Some(&home_dir)),
            Some(legacy_py)
        );

        let mut file_ov = BTreeMap::new();
        file_ov.insert(RUNTIME_PYTHON_TORCH.to_string(), override_py.clone());
        let reg_file = RuntimeRegistry::new(data_dir.clone(), BTreeMap::new(), file_ov.clone(), None);
        assert_eq!(
            reg_file.resolve_executable_with_home(RUNTIME_PYTHON_TORCH, Some(&home_dir)),
            Some(override_py)
        );

        let mut cli_ov = BTreeMap::new();
        cli_ov.insert(RUNTIME_PYTHON_TORCH.to_string(), cli_py.clone());
        let script = root.join("worker.py");
        std::fs::write(&script, b"print('hi')").unwrap();
        let reg_cli = RuntimeRegistry::new(data_dir, cli_ov, file_ov, Some(script.clone()));
        assert_eq!(
            reg_cli.resolve_executable_with_home(RUNTIME_PYTHON_TORCH, Some(&home_dir)),
            Some(cli_py.clone())
        );

        let registry = ModelRegistry::embedded_default().unwrap();
        let (_, sam2_variant) = registry
            .resolve_variant("video-seg-sam2.1-large", "darwin-arm64", None)
            .unwrap();
        let cmd = reg_cli
            .build_launch_command(
                sam2_variant,
                &WorkerLaunchSpec {
                    mode: WorkerMode::Segment,
                    model_id: "video-seg-sam2.1-large".to_string(),
                    model_dir: root.join("weights"),
                    mtp_dir: None,
                    kv_cache_slots: None,
                    ipc_path: root.join("w.sock"),
                    auth_token_env: "ACPM_WORKER_TOKEN".to_string(),
                    auth_token: "tok".to_string(),
                    memory_limit_mb: 4096,
                    threads: 4,
                },
            )
            .unwrap();
        let std_cmd = cmd.as_std();
        assert_eq!(std_cmd.get_program(), cli_py.as_os_str());
        let args: Vec<String> = std_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args[0], "-u");
        assert_eq!(args[1], script.display().to_string());
        assert!(args.windows(2).any(|w| w == ["--mode", "segment"]));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_launch_command_passes_mtp_dir_only_for_llm() {
        let root = std::env::temp_dir().join(format!("acpm-rt-mtp-{}", Uuid::new_v4()));
        let data_dir = root.join("data");
        let mlx_bin = root.join("acpm-worker-mlx");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::write(&mlx_bin, b"bin").unwrap();

        let mut cli_overrides = BTreeMap::new();
        cli_overrides.insert(RUNTIME_MLX_SWIFT.to_string(), mlx_bin);
        let reg = RuntimeRegistry::new(data_dir, BTreeMap::new(), cli_overrides, None);
        let model_reg = ModelRegistry::embedded_default().unwrap();

        let (_, llm_variant) = model_reg
            .resolve_variant("yanmo-correct-4b-cot", "darwin-arm64", None)
            .unwrap();
        let mtp_path = root.join("mtp-v17");
        let cmd_with_mtp = reg
            .build_launch_command(
                llm_variant,
                &WorkerLaunchSpec {
                    mode: WorkerMode::Llm,
                    model_id: "yanmo-correct-4b-cot".to_string(),
                    model_dir: root.join("llm-v17"),
                    mtp_dir: Some(mtp_path.clone()),
                    kv_cache_slots: Some(4),
                    ipc_path: root.join("llm.sock"),
                    auth_token_env: "ACPM_WORKER_TOKEN".to_string(),
                    auth_token: "tok".to_string(),
                    memory_limit_mb: 8192,
                    threads: 4,
                },
            )
            .unwrap();
        let args_with: Vec<String> = cmd_with_mtp
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args_with
            .windows(2)
            .any(|w| w == ["--mtp-dir", &mtp_path.display().to_string()]));
        assert!(args_with
            .windows(2)
            .any(|w| w == ["--kv-cache-slots", "4"]));

        let cmd_without_mtp = reg
            .build_launch_command(
                llm_variant,
                &WorkerLaunchSpec {
                    mode: WorkerMode::Llm,
                    model_id: "yanmo-correct-4b-cot".to_string(),
                    model_dir: root.join("llm-v17"),
                    mtp_dir: None,
                    kv_cache_slots: None,
                    ipc_path: root.join("llm2.sock"),
                    auth_token_env: "ACPM_WORKER_TOKEN".to_string(),
                    auth_token: "tok".to_string(),
                    memory_limit_mb: 8192,
                    threads: 4,
                },
            )
            .unwrap();
        let args_without: Vec<String> = cmd_without_mtp
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!args_without.iter().any(|a| a == "--mtp-dir"));
        assert!(!args_without.iter().any(|a| a == "--kv-cache-slots"));

        let (_, asr_variant) = model_reg
            .resolve_variant("qwen3-asr-0.6b", "darwin-arm64", None)
            .unwrap();
        let cmd_asr = reg
            .build_launch_command(
                asr_variant,
                &WorkerLaunchSpec {
                    mode: WorkerMode::Asr,
                    model_id: "qwen3-asr-0.6b".to_string(),
                    model_dir: root.join("asr"),
                    mtp_dir: Some(mtp_path),
                    kv_cache_slots: Some(4),
                    ipc_path: root.join("asr.sock"),
                    auth_token_env: "ACPM_WORKER_TOKEN".to_string(),
                    auth_token: "tok".to_string(),
                    memory_limit_mb: 4096,
                    threads: 4,
                },
            )
            .unwrap();
        let args_asr: Vec<String> = cmd_asr
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!args_asr.iter().any(|a| a == "--mtp-dir"));
        assert!(!args_asr.iter().any(|a| a == "--kv-cache-slots"));

        let (_, cuda_variant) = model_reg
            .resolve_variant("yanmo-correct-4b-cot", "windows-x64", None)
            .unwrap();
        let cuda_bin = root.join("cuda-llamacpp.exe");
        std::fs::write(&cuda_bin, b"#!/bin/sh\n").unwrap();
        let mut cuda_overrides = BTreeMap::new();
        cuda_overrides.insert("cuda-llamacpp".to_string(), cuda_bin);
        let cuda_reg = RuntimeRegistry::new(root.join("data2"), BTreeMap::new(), cuda_overrides, None);
        let cmd_cuda = cuda_reg
            .build_launch_command(
                cuda_variant,
                &WorkerLaunchSpec {
                    mode: WorkerMode::Llm,
                    model_id: "yanmo-correct-4b-cot".to_string(),
                    model_dir: root.join("gguf"),
                    mtp_dir: Some(root.join("mtp-unused")),
                    kv_cache_slots: Some(4),
                    ipc_path: root.join("cuda.sock"),
                    auth_token_env: "ACPM_WORKER_TOKEN".to_string(),
                    auth_token: "tok".to_string(),
                    memory_limit_mb: 6144,
                    threads: 4,
                },
            )
            .unwrap();
        let args_cuda: Vec<String> = cmd_cuda
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!args_cuda.iter().any(|a| a == "--mtp-dir"));
        assert!(!args_cuda.iter().any(|a| a == "--kv-cache-slots"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
