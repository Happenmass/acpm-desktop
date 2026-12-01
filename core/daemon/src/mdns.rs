use std::net::{IpAddr, Ipv4Addr, UdpSocket};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::sync::watch;
use tracing::{info, warn};

/// Normalizes a `.local` mDNS hostname (strips trailing dots, lowercases).
pub fn normalize_mdns_hostname(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('.').to_ascii_lowercase();
    if trimmed.is_empty() {
        "acpm.local".to_string()
    } else if trimmed.contains('.') {
        trimmed
    } else {
        format!("{trimmed}.local")
    }
}

/// Returns `true` when `ip` is a usable LAN IPv4 address for mDNS advertisement,
/// filtering out loopback, unspecified, link-local, multicast, broadcast, and
/// RFC 2544 / proxy fake-IP TUN addresses (`198.18.0.0/15`).
pub fn is_usable_lan_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    let is_benchmark_or_fake_ip_tun = a == 198 && (b == 18 || b == 19);
    !ip.is_loopback()
        && !ip.is_unspecified()
        && !ip.is_link_local()
        && !ip.is_multicast()
        && !ip.is_broadcast()
        && !is_benchmark_or_fake_ip_tun
}

/// Detects the host's primary non-loopback LAN IPv4 address.
pub fn detect_lan_ipv4() -> Option<Ipv4Addr> {
    #[cfg(target_os = "macos")]
    {
        for iface in ["en0", "en1", "en2", "en3", "en4", "en5", "en6", "bridge0"] {
            if let Ok(output) = Command::new("ipconfig").args(["getifaddr", iface]).output() {
                if output.status.success() {
                    if let Ok(ip) = String::from_utf8_lossy(&output.stdout)
                        .trim()
                        .parse::<Ipv4Addr>()
                    {
                        if is_usable_lan_ipv4(ip) {
                            return Some(ip);
                        }
                    }
                }
            }
        }
    }

    for probe in ["192.0.2.1:80", "8.8.8.8:80"] {
        if let Ok(socket) = UdpSocket::bind("0.0.0.0:0") {
            if socket.connect(probe).is_ok() {
                if let Ok(local) = socket.local_addr() {
                    if let IpAddr::V4(v4) = local.ip() {
                        if is_usable_lan_ipv4(v4) {
                            return Some(v4);
                        }
                    }
                }
            }
        }
    }

    None
}

#[derive(Debug, Clone)]
pub struct MdnsConfig {
    pub service_name: String,
    pub hostname: String,
    pub port: u16,
    pub hub_instance_id: String,
    pub server_pubkey_fp: String,
    pub sync_enabled: bool,
}

fn sanitize_dns_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            out.push(lower);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

fn detect_local_hostname_label() -> Option<String> {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast::<libc::c_char>(), buf.len()) };
        if rc == 0 {
            let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            if let Ok(raw) = std::str::from_utf8(&buf[..len]) {
                let first_label = raw.split('.').next().unwrap_or("");
                let cleaned = sanitize_dns_label(first_label);
                if !cleaned.is_empty() {
                    return Some(cleaned);
                }
            }
        }
    }
    for env_key in ["COMPUTERNAME", "HOSTNAME"] {
        if let Ok(raw) = std::env::var(env_key) {
            let first_label = raw.split('.').next().unwrap_or("");
            let cleaned = sanitize_dns_label(first_label);
            if !cleaned.is_empty() {
                return Some(cleaned);
            }
        }
    }
    None
}

/// Formats the DNS-SD instance name as `acpm-<hostname>-<hub_instance_id_prefix4>`
/// keeping only valid hostname label characters (`[a-z0-9-]`), or uses an explicit
/// sanitized override if supplied.
pub fn build_mdns_instance_name(
    explicit_override: Option<&str>,
    mdns_host: &str,
    hub_instance_id: &str,
) -> String {
    if let Some(raw) = explicit_override {
        let cleaned = sanitize_dns_label(raw);
        if !cleaned.is_empty() {
            let mut truncated: String = cleaned.chars().take(63).collect();
            while truncated.ends_with('-') {
                truncated.pop();
            }
            if !truncated.is_empty() {
                return truncated;
            }
        }
    }

    let host_label = detect_local_hostname_label()
        .or_else(|| {
            let stripped = mdns_host.trim().trim_end_matches(".local");
            let cleaned = sanitize_dns_label(stripped);
            if cleaned.is_empty() {
                None
            } else {
                Some(cleaned)
            }
        })
        .unwrap_or_else(|| "hub".to_string());

    let id_prefix: String = hub_instance_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(4)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let id_suffix = if id_prefix.is_empty() {
        "0000".to_string()
    } else {
        id_prefix
    };

    let max_host_len = 63usize.saturating_sub("acpm--".len() + id_suffix.len());
    let mut host_part: String = host_label.chars().take(max_host_len).collect();
    while host_part.ends_with('-') {
        host_part.pop();
    }
    if host_part.is_empty() {
        host_part = "hub".to_string();
    }
    format!("acpm-{host_part}-{id_suffix}")
}

/// Builds strict protocol-compliant ASCII TXT records for `_acpm._tcp.local.`.
/// Never includes system usernames, account identifiers, `vault_id`, Bearer tokens, or keys.
pub fn build_txt_records(config: &MdnsConfig) -> Vec<String> {
    vec![
        "v=1".to_string(),
        format!("id={}", config.hub_instance_id),
        format!("fp={}", config.server_pubkey_fp),
        format!("sync={}", if config.sync_enabled { "1" } else { "0" }),
        "api=/v1".to_string(),
    ]
}

/// Manages mDNS proxy registration (`_acpm._tcp` + `<hostname>.local`) via macOS `dns-sd -P`
/// and tracks active LAN IPv4 changes so `Host` header validation stays current.
pub struct MdnsAdvertiser {
    active_ip: Arc<RwLock<Option<Ipv4Addr>>>,
    shutdown_tx: watch::Sender<bool>,
    task_handle: Option<tokio::task::JoinHandle<()>>,
    child: Arc<std::sync::Mutex<Option<Child>>>,
}

impl MdnsAdvertiser {
    pub fn start(config: MdnsConfig) -> Self {
        let initial_ip = detect_lan_ipv4();
        let active_ip = Arc::new(RwLock::new(initial_ip));
        let child = Arc::new(std::sync::Mutex::new(None));
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

        if let Some(ip) = initial_ip {
            if let Some(proc) = spawn_dns_sd(&config, ip) {
                if let Ok(mut guard) = child.lock() {
                    *guard = Some(proc);
                }
            }
        } else {
            warn!(
                hostname = %config.hostname,
                "no active LAN IPv4 detected at startup; mDNS advertisement will retry in background"
            );
        }

        let ip_ref = Arc::clone(&active_ip);
        let child_ref = Arc::clone(&child);
        let task_handle = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(10));
            interval.tick().await;
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = interval.tick() => {
                        let next_ip = detect_lan_ipv4();
                        let prev_ip = ip_ref.read().ok().and_then(|g| *g);
                        let child_exited = child_ref
                            .lock()
                            .ok()
                            .and_then(|mut g| match g.as_mut() {
                                Some(c) => Some(c.try_wait().ok().flatten().is_some()),
                                None => Some(true),
                            })
                            .unwrap_or(true);

                        if next_ip != prev_ip || (next_ip.is_some() && child_exited) {
                            if let Ok(mut g) = child_ref.lock() {
                                if let Some(mut old) = g.take() {
                                    let _ = old.kill();
                                    let _ = old.wait();
                                }
                                if let Some(ip) = next_ip {
                                    *g = spawn_dns_sd(&config, ip);
                                }
                            }
                            if let Ok(mut g) = ip_ref.write() {
                                *g = next_ip;
                            }
                        }
                    }
                }
            }
        });

        Self {
            active_ip,
            shutdown_tx,
            task_handle: Some(task_handle),
            child,
        }
    }

    pub fn active_ip_handle(&self) -> Arc<RwLock<Option<Ipv4Addr>>> {
        Arc::clone(&self.active_ip)
    }

    pub fn stop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.task_handle.take() {
            handle.abort();
        }
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut proc) = guard.take() {
                let _ = proc.kill();
                let _ = proc.wait();
            }
        }
    }
}

impl Drop for MdnsAdvertiser {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(target_os = "macos")]
fn spawn_dns_sd(config: &MdnsConfig, lan_ip: Ipv4Addr) -> Option<Child> {
    let fqdn = format!("{}.", config.hostname.trim_end_matches('.'));
    let port_str = config.port.to_string();
    let ip_str = lan_ip.to_string();
    let mut args = vec![
        "-P".to_string(),
        config.service_name.clone(),
        "_acpm._tcp".to_string(),
        "local.".to_string(),
        port_str,
        fqdn,
        ip_str.clone(),
    ];
    args.extend(build_txt_records(config));

    match Command::new("/usr/bin/dns-sd")
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => {
            info!(
                pid = child.id(),
                hostname = %config.hostname,
                lan_ip = %ip_str,
                port = config.port,
                "mDNS fixed-domain advertisement started (_acpm._tcp.local.)"
            );
            Some(child)
        }
        Err(err) => {
            warn!(error = %err, "failed to launch /usr/bin/dns-sd for mDNS advertisement");
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn spawn_dns_sd(_config: &MdnsConfig, _lan_ip: Ipv4Addr) -> Option<Child> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_mdns_hostname() {
        assert_eq!(normalize_mdns_hostname("acpm.local"), "acpm.local");
        assert_eq!(normalize_mdns_hostname("ACPM.LOCAL."), "acpm.local");
        assert_eq!(normalize_mdns_hostname("yanmo"), "yanmo.local");
        assert_eq!(normalize_mdns_hostname("  "), "acpm.local");
    }

    #[test]
    fn filters_fake_ip_tun_and_non_lan_addresses() {
        assert!(is_usable_lan_ipv4(Ipv4Addr::new(192, 168, 31, 127)));
        assert!(is_usable_lan_ipv4(Ipv4Addr::new(10, 0, 0, 5)));
        assert!(!is_usable_lan_ipv4(Ipv4Addr::new(127, 0, 0, 1)));
        assert!(!is_usable_lan_ipv4(Ipv4Addr::new(0, 0, 0, 0)));
        assert!(!is_usable_lan_ipv4(Ipv4Addr::new(169, 254, 1, 2)));
        assert!(!is_usable_lan_ipv4(Ipv4Addr::new(198, 18, 0, 1)));
        assert!(!is_usable_lan_ipv4(Ipv4Addr::new(198, 19, 255, 254)));
    }

    #[test]
    fn formats_mdns_instance_name_and_txt_records() {
        let name = build_mdns_instance_name(
            None,
            "acpm.local",
            "3c8e2a10-4b5d-4f6a-9c8d-1234567890ab",
        );
        assert!(name.starts_with("acpm-"));
        assert!(name.ends_with("-3c8e"));
        assert!(name.len() <= 63);
        assert!(name
            .chars()
            .all(|c| matches!(c, 'a'..='z' | '0'..='9' | '-')));

        let custom = build_mdns_instance_name(
            Some("My Mac Studio!"),
            "acpm.local",
            "3c8e2a10-4b5d-4f6a-9c8d-1234567890ab",
        );
        assert_eq!(custom, "my-mac-studio");

        let cfg = MdnsConfig {
            service_name: name,
            hostname: "acpm-mac.local".to_string(),
            port: 18790,
            hub_instance_id: "3c8e2a10-4b5d-4f6a-9c8d-1234567890ab".to_string(),
            server_pubkey_fp: "9f4a1c8e2b7d0341".to_string(),
            sync_enabled: true,
        };
        let txt = build_txt_records(&cfg);
        assert_eq!(
            txt,
            vec![
                "v=1",
                "id=3c8e2a10-4b5d-4f6a-9c8d-1234567890ab",
                "fp=9f4a1c8e2b7d0341",
                "sync=1",
                "api=/v1",
            ]
        );

        let cfg_nosync = MdnsConfig {
            sync_enabled: false,
            ..cfg
        };
        assert_eq!(build_txt_records(&cfg_nosync)[3], "sync=0");
    }
}
