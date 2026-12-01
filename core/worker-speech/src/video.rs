use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

pub const FRAME_WIDTH: usize = 48;
pub const FRAME_HEIGHT: usize = 27;
pub const FRAME_CHANNELS: usize = 3;
pub const FRAME_BYTES: usize = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS; // 3888 bytes

fn resolve_tool_binary(env_var: &str, bin_name: &str) -> PathBuf {
    if let Ok(raw) = std::env::var(env_var) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return p;
            }
        }
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return candidate;
            }
            #[cfg(windows)]
            {
                let exe_cand = dir.join(format!("{bin_name}.exe"));
                if exe_cand.is_file() {
                    return exe_cand;
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    for dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
        let candidate = Path::new(dir).join(bin_name);
        if candidate.is_file() {
            return candidate;
        }
    }

    PathBuf::from(bin_name)
}

pub fn resolve_ffmpeg_bin() -> PathBuf {
    resolve_tool_binary("ACPM_FFMPEG_BIN", "ffmpeg")
}

pub fn resolve_ffprobe_bin() -> PathBuf {
    resolve_tool_binary("ACPM_FFPROBE_BIN", "ffprobe")
}

pub fn parse_rational_fps(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0/0" || trimmed == "N/A" {
        return None;
    }
    if let Some((num_str, den_str)) = trimmed.split_once('/') {
        let num = num_str.trim().parse::<f64>().ok()?;
        let den = den_str.trim().parse::<f64>().ok()?;
        if num > 0.0 && den > 0.0 {
            let fps = num / den;
            if fps.is_finite() && fps > 0.0 {
                return Some(fps);
            }
        }
        return None;
    }
    let fps = trimmed.parse::<f64>().ok()?;
    if fps.is_finite() && fps > 0.0 {
        Some(fps)
    } else {
        None
    }
}

pub fn parse_ffprobe_fps_output(stdout: &str) -> Option<f64> {
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split(',');
        if let Some(r_fps) = parts.next().and_then(parse_rational_fps) {
            return Some(r_fps);
        }
        if let Some(avg_fps) = parts.next().and_then(parse_rational_fps) {
            return Some(avg_fps);
        }
    }
    None
}

pub fn probe_video_fps(path: &Path) -> Result<f64, String> {
    if !path.is_file() {
        return Err(format!("video file does not exist: {}", path.display()));
    }
    let ffprobe = resolve_ffprobe_bin();
    let output = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate,avg_frame_rate",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("failed executing ffprobe ({}): {e}", ffprobe.display()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ffprobe failed probing '{}': {}",
            path.display(),
            stderr.trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(parse_ffprobe_fps_output(&stdout).unwrap_or(25.0))
}

pub fn parse_blackdetect_stderr(stderr: &str, fps: f64) -> Vec<[usize; 2]> {
    let mut segments = Vec::new();
    for line in stderr.lines() {
        let Some(start_idx) = line.find("black_start:") else {
            continue;
        };
        let rest = &line[start_idx + "black_start:".len()..];
        let start_token = rest.split_whitespace().next().unwrap_or("");
        let Ok(start_sec) = start_token.parse::<f64>() else {
            continue;
        };

        let Some(end_idx) = rest.find("black_end:") else {
            continue;
        };
        let end_rest = &rest[end_idx + "black_end:".len()..];
        let end_token = end_rest.split_whitespace().next().unwrap_or("");
        let Ok(end_sec) = end_token.parse::<f64>() else {
            continue;
        };

        let start_frame = (start_sec * fps).round().max(0.0) as usize;
        let end_frame = (end_sec * fps).round().max(0.0) as usize;
        segments.push([start_frame, end_frame]);
    }
    segments
}

pub fn detect_black_segments(path: &Path, fps: f64) -> Result<Vec<[usize; 2]>, String> {
    let ffmpeg = resolve_ffmpeg_bin();
    let output = Command::new(&ffmpeg)
        .args(["-v", "info", "-i"])
        .arg(path)
        .args([
            "-vf",
            "blackdetect=d=0.1:pix_th=0.10",
            "-an",
            "-f",
            "null",
            "-",
        ])
        .output()
        .map_err(|e| format!("failed executing ffmpeg blackdetect ({}): {e}", ffmpeg.display()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ffmpeg blackdetect failed for '{}': {}",
            path.display(),
            stderr.trim()
        ));
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    Ok(parse_blackdetect_stderr(&stderr, fps))
}

pub struct FrameStream {
    child: Child,
    stdout: ChildStdout,
}

impl FrameStream {
    pub fn open(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("video file does not exist: {}", path.display()));
        }
        let ffmpeg = resolve_ffmpeg_bin();
        let mut child = Command::new(&ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(path)
            .args([
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "48x27",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed spawning ffmpeg ({}): {e}", ffmpeg.display()))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ffmpeg child stdout pipe missing".to_string())?;
        Ok(Self { child, stdout })
    }

    /// Reads the next 48x27x3 RGB frame into `buf` (must be length `FRAME_BYTES`).
    /// Returns `Ok(true)` if a frame was read, `Ok(false)` on clean EOF.
    pub fn read_frame(&mut self, buf: &mut [u8]) -> Result<bool, String> {
        debug_assert_eq!(buf.len(), FRAME_BYTES);
        let mut offset = 0usize;
        while offset < FRAME_BYTES {
            match self.stdout.read(&mut buf[offset..]) {
                Ok(0) => {
                    if offset == 0 {
                        return Ok(false);
                    }
                    return Err(format!(
                        "ffmpeg rawvideo stream truncated mid-frame ({offset}/{FRAME_BYTES} bytes)"
                    ));
                }
                Ok(n) => offset += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("failed reading ffmpeg frame stream: {e}")),
            }
        }
        Ok(true)
    }

    pub fn finish(self) -> Result<(), String> {
        drop(self.stdout);
        let output = self
            .child
            .wait_with_output()
            .map_err(|e| format!("failed waiting for ffmpeg exit: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("ffmpeg decode failed: {}", stderr.trim()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rational_and_ffprobe_fps_values() {
        assert_eq!(parse_rational_fps("30000/1001").map(|v| (v * 100.0).round()), Some(2997.0));
        assert_eq!(parse_rational_fps("25/1"), Some(25.0));
        assert_eq!(parse_rational_fps("24"), Some(24.0));
        assert_eq!(parse_rational_fps("0/0"), None);
        assert_eq!(parse_rational_fps("N/A"), None);

        assert_eq!(parse_ffprobe_fps_output("0/0,25/1\n"), Some(25.0));
        assert_eq!(parse_ffprobe_fps_output("24000/1001,24000/1001\n").map(|v| (v * 100.0).round()), Some(2398.0));
        assert_eq!(parse_ffprobe_fps_output(""), None);
    }

    #[test]
    fn parses_ffmpeg_blackdetect_stderr_lines() {
        let log = "\
[blackdetect @ 0x142] black_start:1.2 black_end:1.44 black_duration:0.24
[info] frame=  100 fps=0.0
[blackdetect @ 0x142] black_start:12.04 black_end:12.56 black_duration:0.52
";
        let segs = parse_blackdetect_stderr(log, 25.0);
        assert_eq!(segs, vec![[30, 36], [301, 314]]);
    }
}
