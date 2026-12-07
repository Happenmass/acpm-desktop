use crate::pyannote_vad::shared_ort_environment;
use acpm_protocol::{TimingMetrics, TranscriptSegment, TranscriptionResponse};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const SAMPLE_RATE: usize = 16_000;
const NUM_MELS: usize = 80;
const WIN_LENGTH: usize = 400; // 25 ms @ 16 kHz
const HOP_LENGTH: usize = 160; // 10 ms @ 16 kHz
const N_FFT: usize = 512;
const PREEMPH_COEFF: f32 = 0.97;

struct SenseVoiceMeta {
    lfr_window_size: usize,
    lfr_window_shift: usize,
    normalize_samples: bool,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    lang_map: HashMap<String, i32>,
    with_itn_id: i32,
}

pub struct SenseVoiceAsr {
    session: Mutex<Session>,
    meta: SenseVoiceMeta,
    tokens: Vec<String>,
    hamming_window: Vec<f32>,
    mel_filters: Vec<Vec<f32>>, // [NUM_MELS][N_FFT / 2]
}

impl SenseVoiceAsr {
    pub fn load(model_path: &Path, tokens_path: &Path, threads: usize) -> Result<Self, String> {
        let env = shared_ort_environment()?;
        let effective_threads = threads.clamp(1, 4);
        let session = Session::builder(&env)
            .map_err(|e| format!("Session::builder failed: {e}"))?
            .with_intra_threads(effective_threads)
            .map_err(|e| format!("with_intra_threads failed: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("with_inter_threads failed: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("failed loading {}: {e}", model_path.display()))?;

        let meta = parse_model_metadata(&session)?;
        let tokens = load_tokens(tokens_path)?;
        let hamming_window = build_hamming_window(WIN_LENGTH);
        let mel_filters = build_kaldi_mel_filters(SAMPLE_RATE, N_FFT, NUM_MELS, 20.0, 8000.0);

        Ok(Self {
            session: Mutex::new(session),
            meta,
            tokens,
            hamming_window,
            mel_filters,
        })
    }

    pub fn transcribe(
        &self,
        samples: &[f32],
        duration_ms: i64,
        language: Option<&str>,
    ) -> Result<TranscriptionResponse, String> {
        let started = Instant::now();
        let requested_lang = normalize_requested_language(language);
        if samples.is_empty() || duration_ms <= 0 {
            return Ok(TranscriptionResponse {
                text: String::new(),
                language: requested_lang,
                duration_ms: duration_ms.max(0),
                segments: Vec::new(),
                x_acpm_timing: Some(TimingMetrics {
                    queue_ms: 0.0,
                    model_load_ms: None,
                    prefill_ms: None,
                    decode_ms: started.elapsed().as_secs_f64() * 1000.0,
                    kv_cache_hit: None,
                    voice_cache_hit: None,
                    ..Default::default()
                }),
            });
        }

        let decoded = self.infer_samples(samples, requested_lang.as_deref())?;
        let decode_ms = started.elapsed().as_secs_f64() * 1000.0;

        let mut segments = Vec::new();
        if !decoded.text.is_empty() {
            let step_ms = (self.meta.lfr_window_shift * 10) as i64;
            let start_ms = ((decoded.first_frame as i64) * step_ms).clamp(0, duration_ms);
            let raw_end = ((decoded.last_frame as i64 + 1) * step_ms).clamp(start_ms, duration_ms);
            let end_ms = if raw_end > start_ms {
                raw_end
            } else {
                duration_ms
            };
            segments.push(TranscriptSegment {
                start_ms,
                end_ms,
                text: decoded.text.clone(),
            });
        }

        Ok(TranscriptionResponse {
            text: decoded.text,
            language: requested_lang.or(decoded.detected_language),
            duration_ms,
            segments,
            x_acpm_timing: Some(TimingMetrics {
                queue_ms: 0.0,
                model_load_ms: None,
                prefill_ms: None,
                decode_ms,
                kv_cache_hit: None,
                voice_cache_hit: None,
                ..Default::default()
            }),
        })
    }

    fn infer_samples(
        &self,
        samples: &[f32],
        normalized_language: Option<&str>,
    ) -> Result<DecodedResult, String> {
        let (feats, t_lfr, feat_dim) = extract_features(
            samples,
            self.meta.normalize_samples,
            self.meta.lfr_window_size,
            self.meta.lfr_window_shift,
            &self.meta.neg_mean,
            &self.meta.inv_stddev,
            &self.hamming_window,
            &self.mel_filters,
        )?;

        if t_lfr == 0 {
            return Ok(DecodedResult {
                text: String::new(),
                detected_language: None,
                first_frame: 0,
                last_frame: 0,
            });
        }

        let lang_id = resolve_lang_id(&self.meta.lang_map, normalized_language);
        let x_tensor = Tensor::from_array(([1usize, t_lfr, feat_dim], feats))
            .map_err(|e| format!("failed creating SenseVoice x tensor: {e}"))?;
        let x_len_tensor = Tensor::from_array(([1usize], vec![t_lfr as i32]))
            .map_err(|e| format!("failed creating SenseVoice x_length tensor: {e}"))?;
        let lang_tensor = Tensor::from_array(([1usize], vec![lang_id]))
            .map_err(|e| format!("failed creating SenseVoice language tensor: {e}"))?;
        let norm_tensor = Tensor::from_array(([1usize], vec![self.meta.with_itn_id]))
            .map_err(|e| format!("failed creating SenseVoice text_norm tensor: {e}"))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| "SenseVoice session lock poisoned".to_string())?;
        let outputs = session
            .run(ort::inputs![x_tensor, x_len_tensor, lang_tensor, norm_tensor])
            .map_err(|e| format!("SenseVoice inference failed: {e}"))?;
        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed extracting SenseVoice logits tensor: {e}"))?;

        decode_ctc_logits(shape.as_ref(), logits, &self.tokens)
    }
}

struct DecodedResult {
    text: String,
    detected_language: Option<String>,
    first_frame: usize,
    last_frame: usize,
}

fn parse_model_metadata(session: &Session) -> Result<SenseVoiceMeta, String> {
    let meta = session
        .metadata()
        .map_err(|e| format!("failed reading SenseVoice ONNX metadata: {e}"))?;

    let parse_usize = |key: &str, default: usize| -> usize {
        meta.custom(key)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default)
    };
    let parse_i32 = |key: &str, default: i32| -> i32 {
        meta.custom(key)
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(default)
    };
    let parse_vec_f32 = |key: &str| -> Result<Vec<f32>, String> {
        let raw = meta
            .custom(key)
            .ok_or_else(|| format!("missing '{key}' metadata in SenseVoice ONNX model"))?;
        let mut out = Vec::new();
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val = trimmed
                .parse::<f32>()
                .map_err(|e| format!("invalid float in '{key}': {e}"))?;
            out.push(val);
        }
        if out.is_empty() {
            return Err(format!("empty '{key}' vector in SenseVoice ONNX metadata"));
        }
        Ok(out)
    };

    let lfr_window_size = parse_usize("lfr_window_size", 7);
    let lfr_window_shift = parse_usize("lfr_window_shift", 6);
    let normalize_samples = parse_i32("normalize_samples", 0) != 0;
    let neg_mean = parse_vec_f32("neg_mean")?;
    let inv_stddev = parse_vec_f32("inv_stddev")?;
    let expected_dim = NUM_MELS * lfr_window_size;
    if neg_mean.len() != expected_dim || inv_stddev.len() != expected_dim {
        return Err(format!(
            "SenseVoice CMVN dimension mismatch: expected {expected_dim}, got neg_mean={} inv_stddev={}",
            neg_mean.len(),
            inv_stddev.len()
        ));
    }

    let mut lang_map = HashMap::new();
    lang_map.insert("auto".to_string(), parse_i32("lang_auto", 0));
    lang_map.insert("zh".to_string(), parse_i32("lang_zh", 3));
    lang_map.insert("en".to_string(), parse_i32("lang_en", 4));
    lang_map.insert("yue".to_string(), parse_i32("lang_yue", 7));
    lang_map.insert("ja".to_string(), parse_i32("lang_ja", 11));
    lang_map.insert("ko".to_string(), parse_i32("lang_ko", 12));
    lang_map.insert("nospeech".to_string(), parse_i32("lang_nospeech", 13));

    let with_itn_id = parse_i32("with_itn", 14);

    Ok(SenseVoiceMeta {
        lfr_window_size,
        lfr_window_shift,
        normalize_samples,
        neg_mean,
        inv_stddev,
        lang_map,
        with_itn_id,
    })
}

fn load_tokens(tokens_path: &Path) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(tokens_path)
        .map_err(|e| format!("failed reading {}: {e}", tokens_path.display()))?;
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        let Some((piece, id_str)) = trimmed.rsplit_once(char::is_whitespace) else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<usize>() else {
            continue;
        };
        max_id = max_id.max(id);
        entries.push((id, piece.to_string()));
    }

    if entries.is_empty() {
        return Err(format!("tokens file '{}' is empty or invalid", tokens_path.display()));
    }

    let mut table = vec![String::new(); max_id + 1];
    for (id, piece) in entries {
        table[id] = piece;
    }
    Ok(table)
}

pub fn normalize_requested_language(language: Option<&str>) -> Option<String> {
    let raw = language?.trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    if lower == "auto" {
        return None;
    }
    if lower == "yue"
        || lower == "cantonese"
        || lower.starts_with("zh-hk")
        || lower.starts_with("zh_hk")
        || lower.starts_with("zh-yue")
        || lower.starts_with("zh_yue")
    {
        return Some("yue".to_string());
    }
    if lower.starts_with("zh") || lower == "chinese" || lower == "mandarin" {
        return Some("zh".to_string());
    }
    if lower.starts_with("en") || lower == "english" {
        return Some("en".to_string());
    }
    if lower.starts_with("ja") || lower == "japanese" {
        return Some("ja".to_string());
    }
    if lower.starts_with("ko") || lower == "korean" {
        return Some("ko".to_string());
    }
    None
}

fn resolve_lang_id(lang_map: &HashMap<String, i32>, normalized_language: Option<&str>) -> i32 {
    if let Some(lang) = normalized_language {
        if let Some(&id) = lang_map.get(lang) {
            return id;
        }
    }
    lang_map.get("auto").copied().unwrap_or(0)
}

fn build_hamming_window(len: usize) -> Vec<f32> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f32;
    (0..len)
        .map(|n| 0.54 - 0.46 * (2.0 * PI * (n as f32) / denom).cos())
        .collect()
}

fn hz_to_mel_kaldi(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn build_kaldi_mel_filters(
    sample_rate: usize,
    n_fft: usize,
    num_mels: usize,
    low_freq: f64,
    high_freq: f64,
) -> Vec<Vec<f32>> {
    let half_fft = n_fft / 2;
    let fft_bin_width = sample_rate as f64 / n_fft as f64;
    let mel_low = hz_to_mel_kaldi(low_freq);
    let mel_high = hz_to_mel_kaldi(high_freq);
    let mel_delta = (mel_high - mel_low) / (num_mels + 1) as f64;

    let mut bank = Vec::with_capacity(num_mels);
    for m in 0..num_mels {
        let left_mel = mel_low + (m as f64) * mel_delta;
        let center_mel = mel_low + ((m + 1) as f64) * mel_delta;
        let right_mel = mel_low + ((m + 2) as f64) * mel_delta;

        let mut row = vec![0.0f32; half_fft];
        for (k, slot) in row.iter_mut().enumerate() {
            let freq = (k as f64) * fft_bin_width;
            let mel = hz_to_mel_kaldi(freq);
            let up = (mel - left_mel) / (center_mel - left_mel);
            let down = (right_mel - mel) / (right_mel - center_mel);
            let w = up.min(down).max(0.0);
            *slot = w as f32;
        }
        bank.push(row);
    }
    bank
}

fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let t_re = w_re * re[v_idx] - w_im * im[v_idx];
                let t_im = w_re * im[v_idx] + w_im * re[v_idx];
                re[v_idx] = re[u_idx] - t_re;
                im[v_idx] = im[u_idx] - t_im;
                re[u_idx] += t_re;
                im[u_idx] += t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        len <<= 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_features(
    samples: &[f32],
    normalize_samples: bool,
    lfr_m: usize,
    lfr_n: usize,
    neg_mean: &[f32],
    inv_stddev: &[f32],
    hamming_window: &[f32],
    mel_filters: &[Vec<f32>],
) -> Result<(Vec<f32>, usize, usize), String> {
    if samples.is_empty() {
        return Ok((Vec::new(), 0, NUM_MELS * lfr_m));
    }

    let scale = if normalize_samples { 1.0f32 } else { 32768.0f32 };
    let mut scaled: Vec<f32> = samples.iter().map(|&s| s * scale).collect();
    if scaled.len() < WIN_LENGTH {
        scaled.resize(WIN_LENGTH, 0.0);
    }

    let num_frames = 1 + (scaled.len() - WIN_LENGTH) / HOP_LENGTH;
    let mut fbank = vec![0.0f32; num_frames * NUM_MELS];
    let mut frame = [0.0f32; WIN_LENGTH];
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];
    let mut power = [0.0f32; N_FFT / 2];

    for f in 0..num_frames {
        let offset = f * HOP_LENGTH;
        frame.copy_from_slice(&scaled[offset..offset + WIN_LENGTH]);

        let mean = frame.iter().sum::<f32>() / (WIN_LENGTH as f32);
        for s in &mut frame {
            *s -= mean;
        }

        for k in (1..WIN_LENGTH).rev() {
            frame[k] -= PREEMPH_COEFF * frame[k - 1];
        }
        frame[0] *= 1.0 - PREEMPH_COEFF;

        for k in 0..WIN_LENGTH {
            frame[k] *= hamming_window[k];
        }

        re[..WIN_LENGTH].copy_from_slice(&frame);
        re[WIN_LENGTH..].fill(0.0);
        im.fill(0.0);
        fft_in_place(&mut re, &mut im);

        for k in 0..(N_FFT / 2) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        let dst_row = &mut fbank[f * NUM_MELS..(f + 1) * NUM_MELS];
        for (m, filter) in mel_filters.iter().enumerate() {
            let mut energy = 0.0f32;
            for k in 0..(N_FFT / 2) {
                energy += filter[k] * power[k];
            }
            dst_row[m] = energy.max(f32::EPSILON).ln();
        }
    }

    // LFR stacking + CMVN
    let t_lfr = num_frames.div_ceil(lfr_n);
    let left_pad = (lfr_m - 1) / 2;
    let feat_dim = NUM_MELS * lfr_m;
    let mut out = vec![0.0f32; t_lfr * feat_dim];

    for t in 0..t_lfr {
        let row = &mut out[t * feat_dim..(t + 1) * feat_dim];
        for j in 0..lfr_m {
            let src_frame = (t * lfr_n + j).saturating_sub(left_pad).min(num_frames - 1);
            let src = &fbank[src_frame * NUM_MELS..(src_frame + 1) * NUM_MELS];
            let dst = &mut row[j * NUM_MELS..(j + 1) * NUM_MELS];
            dst.copy_from_slice(src);
        }
        for d in 0..feat_dim {
            row[d] = (row[d] + neg_mean[d]) * inv_stddev[d];
        }
    }

    Ok((out, t_lfr, feat_dim))
}

fn argmax(slice: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in slice.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

fn decode_ctc_logits(
    shape: &[i64],
    logits: &[f32],
    tokens: &[String],
) -> Result<DecodedResult, String> {
    if shape.len() != 3 {
        return Err(format!("unexpected SenseVoice output rank {}", shape.len()));
    }
    let batch = shape[0].max(0) as usize;
    let total_t = shape[1].max(0) as usize;
    let vocab_size = shape[2].max(0) as usize;
    if batch != 1 || vocab_size == 0 {
        return Err(format!("unexpected SenseVoice output shape {:?}", shape));
    }
    if total_t <= 4 {
        return Ok(DecodedResult {
            text: String::new(),
            detected_language: None,
            first_frame: 0,
            last_frame: 0,
        });
    }

    let lang_id = argmax(&logits[..vocab_size]);
    let detected_language = tokens.get(lang_id).and_then(|tok| {
        tok.strip_prefix("<|")
            .and_then(|s| s.strip_suffix("|>"))
            .filter(|&s| !s.is_empty() && s != "nospeech")
            .map(ToString::to_string)
    });

    // Frames 0..4 are [language, emotion, event, text_norm]; CTC transcript starts at frame 4.
    let mut prev_id: Option<usize> = None;
    let mut raw = String::new();
    let mut first_frame: Option<usize> = None;
    let mut last_frame = 0usize;

    for t in 4..total_t {
        let base = t * vocab_size;
        let id = argmax(&logits[base..base + vocab_size]);
        if id != 0 && Some(id) != prev_id {
            if let Some(piece) = tokens.get(id) {
                if !is_special_token(piece) {
                    raw.push_str(piece);
                    let content_frame = t - 4;
                    if first_frame.is_none() {
                        first_frame = Some(content_frame);
                    }
                    last_frame = content_frame;
                }
            }
        }
        prev_id = Some(id);
    }

    let cleaned = raw.replace('\u{2581}', " ").trim().to_string();
    Ok(DecodedResult {
        text: cleaned,
        detected_language,
        first_frame: first_frame.unwrap_or(0),
        last_frame,
    })
}

fn is_special_token(piece: &str) -> bool {
    piece.is_empty()
        || (piece.starts_with("<|") && piece.ends_with("|>"))
        || matches!(piece, "<unk>" | "<s>" | "</s>")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::load_audio_16k_mono;
    use std::path::PathBuf;

    #[test]
    fn fft_matches_naive_dft_on_impulse_and_sine() {
        let n = 64usize;
        let mut re: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 3.0 * (i as f32) / n as f32).sin() + if i == 0 { 1.0 } else { 0.0 })
            .collect();
        let mut im = vec![0.0f32; n];
        let orig = re.clone();

        fft_in_place(&mut re, &mut im);

        for k in 0..n {
            let mut ref_re = 0.0f32;
            let mut ref_im = 0.0f32;
            for (t, &x) in orig.iter().enumerate() {
                let ang = -2.0 * PI * (k as f32) * (t as f32) / (n as f32);
                ref_re += x * ang.cos();
                ref_im += x * ang.sin();
            }
            assert!((re[k] - ref_re).abs() < 1e-3, "re[{k}] mismatch");
            assert!((im[k] - ref_im).abs() < 1e-3, "im[{k}] mismatch");
        }
    }

    #[test]
    fn fbank_lfr_cmvn_produces_expected_dimensions() {
        let samples = vec![0.05f32; SAMPLE_RATE]; // 1 second -> 99 frames -> ceil(99/6)=17 LFR frames
        let neg_mean = vec![0.0f32; NUM_MELS * 7];
        let inv_stddev = vec![1.0f32; NUM_MELS * 7];
        let hamming = build_hamming_window(WIN_LENGTH);
        let mel = build_kaldi_mel_filters(SAMPLE_RATE, N_FFT, NUM_MELS, 20.0, 8000.0);

        let (feats, t_lfr, feat_dim) =
            extract_features(&samples, false, 7, 6, &neg_mean, &inv_stddev, &hamming, &mel)
                .unwrap();
        assert_eq!(feat_dim, 560);
        assert_eq!(t_lfr, 17);
        assert_eq!(feats.len(), 17 * 560);
        assert!(feats.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ctc_greedy_decode_collapses_repeats_handles_blanks_and_strips_special_tokens() {
        let tokens = vec![
            "<blk>".to_string(),
            "<|zh|>".to_string(),
            "<|HAPPY|>".to_string(),
            "<|Speech|>".to_string(),
            "<|withitn|>".to_string(),
            "▁hello".to_string(),
            "▁world".to_string(),
            "!".to_string(),
            "妈".to_string(),
            "<|nospeech|>".to_string(),
        ];
        let vocab = tokens.len();
        // 12 frames total: [0..4] prompt tokens, [4..12] content:
        // ▁hello, ▁hello, blk, ▁world, 妈, blk, 妈, !
        let seq = [1, 2, 3, 4, 5, 5, 0, 6, 8, 0, 8, 7];
        let mut logits = vec![-10.0f32; seq.len() * vocab];
        for (t, &tok) in seq.iter().enumerate() {
            logits[t * vocab + tok] = 10.0;
        }
        let decoded = decode_ctc_logits(&[1, seq.len() as i64, vocab as i64], &logits, &tokens)
            .expect("ctc decode should succeed");
        assert_eq!(decoded.detected_language.as_deref(), Some("zh"));
        assert_eq!(decoded.text, "hello world妈妈!");
    }

    #[test]
    fn language_mapping_normalizes_aliases() {
        assert_eq!(normalize_requested_language(None), None);
        assert_eq!(normalize_requested_language(Some("auto")), None);
        assert_eq!(normalize_requested_language(Some("zh-CN")).as_deref(), Some("zh"));
        assert_eq!(normalize_requested_language(Some("zh-HK")).as_deref(), Some("yue"));
        assert_eq!(normalize_requested_language(Some("yue")).as_deref(), Some("yue"));
        assert_eq!(normalize_requested_language(Some("en-US")).as_deref(), Some("en"));
        assert_eq!(normalize_requested_language(Some("ja")).as_deref(), Some("ja"));
        assert_eq!(normalize_requested_language(Some("ko")).as_deref(), Some("ko"));
        assert_eq!(normalize_requested_language(Some("fr")), None);
    }

    #[test]
    fn real_sensevoice_model_transcribes_zh_and_en_when_present() {
        let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
            return;
        };
        let model_dir = home.join(
            ".cache/codex/models/sherpa-onnx/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        );
        let model_path = model_dir.join("model.int8.onnx");
        let tokens_path = model_dir.join("tokens.txt");
        if !model_path.is_file() || !tokens_path.is_file() {
            return;
        }
        if crate::runtime_lib::resolve_onnxruntime_dylib().is_none() {
            return;
        }

        let engine = SenseVoiceAsr::load(&model_path, &tokens_path, 2)
            .expect("SenseVoice ONNX model should load");

        let (zh_samples, zh_dur) = load_audio_16k_mono(&model_dir.join("test_wavs/zh.wav"))
            .expect("zh.wav should load");
        let zh_resp = engine
            .transcribe(&zh_samples, zh_dur, Some("auto"))
            .expect("zh transcription should succeed");
        assert!(!zh_resp.text.trim().is_empty(), "zh transcript should not be empty");
        assert_eq!(zh_resp.language.as_deref(), Some("zh"));
        assert!(!zh_resp.segments.is_empty());

        // Unsupported language hint should fall back to auto detection instead of echoing "fr".
        let zh_fallback = engine
            .transcribe(&zh_samples, zh_dur, Some("fr"))
            .expect("zh transcription with unsupported language hint should fall back to auto");
        assert_eq!(zh_fallback.text, zh_resp.text);
        assert_eq!(zh_fallback.language.as_deref(), Some("zh"));

        let (en_samples, en_dur) = load_audio_16k_mono(&model_dir.join("test_wavs/en.wav"))
            .expect("en.wav should load");
        let en_resp = engine
            .transcribe(&en_samples, en_dur, Some("auto"))
            .expect("en transcription should succeed");
        assert!(!en_resp.text.trim().is_empty(), "en transcript should not be empty");
        assert_eq!(en_resp.language.as_deref(), Some("en"));
    }
}
