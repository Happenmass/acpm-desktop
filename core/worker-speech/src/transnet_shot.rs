use crate::pyannote_vad::shared_ort_environment;
use crate::video::{
    detect_black_segments, probe_video_fps, FrameStream, FRAME_BYTES, FRAME_CHANNELS, FRAME_HEIGHT,
    FRAME_WIDTH,
};
use acpm_protocol::{ShotDetectionResponse, ShotSegment, TimingMetrics};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const WINDOW_SIZE: usize = 100;
const STEP_SIZE: usize = 50;
const PAD_START: usize = 25;
const WEAK_PEAK_MIN: f32 = 0.15;

pub struct TransNetV2ShotDetector {
    session: Mutex<Session>,
}

impl TransNetV2ShotDetector {
    pub fn load(model_path: &Path, threads: usize) -> Result<Self, String> {
        let env = shared_ort_environment()?;
        let session = Session::builder(&env)
            .map_err(|e| format!("Session::builder failed: {e}"))?
            .with_intra_threads(threads.max(1))
            .map_err(|e| format!("with_intra_threads failed: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("with_inter_threads failed: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("failed loading {}: {e}", model_path.display()))?;

        Ok(Self {
            session: Mutex::new(session),
        })
    }

    pub fn detect(
        &self,
        video_path: &Path,
        threshold: f32,
        min_shot_frames: usize,
        detect_black: bool,
        include_predictions: bool,
    ) -> Result<ShotDetectionResponse, String> {
        let started = Instant::now();
        let fps = probe_video_fps(video_path)?;

        let mut stream = FrameStream::open(video_path)?;
        let mut frame_buf = vec![0u8; FRAME_BYTES];
        let mut luma: Vec<f32> = Vec::new();
        let mut sliding_buf: Vec<f32> = Vec::with_capacity(WINDOW_SIZE * FRAME_BYTES);
        let mut last_frame_f32: Vec<f32> = Vec::new();

        let mut single_preds: Vec<f32> = Vec::new();
        let mut all_preds: Vec<f32> = Vec::new();

        {
            let mut session = self
                .session
                .lock()
                .map_err(|_| "TransNetV2 session lock poisoned".to_string())?;

            while stream.read_frame(&mut frame_buf)? {
                let mut sum_luma: u64 = 0;
                for &b in &frame_buf {
                    sum_luma += b as u64;
                }
                luma.push(sum_luma as f32 / FRAME_BYTES as f32);

                let frame_f32: Vec<f32> = frame_buf.iter().map(|&b| b as f32).collect();
                if last_frame_f32.is_empty() {
                    for _ in 0..PAD_START {
                        sliding_buf.extend_from_slice(&frame_f32);
                    }
                }
                sliding_buf.extend_from_slice(&frame_f32);
                last_frame_f32 = frame_f32;

                if sliding_buf.len() >= WINDOW_SIZE * FRAME_BYTES {
                    let (s_win, a_win) =
                        run_window(&mut session, &sliding_buf[..WINDOW_SIZE * FRAME_BYTES])?;
                    single_preds.extend_from_slice(&s_win);
                    all_preds.extend_from_slice(&a_win);
                    sliding_buf.drain(..STEP_SIZE * FRAME_BYTES);
                }
            }

            stream.finish()?;

            let n_frames = luma.len();
            if n_frames == 0 {
                return Err(format!("video '{}' contains 0 frames", video_path.display()));
            }

            let rem = n_frames % STEP_SIZE;
            let tail_pad = PAD_START + STEP_SIZE - if rem != 0 { rem } else { STEP_SIZE };
            for _ in 0..tail_pad {
                sliding_buf.extend_from_slice(&last_frame_f32);
            }

            while sliding_buf.len() >= WINDOW_SIZE * FRAME_BYTES {
                let (s_win, a_win) =
                    run_window(&mut session, &sliding_buf[..WINDOW_SIZE * FRAME_BYTES])?;
                single_preds.extend_from_slice(&s_win);
                all_preds.extend_from_slice(&a_win);
                sliding_buf.drain(..STEP_SIZE * FRAME_BYTES);
            }
        }

        let n_frames = luma.len();
        single_preds.truncate(n_frames);
        all_preds.truncate(n_frames);

        let blacks = if detect_black {
            detect_black_segments(video_path, fps)?
        } else {
            Vec::new()
        };

        let mut resp = build_shot_response(
            fps,
            &luma,
            &single_preds,
            &all_preds,
            &blacks,
            threshold,
            min_shot_frames,
            include_predictions,
        );
        resp.x_acpm_timing = Some(TimingMetrics {
            queue_ms: 0.0,
            model_load_ms: None,
            prefill_ms: None,
            decode_ms: started.elapsed().as_secs_f64() * 1000.0,
            kv_cache_hit: None,
            voice_cache_hit: None,
            ..Default::default()
        });
        Ok(resp)
    }
}

fn run_window(session: &mut Session, window_data: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
    let input = Tensor::from_array((
        [1usize, WINDOW_SIZE, FRAME_HEIGHT, FRAME_WIDTH, FRAME_CHANNELS],
        window_data.to_vec(),
    ))
    .map_err(|e| format!("failed creating TransNetV2 input tensor: {e}"))?;

    let outputs = session
        .run(ort::inputs![input])
        .map_err(|e| format!("TransNetV2 ONNX inference failed: {e}"))?;

    if outputs.len() < 2 {
        return Err(format!(
            "expected 2 TransNetV2 outputs, got {}",
            outputs.len()
        ));
    }

    let (s_shape, s_vals) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("failed extracting single_frame_pred tensor: {e}"))?;
    let (a_shape, a_vals) = outputs[1]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("failed extracting all_frame_pred tensor: {e}"))?;

    if s_vals.len() < 75 || a_vals.len() < 75 {
        return Err(format!(
            "unexpected TransNetV2 output shapes: single={:?}, all={:?}",
            s_shape.as_ref(),
            a_shape.as_ref()
        ));
    }

    Ok((s_vals[25..75].to_vec(), a_vals[25..75].to_vec()))
}

#[allow(clippy::too_many_arguments)]
pub fn build_shot_response(
    fps: f64,
    luma: &[f32],
    single: &[f32],
    all_: &[f32],
    blacks: &[[usize; 2]],
    threshold: f32,
    min_shot_frames: usize,
    include_predictions: bool,
) -> ShotDetectionResponse {
    let n = single.len();
    let is_peak = |i: usize| -> bool {
        i > 0 && i + 1 < n && single[i] >= single[i - 1] && single[i] >= single[i + 1]
    };

    let mut hard = Vec::new();
    let mut weak = Vec::new();
    for i in 1..n.saturating_sub(1) {
        if !is_peak(i) {
            continue;
        }
        if single[i] >= threshold {
            hard.push(i + 1);
        } else if single[i] >= WEAK_PEAK_MIN {
            weak.push(i + 1);
        }
    }

    let mut black_cuts_set: BTreeSet<usize> = BTreeSet::new();
    for &[s, e] in blacks {
        for f in [s, e] {
            if f > 2 && f + 2 < n && !hard.iter().any(|&c| c.abs_diff(f) <= 2) {
                black_cuts_set.insert(f);
            }
        }
    }

    let mut cuts_set: BTreeSet<usize> = hard.iter().copied().collect();
    cuts_set.extend(black_cuts_set.iter().copied());
    let cuts: Vec<usize> = cuts_set.into_iter().collect();

    let starts: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).collect();
    let ends: Vec<usize> = cuts
        .iter()
        .map(|&c| c.saturating_sub(1))
        .chain(std::iter::once(n.saturating_sub(1)))
        .collect();

    let mut shots = Vec::with_capacity(starts.len());
    for (idx, (&a, &b)) in starts.iter().zip(ends.iter()).enumerate() {
        let lo = a.saturating_sub(8);
        let hi = (a + 8).min(n);
        let is_black = blacks.iter().any(|&[bs, be]| a >= bs && b <= be);

        let med = median_f32(&luma[a..=b]);
        let mut sa = a;
        let mut sb = b;
        while sa < b && sa - a < 20 && luma[sa] < 0.8 * med {
            sa += 1;
        }
        while sb > sa && b - sb < 20 && luma[sb] < 0.8 * med {
            sb -= 1;
        }

        let start_ms = ((a as f64 / fps) * 1000.0).round() as i64;
        let end_ms = (((b + 1) as f64 / fps) * 1000.0).round() as i64;
        let cut_conf = if idx == 0 {
            1.0
        } else {
            round3(single[a.saturating_sub(1)])
        };
        let cut_source = if idx == 0 {
            "start"
        } else if black_cuts_set.contains(&a) {
            "black"
        } else {
            "transnet"
        };
        let gradual = idx > 0 && all_[lo..hi].iter().filter(|&&v| v > 0.5).count() >= 5;
        let transition = is_black || (b + 1 - a) < min_shot_frames;

        shots.push(ShotSegment {
            shot_id: idx + 1,
            start_frame: a,
            end_frame: b,
            safe_start_frame: sa,
            safe_end_frame: sb,
            start_ms,
            end_ms,
            duration_ms: (end_ms - start_ms).max(0),
            cut_conf,
            cut_source: cut_source.to_string(),
            gradual,
            transition,
        });
    }

    let usable_shot_count = shots.iter().filter(|s| !s.transition).count();
    let duration_ms = ((n as f64 / fps) * 1000.0).round() as i64;

    ShotDetectionResponse {
        fps,
        frame_count: n,
        duration_ms,
        threshold,
        usable_shot_count,
        shots,
        black_segments: blacks.to_vec(),
        review_weak_peaks: weak,
        single_frame_predictions: if include_predictions {
            Some(single.to_vec())
        } else {
            None
        },
        all_frame_predictions: if include_predictions {
            Some(all_.to_vec())
        } else {
            None
        },
        x_acpm_timing: None,
    }
}

fn median_f32(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let mut sorted = slice.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_shots_with_peaks_weak_peaks_blacks_and_safe_ranges() {
        // 120 frames at 25 fps; hard cut at frame 50 (single[49]=0.92), weak peak at frame 20 (single[19]=0.32),
        // black segment at 90..94 (transition < 6 frames and black).
        let n = 120usize;
        let mut single = vec![0.01f32; n];
        let mut all_ = vec![0.01f32; n];
        let mut luma = vec![100.0f32; n];

        single[19] = 0.32;
        single[49] = 0.92;
        // Fade-in ramp at start of shot 2 (frames 50, 51 have low luma)
        luma[50] = 20.0;
        luma[51] = 40.0;
        // Gradual high many-hot around frame 50
        for v in &mut all_[47..53] {
            *v = 0.8;
        }
        for v in &mut luma[90..=94] {
            *v = 2.0;
        }

        let blacks = vec![[90usize, 94usize]];
        let resp = build_shot_response(25.0, &luma, &single, &all_, &blacks, 0.5, 6, true);

        assert_eq!(resp.frame_count, 120);
        assert_eq!(resp.duration_ms, 4800);
        assert_eq!(resp.review_weak_peaks, vec![20]);
        assert_eq!(resp.shots.len(), 4);
        assert_eq!(resp.usable_shot_count, 3);

        assert_eq!(resp.shots[0].start_frame, 0);
        assert_eq!(resp.shots[0].end_frame, 49);
        assert_eq!(resp.shots[0].cut_source, "start");

        assert_eq!(resp.shots[1].start_frame, 50);
        assert_eq!(resp.shots[1].end_frame, 89);
        assert_eq!(resp.shots[1].safe_start_frame, 52);
        assert_eq!(resp.shots[1].cut_source, "transnet");
        assert!(resp.shots[1].gradual);
        assert!(!resp.shots[1].transition);

        assert_eq!(resp.shots[2].start_frame, 90);
        assert_eq!(resp.shots[2].end_frame, 93);
        assert_eq!(resp.shots[2].cut_source, "black");
        assert!(resp.shots[2].transition);

        assert_eq!(resp.shots[3].start_frame, 94);
        assert_eq!(resp.shots[3].end_frame, 119);
        assert_eq!(resp.shots[3].cut_source, "black");
        assert!(!resp.shots[3].transition);

        assert_eq!(resp.single_frame_predictions.as_ref().unwrap().len(), 120);
        assert_eq!(resp.all_frame_predictions.as_ref().unwrap().len(), 120);
    }
}
