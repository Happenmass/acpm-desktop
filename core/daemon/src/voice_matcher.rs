use acpm_protocol::{VoiceClip, VoiceMatchCandidate, VoiceMatchRequest, VoiceMatchResponse};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
struct StructFeatures {
    char_count: usize,
    has_question: bool,
    has_exclaim: bool,
    has_sep: bool,
    comma_density: f32,
}

#[derive(Debug, Clone)]
struct IndexedClip {
    clip: VoiceClip,
    word_vec: HashMap<String, f32>,
    bigram_vec: HashMap<String, f32>,
    struct_feat: StructFeatures,
}

#[derive(Debug, Clone)]
pub struct VoiceMatchIndex {
    word_idf: HashMap<String, f32>,
    bigram_idf: HashMap<String, f32>,
    indexed_clips: Vec<IndexedClip>,
}

impl VoiceMatchIndex {
    pub fn build(clips: &[VoiceClip]) -> Self {
        let matchable: Vec<&VoiceClip> = clips
            .iter()
            .filter(|c| c.enabled && matchable_text(c).is_some())
            .collect();

        let mut word_docs: Vec<Vec<String>> = Vec::with_capacity(matchable.len());
        let mut bigram_docs: Vec<Vec<String>> = Vec::with_capacity(matchable.len());

        for clip in &matchable {
            let text = matchable_text(clip).unwrap_or("");
            word_docs.push(word_phrase_tokens(text));
            bigram_docs.push(char_bigram_tokens(text));
        }

        let word_idf = build_idf(&word_docs);
        let bigram_idf = build_idf(&bigram_docs);

        let mut indexed_clips = Vec::with_capacity(matchable.len());
        for ((clip, w_toks), b_toks) in matchable
            .into_iter()
            .zip(word_docs.into_iter())
            .zip(bigram_docs.into_iter())
        {
            let text = matchable_text(clip).unwrap_or("");
            indexed_clips.push(IndexedClip {
                clip: clip.clone(),
                word_vec: vectorize(&w_toks, &word_idf),
                bigram_vec: vectorize(&b_toks, &bigram_idf),
                struct_feat: extract_struct_features(text),
            });
        }

        Self {
            word_idf,
            bigram_idf,
            indexed_clips,
        }
    }

    pub fn match_clips(
        &self,
        voice_id: &str,
        all_clips: &[VoiceClip],
        default_clip_id: Option<&str>,
        req: &VoiceMatchRequest,
    ) -> VoiceMatchResponse {
        let top_k = req.top_k.unwrap_or(5).clamp(1, 20);
        let excluded_ids: HashSet<&str> = req
            .exclude_clip_ids
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        let exclude_source = req
            .exclude_source
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let requested_tags: HashSet<String> = req
            .tags
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        let requested_style = req
            .style
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        if self.indexed_clips.is_empty() {
            return fallback_no_text_clips(voice_id, all_clips, default_clip_id, &excluded_ids);
        }

        let mut fallback_used = false;
        let mut pool: Vec<&IndexedClip> = self
            .indexed_clips
            .iter()
            .filter(|ic| !excluded_ids.contains(ic.clip.clip_id.as_str()))
            .filter(|ic| {
                exclude_source.map_or(true, |src| {
                    ic.clip.source.as_deref().map(str::trim) != Some(src)
                })
            })
            .filter(|ic| {
                let tag_ok = requested_tags.is_empty()
                    || ic
                        .clip
                        .tags
                        .iter()
                        .any(|t| requested_tags.contains(&t.trim().to_ascii_lowercase()));
                let style_ok = requested_style.as_deref().map_or(true, |st| {
                    ic.clip
                        .style
                        .as_deref()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .as_deref()
                        == Some(st)
                });
                tag_ok && style_ok
            })
            .collect();

        if pool.is_empty() {
            fallback_used = true;
            pool = self
                .indexed_clips
                .iter()
                .filter(|ic| !excluded_ids.contains(ic.clip.clip_id.as_str()))
                .filter(|ic| {
                    exclude_source.map_or(true, |src| {
                        ic.clip.source.as_deref().map(str::trim) != Some(src)
                    })
                })
                .collect();
        }

        if pool.is_empty() {
            fallback_used = true;
            pool = self
                .indexed_clips
                .iter()
                .filter(|ic| !excluded_ids.contains(ic.clip.clip_id.as_str()))
                .collect();
        }

        if pool.is_empty() {
            fallback_used = true;
            pool = self.indexed_clips.iter().collect();
        }

        let q_wvec = vectorize(&word_phrase_tokens(&req.text), &self.word_idf);
        let q_bvec = vectorize(&char_bigram_tokens(&req.text), &self.bigram_idf);
        let q_struct = extract_struct_features(&req.text);

        let mut scored: Vec<VoiceMatchCandidate> = pool
            .into_iter()
            .map(|ic| {
                let w_cos = dot(&q_wvec, &ic.word_vec);
                let b_cos = dot(&q_bvec, &ic.bigram_vec);
                let lexical_score = 0.55 * w_cos + 0.45 * b_cos;

                let len_diff = (q_struct.char_count as f32 - ic.struct_feat.char_count as f32).abs();
                let len_sim = (-len_diff / 45.0).exp();
                let punct_sim = (if q_struct.has_question == ic.struct_feat.has_question {
                    0.25
                } else {
                    0.0
                }) + (if q_struct.has_exclaim == ic.struct_feat.has_exclaim {
                    0.25
                } else {
                    0.0
                }) + (if q_struct.has_sep == ic.struct_feat.has_sep {
                    0.25
                } else {
                    0.0
                }) + 0.25
                    * (1.0 - (q_struct.comma_density - ic.struct_feat.comma_density).abs() * 10.0)
                        .max(0.0);
                let structure_score = 0.5 * len_sim + 0.5 * punct_sim;

                let style_matched = requested_style.as_deref().is_some_and(|st| {
                    ic.clip
                        .style
                        .as_deref()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .as_deref()
                        == Some(st)
                });
                let tag_matched = !requested_tags.is_empty()
                    && ic
                        .clip
                        .tags
                        .iter()
                        .any(|t| requested_tags.contains(&t.trim().to_ascii_lowercase()));
                let tag_bonus = if style_matched || tag_matched {
                    0.05
                } else {
                    0.0
                };

                let quality_bonus = ic
                    .clip
                    .quality_score
                    .map(|q| 0.03 * ((q - 0.75) / 0.20).clamp(0.0, 1.0))
                    .unwrap_or(0.0);

                let score = 0.80 * lexical_score + 0.12 * structure_score + tag_bonus + quality_bonus;

                VoiceMatchCandidate {
                    clip_id: ic.clip.clip_id.clone(),
                    score: round4(score),
                    lexical_score: round4(lexical_score),
                    structure_score: round4(structure_score),
                    tag_bonus: round4(tag_bonus),
                    quality_bonus: round4(quality_bonus),
                    reference_text: ic.clip.reference_text.clone(),
                    match_text: ic.clip.match_text.clone(),
                    tags: ic.clip.tags.clone(),
                    style: ic.clip.style.clone(),
                    source: ic.clip.source.clone(),
                    duration_ms: ic.clip.duration_ms,
                }
            })
            .collect();

        let quality_map: HashMap<&str, f32> = self
            .indexed_clips
            .iter()
            .filter_map(|ic| {
                ic.clip
                    .quality_score
                    .map(|q| (ic.clip.clip_id.as_str(), q))
            })
            .collect();

        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    let qa = quality_map.get(a.clip_id.as_str()).copied().unwrap_or(0.0);
                    let qb = quality_map.get(b.clip_id.as_str()).copied().unwrap_or(0.0);
                    qb.partial_cmp(&qa).unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.clip_id.cmp(&b.clip_id))
        });

        scored.truncate(top_k);
        VoiceMatchResponse {
            voice_id: voice_id.to_string(),
            fallback_used,
            candidates: scored,
        }
    }
}

fn fallback_no_text_clips(
    voice_id: &str,
    all_clips: &[VoiceClip],
    default_clip_id: Option<&str>,
    excluded_ids: &HashSet<&str>,
) -> VoiceMatchResponse {
    let pick = default_clip_id
        .and_then(|id| {
            all_clips
                .iter()
                .find(|c| c.enabled && c.clip_id == id && !excluded_ids.contains(c.clip_id.as_str()))
        })
        .or_else(|| {
            all_clips
                .iter()
                .find(|c| c.enabled && !excluded_ids.contains(c.clip_id.as_str()))
        })
        .or_else(|| default_clip_id.and_then(|id| all_clips.iter().find(|c| c.clip_id == id)))
        .or_else(|| all_clips.iter().find(|c| c.enabled))
        .or_else(|| all_clips.first());

    let candidates = pick
        .into_iter()
        .map(|c| VoiceMatchCandidate {
            clip_id: c.clip_id.clone(),
            score: 0.0,
            lexical_score: 0.0,
            structure_score: 0.0,
            tag_bonus: 0.0,
            quality_bonus: 0.0,
            reference_text: c.reference_text.clone(),
            match_text: c.match_text.clone(),
            tags: c.tags.clone(),
            style: c.style.clone(),
            source: c.source.clone(),
            duration_ms: c.duration_ms,
        })
        .collect();

    VoiceMatchResponse {
        voice_id: voice_id.to_string(),
        fallback_used: true,
        candidates,
    }
}

pub fn matchable_text(clip: &VoiceClip) -> Option<&str> {
    clip.match_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            clip.reference_text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
    )
}

fn is_token_char(ch: char) -> bool {
    is_cjk(ch) || ch.is_ascii_alphanumeric()
}

fn is_cjk_stopword(ch: char) -> bool {
    matches!(
        ch,
        '的' | '了' | '着' | '过' | '是' | '在' | '和' | '与' | '把' | '被' | '给' | '让'
            | '对' | '向' | '从' | '到' | '这' | '那' | '也' | '都' | '就' | '还' | '却'
            | '而' | '并' | '或' | '啊' | '呢' | '吧' | '吗' | '呀' | '么'
    )
}

fn is_ascii_stopword(w: &str) -> bool {
    matches!(
        w,
        "the" | "a" | "an" | "is" | "are" | "was" | "were" | "to" | "of" | "in" | "on" | "at"
            | "and" | "or" | "for" | "it" | "this" | "that" | "with" | "as" | "by"
    )
}

fn word_phrase_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if !buf.is_empty() {
            let w = buf.to_ascii_lowercase();
            let has_digit = w.chars().any(|c| c.is_ascii_digit());
            if (w.len() >= 2 || has_digit) && !is_ascii_stopword(&w) {
                out.push(w);
            }
            buf.clear();
        }
    };

    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.len() >= 3 {
            for win in run.windows(3) {
                let s: String = win.iter().collect();
                out.push(s);
            }
        } else if run.len() == 2 {
            let s: String = run.iter().collect();
            out.push(s);
        }
        run.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            flush_cjk(&mut cjk_run, &mut tokens);
            ascii_buf.push(ch);
        } else if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut tokens);
            if !is_cjk_stopword(ch) {
                cjk_run.push(ch);
            } else {
                flush_cjk(&mut cjk_run, &mut tokens);
            }
        } else {
            flush_ascii(&mut ascii_buf, &mut tokens);
            flush_cjk(&mut cjk_run, &mut tokens);
        }
    }
    flush_ascii(&mut ascii_buf, &mut tokens);
    flush_cjk(&mut cjk_run, &mut tokens);
    tokens
}

fn char_bigram_tokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text
        .chars()
        .filter(|c| is_token_char(*c))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if chars.is_empty() {
        return Vec::new();
    }
    if chars.len() == 1 {
        return vec![chars[0].to_string()];
    }
    chars
        .windows(2)
        .map(|w| {
            let mut s = String::with_capacity(6);
            s.push(w[0]);
            s.push(w[1]);
            s
        })
        .collect()
}

fn build_idf(docs: &[Vec<String>]) -> HashMap<String, f32> {
    let n = docs.len() as f32;
    let mut df: HashMap<String, usize> = HashMap::new();
    for tokens in docs {
        let unique: HashSet<&String> = tokens.iter().collect();
        for tok in unique {
            *df.entry(tok.clone()).or_insert(0) += 1;
        }
    }
    df.into_iter()
        .map(|(tok, cnt)| (tok, ((n + 1.0) / (cnt as f32 + 1.0)).ln() + 1.0))
        .collect()
}

fn vectorize(tokens: &[String], idf: &HashMap<String, f32>) -> HashMap<String, f32> {
    if tokens.is_empty() {
        return HashMap::new();
    }
    let total = tokens.len() as f32;
    let mut tf: HashMap<&str, usize> = HashMap::new();
    for t in tokens {
        *tf.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut vec: HashMap<String, f32> = HashMap::with_capacity(tf.len());
    let mut norm_sq = 0.0f32;
    for (tok, cnt) in tf {
        let w = (cnt as f32 / total) * idf.get(tok).copied().unwrap_or(1.0);
        norm_sq += w * w;
        vec.insert(tok.to_string(), w);
    }
    let norm = norm_sq.sqrt();
    if norm <= 0.0 {
        return HashMap::new();
    }
    for v in vec.values_mut() {
        *v /= norm;
    }
    vec
}

fn dot(a: &HashMap<String, f32>, b: &HashMap<String, f32>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small
        .iter()
        .filter_map(|(k, v)| large.get(k).map(|lv| v * lv))
        .sum()
}

fn extract_struct_features(text: &str) -> StructFeatures {
    let char_count = text.chars().filter(|c| is_token_char(*c)).count();
    let has_question = text.contains('？') || text.contains('?');
    let has_exclaim = text.contains('！') || text.contains('!');
    let has_sep = text.contains('：') || text.contains(':') || text.contains('—');
    let comma_count = text
        .chars()
        .filter(|c| matches!(c, '，' | '、' | '；' | ',' | ';'))
        .count();
    let comma_density = comma_count as f32 / char_count.max(1) as f32;
    StructFeatures {
        char_count,
        has_question,
        has_exclaim,
        has_sep,
        comma_density,
    }
}

fn round4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(
        id: &str,
        text: &str,
        tags: &[&str],
        style: Option<&str>,
        source: Option<&str>,
        quality: Option<f32>,
    ) -> VoiceClip {
        VoiceClip {
            clip_id: id.to_string(),
            reference_text: Some(text.to_string()),
            match_text: None,
            tags: tags.iter().map(|s| s.to_string()).collect(),
            style: style.map(ToOwned::to_owned),
            source: source.map(ToOwned::to_owned),
            notes: None,
            quality_score: quality,
            enabled: true,
            is_default: false,
            duration_ms: 5000,
            sha256: id.to_string(),
            created_at: "2026-12-03T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn matches_lexically_and_structurally_closest_clip() {
        let clips = vec![
            clip(
                "c_intro",
                "各位观众大家好，欢迎收看今天的节目。",
                &["intro"],
                Some("plain"),
                Some("ep1"),
                Some(0.85),
            ),
            clip(
                "c_forensic",
                "法医在显微镜下检查了骨骼和血迹样本，通过DNA比对锁定了关键物证。",
                &["forensic"],
                Some("calm"),
                Some("ep1"),
                Some(0.88),
            ),
            clip(
                "c_question",
                "这名神秘人物究竟是谁？为什么他会出现在现场？",
                &["question"],
                Some("tense"),
                Some("ep2"),
                Some(0.86),
            ),
        ];

        let index = VoiceMatchIndex::build(&clips);
        let resp = index.match_clips(
            "v_test",
            &clips,
            Some("c_intro"),
            &VoiceMatchRequest {
                text: "经过DNA化验和骨骼显微镜比对，血迹物证终于水落石出。".to_string(),
                top_k: Some(3),
                ..Default::default()
            },
        );
        assert!(!resp.fallback_used);
        assert_eq!(resp.candidates[0].clip_id, "c_forensic");

        let q_resp = index.match_clips(
            "v_test",
            &clips,
            Some("c_intro"),
            &VoiceMatchRequest {
                text: "幕后真凶究竟是谁？".to_string(),
                top_k: Some(3),
                ..Default::default()
            },
        );
        assert_eq!(q_resp.candidates[0].clip_id, "c_question");
    }

    #[test]
    fn respects_tags_exclusions_and_falls_back_gracefully() {
        let clips = vec![
            clip("c_1", "法医检出DNA物证。", &["forensic"], None, Some("ep1"), Some(0.8)),
            clip("c_2", "今天天气真不错，适合出门散步。", &["daily"], None, Some("ep2"), Some(0.9)),
        ];
        let index = VoiceMatchIndex::build(&clips);

        // Exclude c_1 -> picks c_2
        let excl = index.match_clips(
            "v_test",
            &clips,
            Some("c_1"),
            &VoiceMatchRequest {
                text: "DNA物证".to_string(),
                exclude_clip_ids: vec!["c_1".to_string()],
                ..Default::default()
            },
        );
        assert!(!excl.fallback_used);
        assert_eq!(excl.candidates[0].clip_id, "c_2");

        // Request unknown tag -> falls back to full pool with fallback_used = true
        let fb = index.match_clips(
            "v_test",
            &clips,
            Some("c_1"),
            &VoiceMatchRequest {
                text: "DNA物证".to_string(),
                tags: vec!["nonexistent_tag".to_string()],
                ..Default::default()
            },
        );
        assert!(fb.fallback_used);
        assert_eq!(fb.candidates[0].clip_id, "c_1");
    }

    #[test]
    fn handles_voices_without_text_clips_via_default_fallback() {
        let mut c1 = clip("c_1", "", &[], None, None, None);
        c1.reference_text = None;
        let mut c2 = clip("c_2", "", &[], None, None, None);
        c2.reference_text = None;
        c2.is_default = true;
        let clips = vec![c1, c2];
        let index = VoiceMatchIndex::build(&clips);
        let resp = index.match_clips(
            "v_test",
            &clips,
            Some("c_2"),
            &VoiceMatchRequest {
                text: "任意文本".to_string(),
                ..Default::default()
            },
        );
        assert!(resp.fallback_used);
        assert_eq!(resp.candidates.len(), 1);
        assert_eq!(resp.candidates[0].clip_id, "c_2");
    }
}
