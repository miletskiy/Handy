//! tinyasr (dkaraush/tinyasr): a pure-Rust, CPU-only recognizer for `.tzf`
//! models. Runs inside the transcribe worker next to transcribe.cpp; the
//! worker picks it by the model file's extension.

use super::protocol::LoadedInfo;
use std::path::{Path, PathBuf};
use transcribe_cpp::{Capabilities, TimestampKind, Transcript};

/// Silero VAD file that must sit next to every `.tzf` model.
pub const VAD_FILE_NAME: &str = "silero_vad.onnx";

/// Most threads tinyasr gets: its gains flatten past a few cores.
const MAX_THREADS: usize = 4;

/// Text of a full pass, and the language it was recognized in (None when
/// nothing was said).
pub struct TinyText {
    pub text: String,
    pub language: Option<String>,
}

/// A loaded tinyasr recognizer (model + VAD).
pub struct TinyEngine {
    models: tinyasr::Models,
}

/// Whether `path` is a tinyasr model (`.tzf`, any case; not `.tzf.gz`).
pub fn is_tinyasr_model(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tzf"))
}

/// The Silero VAD file tinyasr needs, in the model's folder.
pub fn vad_path_for(model: &Path) -> PathBuf {
    model
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join(VAD_FILE_NAME)
}

impl TinyEngine {
    pub fn load(path: &Path) -> Result<Self, String> {
        let vad_path = vad_path_for(path);
        let asr = std::fs::read(path)
            .map_err(|e| format!("Failed to read tinyasr model {}: {e}", path.display()))?;
        let vad = std::fs::read(&vad_path).map_err(|e| {
            format!(
                "Failed to read {VAD_FILE_NAME} for tinyasr ({}): {e}",
                vad_path.display()
            )
        })?;
        let mut models = tinyasr::Models::load(tinyasr::Files {
            asr: &asr,
            vad: &vad,
        })
        .map_err(|e| format!("Failed to load tinyasr model {}: {e}", path.display()))?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(MAX_THREADS);
        models.set_threads(threads);
        Ok(Self { models })
    }

    /// The model's language codes, in its order.
    pub fn langs(&self) -> Vec<String> {
        self.models
            .langs()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// Full-context pass over the whole recording (16 kHz mono). With no
    /// usable `language`, tinyasr decodes each piece in every model language
    /// and keeps the surest (about 3x the work for en-ru-uk): keep the
    /// language set in Handy.
    pub fn transcribe(&self, pcm: &[f32], language: Option<&str>) -> TinyText {
        let model_langs = self.langs();
        let langs = langs_for(&model_langs, language);
        if let Some(lang) = language.filter(|l| langs.is_empty() && *l != "auto") {
            log::warn!(
                "tinyasr: the model has no language '{lang}' ({}); recognizing in all of them",
                model_langs.join(", ")
            );
        }
        let mut run = tinyasr::Transcription::new(&self.models, pcm, &langs, tinyasr::DEFAULT_BEAM);
        // `lang()` right after a piece is that piece's language (Handy binds
        // no tinypar model, so there is no lookahead past it).
        let pieces = std::iter::from_fn(|| {
            let piece = run.next()?;
            let lang = run.lang().to_string();
            Some((piece, lang))
        });
        fold_pieces(pieces)
    }
}

/// What the worker reports for a loaded tinyasr model. Long-form: tinyasr
/// cuts the recording at pauses itself, so Handy hands it the whole clip.
pub fn tiny_loaded_info(path: &Path, langs: Vec<String>) -> LoadedInfo {
    LoadedInfo {
        arch: "tinyasr".to_string(),
        variant: path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
        backend: "cpu".to_string(),
        device: "CPU".to_string(),
        device_uuid: None,
        on_gpu: false,
        capabilities: Capabilities {
            native_sample_rate: tinyasr::SAMPLE_RATE as i32,
            languages: language_tags(&langs),
            translate_target_languages: Vec::new(),
            max_timestamp_kind: TimestampKind::None,
            supports_language_detect: true,
            supports_translate: false,
            supports_streaming: false,
            supports_spec_decode: false,
            max_audio_ms: 0,
        },
        supports_initial_prompt: false,
        supports_long_form: true,
        supports_vocabulary: false,
    }
}

/// A transcript carrying only the text (and language, when known).
pub fn tiny_transcript(text: String, language: Option<String>) -> Transcript {
    Transcript {
        raw_text: text.clone(),
        text,
        language,
        timestamp_kind: TimestampKind::None,
        ..Default::default()
    }
}

/// A model's language code as a BCP-47 tag, the form the rest of Handy
/// (and the settings UI's `Intl` calls) expects. tinyasr files also use `_`
/// and spelled-out or lower-case scripts (`sr_latn`, `uz_cyrillic`), which
/// are not valid tags. A code that still isn't a valid tag (a subtag other
/// than 2-8 ASCII letters or digits) falls back to its primary subtag.
/// Inference keeps the model's own codes.
fn language_tag(code: &str) -> String {
    let mut parts = code.split(['_', '-']);
    let primary = parts.next().unwrap_or_default().to_ascii_lowercase();
    let mut tag = primary.clone();
    for part in parts {
        let script = match part.to_ascii_lowercase().as_str() {
            "arabic" => "Arab".to_string(),
            "cyrillic" => "Cyrl".to_string(),
            "devanagari" => "Deva".to_string(),
            "latin" => "Latn".to_string(),
            "simplified" => "Hans".to_string(),
            "traditional" => "Hant".to_string(),
            p if p.len() == 4 && p.chars().all(|c| c.is_ascii_alphabetic()) => {
                p[..1].to_ascii_uppercase() + &p[1..]
            }
            _ => part.to_string(),
        };
        if !valid_subtag(&script) {
            return primary;
        }
        tag.push('-');
        tag.push_str(&script);
    }
    tag
}

/// A BCP-47 subtag: 2-8 ASCII letters or digits.
fn valid_subtag(subtag: &str) -> bool {
    (2..=8).contains(&subtag.len()) && subtag.chars().all(|c| c.is_ascii_alphanumeric())
}

/// The model's languages as BCP-47 tags, each once, in the model's order.
fn language_tags(codes: &[String]) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    for tag in codes.iter().map(|c| language_tag(c)) {
        if !tags.contains(&tag) {
            tags.push(tag);
        }
    }
    tags
}

/// The language to report for a transcript, as a BCP-47 tag: the
/// recognized one, else the setting when the model has that language (so
/// never `auto` or a language the model can't speak), else None.
pub fn transcript_language(
    detected: Option<String>,
    model_langs: &[String],
    setting: Option<&str>,
) -> Option<String> {
    detected
        .as_deref()
        .or_else(|| langs_for(model_langs, setting).first().copied())
        .map(language_tag)
}

/// `[language]` (the model's own code) when the model has it, by its code
/// or its BCP-47 tag, case ignored; failing that, by the setting's primary
/// subtag (`zh-Hans` or `pt-BR` picks a model's `zh` or `pt`); else `[]`,
/// which lets tinyasr pick among all of the model's languages.
fn langs_for<'a>(model_langs: &'a [String], language: Option<&str>) -> Vec<&'a str> {
    let find = |lang: &str| {
        model_langs
            .iter()
            .find(|l| l.eq_ignore_ascii_case(lang) || language_tag(l).eq_ignore_ascii_case(lang))
    };
    language
        .and_then(|lang| {
            find(lang).or_else(|| {
                let primary = lang.split(['_', '-']).next().unwrap_or_default();
                (primary != lang).then(|| find(primary)).flatten()
            })
        })
        .map(|l| vec![l.as_str()])
        .unwrap_or_default()
}

/// The text of a pass from its pieces and their languages. Within a piece
/// words are joined by spaces (none before a `join` word); pieces are
/// joined as Handy joins chunks (no space next to unspaced script such as
/// Chinese). The language is reported only when every piece with words
/// agrees (as Handy does across chunks); mixed languages, or nothing said,
/// leave it None.
fn fold_pieces(pieces: impl IntoIterator<Item = (Vec<tinyasr::Word>, String)>) -> TinyText {
    let mut texts: Vec<String> = Vec::new();
    let mut language: Option<String> = None;
    let mut mixed = false;
    for (piece, lang) in pieces {
        if piece.is_empty() {
            continue;
        }
        match &language {
            None => language = Some(lang),
            Some(first) if *first != lang => mixed = true,
            Some(_) => {}
        }
        let mut text = String::new();
        for (i, word) in piece.into_iter().enumerate() {
            if i > 0 && !word.join {
                text.push(' ');
            }
            text.push_str(&word.text);
        }
        texts.push(text);
    }
    let text = crate::audio_toolkit::chunking::join_transcripts(&texts);
    let language = language.filter(|_| !mixed && !text.is_empty());
    TinyText { text, language }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use tinyasr::Word;

    fn w(text: &str, join: bool) -> Word {
        Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.0,
            join,
        }
    }

    #[test]
    fn detects_tzf_by_extension() {
        assert!(is_tinyasr_model(Path::new("a/en-ru-uk.tzf")));
        assert!(is_tinyasr_model(Path::new("a/x.TZF")));
        assert!(!is_tinyasr_model(Path::new("a/x.gguf")));
        assert!(!is_tinyasr_model(Path::new("a/x.tzf.gz")));
    }

    #[test]
    fn vad_sits_next_to_the_model() {
        assert_eq!(
            vad_path_for(Path::new("/m/en-ru-uk.tzf")),
            PathBuf::from("/m/silero_vad.onnx")
        );
    }

    #[test]
    fn langs_for_picks_the_setting_only_when_the_model_has_it() {
        let model: Vec<String> = ["en", "ru", "uk"].iter().map(|s| s.to_string()).collect();
        assert_eq!(langs_for(&model, Some("uk")), vec!["uk"]);
        assert_eq!(langs_for(&model, Some("UK")), vec!["uk"]);
        assert!(langs_for(&model, Some("de")).is_empty());
        assert!(langs_for(&model, Some("auto")).is_empty());
        assert!(langs_for(&model, None).is_empty());
    }

    #[test]
    fn langs_for_falls_back_to_the_settings_primary_subtag() {
        let model = real_codes(&["en", "zh", "pt"]);
        assert_eq!(langs_for(&model, Some("zh-Hans")), vec!["zh"]);
        assert_eq!(langs_for(&model, Some("pt-BR")), vec!["pt"]);
        assert_eq!(langs_for(&model, Some("PT_br")), vec!["pt"]);
        assert!(langs_for(&model, Some("de-DE")).is_empty());
        // An exact match wins over the primary subtag.
        let balkan = real_codes(&["sr", "sr_latn"]);
        assert_eq!(langs_for(&balkan, Some("sr-Latn")), vec!["sr_latn"]);
        assert_eq!(langs_for(&balkan, Some("sr-Cyrl")), vec!["sr"]);
        assert_eq!(
            transcript_language(None, &model, Some("zh-Hans")).as_deref(),
            Some("zh")
        );
    }

    #[test]
    fn unknown_long_parts_fall_back_to_the_primary_subtag() {
        assert_eq!(language_tag("uz_devanagari"), "uz-Deva");
        assert_eq!(language_tag("ar_arabic"), "ar-Arab");
        assert_eq!(language_tag("zh_simplified"), "zh-Hans");
        assert_eq!(language_tag("zh_traditional"), "zh-Hant");
        // Not a valid subtag: too long, too short, or not alphanumeric.
        assert_eq!(language_tag("uz_somethinglong"), "uz");
        assert_eq!(language_tag("uz_x"), "uz");
        assert_eq!(language_tag("uz_lat.n"), "uz");
        assert_eq!(language_tag("UZ_Latn_somethinglong"), "uz");
    }

    /// Language codes read from real tinyasr 0.1.0 model files.
    fn real_codes(codes: &[&str]) -> Vec<String> {
        codes.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn real_model_codes_become_valid_language_tags() {
        // bg-sr-hr-bs-sl-mk.tzf
        let balkan = real_codes(&["bg", "sr", "sr_latn", "hr", "bs", "sl", "mk"]);
        assert_eq!(
            language_tags(&balkan),
            vec!["bg", "sr", "sr-Latn", "hr", "bs", "sl", "mk"]
        );
        // uz.tzf
        let uz = real_codes(&["en", "uz-Latn", "uz-Latin-Russian", "uz-Cyrl"]);
        assert_eq!(
            language_tags(&uz),
            vec!["en", "uz-Latn", "uz-Latn-Russian", "uz-Cyrl"]
        );
        // The crate's documented example, and duplicates after normalizing.
        assert_eq!(language_tag("uz_cyrillic"), "uz-Cyrl");
        assert_eq!(
            language_tags(&real_codes(&["sr_latn", "sr-Latn", "SR_LATN"])),
            vec!["sr-Latn"]
        );
        // No tag keeps an underscore (`Intl` throws a RangeError on one).
        for tag in language_tags(&balkan).iter().chain(&language_tags(&uz)) {
            assert!(!tag.contains('_'), "{tag}");
        }
    }

    #[test]
    fn a_language_tag_selects_the_models_own_code() {
        let balkan = real_codes(&["bg", "sr", "sr_latn", "hr", "bs", "sl", "mk"]);
        assert_eq!(langs_for(&balkan, Some("sr-Latn")), vec!["sr_latn"]);
        assert_eq!(langs_for(&balkan, Some("sr_latn")), vec!["sr_latn"]);
        assert_eq!(langs_for(&balkan, Some("sr")), vec!["sr"]);
        let uz = real_codes(&["en", "uz-Latn", "uz-Latin-Russian", "uz-Cyrl"]);
        assert_eq!(
            langs_for(&uz, Some("uz-Latn-Russian")),
            vec!["uz-Latin-Russian"]
        );
        // The transcript reports the tag, not the file's code.
        assert_eq!(
            transcript_language(Some("sr_latn".to_string()), &balkan, None).as_deref(),
            Some("sr-Latn")
        );
        assert_eq!(
            transcript_language(None, &balkan, Some("sr-Latn")).as_deref(),
            Some("sr-Latn")
        );
    }

    #[test]
    fn transcript_language_falls_back_only_to_a_model_language() {
        let model = en_ru_uk();
        let lang = |detected: Option<&str>, setting: Option<&str>| {
            transcript_language(detected.map(str::to_string), &model, setting)
        };
        assert_eq!(lang(Some("ru"), Some("uk")).as_deref(), Some("ru"));
        assert_eq!(lang(None, Some("uk")).as_deref(), Some("uk"));
        assert_eq!(lang(None, Some("UK")).as_deref(), Some("uk"));
        assert_eq!(lang(None, Some("auto")), None);
        assert_eq!(lang(None, Some("de")), None);
        assert_eq!(lang(None, None), None);
    }

    #[test]
    fn join_pieces_spaces_words_and_pieces() {
        let text = join_pieces(vec![vec![w("Привіт,", false)], vec![w("світ.", false)]]);
        assert_eq!(text, "Привіт, світ.");
    }

    #[test]
    fn join_pieces_glues_join_words() {
        let text = join_pieces(vec![vec![w("ab", false), w("cd", true), w("ef", false)]]);
        assert_eq!(text, "abcd ef");
    }

    #[test]
    fn join_pieces_never_glues_across_pieces() {
        let text = join_pieces(vec![
            vec![w("ab", false)],
            vec![w("cd", true), w("ef", true)],
        ]);
        assert_eq!(text, "ab cdef");
        // An empty piece adds no extra space.
        let text = join_pieces(vec![vec![w("ab", false)], vec![], vec![w("cd", false)]]);
        assert_eq!(text, "ab cd");
    }

    /// The text of pieces all in one language.
    fn join_pieces(pieces: Vec<Vec<Word>>) -> String {
        fold_pieces(pieces.into_iter().map(|p| (p, "en".to_string()))).text
    }

    fn piece(text: &str, lang: &str) -> (Vec<Word>, String) {
        (vec![w(text, false)], lang.to_string())
    }

    #[test]
    fn fold_pieces_reports_a_language_only_when_all_pieces_agree() {
        let same = fold_pieces(vec![piece("Привіт.", "uk"), piece("Як справи?", "uk")]);
        assert_eq!(same.text, "Привіт. Як справи?");
        assert_eq!(same.language.as_deref(), Some("uk"));

        // English dictation ending with a Ukrainian sentence: unknown, not
        // the last piece's language.
        let mixed = fold_pieces(vec![
            piece("Hello there.", "en"),
            piece("See you.", "en"),
            piece("Дякую.", "uk"),
        ]);
        assert_eq!(mixed.text, "Hello there. See you. Дякую.");
        assert_eq!(mixed.language, None);

        // An empty piece has no say in the language.
        let gap = fold_pieces(vec![
            piece("Hello.", "en"),
            (Vec::new(), "uk".to_string()),
            piece("Bye.", "en"),
        ]);
        assert_eq!(gap.text, "Hello. Bye.");
        assert_eq!(gap.language.as_deref(), Some("en"));

        // Nothing said: no language.
        let empty = fold_pieces(vec![(Vec::new(), "uk".to_string())]);
        assert_eq!(empty.text, "");
        assert_eq!(empty.language, None);
    }

    #[test]
    fn join_pieces_adds_no_space_next_to_unspaced_script() {
        let zh = join_pieces(vec![vec![w("你好。", false)], vec![w("世界。", false)]]);
        assert_eq!(zh, "你好。世界。");
        let uk = join_pieces(vec![vec![w("Привіт.", false)], vec![w("Світ.", false)]]);
        assert_eq!(uk, "Привіт. Світ.");
    }

    #[test]
    fn join_pieces_empty_is_empty() {
        assert_eq!(join_pieces(vec![]), "");
        assert_eq!(join_pieces(vec![vec![], vec![]]), "");
    }

    fn en_ru_uk() -> Vec<String> {
        ["en", "ru", "uk"].iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn tiny_loaded_info_is_long_form_batch() {
        use crate::managers::transcription::policy::{
            batch_decode, live_decode, BatchDecode, LiveDecode, ModelTraits,
        };
        let info = tiny_loaded_info(Path::new("/m/en-ru-uk.tzf"), en_ru_uk());
        assert_eq!(info.arch, "tinyasr");
        assert_eq!(info.variant, "en-ru-uk");
        assert_eq!(info.backend, "cpu");
        assert!(!info.on_gpu);
        assert!(info.supports_long_form);
        assert!(!info.supports_initial_prompt);
        assert!(!info.supports_vocabulary);
        assert!(!info.capabilities.supports_streaming);
        assert!(!info.capabilities.supports_translate);
        assert!(info.capabilities.supports_language_detect);
        assert_eq!(info.capabilities.languages, en_ru_uk());
        let traits = ModelTraits::of(&info);
        // Whole recording in one run even with long-form chunking on.
        assert_eq!(batch_decode(traits, true), BatchDecode::Whole);
        assert_eq!(live_decode(traits, true), LiveDecode::None);
    }

    #[test]
    fn tiny_transcript_carries_text() {
        let t = tiny_transcript("Привіт, світ.".to_string(), Some("uk".to_string()));
        assert_eq!(t.text, "Привіт, світ.");
        assert_eq!(t.raw_text, "Привіт, світ.");
        assert_eq!(t.language.as_deref(), Some("uk"));
    }

    fn model_path() -> PathBuf {
        PathBuf::from(std::env::var("TINYASR_MODEL").expect("set TINYASR_MODEL to a .tzf"))
    }

    /// 16 kHz mono 16-bit PCM WAV → f32 samples.
    fn read_wav(path: &Path) -> Vec<f32> {
        let mut reader = hound::WavReader::open(path).expect("open wav");
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, tinyasr::SAMPLE_RATE, "need 16 kHz");
        assert_eq!(spec.channels, 1, "need mono");
        reader
            .samples::<i16>()
            .map(|s| s.expect("sample") as f32 / 32768.0)
            .collect()
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn load_reports_uk() {
        let engine = TinyEngine::load(&model_path()).expect("load");
        assert!(engine.langs().iter().any(|l| l == "uk"));
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn transcribe_silence_is_empty() {
        let engine = TinyEngine::load(&model_path()).expect("load");
        let silence = vec![0.0f32; 3 * tinyasr::SAMPLE_RATE as usize];
        assert_eq!(engine.transcribe(&silence, Some("uk")).text, "");
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn transcribe_empty_and_sub_vad_window_audio_is_empty() {
        let engine = TinyEngine::load(&model_path()).expect("load");
        for (name, pcm) in [
            ("empty", Vec::new()),
            // 160 samples: shorter than one 512-sample VAD window.
            ("10 ms", vec![0.01f32; tinyasr::SAMPLE_RATE as usize / 100]),
            // 1600 samples: a few VAD windows of near-silence.
            ("100 ms", vec![0.01f32; tinyasr::SAMPLE_RATE as usize / 10]),
        ] {
            for language in [Some("uk"), None] {
                let out = engine.transcribe(&pcm, language);
                assert_eq!(out.text, "", "{name} {language:?}");
                assert_eq!(out.language, None, "{name} {language:?}");
            }
        }
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL and TINYASR_WAV"]
    fn transcribe_wav_is_nonempty() {
        let engine = TinyEngine::load(&model_path()).expect("load");
        let wav = PathBuf::from(std::env::var("TINYASR_WAV").expect("set TINYASR_WAV"));
        let text = engine.transcribe(&read_wav(&wav), Some("uk")).text;
        eprintln!("tinyasr: {text}");
        assert!(!text.is_empty());
        assert!(text.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)));
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL and TINYASR_WAV"]
    fn auto_language_reports_the_detected_one() {
        let engine = TinyEngine::load(&model_path()).expect("load");
        let wav = PathBuf::from(std::env::var("TINYASR_WAV").expect("set TINYASR_WAV"));
        let out = engine.transcribe(&read_wav(&wav), None);
        assert!(!out.text.is_empty());
        assert_eq!(out.language.as_deref(), Some("uk"));
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn silence_reports_no_language() {
        let engine = TinyEngine::load(&model_path()).expect("load");
        let silence = vec![0.0f32; 3 * tinyasr::SAMPLE_RATE as usize];
        assert_eq!(engine.transcribe(&silence, None).language, None);
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn load_corrupt_models_errors_without_panicking() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = std::fs::read(model_path()).expect("read model");
        std::fs::copy(vad_path_for(&model_path()), dir.path().join(VAD_FILE_NAME)).unwrap();
        let n = model.len();
        let variants: Vec<(&str, Vec<u8>)> = vec![
            (
                "garbage",
                (0..4096u32)
                    .map(|i| (i.wrapping_mul(2654435761u32) >> 24) as u8)
                    .collect(),
            ),
            ("header_only", model[..64.min(n)].to_vec()),
            ("ff_middle", {
                let mut m = model.clone();
                for b in &mut m[n / 4..n / 4 + (1 << 20)] {
                    *b = 0xFF;
                }
                m
            }),
            ("ff_start", {
                let mut m = model.clone();
                for b in &mut m[16..4096] {
                    *b = 0xFF;
                }
                m
            }),
            ("zero_tail", {
                let mut m = model.clone();
                for b in &mut m[n / 2..] {
                    *b = 0;
                }
                m
            }),
        ];
        for (name, bytes) in variants {
            let p = dir.path().join("x.tzf");
            std::fs::write(&p, &bytes).unwrap();
            // A panic here would crash the worker, which the supervisor
            // blames on the GPU; a clean Err only fails this load.
            let r = std::panic::catch_unwind(|| TinyEngine::load(&p).map(|_| ()));
            let err = r
                .unwrap_or_else(|_| panic!("{name}: load panicked"))
                .err()
                .unwrap_or_else(|| panic!("{name}: corrupt model loaded"));
            assert!(err.contains("x.tzf"), "{name}: {err}");
        }
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn load_truncated_model_errors_without_panicking() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = std::fs::read(model_path()).expect("read model");
        let copy = dir.path().join("en-ru-uk.tzf");
        std::fs::write(&copy, &model[..model.len() / 3]).expect("write truncated");
        std::fs::copy(vad_path_for(&model_path()), vad_path_for(&copy)).expect("copy vad");
        let err = TinyEngine::load(&copy)
            .err()
            .expect("truncated model must fail");
        assert!(err.contains("en-ru-uk.tzf"), "{err}");
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn load_missing_vad_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let copy = dir.path().join("en-ru-uk.tzf");
        std::fs::copy(model_path(), &copy).expect("copy model");
        let err = TinyEngine::load(&copy)
            .err()
            .expect("must fail without VAD");
        assert!(err.contains("silero_vad.onnx"), "{err}");
    }
}
