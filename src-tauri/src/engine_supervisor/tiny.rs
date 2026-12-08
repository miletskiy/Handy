//! tinyasr (dkaraush/tinyasr): a pure-Rust, CPU-only recognizer for `.tzf`
//! models. Runs inside the transcribe worker next to transcribe.cpp; the
//! worker picks it by the model file's extension.

use std::path::{Path, PathBuf};

/// Silero VAD file that must sit next to every `.tzf` model.
pub const VAD_FILE_NAME: &str = "silero_vad.onnx";

/// Most threads tinyasr gets: its gains flatten past a few cores.
const MAX_THREADS: usize = 4;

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
        self.models.langs().into_iter().map(str::to_string).collect()
    }

    /// Full-context pass over the whole recording (16 kHz mono).
    pub fn transcribe(&self, pcm: &[f32], language: Option<&str>) -> String {
        let model_langs = self.langs();
        let langs = langs_for(&model_langs, language);
        let pieces =
            tinyasr::Transcription::new(&self.models, pcm, &langs, tinyasr::DEFAULT_BEAM).collect();
        join_pieces(pieces)
    }
}

/// `[language]` when the model has it (case ignored), else `[]`, which lets
/// tinyasr pick among all of the model's languages.
fn langs_for<'a>(model_langs: &'a [String], language: Option<&str>) -> Vec<&'a str> {
    language
        .and_then(|lang| model_langs.iter().find(|l| l.eq_ignore_ascii_case(lang)))
        .map(|l| vec![l.as_str()])
        .unwrap_or_default()
}

/// Words joined by spaces (none before a `join` word), pieces by spaces.
fn join_pieces(pieces: Vec<Vec<tinyasr::Word>>) -> String {
    let mut text = String::new();
    for word in pieces.into_iter().flatten() {
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
    text.trim().to_string()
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
    fn join_pieces_empty_is_empty() {
        assert_eq!(join_pieces(vec![]), "");
        assert_eq!(join_pieces(vec![vec![], vec![]]), "");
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
        assert_eq!(engine.transcribe(&silence, Some("uk")), "");
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL and TINYASR_WAV"]
    fn transcribe_wav_is_nonempty() {
        let engine = TinyEngine::load(&model_path()).expect("load");
        let wav = PathBuf::from(std::env::var("TINYASR_WAV").expect("set TINYASR_WAV"));
        let text = engine.transcribe(&read_wav(&wav), Some("uk"));
        eprintln!("tinyasr: {text}");
        assert!(!text.is_empty());
        assert!(text.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)));
    }

    #[test]
    #[ignore = "needs TINYASR_MODEL"]
    fn load_missing_vad_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let copy = dir.path().join("en-ru-uk.tzf");
        std::fs::copy(model_path(), &copy).expect("copy model");
        let err = TinyEngine::load(&copy).err().expect("must fail without VAD");
        assert!(err.contains("silero_vad.onnx"), "{err}");
    }
}
