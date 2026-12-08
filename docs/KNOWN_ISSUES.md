# Known issues

- Arabic player-name correction is best-effort when the lineup contains only
  Latin spelling; Arabic aliases improve matching.
- Fixed chunk boundaries can split words, and Whisper may hallucinate on silence.
- Commentary audio quality, dialect, speaker pace, and available references vary;
  results must be reported with their sample sizes.
- Evaluation scores are unavailable until human-checked source transcripts,
  human-written or verified English translations, and clip permissions are added
  to `data/eval/manifest.json`.
- Large Whisper models can take several minutes to load or stop on CPU.
