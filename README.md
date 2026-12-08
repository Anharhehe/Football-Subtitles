# Football Subtitles

Football Subtitles is a local application for recorded or live football commentary in Arabic, Spanish, French, German, and Italian. It combines faster-whisper transcription, optional lineup-based name correction, a football glossary, and local MarianMT translation to English. The CLI writes chunk-level logs; the web app stores transcripts and subtitles in SQLite.

## Install

Use Python 3.10 or 3.11, ffmpeg on `PATH`, and enough free disk space for the
selected Whisper and Marian model downloads and caches. RAM requirements depend
on model size and device; larger models can be slow or impractical on CPU.
Create a virtual environment and install the project dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Install `ffmpeg` separately and ensure it is available on `PATH`.
To recreate the pinned environment from the project root instead, use
`pip install -r requirements.lock`.

For the Windows/Python 3.11 GPU setup used by this project, replace a CPU-only
Torch wheel with the CUDA 13.4 build:

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade --force-reinstall "torch==2.15.0+cu134" --extra-index-url https://download.pytorch.org/whl/cu134
```

Confirm both model runtimes can see the GPU with
`.\venv\Scripts\python.exe -c "import torch, ctranslate2; print(torch.cuda.is_available(), ctranslate2.get_cuda_device_count())"`.

## Download models

Download once while online. The runtime uses only local models after this step:

```powershell

`scripts/fresh_install_check.ps1` (Windows PowerShell) and
`scripts/fresh_install_check.sh` (POSIX shell) check a new environment, the test
suite, and the demo `/api/config` endpoint. They install the full requirements
and may take time because ML libraries and models are large. Model downloads
must be completed once while online; after download, use the offline settings
shown in the recorded-file section.powershell
python -m fbsubs.cli download-models --whisper-model small
```

To try a smaller or larger Whisper model:

```powershell
python -m fbsubs.cli download-models --whisper-model base
```

## Match setup

The setup command accepts CSV, TXT, JSON, pasted text, or interactive typing. The corresponding sample files in `data/demo_lineups/` contain the same fictional teams and players.

```powershell
python -m fbsubs.cli setup --file data\demo_lineups\demo.csv --out matches\northport.json
python -m fbsubs.cli setup --text "Home: FC Northport`n9 Tomas Brenner (FW)`nAway: Dynamo Valley`n11 Kofi Mensarah (FW)" --out matches\northport.json
python -m fbsubs.cli setup --interactive --out matches\northport.json
python -m fbsubs.cli setup-show --match matches\northport.json
```

CSV requires `team` and `name` headers; `number`, `position`, and pipe-separated `aliases` are optional. TXT uses `Home:` and `Away:` sections, player lines such as `9 Tomas Brenner (FW) | Tomi, Tomas`, and optional `Aliases: Los Blancos, ريال مدريد`, `Referee:`, or `Coach:` lines. JSON uses the saved `MatchSetup` structure.

Built-in teams are a shortcut for team names and aliases; user-provided players and custom teams are always supported:

```powershell
python -m fbsubs.cli setup --builtin-home "Real Madrid" --builtin-away "Barcelona" --out matches\clasico.json
```

The built-in list has team aliases only, not rosters. Only include player names from a lineup supplied by the user.

## Recorded-file pipeline

Without a match file, the glossary is active and name correction is disabled. Pass `--match` to enable lineup correction. The Whisper names prompt remains off unless `--use-prompt` is specified:

```powershell
python -m fbsubs.cli run --file data\clips\es\match.mp4 --lang es --match matches\northport.json
python -m fbsubs.cli run --file data\clips\ar\match.mp4 --lang ar --match matches\northport.json --realtime
```

The supported `--lang` codes are `ar`, `es`, `fr`, `de`, and `it`. Existing Phase 1 options remain available, including `--model`, `--chunk-seconds`, `--max-seconds`, `--beam-asr`, `--beam-mt`, `--device`, `--realtime`, and `--out`. Use `--no-correct` to disable both lineup correction and glossary protection for a before/after comparison, or `--debug-correct` to print each accepted name correction. The lineup names prompt is off by default; pass `--use-prompt` to enable it.

`--device` selects faster-whisper/CTranslate2 only; `--mt-device` independently selects the Marian translator/PyTorch device. Both accept `auto`, `cpu`, or `cuda`. Auto-detection uses CTranslate2 for ASR and PyTorch for translation. `--compute-type` overrides Whisper's compute type; by default it is `float16` on CUDA and `int8` on CPU. The same choices are available under the web app's Advanced options. On Windows, the app adds installed `nvidia` package `bin` folders to DLL search paths before loading Whisper. ASR chunk errors are printed to the console; if the first three chunks fail with the same ASR error, processing stops and recommends `--device cpu`.

For difficult crowd recordings, `--no-vad` disables Whisper's VAD filter, while `--vad-threshold 0.35` lowers its speech threshold (default `0.5`). Select a non-default audio stream with `--audio-track 1`; `--normalize` enables ffmpeg's `dynaudnorm`; `--voice-filter` applies a 150-3800 Hz band-pass; and `--channel left` or `--channel right` selects one stereo channel instead of the default mono mix. Audio track, normalization, filtering, and channel selection apply to recorded files only.

Chunk output is printed and appended to the `.jsonl` log as soon as each chunk is processed. Records include raw and corrected text, name matches, glossary hits, per-stage timings, true delay, the source, and whether a placeholder fallback occurred. A summary JSON is written beside the log.

`delay_ms` is the processing delay after the chunk is complete. `true_delay_ms` compares emission time with the scheduled end of the chunk and is clamped at zero. The first chunk can still wait for its chunk interval; words at the beginning of a chunk have that additional buffering delay.

The end-of-run summary reports how many chunks Whisper classified as silence. If over half are silent, it suggests audio/VAD troubleshooting options.

Run offline after model download:

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; python -m fbsubs.cli run --file data\clips\es\match.wav --lang es
```

## Glossary

Built-in terms live in `data/glossary/glossary.json`, with at least 40 first-draft entries per language. Each entry has a source `term`, English equivalent, optional `variants`, and a `type` (`term`, `slang`, or `event`). Arabic entries may also specify a dialect. Add user entries in a JSON object keyed by language, then pass it with `--glossary-file`:

```json
{
  "es": [
    {"term": "golazo", "english": "a stunning goal", "variants": ["golazos"], "type": "slang"}
  ]
}
```

Entries from the extra file override built-in entries with the same normalized term. Matching protects the longest whole-word phrase first, using token spans in the original text so accent normalization does not shift replacement offsets. The placeholder test script compares `ZZ{n}ZZ`, `QX{n}`, `[{n}]`, `<{n}>`, and `XQ{n}X` with the local Marian models:

```powershell
python scripts\check_placeholders.py
```

On 20 Spanish sentence-context samples measured during implementation, all five formats survived 20/20 translations. `ZZ{n}ZZ` is the default, with the tie broken in favor of its clearly delimited format. Run the script after downloading the other language models to compare all five language pairs. A dropped placeholder triggers a second translation of the unprotected corrected text.

Please have a fluent speaker of each language review the glossary, especially Arabic dialect entries, before relying on its translations.

## Name evaluation

Three clearly marked synthetic example lines per language are provided in `data/name_tests/names_<lang>.jsonl`. Add at least 10 real examples per language from your own raw ASR output, with expected player/team names. The clean files contain 20 name-free sentences per language for measuring false positives.

```powershell
python -m fbsubs.cli eval-names --tests data\name_tests\names_es.jsonl --match matches\northport.json
python -m fbsubs.cli eval-names --all --match matches\northport.json
```

The command reports name accuracy before and after correction, false-positive sentences and changed words, and remaining incorrect expected names. Per-language JSON reports go to `outputs/name_eval_<lang>.json`.

## Live audio

List available input devices, then start a live stream:

```powershell
python -m fbsubs.cli list-devices
python -m fbsubs.cli live --lang es --match matches\northport.json --device-index 2 --duration 120
```

The live command accepts the same `--device`, `--mt-device`, and
`--compute-type` options as `run`.

The live source captures mono float audio at 16 kHz, falling back to the device's default rate with local resampling if needed. A bounded queue drops old audio rather than allowing latency to grow without limit. Ctrl+C stops the stream and writes the summary.

Live capture supports `--no-vad` and `--vad-threshold`. Audio-track selection, ffmpeg filters, and channel selection are file-only options; live capture rejects them rather than silently ignoring them.

Windows does not normally expose system playback as a microphone input. To capture commentary played on the computer, either enable **Stereo Mix** in Windows Sound settings or install a virtual audio cable such as VB-Cable. Select the resulting input device with `--device-index`.

## Web app

Start the web app with the real local ASR and translation pipeline:

```powershell
python -m fbsubs.cli serve
```

Open `http://127.0.0.1:8000/` for the one-page interface. It is plain HTML, CSS, and JavaScript with no external assets. Recorded playback starts when the server is ready; the audio is decoded before playback and then processed in real time so captions stay synchronized. Live sessions capture from the selected input device. For YouTube or other audio playing on the same computer, select **Stereo Mix/loopback**; a physical microphone does not automatically receive system playback. The UI shows processed and silence-skipped chunk counts and warns when live input contains no detected speech. After a refresh, the most recently used saved match and live-input settings are restored from history. Click a session in History to open its full transcript, including English, original, and corrected text when available. Stopping waits for any current model load or inference to finish; large models can take several minutes on CPU. The warmed ASR and translation models are reused between sessions.

The web app defaults to the tested GPU profile: `large-v3`, ASR CUDA with `float16`, translation CUDA, and VAD disabled. In Match Setup, upload `matches\match2.json`, preview it, and save it to use the same lineup as the CLI example. Change the device selectors to CPU if CUDA is unavailable.

For a model-free demo, run `python -m fbsubs.cli serve --demo`. It replays the fixed sample transcript in `data/demo_script_es.json` (about 2 minutes 50 seconds); it does not listen to the microphone or transcribe uploaded recordings. The page displays a demo-mode warning. Run `python -m fbsubs.cli serve` without `--demo` for real microphone or file transcription. The API also supports match setup, session status, transcript retrieval, SRT/TXT/JSON export, and transcript-grounded questions.

The CLI can query or export a saved session using the same local database:

```powershell
python -m fbsubs.cli ask --session SESSION_ID --question "Who scored first?"
python -m fbsubs.cli export --session SESSION_ID --format srt --out outputs\match.srt
```

## Transcript-grounded Q&A providers

The backend can use Anthropic, Ollama, or Groq for transcript-grounded
questions. To use Groq, set `FBSUBS_LLM_PROVIDER=groq`, `GROQ_API_KEY`, and
optionally `GROQ_MODEL` in the backend environment. The default model is
`openai/gpt-oss-120b`, which Groq currently lists as a production model:
[Groq supported models](https://console.groq.com/docs/models) and
[model details](https://console.groq.com/docs/model/openai/gpt-oss-120b).
Keep the API key on the backend; do not put it in frontend code or commit it.

For a one-request smoke test after setting a newly issued key in PowerShell:

```powershell
$env:GROQ_API_KEY = "YOUR_NEW_GROQ_KEY"
$env:FBSUBS_LLM_PROVIDER = "groq"
$env:GROQ_MODEL = "openai/gpt-oss-120b"
python -c "from fbsubs.server.llm import get_llm; print(get_llm().complete('Answer briefly.', 'Reply with Groq connection successful.'))"
```

Replace the placeholder only in your local shell after revoking any key that
has been shared; never paste a real key into source, documentation, or chat.

Measure subtitle-delay isolation while slow question answers run in parallel:

```powershell
python scripts\ask_load_test.py
```

The load test uses the fake real-time pipeline and a local fake LLM that waits five seconds; it makes no external LLM requests. Use `--duration 30` for a shorter check.

## Evaluation toolkit (Phase 4)

Evaluation runs locally and uses the same normalization for references and
hypotheses. Word and character errors are pooled over clips, not averaged as
per-clip percentages. Latin accents are preserved, Arabic orthographic variants
are normalized for Arabic, and hyphens/apostrophes become word boundaries.
Write numbers in references as spoken words.

Add human-checked source references and documented permission details to
`data/eval/manifest.json` before running metrics. The checked-in manifest is
intentionally empty: the local clips currently have no verified references or
documented licences. Source references belong in
`data/refs/<lang>/<clip>.txt`; English references belong in
`data/refs_en/<lang>/<clip>.txt` and must be human-written or human-verified.
Do not use unchecked LLM translations as references. See
`docs/LICENSES.md` before redistributing any media.

```powershell
python -m fbsubs.eval validate --manifest data/eval/manifest.json
python -m fbsubs.eval run --manifest data/eval/manifest.json --langs es ar
python -m fbsubs.eval metrics --run outputs/eval/latest
python -m fbsubs.eval delay --run outputs/eval/latest
python -m fbsubs.eval names --run outputs/eval/latest
python -m fbsubs.eval failures --run outputs/eval/latest
python -m fbsubs.eval report --run outputs/eval/latest
python -m fbsubs.eval all --manifest data/eval/manifest.json
```

End-to-end chrF++ and BLEU are corpus-level commentary scores; they are for
comparison between this project's languages and settings, not against news
benchmarks. Translation ratings, dialect labels, permissions, and reference
transcripts require human input. Files in `data/slang_tests/` and
`data/qa_tests/demo.jsonl` are synthetic starter cases, not real-match evidence.
See `report/REPORT_TEMPLATE.md`,
`docs/ARCHITECTURE.md`, `docs/KNOWN_ISSUES.md`, and `docs/DEMO.md`.

## Evaluate the real-time test clip

Place the Spanish video and its two timestamped reference transcripts in
`real time test/` as `clip.mp4`, `original language.txt`, and
`original translation.txt`. From the project root, run:

```powershell
.\venv\Scripts\python.exe ".\real time test\evaluate_clip.py"
```

The script uses the normal Spanish ASR and English translation pipeline. It
writes `model_spanish.txt`, `model_english.txt`, `model_subtitles.srt`, and
`evaluation_report.txt` under `real time test\evaluation_output\`. Timestamps
are removed from references before scoring, and processing is capped at the
shorter timestamped reference's coverage (or the lower `--max-seconds`, if
provided). The report includes Spanish ASR WER/CER and English subtitle WER/CER,
BLEU, and chrF++.
Lower WER/CER and higher BLEU/chrF++ are better; the scores measure text
similarity and should be reviewed alongside the transcripts for meaning and
timing. Use `--max-seconds 30` for a short smoke run before processing the full
video.

## Phase 1 and summaries

Generate a 10-second test tone and run a recorded clip without lineup correction:

```powershell
python scripts\make_test_tone.py
python -m fbsubs.cli run --file data\clips\test_tone.wav --lang es
python -m fbsubs.cli summarize --log outputs\test_tone_es.jsonl
```

Fixed cuts can split a word at a boundary; a later VAD-based chunker can improve boundaries. The ASR layer retains the Phase 1 repetition fallback and collapses loops; chunks with more than six recognized words per second are logged as `suspect` and not translated.

## Decisions

- Fixed, non-overlapping chunks remain the default; chunks shorter than 0.5 seconds are dropped.
- Name matching uses normalized exact lookup first, then RapidFuzz with a phonetic confirmation for non-strong fuzzy matches.
- Placeholder format `ZZ{n}ZZ` was selected from the measured Spanish survival comparison above; compare the remaining language pairs with `check_placeholders.py`.
- Live audio queue capacity is scaled to hold approximately `queue_max` chunks of callback blocks.
- Local glossary and stopword seed lists are first drafts, not authoritative linguistic references.
- Phase 3 cues are immutable after scheduling; long words are split only when no word boundary can keep lines within 42 characters.
- SQLite connections are opened and closed per operation, so no connection crosses threads; the dedicated writer commits each transcript record and its cues together.
- Match facts are generated once when a match is saved, using only team, player, and explicitly identified referee data from the setup.
- RAG calls an LLM only after transcript or distinctive match-fact evidence passes the gate; citations must point to context IDs, including `F`-prefixed match-fact IDs.
- LLM providers are selected with environment variables; Anthropic is imported only when that provider is used, and the Ollama client uses the standard library HTTP stack.
- Evaluation normalization preserves Latin accents and only applies Arabic-specific normalization to Arabic. Punctuation is removed; hyphens and apostrophes become word boundaries.
- Evaluation aggregates edit counts over all clips in a language. Missing references, permissions, and human ratings remain missing rather than receiving invented defaults.

## Known issues

- Arabic names matched against Latin-only lineups are best-effort phonetic matches; provide Arabic aliases when possible.
- First-name-only mentions are exact-match only to reduce false positives.
- Built-in teams provide aliases only; they do not supply current rosters.
- A fluent speaker should review each language's glossary, particularly dialectal Arabic.
- Fixed chunk boundaries and occasional Whisper hallucinations on silence remain possible.

## Clip register

| lang | clip | duration | source/licence | reference written (Y/N) |
|---|---|---:|---|---|
| ar |  |  |  |  |
| es |  |  |  |  |
| fr |  |  |  |  |
| de |  |  |  |  |
| it |  |  |  |  |

Only add clips that you have the right to use.
