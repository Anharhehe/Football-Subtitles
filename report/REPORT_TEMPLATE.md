# Football Subtitles Evaluation Report

Replace each placeholder with values copied from the generated `results.md` and
include the relevant clip, word, and chunk counts. Do not report a metric when
its reference data or sample size is missing.

## 1. Overview and architecture

Describe the two lanes, the local data flow, and attach the architecture diagram.
State which parts run locally and identify the optional question-answering LLM.

## 2. Data

Paste the clip inventory with language, source, licence, duration, reference-word
count, reference author, and native-speaker review status. State whether references
are verbatim in the spoken language and whether English references were human
written or human verified.

## 3. Method

Describe ASR and chunking, evaluation normalization, glossary and lineup correction,
translation placeholders, subtitle stabilization, transcript storage, and RAG.
Explain why the LLM is outside the latency-sensitive transcription lane.

## 4. Results

### 4.1 WER and CER

Paste pooled raw and corrected results with substitutions, deletions, insertions,
clips, reference words, and chunks.

### 4.2 Translation quality

Report end-to-end chrF++ and BLEU, MT-only oracle chrF++, manual rating counts,
and rater counts.

### 4.3 Delay and viewer delay

Paste stage delay statistics, their source labels, hardware, and the viewer-delay
formula and assumptions.

### 4.4 Name accuracy

Report before/after precision and recall, false-positive sentences, changed words,
spurious names, and reference mention counts.

### 4.5 Slang and glossary

Report accuracy off/on, test counts, placeholder fallback count, and any leftover
placeholder count.

### 4.6 Question answering

Report found accuracy, correct answer rate, false answer rate, missed rate,
citation validity, mode share, and latency for configured-LLM and no-LLM runs.

### 4.7 Ablations and stress tests

Report settings, model/VAD/prompt/chunk configurations, SNR levels and whether
noise is synthetic or recorded, and lineup completeness results.

## 5. Arabic deep dive

Report measured clip, reference-word, and speaker counts; dialects present; WER,
CER, translation and manual-rating results; categorized error examples; dialect
lexicon analysis; and model/VAD comparisons. State explicitly what the sample
does not support.

## 6. Failure analysis

Use real examples from `failures.md` and `worst_chunks.md`. Include counts by
category and do not generalize beyond observed data.

## 7. Limitations and reproducibility

Describe sample sizes, reference authors and reviewers, synthetic noise if used,
hardware limits, package versions, and exact commands needed to repeat `eval all`.

## Claims checklist

- Every empirical claim has a number or a concrete example beside it.
- Every reported number appears in generated results files and includes sample size.
- Every figure caption identifies the sample size.
- No conclusion is stronger than the available data.
