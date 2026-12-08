# Architecture

The application has two lanes:

1. **Fast subtitle lane:** audio source → fixed-duration chunks → local Whisper
   ASR → optional name/glossary correction → local Marian translation → cue
   scheduler → SQLite transcript and live display.
2. **Question lane:** stored transcript and match facts → retrieval/gating →
   optional local/remote LLM or extractive answer. Question processing does not
   block subtitle generation.

```text
Recorded file / microphone
          |
     audio source
          v
       chunker -> Whisper -> correction/glossary -> MarianMT -> cue scheduler
                                                           |             |
                                                           v             v
                                                       SQLite store   WebSocket UI

Question -> RAG retrieval/gate -> optional LLM -> answer + citations
                  ^                              |
                  +---------- SQLite ------------+
```

Core modules: `audio.py` loads and filters media; `sources.py` yields file/live
chunks; `asr.py` wraps Whisper; `correct.py` corrects lineup names; `glossary.py`
protects football terms; `translate.py` runs MarianMT; `pipeline.py` times and
joins the fast lane. `server/stabilize.py` schedules readable cues,
`server/store.py` persists records, `server/session.py` manages sessions,
`server/rag.py` retrieves transcript evidence, and `server/llm.py` provides
optional answer providers. `eval/` contains offline evaluation and reporting.
