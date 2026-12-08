import time
from pathlib import Path

from .audio import check_ffmpeg
from .asr import LocalASR
from .config import SUPPORTED_LANGS
from .correct import Corrector, load_stopwords
from .devices import print_runtime_devices, resolve_devices
from .glossary import Glossary
from .hooks import MatchContext, finalize_translation, prepare_for_translation
from .match_setup import MatchSetup, build_prompt, load_match
from .models import SubtitleResult
from .sources import FileSource
from .timing import Stopwatch
from .translate import MarianTranslator


_DEFAULT_CONTEXT = object()


def _measure(function):
    value = None
    error = None
    with Stopwatch() as stopwatch:
        try:
            value = function()
        except Exception as exc:
            error = exc
    if error is not None:
        return None, stopwatch.ms, error
    return value, stopwatch.ms, None


def build_context(
    match_path=None,
    glossary_extra=None,
    use_prompt=False,
    correct=True,
    debug_correct=False,
) -> MatchContext:
    if isinstance(match_path, MatchSetup):
        setup = match_path
    elif isinstance(match_path, dict):
        setup = MatchSetup.from_dict(match_path)
    else:
        setup = load_match(match_path) if match_path else None
    glossary = Glossary.load(extra_path=glossary_extra)
    corrector = None
    if setup is not None and correct:
        stopwords = {lang: load_stopwords(lang) for lang in SUPPORTED_LANGS}
        terms = {lang: glossary.terms(lang) for lang in SUPPORTED_LANGS}
        corrector = Corrector(setup, stopwords, terms, debug=debug_correct)
    prompt = build_prompt(setup, "") if setup and use_prompt else ""
    return MatchContext(
        setup=setup,
        corrector=corrector,
        glossary=glossary,
        prompt=prompt,
        correction_enabled=correct,
    )


def process_chunk(
    chunk,
    lang,
    asr,
    translator,
    ctx,
    beam_asr,
    beam_mt,
    stream_start,
    source,
    no_vad=False,
    vad_threshold=0.5,
) -> SubtitleResult:
    arrival = chunk.arrival if chunk.arrival is not None else time.perf_counter()
    asr_ms = correction_ms = translate_ms = restore_ms = 0.0
    original = corrected = english = ""
    name_matches = []
    glossary_hits = []
    skipped_reason = ""
    placeholder_fallback = False
    flags = []
    audio_duration_s = chunk.end_s - chunk.start_s
    correction_enabled = bool(ctx and ctx.correction_enabled)
    scheduled_s = stream_start + chunk.end_s
    asr_error_message = None

    try:
        try:
            transcribed, asr_ms, error = _measure(
                lambda: asr.transcribe_chunk(
                    chunk.audio,
                    lang,
                    prompt=ctx.prompt if ctx else None,
                    beam_size=beam_asr,
                    vad_filter=not no_vad,
                    vad_threshold=vad_threshold,
                )
            )
            if error:
                raise error
        except Exception as exc:
            asr_error_message = f"{type(exc).__name__}: {exc}"
            print(
                f"ERROR: ASR failed on chunk {chunk.index + 1}: "
                f"{asr_error_message}",
                flush=True,
            )
            raise
        flags.extend(
            flag for flag in getattr(asr, "last_flags", [])
            if flag == "collapsed_repeats" and flag not in flags
        )
        original = transcribed

        if not original:
            skipped_reason = "silence"
        elif len(original.split()) > 6 * audio_duration_s:
            print(
                "WARNING: suspicious ASR output (possible hallucination)",
                flush=True,
            )
            corrected = original
            skipped_reason = "suspect"
            flags.append("suspect")
        else:
            prepared, correction_ms, error = _measure(
                lambda: prepare_for_translation(original, lang, ctx)
            )
            if error:
                raise error
            (
                    text_to_translate,
                    protected,
                    name_matches,
                    glossary_hits,
            ) = prepared
            corrected = protected.original_text if protected else original

            translated, translate_ms, error = _measure(
                lambda: translator.translate(
                    text_to_translate, lang, beam_size=beam_mt
                )
            )
            if error:
                raise error
            english = translated

            finalized, restore_ms, error = _measure(
                lambda: finalize_translation(
                    english, protected
                )
            )
            if error:
                raise error
            english, placeholders_found = finalized

            if not placeholders_found and protected and protected.mapping:
                placeholder_fallback = True
                flags.append("placeholder_fallback")
                fallback_english, fallback_translate_ms, error = _measure(
                    lambda: translator.translate(
                        corrected, lang, beam_size=beam_mt
                    )
                )
                translate_ms += fallback_translate_ms
                if error:
                    raise error
                english = fallback_english
    except Exception as exc:
        skipped_reason = f"error: {exc}"
        flags.append("error")
        if asr_error_message is not None:
            flags.append("asr_error")

    emit = time.perf_counter()
    processing_ms = asr_ms + correction_ms + translate_ms + restore_ms
    delay_ms = (emit - arrival) * 1000.0
    true_delay_ms = max(0.0, (emit - scheduled_s) * 1000.0)
    rtf = (asr_ms / 1000.0) / audio_duration_s if audio_duration_s > 0 else 0.0
    return SubtitleResult(
        chunk_index=chunk.index,
        lang=lang,
        start_s=chunk.start_s,
        end_s=chunk.end_s,
        original_text=original,
        corrected_text=corrected,
        english_text=english,
        asr_ms=asr_ms,
        correction_ms=correction_ms,
        translate_ms=translate_ms,
        processing_ms=processing_ms,
        delay_ms=delay_ms,
        audio_duration_s=audio_duration_s,
        rtf=rtf,
        skipped_reason=skipped_reason,
        restore_ms=restore_ms,
        scheduled_s=scheduled_s,
        true_delay_ms=true_delay_ms,
        name_matches=name_matches,
        glossary_hits=glossary_hits,
        correction_enabled=correction_enabled,
        source=source,
        placeholder_fallback=placeholder_fallback,
        flags=flags,
    )


def run_pipeline(
    source_obj,
    lang,
    ctx=_DEFAULT_CONTEXT,
    whisper_model="small",
    chunk_seconds=5.0,
    realtime=False,
    max_seconds=None,
    beam_asr=1,
    beam_mt=2,
    device="auto",
    mt_device="auto",
    compute_type=None,
    on_result=None,
    source=None,
    no_vad=False,
    vad_threshold=0.5,
    audio_track=0,
    normalize=False,
    voice_filter=False,
    channel="mix",
    debug_correct=False,
    should_stop=None,
    asr=None,
    translator=None,
):
    if isinstance(ctx, str):
        whisper_model, ctx = ctx, None
    if lang not in SUPPORTED_LANGS:
        raise ValueError(
            f"Unsupported language '{lang}'. Supported codes: {', '.join(SUPPORTED_LANGS)}"
        )
    if isinstance(source_obj, (str, Path, FileSource)):
        check_ffmpeg()
        file_path = source_obj.path if isinstance(source_obj, FileSource) else source_obj
        if not Path(file_path).exists():
            raise FileNotFoundError(f"File not found: {file_path}")
    if isinstance(source_obj, (str, Path)):
        source_obj = FileSource(
            source_obj,
            chunk_seconds,
            realtime,
            max_seconds,
            audio_track=audio_track,
            normalize=normalize,
            voice_filter=voice_filter,
            channel=channel,
            should_stop=should_stop,
        )
        source = source or "file"
    source = source or ("live" if source_obj.__class__.__name__ == "LiveSource" else "file")
    if ctx is _DEFAULT_CONTEXT:
        ctx = build_context(debug_correct=debug_correct)

    if asr is None or translator is None:
        devices = resolve_devices(
            asr_device=device,
            mt_device=mt_device,
            compute_type=compute_type,
        )
        print_runtime_devices(devices)
    else:
        devices = None

    if asr is None:
        asr = LocalASR(
            model_size=whisper_model,
            device=devices.asr_device,
            compute_type=devices.compute_type,
        )
        asr.warmup()
    if translator is None:
        translator = MarianTranslator(device=devices.mt_device)
        translator.load(lang)
        dummy_text = {
            "ar": "مرحبا",
            "es": "hola",
            "fr": "bonjour",
            "de": "Hallo",
            "it": "ciao",
        }[lang]
        translator.translate(dummy_text, lang, beam_size=beam_mt)

    results = []
    stream_start = None
    try:
        for chunk in source_obj:
            if should_stop is not None and should_stop():
                break
            if stream_start is None:
                stream_start = getattr(source_obj, "stream_start", None) or time.perf_counter()
            result = process_chunk(
                chunk,
                lang,
                asr,
                translator,
                ctx,
                beam_asr,
                beam_mt,
                stream_start,
                source,
                no_vad,
                vad_threshold,
            )
            results.append(result)
            if result.rtf > 1.0 and (
                source == "live" or getattr(source_obj, "realtime", False)
            ):
                print("WARNING: falling behind real time (rtf > 1)", flush=True)
            if on_result is not None:
                on_result(result)
            if len(results) == 3 and all(
                "asr_error" in item.flags for item in results
            ):
                first_error = results[0].skipped_reason
                if all(item.skipped_reason == first_error for item in results[1:]):
                    print(
                        "ERROR: ASR failed on the first 3 chunks with the same "
                        f"error: {first_error.removeprefix('error: ')}; "
                        "try --device cpu",
                        flush=True,
                    )
                    break
    finally:
        close = getattr(source_obj, "close", None)
        if close is not None:
            close()
    return results


def run_pipeline_file(
    file_path,
    lang,
    whisper_model="small",
    chunk_seconds=5.0,
    realtime=False,
    max_seconds=None,
    beam_asr=1,
    beam_mt=2,
    device="auto",
    mt_device="auto",
    compute_type=None,
    on_result=None,
    match_path=None,
    glossary_extra=None,
    correct=True,
    use_prompt=False,
    no_vad=False,
    vad_threshold=0.5,
    audio_track=0,
    normalize=False,
    voice_filter=False,
    channel="mix",
    debug_correct=False,
    ctx=_DEFAULT_CONTEXT,
    correction_enabled=None,
):
    if ctx is _DEFAULT_CONTEXT:
        context = build_context(
            match_path=match_path,
            glossary_extra=glossary_extra,
            use_prompt=use_prompt,
            correct=correct if correction_enabled is None else correction_enabled,
            debug_correct=debug_correct,
        )
    else:
        context = ctx
    return run_pipeline(
        FileSource(
            file_path,
            chunk_seconds,
            realtime,
            max_seconds,
            audio_track=audio_track,
            normalize=normalize,
            voice_filter=voice_filter,
            channel=channel,
        ),
        lang,
        ctx=context,
        whisper_model=whisper_model,
        chunk_seconds=chunk_seconds,
        beam_asr=beam_asr,
        beam_mt=beam_mt,
        device=device,
        mt_device=mt_device,
        compute_type=compute_type,
        on_result=on_result,
        source="file",
        no_vad=no_vad,
        vad_threshold=vad_threshold,
    )


def translate_text(text, lang, ctx, translator, beam_mt=2) -> str:
    """Translate text through the normal correction, glossary, and restoration path."""
    prepared, protected, _, _ = prepare_for_translation(text, lang, ctx)
    translated = translator.translate(prepared, lang, beam_size=beam_mt)
    finalized, _ = finalize_translation(translated, protected)
    return finalized
