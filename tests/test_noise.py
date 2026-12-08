import numpy as np

from fbsubs.eval.stress import (
    evaluate_noise_stress,
    measure_snr_db,
    mix_noise,
    pink_noise,
)


def test_noise_mix_hits_requested_active_speech_snr_and_preserves_length():
    sample_rate = 16_000
    samples = sample_rate * 2
    time = np.arange(samples) / sample_rate
    mask = np.zeros(samples, dtype=bool)
    mask[sample_rate // 4:sample_rate] = True
    mask[sample_rate + sample_rate // 4:sample_rate * 2] = True
    speech = np.zeros(samples, dtype=np.float32)
    speech[mask] = 0.25 * np.sin(2 * np.pi * 220 * time[mask])
    noise = np.random.default_rng(7).normal(size=samples)

    mixed = mix_noise(speech, noise, 7.0, speech_mask=mask)

    assert mixed.shape == speech.shape
    assert abs(measure_snr_db(speech, mixed, speech_mask=mask) - 7.0) <= 0.5


def test_pink_noise_is_seeded_and_stress_evaluator_is_injected():
    audio = np.sin(np.arange(8000) * 2 * np.pi * 190 / 16_000).astype(np.float32)
    noise = pink_noise(len(audio), seed=11)
    assert np.array_equal(noise, pink_noise(len(audio), seed=11))

    seen = []
    rows = evaluate_noise_stress(
        audio,
        [-5, 10],
        lambda mixed, level: seen.append((mixed.shape, level)) or "ok",
        seed=11,
    )

    assert len(rows) == 2
    assert [level for _, level in seen] == [-5.0, 10.0]
    assert all(shape == audio.shape for shape, _ in seen)
    assert all(abs(row["measured_snr_db"] - row["snr_db"]) <= 0.5 for row in rows)
