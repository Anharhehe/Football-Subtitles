import sys, time
from faster_whisper import WhisperModel
from fbsubs.audio import load_audio

size, device, ctype = sys.argv[1], sys.argv[2], sys.argv[3]
audio = load_audio("data/clips/es/match2.mp4")[:16000 * 5]
t = time.time()
model = WhisperModel(size, device=device, compute_type=ctype)
print("load seconds:", round(time.time() - t, 1), flush=True)
for i in range(2):
    t = time.time()
    segs, _ = model.transcribe(audio, language="es", beam_size=1, vad_filter=False)
    text = " ".join(s.text.strip() for s in segs)
    print(f"run {i+1}: {round(time.time() - t, 2)} s ->", text, flush=True)
