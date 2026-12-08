import math
import queue
import threading
import time

import numpy as np
import sounddevice as sd

from .audio import load_audio
from .chunker import iter_chunks
from .config import SAMPLE_RATE
from .models import AudioChunk


class FileSource:
    def __init__(
        self,
        path,
        chunk_seconds,
        realtime=False,
        max_seconds=None,
        audio_track=0,
        normalize=False,
        voice_filter=False,
        channel="mix",
        should_stop=None,
    ):
        self.path = path
        self.chunk_seconds = chunk_seconds
        self.realtime = realtime
        self.max_seconds = max_seconds
        self.audio_track = audio_track
        self.normalize = normalize
        self.voice_filter = voice_filter
        self.channel = channel
        self.should_stop = should_stop
        self._stop_requested = threading.Event()
        self._audio = None
        self.stream_start = None

    def prepare(self):
        if self._audio is None:
            self._audio = load_audio(
                self.path,
                audio_track=self.audio_track,
                normalize=self.normalize,
                voice_filter=self.voice_filter,
                channel=self.channel,
            )
        return self._audio

    def __iter__(self):
        audio = self.prepare()
        self.stream_start = time.perf_counter()
        for chunk in iter_chunks(audio, self.chunk_seconds, self.max_seconds):
            if self._is_stopping():
                break
            if self.realtime:
                target = self.stream_start + chunk.end_s
                while not self._is_stopping():
                    remaining = target - time.perf_counter()
                    if remaining <= 0:
                        break
                    time.sleep(min(0.05, remaining))
                if self._is_stopping():
                    break
            chunk.arrival = time.perf_counter()
            yield chunk

    def _is_stopping(self):
        return self._stop_requested.is_set() or (
            self.should_stop is not None and self.should_stop()
        )

    def close(self):
        self._stop_requested.set()


class LiveSource:
    def __init__(
        self,
        device_index=None,
        chunk_seconds=5.0,
        duration_s=None,
        queue_max=12,
        should_stop=None,
    ):
        if chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be greater than zero")
        self.device_index = device_index
        self.chunk_seconds = chunk_seconds
        self.duration_s = duration_s
        self.queue_max = max(1, queue_max)
        self.should_stop = should_stop
        self.stream = None
        self.stream_start = None
        self._stop_requested = False
        self._close_lock = threading.Lock()

    def _is_stopping(self):
        return self._stop_requested or (
            self.should_stop is not None and self.should_stop()
        )

    def _open_stream(self, samplerate):
        chunk_samples = max(1, int(round(self.chunk_seconds * samplerate)))
        blocks_per_chunk = math.ceil(chunk_samples / 1600)
        audio_queue = queue.Queue(maxsize=max(1, blocks_per_chunk * self.queue_max))

        def callback(indata, frames, time_info, status):
            item = (indata.copy().reshape(-1), time.perf_counter())
            try:
                audio_queue.put_nowait(item)
            except queue.Full:
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    pass
                print("WARNING: live backlog, dropping audio", flush=True)
                try:
                    audio_queue.put_nowait(item)
                except queue.Full:
                    pass

        stream = sd.InputStream(
            samplerate=samplerate,
            channels=1,
            dtype="float32",
            device=self.device_index,
            blocksize=1600,
            callback=callback,
        )
        try:
            stream.start()
        except sd.PortAudioError:
            stream.close()
            raise
        self.stream = stream
        return audio_queue, samplerate

    def _start(self):
        try:
            return self._open_stream(SAMPLE_RATE)
        except sd.PortAudioError:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            device = sd.query_devices(self.device_index, "input")
            return self._open_stream(float(device["default_samplerate"]))

    @staticmethod
    def _resample(audio, source_rate):
        if source_rate == SAMPLE_RATE:
            return audio.astype(np.float32, copy=False)
        target_length = int(round(len(audio) * SAMPLE_RATE / source_rate))
        if target_length <= 0:
            return np.zeros(0, dtype=np.float32)
        old_times = np.arange(len(audio), dtype=np.float64) / source_rate
        new_times = np.arange(target_length, dtype=np.float64) / SAMPLE_RATE
        return np.interp(new_times, old_times, audio).astype(np.float32)

    def __iter__(self):
        self.stream_start = time.perf_counter()
        try:
            audio_queue, source_rate = self._start()
            wanted = max(1, int(round(self.chunk_seconds * source_rate)))
            duration_limit = (
                int(round(self.duration_s * source_rate))
                if self.duration_s is not None
                else None
            )
            parts = []
            samples = 0
            captured = 0
            last_arrival = self.stream_start
            index = 0
            while not self._is_stopping():
                if duration_limit is not None and captured >= duration_limit:
                    break
                try:
                    block, block_arrival = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if duration_limit is not None:
                    block = block[: max(0, duration_limit - captured)]
                if len(block) == 0:
                    continue
                parts.append(block)
                samples += len(block)
                captured += len(block)
                last_arrival = block_arrival
                if samples < wanted and (
                    duration_limit is None or captured < duration_limit
                ):
                    continue

                raw_chunk = np.concatenate(parts)
                if len(raw_chunk) > wanted:
                    remainder = raw_chunk[wanted:]
                    raw_chunk = raw_chunk[:wanted]
                    parts = [remainder]
                    samples = len(remainder)
                else:
                    parts = []
                    samples = 0

                audio = self._resample(raw_chunk, source_rate)
                start_s = index * self.chunk_seconds
                end_s = start_s + len(raw_chunk) / source_rate
                yield AudioChunk(
                    index=index,
                    start_s=start_s,
                    end_s=end_s,
                    audio=audio,
                    arrival=last_arrival,
                )
                index += 1

            if parts and not self._is_stopping():
                raw_chunk = np.concatenate(parts)
                audio = self._resample(raw_chunk, source_rate)
                start_s = index * self.chunk_seconds
                end_s = start_s + len(raw_chunk) / source_rate
                yield AudioChunk(
                    index=index,
                    start_s=start_s,
                    end_s=end_s,
                    audio=audio,
                    arrival=last_arrival,
                )
        except KeyboardInterrupt:
            self.close()
        finally:
            self.close()

    def close(self):
        with self._close_lock:
            self._stop_requested = True
            stream = self.stream
            self.stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()


def list_input_devices():
    devices = sd.query_devices()
    return [
        {
            "index": index,
            "name": device["name"],
            "channels": device.get("max_input_channels", 0),
            "default_rate": device.get("default_samplerate", 0),
        }
        for index, device in enumerate(devices)
        if device.get("max_input_channels", 0) > 0
    ]
