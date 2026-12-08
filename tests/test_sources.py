import numpy as np

from fbsubs import sources


def test_file_source_sets_arrival_and_chunks(monkeypatch):
    monkeypatch.setattr(
        sources,
        "load_audio",
        lambda path, **kwargs: np.zeros(2 * 16000, dtype=np.float32),
    )
    chunks = list(sources.FileSource("clip.wav", 1.0))
    assert len(chunks) == 2
    assert all(chunk.arrival is not None for chunk in chunks)


def test_file_source_checks_stop_between_chunks(monkeypatch):
    monkeypatch.setattr(
        sources,
        "load_audio",
        lambda path, **kwargs: np.zeros(2 * 16000, dtype=np.float32),
    )
    checks = 0

    def should_stop():
        nonlocal checks
        checks += 1
        return checks > 1

    chunks = list(sources.FileSource("clip.wav", 1.0, should_stop=should_stop))
    assert len(chunks) == 1


def test_file_source_reuses_audio_decoded_during_prepare(monkeypatch):
    calls = []
    monkeypatch.setattr(
        sources,
        "load_audio",
        lambda path, **kwargs: (
            calls.append(path) or np.zeros(16000, dtype=np.float32)
        ),
    )
    source = sources.FileSource("clip.wav", 1.0)
    source.prepare()
    assert source.stream_start is None

    chunks = list(source)

    assert len(chunks) == 1
    assert calls == ["clip.wav"]


class FakeStream:
    def __init__(self, blocks, samplerate, callback, fail=False):
        self.blocks = blocks
        self.samplerate = samplerate
        self.callback = callback
        self.fail = fail

    def start(self):
        if self.fail:
            raise sources.sd.PortAudioError("unsupported rate")
        for block in self.blocks:
            self.callback(block, len(block), None, None)

    def stop(self):
        pass

    def close(self):
        pass


def test_live_source_yields_and_resamples(monkeypatch):
    blocks = [np.ones((1600, 1), dtype=np.float32) for _ in range(2)]
    monkeypatch.setattr(
        sources.sd,
        "InputStream",
        lambda **kwargs: FakeStream(blocks, kwargs["samplerate"], kwargs["callback"]),
    )
    live = sources.LiveSource(chunk_seconds=0.1, duration_s=0.2)
    chunks = list(live)
    assert len(chunks) == 2
    assert all(len(chunk.audio) == 1600 for chunk in chunks)
    assert all(chunk.arrival is not None for chunk in chunks)


def test_live_source_falls_back_to_device_rate(monkeypatch):
    blocks = [np.ones((1600, 1), dtype=np.float32) for _ in range(3)]
    calls = []

    def create_stream(**kwargs):
        calls.append(kwargs["samplerate"])
        return FakeStream(
            blocks,
            kwargs["samplerate"],
            kwargs["callback"],
            fail=kwargs["samplerate"] == 16000,
        )

    monkeypatch.setattr(sources.sd, "InputStream", create_stream)
    monkeypatch.setattr(
        sources.sd,
        "query_devices",
        lambda *args: {"default_samplerate": 48000},
    )
    live = sources.LiveSource(chunk_seconds=0.1, duration_s=0.1)
    chunks = list(live)
    assert calls == [16000, 48000.0]
    assert len(chunks) == 1
    assert len(chunks[0].audio) == 1600


def test_live_source_drops_oldest_on_backlog(monkeypatch, capsys):
    blocks = [np.full((1600, 1), index, dtype=np.float32) for index in range(11)]
    monkeypatch.setattr(
        sources.sd,
        "InputStream",
        lambda **kwargs: FakeStream(blocks, kwargs["samplerate"], kwargs["callback"]),
    )
    live = sources.LiveSource(chunk_seconds=1.0, duration_s=1.0, queue_max=1)
    chunks = list(live)
    assert len(chunks) == 1
    assert "WARNING: live backlog, dropping audio" in capsys.readouterr().out


def test_live_source_stops_and_closes_stream_promptly(monkeypatch):
    blocks = [np.ones((1600, 1), dtype=np.float32) for _ in range(2)]
    streams = []

    class TrackingStream(FakeStream):
        stopped = False
        closed = False

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    def create_stream(**kwargs):
        stream = TrackingStream(
            blocks, kwargs["samplerate"], kwargs["callback"]
        )
        streams.append(stream)
        return stream

    monkeypatch.setattr(sources.sd, "InputStream", create_stream)
    checks = 0

    def should_stop():
        nonlocal checks
        checks += 1
        return checks > 1

    chunks = list(sources.LiveSource(
        chunk_seconds=0.1,
        should_stop=should_stop,
    ))

    assert len(chunks) == 1
    assert streams[0].stopped is True
    assert streams[0].closed is True
