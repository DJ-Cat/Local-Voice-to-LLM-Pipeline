import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tts import SpeechPipeline, VoiceBank, resample, resolve_voice


class FakeStream:
    def __init__(self, samplerate, **kw):
        self.samplerate = samplerate
        self.written = []
        self.lock = threading.Lock()

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass

    def write(self, data):
        time.sleep(len(data) / self.samplerate / 20)   # 20x real time
        with self.lock:
            self.written.append(data.ravel().copy())


class FakeSd:
    def __init__(self):
        self.stream = None

    def OutputStream(self, **kw):
        self.stream = FakeStream(**kw)
        return self.stream


class FakeVoice:
    """Each sentence becomes one second of a constant tone = its index."""

    def __init__(self, rate=22050):
        self.config = SimpleNamespace(sample_rate=rate)
        self.synthesized = []

    def synthesize(self, text, syn_config=None):
        self.synthesized.append(text)
        value = float(text.split()[-1])
        yield SimpleNamespace(
            audio_float_array=np.full(self.config.sample_rate, value, np.float32))


class FakeBank(VoiceBank):
    def __init__(self, voice):
        super().__init__()
        self.voice = voice

    def voice_for(self, text, hint=None):
        return self.voice


def test_pipeline_plays_sentences_in_order():
    sd, voice = FakeSd(), FakeVoice()
    started = []
    with SpeechPipeline(sd, FakeBank(voice), on_sentence=started.append) as speech:
        for i in range(1, 4):
            speech.say(f"sentence {i}")
        assert speech.wait(timeout=5)
    played = np.concatenate(sd.stream.written)
    assert started == ["sentence 1", "sentence 2", "sentence 3"]
    assert len(played) == 3 * 22050
    assert list(dict.fromkeys(played.tolist())) == [1.0, 2.0, 3.0]


def test_interrupt_stops_playback_quickly():
    sd, voice = FakeSd(), FakeVoice()
    with SpeechPipeline(sd, FakeBank(voice)) as speech:
        for i in range(1, 6):
            speech.say(f"sentence {i}")
        time.sleep(0.03)
        speech.interrupt()
        assert speech.wait(timeout=0.01)
        time.sleep(0.1)
        played = sum(len(w) for w in sd.stream.written)
        assert played < 2 * 22050
        speech.say("sentence 9")           # still usable afterwards
        assert speech.wait(timeout=5)
    assert sd.stream.written[-1][0] == 9.0


def test_resample_changes_length_not_content():
    audio = np.ones(16000, dtype=np.float32)
    out = resample(audio, 16000, 22050)
    assert len(out) == 22050
    assert np.allclose(out, 1.0)


def test_pipeline_resamples_other_voice_rates():
    sd = FakeSd()
    with SpeechPipeline(sd, FakeBank(FakeVoice(16000)), sample_rate=22050) as speech:
        speech.say("sentence 1")
        assert speech.wait(timeout=5)
    assert sum(len(w) for w in sd.stream.written) == 22050


def test_resolve_voice_finds_bundled_voices():
    assert resolve_voice("en_US-lessac-medium").exists()
    with pytest.raises(SystemExit):
        resolve_voice("does-not-exist")
