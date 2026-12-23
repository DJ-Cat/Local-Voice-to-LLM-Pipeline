from pathlib import Path

import numpy as np
import pytest

from audio import (BLOCK_SIZE, SAMPLE_RATE, Utterance, VoiceDetector,
                   parse_device, rms)

SAMPLE = Path(__file__).parent.parent / "test_audio" / "sample.mp3"


def blocks(seconds: float, level: float = 0.0):
    rng = np.random.default_rng(0)
    for _ in range(int(seconds * SAMPLE_RATE / BLOCK_SIZE)):
        yield (rng.standard_normal(BLOCK_SIZE) * level).astype(np.float32)


def test_parse_device():
    assert parse_device("3") == 3
    assert parse_device("MacBook") == "MacBook"
    assert parse_device(None) is None


def test_utterance_ends_after_pause():
    utt = Utterance(pause=0.5)
    for b in blocks(1.0):
        assert not utt.add(b, False)
    assert not utt.has_speech
    assert utt.seconds <= 0.5 + 1e-9            # silence before speech is trimmed
    for b in blocks(1.0, 0.1):
        assert not utt.add(b, True)
    finished = [utt.add(b, False) for b in blocks(0.7)]
    assert finished[-1] and not finished[0]


def test_utterance_length_limit():
    utt = Utterance(pause=10, max_seconds=1.0)
    results = [utt.add(b, True) for b in blocks(1.2, 0.1)]
    assert results[-1]


def test_rms_detector_calibrates_to_room_noise():
    det = VoiceDetector("rms")
    det.calibrate(np.concatenate(list(blocks(0.5, 0.01))))
    assert det.gate == pytest.approx(0.03, rel=0.1)
    assert not det.is_speech(next(blocks(0.1, 0.01)))
    assert det.is_speech(next(blocks(0.1, 0.2)))


def test_rms():
    assert rms(np.full(100, 0.5, dtype=np.float32)) == pytest.approx(0.5)
    assert rms(np.zeros(0, dtype=np.float32)) == 0.0


def test_silero_detects_speech_not_noise():
    from stt import decode_audio
    det = VoiceDetector("silero")
    noise = list(blocks(1.0, 0.02))
    assert not any(det.is_speech(b) for b in noise)
    det.reset()
    speech = decode_audio(SAMPLE)[:SAMPLE_RATE * 3]
    hits = [det.is_speech(speech[i:i + BLOCK_SIZE])
            for i in range(0, len(speech) - BLOCK_SIZE, BLOCK_SIZE)]
    assert sum(hits) > len(hits) / 3
