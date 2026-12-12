"""Choosing the harmony voices: PitchCorrector(harmony_intervals=...), theory.scale_note, CLI, dashboard."""

import io
import wave

import numpy as np
import pytest

from dsfp_tune.correction import PitchCorrector, check_harmony_intervals, correct_pitch
from dsfp_tune.io import save_wav
from dsfp_tune.theory import Key, all_keys, diatonic_triad, interval_name, midi_to_freq, scale_note
from dsfp_tune.web import SnapSettings
from tests.test_correction import SR, fake_sd, held  # noqa: F401  (fake_sd is a fixture)
from tests.test_harmony import level_at

# --- scale_note ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("interval, note", [
    (2, 59), (3, 60), (4, 62), (5, 64), (6, 65), (7, 67), (8, 69),        # above A3 in C major
    (-2, 55), (-3, 53), (-4, 52), (-5, 50), (-6, 48), (-7, 47), (-8, 45),  # below
])
def test_scale_note_in_c_major(interval, note):
    assert scale_note(Key("C", "major"), 57, interval) == note


def test_scale_note_size_comes_from_the_key():
    assert scale_note(Key("C", "major"), 60, 3) == 64          # C -> E: major third
    assert scale_note(Key("C", "minor"), 60, 3) == 63          # C -> Eb: minor third
    assert scale_note(Key("D", "dorian"), 71, 5) == 77         # B -> F: diminished fifth in the key
    assert scale_note(Key("A", "minor"), 69, -3) == 65         # A -> F below


def test_scale_note_matches_the_triads():
    for key in (k for k in all_keys() if len(k.intervals) == 7):
        for root in range(48, 72):
            if root % 12 in key.pitch_classes:
                assert diatonic_triad(key, root) == (root, scale_note(key, root, 3), scale_note(key, root, 5))


def test_scale_note_errors():
    with pytest.raises(ValueError, match="interval"):
        scale_note(Key("C", "major"), 60, 1)
    with pytest.raises(ValueError, match="not in"):
        scale_note(Key("C", "major"), 61, 3)


def test_interval_name():
    assert [interval_name(n) for n in (2, 3, 4, 8, -3, -8)] == [
        "2nd above", "3rd above", "4th above", "octave above", "3rd below", "octave below"]


# --- PitchCorrector(harmony_intervals=...) ----------------------------------------------------------


@pytest.mark.parametrize("bad", [(), (1,), (0,), (9,), (-9,), (3, 5, 6, 7, 8), ("third",), (3.5,)])
def test_bad_intervals(bad):
    with pytest.raises(ValueError, match="harmony"):
        check_harmony_intervals(bad)
    with pytest.raises(ValueError, match="harmony"):
        PitchCorrector(SR, key="C major", harmony=0.5, harmony_intervals=bad)


def test_default_is_the_triad():
    x = held(57, cents=30, seconds=0.8)
    np.testing.assert_array_equal(correct_pitch(x, SR, key="C major", harmony=0.5).samples,
                                  correct_pitch(x, SR, key="C major", harmony=0.5, harmony_intervals=(3, 5)).samples)


def test_a_sixth_above():
    x = held(57, cents=30)                                  # A3 in C major
    y = correct_pitch(x, SR, key="C major", harmony=0.5, harmony_intervals=(6,)).samples
    a, f = level_at(y, midi_to_freq(57)), level_at(y, midi_to_freq(65))
    assert 0.3 < f / a < 0.8                                 # F4 added
    for m in (60, 64, 66):                                   # no triad, nothing a semitone off
        assert level_at(y, midi_to_freq(m)) < 0.1 * a


def test_voices_below_and_octave():
    pc = PitchCorrector(SR, key="C major", harmony=0.5, harmony_intervals=(-3, 8), keep_history=True)
    y = pc.process(held(57, cents=30))
    assert {f.chord for f in pc.history if f.chord} == {(57, 53, 69)}  # F3 below, A4 above
    a = level_at(y, midi_to_freq(57))
    assert level_at(y, midi_to_freq(53)) > 0.3 * a
    assert level_at(y, midi_to_freq(69)) > 0.3 * a


def test_up_to_four_voices():
    pc = PitchCorrector(SR, key="G major", harmony=0.3, harmony_intervals=(3, 5, 7, -8), keep_history=True)
    pc.process(held(67, cents=-20, seconds=0.6))             # G4
    assert {f.chord for f in pc.history if f.chord} == {(67, 71, 74, 78, 55)}  # G B D F# + G3


# --- CLI and dashboard -------------------------------------------------------------------------------


def test_cli_intervals(tmp_path, capsys, fake_sd):
    from tune import main

    wav = save_wav(tmp_path / "take.wav", held(57, cents=35, seconds=1.0), SR)
    main(["autotune", str(wav), "--key", "C major", "--harmony", "0.5", "--harmony-intervals", "6,-3",
          "--out", str(tmp_path / "tuned.wav"), "--no-plot", "--no-play"])
    assert "6th above, 3rd below" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["1", "3,x", "9", "3,5,6,7,8"])
def test_cli_bad_intervals(fake_sd, text):
    from tune import main

    with pytest.raises(SystemExit, match="harmony-intervals"):
        main(["autotune", "--no-play", "--no-plot", "--key", "C", "--harmony", "0.5", "--harmony-intervals", text])


def test_dashboard_setting():
    assert SnapSettings().harmony_intervals == (3, 5)
    assert SnapSettings.from_dict({"harmony_intervals": "6,-3"}).harmony_intervals == (6, -3)
    assert SnapSettings.from_dict({"harmony_intervals": [8]}).harmony_intervals == (8,)
    for bad in ("", "x", [1], [3, 5, 6, 7, 8]):
        with pytest.raises(ValueError, match="harmony"):
            SnapSettings.from_dict({"harmony_intervals": bad})


def test_dashboard_autotune_with_a_sixth():
    from dsfp_tune.web.server import autotune_samples

    x = held(57, cents=30, seconds=1.0)
    wav, summary = autotune_samples(x, SR, SnapSettings("key", 0, "major", 0.5, harmony_intervals=(6,)))
    assert summary["harmony_intervals"] == [6]
    with wave.open(io.BytesIO(wav)) as w:
        y = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767
    assert level_at(y, midi_to_freq(65)) > 0.2 * level_at(y, midi_to_freq(57))   # F4 over A3
    assert level_at(y, midi_to_freq(60)) < 0.1 * level_at(y, midi_to_freq(57))   # no C4 (not the triad)
