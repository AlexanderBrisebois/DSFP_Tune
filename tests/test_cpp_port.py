"""The C++ port (cpp/src/dsp, used by the AU/VST3 plugin) must match the Python reference.

Runs the `dsfp_offline` tool built from cpp/ (those tests are skipped if it hasn't been built):

    cmake -S cpp -B cpp/build/core -G Ninja -DDSFP_BUILD_PLUGIN=OFF && cmake --build cpp/build/core

and the built AU / VST3 plugin through `dsfp_plugin_host` (skipped if the plugin isn't built; see
cpp/README.md).

The reference is always the NumPy code: when the optional C++ bindings (dsfp_tune._native, which
wrap this same C++) are built, Python's Yin and FrequencyShifter would otherwise run the C++ too and
the comparison would prove nothing (see the numpy_reference fixture).
"""

import csv
import importlib
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dsfp_tune.analysis import yin_track
from dsfp_tune.correction import PitchCorrector
from dsfp_tune.synthesis import freq_shift
from dsfp_tune.theory import Key

ROOT = Path(__file__).resolve().parents[1]
SR = 44100
EXE = ".exe" if os.name == "nt" else ""  # Windows builds (see .github/workflows/plugin.yml)


def _find_tool():
    env = os.environ.get("DSFP_OFFLINE")
    candidates = [Path(env)] if env else []
    candidates += [ROOT / f"cpp/build/core/dsfp_offline{EXE}", ROOT / f"cpp/build/cmake/dsfp_offline{EXE}"]
    return next((p for p in candidates if p.is_file()), None)


TOOL = _find_tool()
needs_tool = pytest.mark.skipif(TOOL is None, reason="C++ dsfp_offline not built (see module docstring)")


@pytest.fixture(autouse=True)
def numpy_reference(monkeypatch):
    """Python objects created in these tests use the NumPy code, never dsfp_tune._native."""
    # importlib: the packages re-export functions with the same names as these modules.
    for module in ("dsfp_tune.analysis.yin", "dsfp_tune.synthesis.freq_shift"):
        monkeypatch.setattr(importlib.import_module(module), "_native", None)


def run(mode, x, tmp_path, *opts, sr=SR):
    src, out = tmp_path / "in.f32", tmp_path / ("out.csv" if mode == "yin" else "out.f32")
    np.asarray(x, dtype="<f4").tofile(src)
    args = [str(TOOL), mode, str(src), str(out), "--sr", str(sr), *map(str, opts)]
    res = subprocess.run(args, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    if mode == "yin":
        with open(out) as f:
            rows = list(csv.DictReader(f))
        return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return np.fromfile(out, dtype="<f4").astype(np.float64)


def f32(x):
    """What the C++ tool sees: the signal rounded to float32."""
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def voice(f0_of_t, seconds, sr=SR, harmonics=(0.5, 1, 0.7, 0.5, 0.3, 0.2, 0.1)):
    t = np.arange(int(seconds * sr)) / sr
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(f0_of_t(t), t.shape)) / sr
    return f32(0.15 * sum(a * np.sin((k + 1) * phase) for k, a in enumerate(harmonics)))


def held(midi, cents=0.0, vibrato=0.0, seconds=1.0, sr=SR):
    f = 440 * 2 ** ((midi - 69) / 12)
    return voice(lambda t: f * 2 ** ((cents + vibrato * np.sin(2 * np.pi * 5.5 * t)) / 1200), seconds, sr)


def phrase(sr=SR):
    rng = np.random.default_rng(7)
    parts = [held(57, 35, 25, 0.8, sr), np.zeros(int(0.15 * sr)), held(60, -40, 20, 0.7, sr),
             held(64, 30, 0, 0.5, sr), 0.05 * rng.standard_normal(int(0.2 * sr)), held(62, -25, 30, 0.8, sr)]
    return f32(np.concatenate(parts) + 0.002 * rng.standard_normal(sum(map(len, parts))))


def breathy(sr=SR):
    """A3 +30 ct with a loud noise gap (YIN drops out, the pitch hold bridges it), a 40 ms octave
    glitch (held as a detection error) and a real octave leap, then silence."""
    rng = np.random.default_rng(11)
    parts = [held(57, 30, 0, 0.5, sr), 0.12 * rng.standard_normal(int(0.08 * sr)), held(57, 30, 0, 0.4, sr),
             held(69, 30, 0, 0.04, sr), held(57, 30, 0, 0.3, sr), held(69, 30, 0, 0.4, sr), np.zeros(int(0.2 * sr))]
    return f32(np.concatenate(parts))


def above_f_max(sr=SR):
    """Sine gliding 1000 -> 1150 Hz, just above YIN's f_max: the dip in d' starts below tau_min, which
    once made the parabolic interpolation return a negative (or huge) f0."""
    return f32(0.3 * np.sin(2 * np.pi * np.cumsum(np.linspace(1000, 1150, sr)) / sr))


SIGNALS = {"phrase": phrase, "breathy": breathy}


# --- YIN ---------------------------------------------------------------------------------------


@needs_tool
@pytest.mark.parametrize("name", ["sine", "voice_vibrato", "missing_fundamental", "noise", "phrase", "quiet",
                                  "above_f_max"])
def test_yin_matches_python(tmp_path, name):
    rng = np.random.default_rng(1)
    t = np.arange(SR) / SR
    x = {
        "sine": f32(0.4 * np.sin(2 * np.pi * 196 * t)),
        "voice_vibrato": held(57, 20, 40),
        "missing_fundamental": f32(sum(np.sin(2 * np.pi * 200 * k * t) for k in (2, 3, 4)) / 3),
        "noise": f32(0.3 * rng.standard_normal(SR)),
        "phrase": phrase(),
        "quiet": f32(held(57) * 10 ** (-65 / 20)),
        "above_f_max": above_f_max(),
    }[name]
    py = yin_track(x, SR, hop_length=256)
    cc = run("yin", x, tmp_path, "--hop", 256)
    assert len(cc["f0"]) == len(py.f0)
    assert np.all(py.f0[py.voiced] > 0) and np.all(np.isfinite(py.f0[py.voiced]))
    np.testing.assert_array_equal(cc["voiced"].astype(bool), py.voiced)
    v = py.voiced
    np.testing.assert_allclose(cc["f0"][v], py.f0[v], rtol=1e-9)  # measured: ~1e-16
    np.testing.assert_allclose(cc["aperiodicity"], py.aperiodicity, atol=1e-9)


@needs_tool
def test_yin_other_sample_rate(tmp_path):
    x = held(60, 15, 20, sr=48000)
    py = yin_track(x, 48000, hop_length=256)
    cc = run("yin", x, tmp_path, "--hop", 256, sr=48000)
    np.testing.assert_array_equal(cc["voiced"].astype(bool), py.voiced)
    np.testing.assert_allclose(cc["f0"][py.voiced], py.f0[py.voiced], rtol=1e-9)


# --- frequency shifter -------------------------------------------------------------------------------


@needs_tool
@pytest.mark.parametrize("ratio", [1.0, 2 ** (1 / 12), 2 ** (-2 / 12), 2 ** (0.3 / 12), 2 ** (-0.07 / 12), 1.5])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_shifter_matches_python(tmp_path, ratio, n_fft):
    x = phrase()[: SR]
    py = freq_shift(x, ratio, n_fft=n_fft)
    cc = run("shift", x, tmp_path, "--ratio", repr(ratio), "--n-fft", n_fft)
    assert len(cc) == len(py)
    np.testing.assert_allclose(cc, py, atol=1e-6)  # measured: float32 rounding (~1.5e-8)


@needs_tool
def test_shifter_recovers_from_a_nan_sample(tmp_path):
    """One NaN input sample spoils only the frames that contain it (not the rest of the note), in
    both versions."""
    x = phrase()[:SR].copy()
    x[5000] = np.nan
    ratio = 2 ** (1 / 12)
    py = freq_shift(x, ratio, n_fft=1024)
    cc = run("shift", x, tmp_path, "--ratio", repr(ratio), "--n-fft", 1024)
    bad = ~np.isfinite(py)
    assert bad.any() and np.all(np.isfinite(py[5000 + 2 * 1024 :]))  # recovers within a couple of frames
    np.testing.assert_array_equal(~np.isfinite(cc), bad)
    np.testing.assert_allclose(cc[~bad], py[~bad], atol=1e-6)


# --- full pitch corrector --------------------------------------------------------------------------------

CASES = {
    "default": ({}, []),
    "a_minor_instant": (dict(key=Key("A", "minor"), retune_ms=0), ["--key", "9:minor", "--retune-ms", 0]),
    "gentle_half": (dict(retune_ms=150, amount=0.5, release_ms=300),
                    ["--retune-ms", 150, "--amount", 0.5, "--release-ms", 300]),
    "c_major_sticky": (dict(key=Key("C", "major"), hysteresis=0.4, note_window_ms=250, note_jump=1.5, hold_ms=150),
                       ["--key", "0:major", "--hysteresis", 0.4, "--note-window-ms", 250, "--note-jump", 1.5, "--hold-ms", 150]),
    "pentatonic_tight": (dict(key=Key("E", "minor_pentatonic"), max_correction=0.6, release_ms=0),
                         ["--key", "4:minor_pentatonic", "--max-correction", 0.6, "--release-ms", 0]),
    "fft1024": (dict(n_fft=1024), ["--n-fft", 1024]),
    "no_pitch_hold": (dict(pitch_hold_ms=0), ["--pitch-hold-ms", 0]),
    "breathy": (dict(), [], "breathy"),
    "breathy_no_pitch_hold": (dict(pitch_hold_ms=0), ["--pitch-hold-ms", 0], "breathy"),
    "breathy_long_hold_d_major": (dict(pitch_hold_ms=700, key=Key("D", "major")),
                                  ["--pitch-hold-ms", 700, "--key", "2:major"], "breathy"),
    # One setting at a time (each must change the result: test_each_setting_matters).
    "retune_slow": (dict(retune_ms=80), ["--retune-ms", 80]),
    "release_long": (dict(release_ms=250), ["--release-ms", 250]),
    "amount_40": (dict(amount=0.4), ["--amount", 0.4]),
    "hysteresis_0": (dict(hysteresis=0.0), ["--hysteresis", 0]),
    "hold_0": (dict(hold_ms=0), ["--hold-ms", 0]),
    "note_window_0": (dict(note_window_ms=0), ["--note-window-ms", 0]),
    "note_jump_small": (dict(note_jump=0.3), ["--note-jump", 0.3]),
    "max_correction_small": (dict(max_correction=0.5), ["--max-correction", 0.5]),
    "b_minor": (dict(key=Key("B", "minor")), ["--key", "11:minor"]),
    "pitch_hold_150": (dict(pitch_hold_ms=150), ["--pitch-hold-ms", 150]),
    # Harmony voices (Python harmony=, harmony_intervals=).
    "harmony_triad": (dict(key=Key("C", "major"), harmony=0.5), ["--key", "0:major", "--harmony", 0.5]),
    "harmony_sixth_and_third_below": (dict(key=Key("A", "minor"), harmony=0.6, harmony_intervals=(6, -3)),
                                      ["--key", "9:minor", "--harmony", 0.6, "--harmony-intervals", "6,-3"]),
    "harmony_four_voices_dorian": (dict(key=Key("D", "dorian"), harmony=0.3, harmony_intervals=(3, 5, 7, -8),
                                        retune_ms=0),
                                   ["--key", "2:dorian", "--harmony", 0.3, "--harmony-intervals", "3,5,7,-8",
                                    "--retune-ms", 0]),
    "harmony_breathy_octave": (dict(key=Key("D", "major"), harmony=0.5, harmony_intervals=(8,)),
                               ["--key", "2:major", "--harmony", 0.5, "--harmony-intervals", 8], "breathy"),
}
SINGLE_SETTING = ["retune_slow", "release_long", "amount_40", "hysteresis_0", "hold_0", "note_window_0",
                  "note_jump_small", "max_correction_small", "b_minor", "no_pitch_hold", "pitch_hold_150"]


def python_reference(x, sr=SR, switch=None, **kwargs):
    """Python PitchCorrector output aligned with the input; `switch` = (sample, {attribute: value})
    changes settings mid-stream."""
    pc = PitchCorrector(sr, keep_history=True, **kwargs)
    lat = pc.latency
    padded = np.concatenate([x, np.zeros(lat)])
    if switch is None:
        y = pc.process(padded)
    else:
        at, changes = switch
        first = pc.process(padded[:at])
        for target, value in changes.items():
            obj = pc
            *path, attr = target.split(".")
            for name in path:
                obj = getattr(obj, name)
            setattr(obj, attr, value)
        y = np.concatenate([first, pc.process(padded[at:])])
    return y[lat : lat + len(x)], pc.history


def assert_frames_match(rows, hist):
    assert len(rows) == len(hist)
    cc_voiced = np.array([r["voiced"] == "1" for r in rows])
    np.testing.assert_array_equal(cc_voiced, [h.voiced for h in hist])
    np.testing.assert_array_equal(  # same target note every frame (NaN = not correcting)
        np.nan_to_num(np.array([float(r["target_midi"]) for r in rows]), nan=-1),
        np.nan_to_num(np.array([h.target_midi for h in hist]), nan=-1))
    np.testing.assert_allclose([float(r["correction"]) for r in rows], [h.correction for h in hist], atol=1e-9)
    # Harmony notes (root first; empty = none) every frame.
    assert [tuple(int(n) for n in r["chord"].split()) for r in rows] == [tuple(h.chord) for h in hist]


def read_frames(path):
    with open(path) as f:
        return list(csv.DictReader(f))


@needs_tool
@pytest.mark.parametrize("case", list(CASES))
def test_corrector_matches_python(tmp_path, case):
    py_kwargs, cc_opts, *signal = CASES[case]
    x = SIGNALS[signal[0] if signal else "phrase"]()
    py_out, hist = python_reference(x, **py_kwargs)

    frames = tmp_path / "frames.csv"
    cc_out = run("correct", x, tmp_path, "--frames", frames, "--block", 384, *cc_opts)
    assert_frames_match(read_frames(frames), hist)
    assert len(cc_out) == len(x)
    np.testing.assert_allclose(cc_out, py_out, atol=1e-6)
    assert np.abs([h.correction for h in hist]).max() > 0.1  # the case actually corrected something


@needs_tool
def test_harmony_is_off_without_a_seven_note_key(tmp_path):
    """Python refuses harmony with a 5-note key; the C++ (where the plugin's key can change at any
    time) just leaves the voices silent."""
    x = phrase()
    py_out, _ = python_reference(x, key=Key("E", "minor_pentatonic"))
    cc_out = run("correct", x, tmp_path, "--key", "4:minor_pentatonic", "--harmony", 0.5)
    np.testing.assert_allclose(cc_out, py_out, atol=1e-6)


@needs_tool
def test_offline_harmony_rejects_bad_intervals(tmp_path):
    src = tmp_path / "in.f32"
    phrase()[:4096].astype("<f4").tofile(src)
    for bad in ("1", "9", "3,5,6,7,8", "x"):
        res = subprocess.run([str(TOOL), "correct", str(src), str(tmp_path / "o.f32"), "--harmony-intervals", bad],
                             capture_output=True, text=True, timeout=60)
        assert res.returncode != 0, bad


@pytest.mark.parametrize("case", SINGLE_SETTING)
def test_each_setting_matters(case):
    """Each single-setting case changes the output on its signal, so the parity test above really
    checks that setting's plumbing in C++ (a setting that is ignored would still 'match')."""
    py_kwargs, _, *signal = CASES[case]
    x = SIGNALS[signal[0] if signal else "phrase"]()
    base, _ = python_reference(x)
    changed, _ = python_reference(x, **py_kwargs)
    assert np.max(np.abs(changed - base)) > 0.01


@needs_tool
def test_settings_changed_mid_stream(tmp_path):
    """Knobs turned during playback: C++ setParams() mid-stream behaves like changing the Python
    corrector's settings at the same sample."""
    x = phrase()
    at = 41_000  # inside the second note
    py_out, hist = python_reference(
        x, switch=(at, {"amount": 0.5, "max_correction": 1.0, "snapper.hysteresis": 0.0}))
    frames = tmp_path / "frames.csv"
    cc_out = run("correct", x, tmp_path, "--frames", frames, "--block", 512, "--switch-at", at,
                 "--then-amount", 0.5, "--then-max-correction", 1.0, "--then-hysteresis", 0)
    assert_frames_match(read_frames(frames), hist)
    np.testing.assert_allclose(cc_out, py_out, atol=1e-6)
    unchanged, _ = python_reference(x)
    assert np.max(np.abs(unchanged - py_out)) > 0.01  # the switch made a difference


@needs_tool
def test_decimated_pitch_tracking_at_96k(tmp_path):
    """At 88.2 kHz and up the plugin runs YIN on a low-passed, 2x (or more) downsampled copy. It
    should pick the same notes as full-rate YIN (the Python reference) and correct about as much."""
    sr = 96000
    x = phrase(sr)
    py_out, hist = python_reference(x, sr=sr, n_fft=2048, hop_length=512)
    frames = tmp_path / "frames.csv"
    cc_out = run("correct", x, tmp_path, "--frames", frames, "--n-fft", 2048, "--hop", 512, "--decimate", 2, sr=sr)
    rows = read_frames(frames)
    assert len(rows) == len(hist)
    py_voiced = np.array([h.voiced for h in hist])
    cc_voiced = np.array([r["voiced"] == "1" for r in rows])
    assert np.mean(py_voiced == cc_voiced) > 0.97
    both = py_voiced & cc_voiced
    py_t = np.array([h.target_midi for h in hist])[both]
    cc_t = np.array([float(r["target_midi"]) for r in rows])[both]
    assert np.mean(np.nan_to_num(py_t, nan=-1) == np.nan_to_num(cc_t, nan=-1)) > 0.97
    py_c = np.array([h.correction for h in hist])
    cc_c = np.array([float(r["correction"]) for r in rows])
    assert np.median(np.abs(py_c - cc_c)) < 0.01  # semitones
    assert np.all(np.isfinite(cc_out)) and np.max(np.abs(cc_out - x)) > 0.01


@needs_tool
@pytest.mark.parametrize("opts, message", [
    (["--bogus", 1], "unknown option"),
    (["--block", 0], "positive integer"),
    (["--block", "1.5"], "positive integer"),
    (["--amount", "abc"], ""),
    (["--then-amount", 0.5, "--ratio", 2], "unknown option"),
])
def test_offline_tool_rejects_bad_options(tmp_path, opts, message):
    src = tmp_path / "in.f32"
    phrase()[:4096].astype("<f4").tofile(src)
    res = subprocess.run([str(TOOL), "correct", str(src), str(tmp_path / "out.f32"), *map(str, opts)],
                         capture_output=True, text=True, timeout=60)
    assert res.returncode != 0
    assert message in res.stderr


def test_pitch_just_above_f_max_is_never_negative():
    """Regression: a pitch just above f_max made YIN report a negative f0 (Python crashed in the
    corrector; the plugin went silent)."""
    x = above_f_max()
    track = yin_track(x, SR, hop_length=256)
    assert np.all(track.f0[track.voiced] > 0)
    y = PitchCorrector(SR).process(x)
    assert np.all(np.isfinite(y))


def test_breathy_signal_exercises_the_pitch_hold():
    """The 'breathy' cases above only test the hold if it actually engages on that signal."""
    x = breathy()
    runs = {}
    for ms in (0, 300):
        pc = PitchCorrector(SR, pitch_hold_ms=ms, keep_history=True)
        pc.process(x)
        runs[ms] = pc.history
    voiced = {ms: sum(h.voiced for h in hist) for ms, hist in runs.items()}
    assert voiced[300] > voiced[0] + 5  # the noise gap is bridged
    t = np.array([h.time for h in runs[300]])
    f0 = np.array([h.f0 for h in runs[300]])
    glitch = (t > 0.985) & (t < 1.015)  # inside the 40 ms octave-up glitch at 0.98-1.02 s
    assert glitch.any() and np.all(f0[glitch] < 300)  # held near 224 Hz, not 448
    leap = (t > 1.45) & (t < 1.7)
    assert leap.any() and np.all(f0[leap] > 400)  # the long octave leap is accepted


# --- the built plugin binaries (AU / VST3), loaded by a real plugin host --------------------------------

BUILD = ROOT / "cpp/build/cmake"
HOST = BUILD / f"dsfp_plugin_host_artefacts/Release/dsfp_plugin_host{EXE}"
PLUGINS = {
    "vst3": BUILD / "DSFPTune_artefacts/Release/VST3/DSFP Tune.vst3",
    "au": BUILD / "DSFPTune_artefacts/Release/AU/DSFP Tune.component",
}
# macOS hosts (this test host included) load Audio Units from the registered install, not from the
# build folder, so an AU test only means something if the installed copy is this build.
INSTALLED_AU = Path.home() / "Library/Audio/Plug-Ins/Components/DSFP Tune.component"
PLUGIN_LATENCY = 1023  # 1024-point shifter frames at 44.1 kHz

PLUGIN_CASES = {
    # plugin parameters (display names / text values)          equivalent Python PitchCorrector arguments
    "defaults": ([], {}),
    # The plugin's Release knob is independent (default 25 ms); in Python release_ms defaults to retune_ms.
    # B minor, not A minor: A minor has the same notes as the default C major, so it wouldn't show
    # whether Key / Scale reach the DSP.
    "b_minor_instant": (["Snap to=Nearest note in key", "Key=B", "Scale=Minor", "Attack=0"],
                        dict(key=Key("B", "minor"), retune_ms=0, release_ms=25)),
    "e_minor_pentatonic": (["Snap to=Nearest note in key", "Key=E", "Scale=Minor pentatonic"],
                           dict(key=Key("E", "minor_pentatonic"))),
    "knobs": (["Amount=50", "Release=200", "Stickiness=30", "Note window=200", "Note jump=100", "Hold=100",
               "Max correction=300"],
              dict(amount=0.5, release_ms=200, hysteresis=0.3, note_window_ms=200, note_jump=1.0, hold_ms=100,
                   max_correction=3.0)),
    # One knob at a time (each changes the output: test_each_plugin_knob_matters).
    "attack": (["Attack=80"], dict(retune_ms=80, release_ms=25)),
    "release": (["Release=250"], dict(release_ms=250)),
    "amount": (["Amount=40"], dict(amount=0.4)),
    "stickiness": (["Stickiness=0"], dict(hysteresis=0.0)),
    "note_window": (["Note window=0"], dict(note_window_ms=0)),
    "note_jump": (["Note jump=30"], dict(note_jump=0.3)),
    "hold": (["Hold=0"], dict(hold_ms=0)),
    "max_correction": (["Max correction=50"], dict(max_correction=0.5)),
    "no_pitch_hold": (["Pitch hold=0"], dict(pitch_hold_ms=0)),
    "pitch_hold_150": (["Pitch hold=150"], dict(pitch_hold_ms=150)),
    "breathy_long_hold": (["Pitch hold=700"], dict(pitch_hold_ms=700), "breathy"),
    # Harmony: the level and the two voice pickers.
    "harmony_triad": (["Snap to=Nearest note in key", "Key=C", "Scale=Major", "Harmony=50"],
                      dict(key=Key("C", "major"), harmony=0.5)),
    "harmony_sixth_third_below": (["Snap to=Nearest note in key", "Key=A", "Scale=Minor", "Harmony=60",
                                   "Voice 1=6th above", "Voice 2=3rd below"],
                                  dict(key=Key("A", "minor"), harmony=0.6, harmony_intervals=(6, -3))),
    "harmony_octave_only": (["Snap to=Nearest note in key", "Key=D", "Scale=Major", "Harmony=40",
                             "Voice 1=Octave above", "Voice 2=Off"],
                            dict(key=Key("D", "major"), harmony=0.4, harmony_intervals=(8,))),
    # Harmony needs a 7-note key: with a pentatonic one the plugin just doesn't add voices.
    "harmony_ignored_pentatonic": (["Snap to=Nearest note in key", "Key=E", "Scale=Minor pentatonic", "Harmony=50"],
                                   dict(key=Key("E", "minor_pentatonic"))),
}
SINGLE_KNOB = ["attack", "release", "amount", "stickiness", "note_window", "note_jump", "hold", "max_correction",
               "no_pitch_hold", "pitch_hold_150", "b_minor_instant", "harmony_triad"]


def plugin_or_skip(fmt):
    if not (HOST.is_file() and PLUGINS[fmt].exists()):
        pytest.skip("plugin not built (see cpp/README.md)")
    if fmt == "au":
        binary = Path("Contents/MacOS/DSFP Tune")
        installed = INSTALLED_AU / binary
        if not installed.is_file() or installed.read_bytes() != (PLUGINS["au"] / binary).read_bytes():
            pytest.skip("the installed AU is not this build (AU hosts load the installed copy); "
                        "build with -DDSFP_INSTALL_PLUGIN=ON")
    return PLUGINS[fmt]


def render(fmt, x, tmp_path, *args, sr=SR, block=333, right=None):
    """Run `x` through the built plugin; returns mono output, or (left, right) with `right`."""
    src, out = tmp_path / "in.f32", tmp_path / "out.f32"
    x.astype("<f4").tofile(src)
    extra = []
    if right is not None:
        right.astype("<f4").tofile(tmp_path / "right.f32")
        extra = ["--right", str(tmp_path / "right.f32")]
    res = subprocess.run([str(HOST), str(plugin_or_skip(fmt)), str(src), str(out), str(sr), str(block), *extra,
                          *map(str, args)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stdout + res.stderr
    y = np.fromfile(out, dtype="<f4").astype(np.float64)
    return (y[0::2], y[1::2]) if right is not None else y


def plugin_reference(x, sr=SR, **kwargs):
    """Python corrector set up like the plugin at 44.1/48 kHz: 1024-point frames (lower latency
    than the Python default of 2048)."""
    return python_reference(x, sr=sr, n_fft=1024, **kwargs)[0]


@pytest.mark.parametrize("case", list(PLUGIN_CASES))
@pytest.mark.parametrize("fmt", list(PLUGINS))
def test_built_plugin_matches_python(tmp_path, fmt, case):
    """Render audio through the real AU / VST3 binary and compare with the Python corrector."""
    params, py_kwargs, *signal = PLUGIN_CASES[case]
    x = SIGNALS[signal[0] if signal else "phrase"]()
    y = render(fmt, x, tmp_path, *params)
    ref = plugin_reference(x, **py_kwargs)
    assert len(y) == len(x)
    np.testing.assert_allclose(y, ref, atol=1e-6)  # float32 audio buffers in the host
    assert np.max(np.abs(y - x)) > 0.01  # and it really changed the audio


@pytest.mark.parametrize("case", SINGLE_KNOB)
def test_each_plugin_knob_matters(case):
    """Each single-knob case gives a different result from the defaults, so its parity test proves
    the knob reaches the DSP (with the right units)."""
    _, py_kwargs, *signal = PLUGIN_CASES[case]
    x = SIGNALS[signal[0] if signal else "phrase"]()
    assert np.max(np.abs(plugin_reference(x, **py_kwargs) - plugin_reference(x))) > 0.01


@pytest.mark.parametrize("fmt", list(PLUGINS))
def test_built_plugin_rejects_a_value_it_did_not_take(tmp_path, fmt):
    """The test host checks the value the plugin reports back, so a typo can't silently test the default."""
    src = tmp_path / "in.f32"
    phrase()[:4096].astype("<f4").tofile(src)
    res = subprocess.run([str(HOST), str(plugin_or_skip(fmt)), str(src), str(tmp_path / "out.f32"), str(SR),
                          "Key=H"], capture_output=True, text=True, timeout=120)
    assert res.returncode != 0 and "Key" in res.stderr


@pytest.mark.parametrize("fmt", list(PLUGINS))
def test_built_plugin_stereo_input(tmp_path, fmt):
    """Stereo in: the plugin corrects the mono sum and sends it to both outputs."""
    left = phrase()
    right = f32(0.3 * left + 0.01 * np.random.default_rng(3).standard_normal(len(left)))
    out_l, out_r = render(fmt, left, tmp_path, right=right)
    ref = plugin_reference((left + right) / 2)
    np.testing.assert_allclose(out_l, ref, atol=1e-6)
    np.testing.assert_array_equal(out_l, out_r)


@pytest.mark.parametrize("fmt", list(PLUGINS))
def test_built_plugin_bypass(tmp_path, fmt):
    """Host bypass gives the dry input delayed by exactly the reported latency (so after the host's
    latency compensation it lines up), switching in and out mid-phrase."""
    x = phrase()
    block = 333
    start, stop = 30_000, 60_000  # bypassed: blocks starting in [start, stop)
    y = render(fmt, x, tmp_path, "--bypass-from", start, "--bypass-to", stop, block=block)
    first = -(-start // block) * block  # first bypassed block, in input time
    last = -(-stop // block) * block    # first block after the bypass
    bypassed = np.arange(first, last) - PLUGIN_LATENCY  # aligned output indices that came from bypassed blocks
    np.testing.assert_array_equal(y[bypassed], x[bypassed])
    ref = plugin_reference(x)
    np.testing.assert_allclose(y[: bypassed[0]], ref[: bypassed[0]], atol=1e-6)  # unchanged before
    after = slice(last + SR // 4, None)  # correcting again later
    assert np.all(np.isfinite(y)) and np.max(np.abs(y[after] - x[after])) > 0.01

    y_all = render(fmt, x, tmp_path, "--bypass-from", 0, block=block)
    np.testing.assert_array_equal(y_all, x)  # fully bypassed: the input, untouched


@pytest.mark.parametrize("fmt", list(PLUGINS))
def test_built_plugin_96k_matches_decimated_port(tmp_path, fmt):
    """At 96 kHz the plugin uses 2048-point frames and runs YIN at 48 kHz: same as the offline tool
    with those settings (whose pitch tracking is checked against Python above)."""
    if TOOL is None:
        pytest.skip("C++ dsfp_offline not built")
    sr = 96000
    x = phrase(sr)
    y = render(fmt, x, tmp_path, sr=sr, block=512)
    expected = run("correct", x, tmp_path, "--n-fft", 2048, "--hop", 512, "--decimate", 2, "--release-ms", 25, sr=sr)
    np.testing.assert_allclose(y, expected, atol=1e-6)
    assert np.max(np.abs(y - x)) > 0.01
