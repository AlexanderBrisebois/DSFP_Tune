# DSFP Tune plugin (AU / VST3 / Standalone)

The pitch correction from the Python package, as an audio plugin for GarageBand, Logic and other DAWs.
GarageBand loads **Audio Units (AU)** only. The same build also produces a **VST3** (Ableton, Reaper, FL Studio,
Cubase, ...) and a **Standalone** app for trying it with a microphone.

```
cpp/
  CMakeLists.txt
  src/dsp/      C++17 port of the Python DSP, no dependencies, real-time safe
    Fft.*               radix-2 FFT with numpy-compatible rfft/irfft
    Yin.*               dsfp_tune/analysis/yin.py         (Yin, YinStream)
    FrequencyShifter.*  dsfp_tune/synthesis/freq_shift.py (phase vocoder)
    PitchHold.*         dsfp_tune/analysis/pitch_hold.py  (PitchHold)
    PitchCorrector.*    dsfp_tune/correction.py           (NoteSnapper, PitchCorrector)
  src/plugin/   JUCE wrapper: parameters, processing, editor UI
  src/tools/
    dsfp_offline.cpp    runs the C++ DSP on files (used by tests/test_cpp_port.py)
    plugin_host.cpp     loads the *built* AU/VST3 and renders audio through it (tests)
```

## Download (Windows and Mac)

**Latest release: https://github.com/AlexanderBrisebois/DSFP_Tune/releases/latest** (no GitHub account needed).

Every push to `main` that touches the C++ also builds the plugin on GitHub (`.github/workflows/plugin.yml`), runs
`tests/test_cpp_port.py` against each build, and uploads the same two zips to that run (**Actions** tab →
**Plugin builds** → a green run → **Artifacts**; signed-in GitHub users only, kept 90 days). To publish a
tested build as a release: `gh release create vX.Y.Z <zips>` with the zips from `gh run download <run-id>`.

- **DSFP-Tune-Windows**: `DSFP Tune.vst3` (Ableton Live, FL Studio, Reaper, Cubase, ...), the Standalone `.exe`,
  and `INSTALL-Windows.txt` (copy the `.vst3` folder to `C:\Program Files\Common Files\VST3`; in Ableton turn
  on *Use VST3 Plug-in System Folders* and Rescan). 64-bit Windows 10/11; no Visual C++ runtime needed.
- **DSFP-Tune-macOS**: universal (Apple Silicon + Intel) `DSFP Tune.component` and `DSFP Tune.vst3`, with
  `INSTALL-macOS.txt`.

The same instructions are in [cpp/packaging/](packaging/). To build a new one by hand: Actions → Plugin builds →
*Run workflow*, or `gh workflow run plugin.yml`.

## Build on Windows

Visual Studio 2022 (or its Build Tools) with the C++ workload, CMake ≥ 3.22 and Ninja, in an
"x64 Native Tools Command Prompt":

```bat
cmake -S cpp -B cpp/build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build/cmake --target DSFPTune_VST3 DSFPTune_Standalone
```

The plugin is `cpp\build\cmake\DSFPTune_artefacts\Release\VST3\DSFP Tune.vst3`. There are no Audio Units on
Windows, and the build doesn't install it (that needs administrator rights): copy it as described above, or
configure with `-DDSFP_INSTALL_PLUGIN=ON` from an administrator prompt.

## Build on macOS

Needs Apple's command-line tools (`xcode-select --install`), CMake ≥ 3.22 and Ninja (`brew install cmake ninja`);
full Xcode is not required. JUCE 8.0.4 is used from `cpp/build/JUCE` if present, otherwise CMake downloads it.

```bash
cmake -S cpp -B cpp/build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build/cmake --target DSFPTune_AU DSFPTune_VST3 DSFPTune_Standalone dsfp_plugin_host dsfp_offline
```

(`dsfp_plugin_host` and `dsfp_offline` are only for the tests.) The build copies the plugins into your user plugin
folders (add `-DDSFP_INSTALL_PLUGIN=OFF` to the first command to skip that):

- `~/Library/Audio/Plug-Ins/Components/DSFP Tune.component` (AU: GarageBand, Logic)
- `~/Library/Audio/Plug-Ins/VST3/DSFP Tune.vst3`

Add `-DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"` for a universal build that also runs on Intel Macs.

The Standalone app is at `cpp/build/cmake/DSFPTune_artefacts/Release/Standalone/DSFP Tune.app`.

Check the AU with Apple's validator (GarageBand only loads AUs that pass):

```bash
auval -v aufx Dstn Dsfp
```

## Use in GarageBand

1. Quit and reopen GarageBand after building, so it rescans plugins.
2. Select the vocal track, open **Smart Controls** (B) → **Plug-ins** → click an empty slot →
   **Audio Units → DSFP → DSFP Tune**.
3. Pick **Snap to** (nearest note or nearest note in key), the key and scale, and adjust the knobs.

If it doesn't appear: run the `auval` command above, then restart the Mac's AU registry with
`killall -9 AudioComponentRegistrar` and reopen GarageBand.

**Latency:** the plugin reports its delay (1023 samples ≈ 23 ms at 44.1 kHz, 21 ms at 48 kHz, 2047 samples at
88.2/96 kHz) so GarageBand lines up playback. While *recording* with monitoring on you'll hear that delay plus the
audio buffer; for tracking, monitor dry and add the plugin afterwards.

**Bypass** (the host's bypass button) plays the dry input delayed by the same latency, so nothing jumps in time,
and keeps tracking the pitch so switching back on doesn't start from cold.

**Sample rates:** at 88.2 kHz and above, pitch detection runs on a low-passed copy downsampled to 44.1/48 kHz
(same CPU as at 48 kHz); the shifter still runs at the full rate. Rates below about 300 Hz aren't supported:
the plugin then passes audio through and the readout says so.

## Controls

Same settings as the dashboard's Correction card and the `tune.py autotune` options:

| Control | Python argument | Default |
|---|---|---|
| Snap to (nearest note / nearest note in key), Key, Scale | `key` | nearest note |
| Attack | `retune_ms` | 25 ms |
| Release | `release_ms` | 25 ms |
| Amount | `amount` | 100 % |
| Stickiness | `hysteresis` | 15 cents |
| Note window | `note_window_ms` | 120 ms |
| Note jump | `note_jump` | 75 cents |
| Hold | `hold_ms` | 60 ms |
| Max correction | `max_correction` | 200 cents |
| Pitch hold | `pitch_hold_ms` | 300 ms |
| Harmony | `harmony` | 0 % (off) |
| Voice 1, Voice 2 | `harmony_intervals` | 3rd above, 5th above |

Stereo tracks are summed to mono for pitch detection and correction, and the result goes to both channels.
Non-finite input samples (NaN/Inf from a broken plugin earlier in the chain) are treated as silence.
Not in the plugin yet: the FFT-peak pitch detector (`--pitch fft`).

**Harmony** adds voices singing other notes of the key along with you: **Harmony** is their level (0 % = off),
**Voice 1** and **Voice 2** pick each one as a scale interval from the note you sing (2nd to octave, above or
below; Voice 2 can be off). The default 3rd + 5th above is the key's own chord on each note (A in C major → A C E).
Harmony needs **Nearest note in key** with a 7-note scale (major, minor or a mode); otherwise the panel is greyed
out and no voices are added. The readout lists the harmony notes after the shift. Each voice is another shifted
copy of your voice (about 2× the CPU for two voices), mixed under the lead without limiting, so lower the track
or the Harmony level if it clips.

## Tests

`tests/test_cpp_port.py` (run with `pytest`) compares the C++ DSP against the Python reference on the same audio:
YIN pitch tracks, the shifter, and the whole corrector (per-frame targets and corrections plus the output). They
agree to floating-point rounding (pitch ~1e-16 relative; audio differs only by float32 rounding). Each setting is
also tested on its own (and checked to change the result), as is changing settings mid-stream (`--switch-at`).

It also renders audio through the built AU and VST3 with `dsfp_plugin_host`: every knob, key/scale, stereo input,
host bypass (dry and latency-aligned), and 96 kHz (decimated pitch tracking). The host checks the value the plugin
reports for each parameter it sets, so a misspelt value fails instead of testing the default. AU hosts load the
*installed* component, not the build folder, so the AU tests are skipped when the installed copy isn't this build.

Offline-tool tests are skipped if `dsfp_offline` hasn't been built; plugin tests if the plugin hasn't.

## License note

JUCE 8 is dual-licensed (AGPLv3 or a commercial licence; see juce.com). Fine for this project; check the terms
before distributing the plugin commercially. Sharing the plugin with other Macs needs signing and notarisation
with an Apple Developer ID.
