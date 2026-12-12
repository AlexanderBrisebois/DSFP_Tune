// dsfp_offline: run the C++ DSP on a raw float32 mono file, mirroring the Python functions so
// tests/test_cpp_port.py can compare the two implementations.
//
//   dsfp_offline yin     <in.f32> <frames.csv> --sr 44100 [--hop 256]
//       like dsfp_tune.analysis.yin_track       -> csv: f0,aperiodicity,voiced
//   dsfp_offline shift   <in.f32> <out.f32>    --sr 44100 --ratio 1.06 [--n-fft 2048 --overlap 4]
//       like dsfp_tune.synthesis.freq_shift     -> float32, same length, no delay
//   dsfp_offline correct <in.f32> <out.f32>    --sr 44100 [--frames f.csv] [--block 512] [options]
//       like dsfp_tune.correction.correct_pitch -> float32, same length, no delay;
//       frames csv: f0,voiced,target_midi,correction,chord (one row per pitch estimate; chord =
//       space-separated MIDI notes, root first)
//       options: --retune-ms --release-ms --amount --hysteresis --hold-ms --pitch-hold-ms
//                --note-window-ms --note-jump --max-correction --key "<tonic 0-11>:<scale id>"
//                --harmony <level> --harmony-intervals 3,5
//                --n-fft --overlap --hop --decimate (YIN on a downsampled copy, as the plugin at 88.2 kHz+)
//       --switch-at <sample> --then-<option> <value> ...: change those options (on top of the
//       others) from that input sample on, like a knob turned during playback
//   Unknown options are an error.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "dsp/FrequencyShifter.h"
#include "dsp/PitchCorrector.h"
#include "dsp/Yin.h"

namespace {

std::vector<double> loadF32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + path);
    const auto bytes = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<float> tmp(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
    return std::vector<double>(tmp.begin(), tmp.end());
}

void saveF32(const std::string& path, const std::vector<double>& x) {
    std::vector<float> tmp(x.begin(), x.end());
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
}

using Options = std::map<std::string, std::string>;

const std::vector<std::string> kParamOptions = {"retune-ms", "release-ms", "amount", "hysteresis", "hold-ms",
                                                "pitch-hold-ms", "note-window-ms", "note-jump", "max-correction", "key",
                                                "harmony", "harmony-intervals"};

std::vector<std::string> allowedOptions(const std::string& mode) {
    if (mode == "yin") return {"sr", "hop", "f-min", "f-max"};
    if (mode == "shift") return {"sr", "ratio", "n-fft", "overlap"};
    std::vector<std::string> o = {"sr", "frames", "block", "n-fft", "overlap", "hop", "f-min", "f-max", "decimate",
                                  "switch-at"};
    for (const auto& k : kParamOptions) {
        o.push_back(k);
        o.push_back("then-" + k);
    }
    return o;
}

Options parseOptions(int argc, char** argv, int start, const std::string& mode) {
    const auto allowed = allowedOptions(mode);
    Options opts;
    for (int i = start; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0 || i + 1 >= argc) throw std::runtime_error("bad option " + a);
        const auto name = a.substr(2);
        if (std::find(allowed.begin(), allowed.end(), name) == allowed.end())
            throw std::runtime_error("unknown option " + a + " for mode " + mode);
        opts[name] = argv[++i];
    }
    return opts;
}

double num(const Options& o, const std::string& k, double def) {
    auto it = o.find(k);
    if (it == o.end()) return def;
    size_t used = 0;
    const double v = std::stod(it->second, &used);
    if (used != it->second.size() || !std::isfinite(v)) throw std::runtime_error("bad number for --" + k);
    return v;
}

int positiveInt(const Options& o, const std::string& k, int def) {
    const double v = num(o, k, def);
    if (v < 1 || v != std::floor(v) || v > 1e9) throw std::runtime_error("--" + k + " must be a positive integer");
    return static_cast<int>(v);
}

struct FrameLog {
    std::vector<dsfp::CorrectorStatus> rows;
    static void cb(void* ctx, const dsfp::CorrectorStatus& s) { static_cast<FrameLog*>(ctx)->rows.push_back(s); }
};

int runYin(const std::vector<double>& x, const std::string& csv, const Options& o) {
    const double sr = num(o, "sr", 44100);
    const int hop = positiveInt(o, "hop", 256);
    dsfp::Yin yin(sr, num(o, "f-min", 70), num(o, "f-max", 1000));
    const int n = yin.frameLength();
    const long len = static_cast<long>(x.size());
    const long nFrames = std::max(1L, static_cast<long>(std::ceil(std::max(len - n, 0L) / static_cast<double>(hop))) + 1);
    std::vector<double> padded(static_cast<size_t>((nFrames - 1) * hop + n), 0.0);
    std::copy(x.begin(), x.end(), padded.begin());
    std::ofstream f(csv);
    f.precision(17);
    f << "f0,aperiodicity,voiced\n";
    for (long i = 0; i < nFrames; ++i) {
        const auto e = yin.detect(padded.data() + i * hop);
        f << e.f0 << "," << e.aperiodicity << "," << (e.voiced ? 1 : 0) << "\n";
    }
    return 0;
}

int runShift(const std::vector<double>& x, const std::string& out, const Options& o) {
    saveF32(out, dsfp::freqShift(x, num(o, "ratio", 1.0), positiveInt(o, "n-fft", 2048), positiveInt(o, "overlap", 4)));
    return 0;
}

// Corrector settings from the options named `prefix + name`, starting from `p`.
dsfp::CorrectorParams readParams(const Options& o, const std::string& prefix, dsfp::CorrectorParams p) {
    p.retuneMs = num(o, prefix + "retune-ms", p.retuneMs);
    p.releaseMs = num(o, prefix + "release-ms", prefix.empty() ? p.retuneMs : p.releaseMs);  // Python default
    p.amount = num(o, prefix + "amount", p.amount);
    p.hysteresis = num(o, prefix + "hysteresis", p.hysteresis);
    p.holdMs = num(o, prefix + "hold-ms", p.holdMs);
    p.pitchHoldMs = num(o, prefix + "pitch-hold-ms", p.pitchHoldMs);
    p.noteWindowMs = num(o, prefix + "note-window-ms", p.noteWindowMs);
    p.noteJump = num(o, prefix + "note-jump", p.noteJump);
    p.maxCorrection = num(o, prefix + "max-correction", p.maxCorrection);
    p.harmony = num(o, prefix + "harmony", p.harmony);
    if (auto it = o.find(prefix + "harmony-intervals"); it != o.end()) {
        p.harmonyIntervals.fill(0);
        size_t k = 0, start = 0;
        const std::string& text = it->second;
        while (start <= text.size()) {
            const size_t comma = std::min(text.find(',', start), text.size());
            if (k == p.harmonyIntervals.size()) throw std::runtime_error("at most 4 harmony intervals");
            const int n = std::stoi(text.substr(start, comma - start));
            if (n > -2 && n < 2) throw std::runtime_error("harmony intervals are 2..8 or -2..-8");
            if (n > 8 || n < -8) throw std::runtime_error("harmony intervals are 2..8 or -2..-8");
            p.harmonyIntervals[k++] = n;
            start = comma + 1;
        }
    }
    if (auto it = o.find(prefix + "key"); it != o.end()) {
        const auto colon = it->second.find(':');
        if (colon == std::string::npos) throw std::runtime_error("--key must look like 9:minor");
        const int tonic = std::stoi(it->second.substr(0, colon));
        const std::string scale = it->second.substr(colon + 1);
        int idx = -1;
        for (size_t i = 0; i < dsfp::scales().size(); ++i)
            if (scale == dsfp::scales()[i].id) idx = static_cast<int>(i);
        if (scale == "chromatic") {
            p.allowed = dsfp::chromaticPitchClasses();
        } else {
            if (idx < 0) throw std::runtime_error("unknown scale " + scale);
            p.allowed = dsfp::keyPitchClasses(tonic, idx);
        }
    }
    return p;
}

int runCorrect(const std::vector<double>& x, const std::string& out, const Options& o) {
    const double sr = num(o, "sr", 44100);
    dsfp::PitchCorrector pc(sr, positiveInt(o, "n-fft", 2048), positiveInt(o, "overlap", 4), positiveInt(o, "hop", 256),
                            num(o, "f-min", 70), num(o, "f-max", 1000), 0.1, 1000.0, positiveInt(o, "decimate", 1));
    const dsfp::CorrectorParams p = readParams(o, "", dsfp::CorrectorParams{});
    pc.setParams(p);
    FrameLog log;
    pc.setEstimateCallback(&FrameLog::cb, &log);

    const int lat = pc.latency();
    const size_t block = static_cast<size_t>(positiveInt(o, "block", 512));
    // Like a plugin host: setParams before every block (it must not disturb the state), and from
    // --switch-at on with the --then-* settings applied too.
    const bool switching = o.count("switch-at") > 0;
    const size_t switchAt = switching ? static_cast<size_t>(num(o, "switch-at", 0)) : 0;
    const dsfp::CorrectorParams later = readParams(o, "then-", p);
    std::vector<double> in(x);
    in.resize(x.size() + static_cast<size_t>(lat), 0.0);
    std::vector<double> y(in.size());
    for (size_t pos = 0; pos < in.size();) {
        size_t n = std::min(in.size() - pos, block);
        if (switching && pos < switchAt) n = std::min(n, switchAt - pos);  // a block boundary at the switch
        pc.setParams(switching && pos >= switchAt ? later : p);
        pc.process(in.data() + pos, y.data() + pos, static_cast<int>(n));
        pos += n;
    }
    saveF32(out, std::vector<double>(y.begin() + lat, y.begin() + lat + static_cast<long>(x.size())));

    if (auto it = o.find("frames"); it != o.end()) {
        std::ofstream f(it->second);
        f.precision(17);
        f << "f0,voiced,target_midi,correction,chord\n";
        for (const auto& s : log.rows) {
            f << s.f0 << "," << (s.voiced ? 1 : 0) << "," << s.targetMidi << "," << s.correction << ",";
            for (int i = 0; i < s.chordSize; ++i) f << (i ? " " : "") << s.chord[static_cast<size_t>(i)];
            f << "\n";
        }
    }
    std::cerr << "latency " << lat << " samples, " << log.rows.size() << " estimates\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: dsfp_offline yin|shift|correct <in.f32> <out> [--options]\n";
        return 2;
    }
    try {
        const std::string mode = argv[1];
        const auto x = loadF32(argv[2]);
        if (mode != "yin" && mode != "shift" && mode != "correct") {
            std::cerr << "unknown mode " << mode << "\n";
            return 2;
        }
        const auto opts = parseOptions(argc, argv, 4, mode);
        if (mode == "yin") return runYin(x, argv[3], opts);
        if (mode == "shift") return runShift(x, argv[3], opts);
        if (mode == "correct") return runCorrect(x, argv[3], opts);
        std::cerr << "unknown mode " << mode << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
