// Pitch hold after YIN: C++ port of dsfp_tune/analysis/pitch_hold.py (PitchHold).
//
// Short YIN dropouts inside a note get the last pitch (for up to holdMs, while the input stays
// within levelDb of the note's level); a brief octave jump is held as a detection error unless it
// lasts octaveMs; the reported pitch is the median of the last `median` good frames.
//
// Real-time safe: no allocation; setHoldMs() can be called while running.
#pragma once

#include <array>

#include "dsp/Yin.h"

namespace dsfp {

class PitchHold {
public:
    static constexpr int kMaxMedian = 15;

    // Throws std::invalid_argument for holdMs or octaveMs < 0, or median outside 1..kMaxMedian.
    PitchHold(double sampleRate, int hop, double holdMs = 300.0, double levelDb = 12.0, double octaveMs = 80.0,
              int median = 3);

    void setHoldMs(double holdMs);  // negative = 0
    int holdFrames() const { return holdFrames_; }

    // Held version of `est`; `rms` is the input level of the newest hop. `held` (optional) is set
    // when the pitch was carried over or replaced.
    PitchEstimate update(const PitchEstimate& est, double rms, bool* held = nullptr);
    void reset();

private:
    int frames(double ms) const;
    bool isOctaveJump(double f0) const;
    double median() const;

    double sampleRate_;
    int hop_;
    int holdFrames_ = 0, octaveFrames_ = 0, medianLen_ = 3;
    double level_ = 0.0;

    std::array<double, kMaxMedian> recent_{};  // ring of the last medianLen_ good pitches
    int recentHead_ = 0, recentCount_ = 0;
    bool hasLast_ = false;
    double last_ = 0.0;  // last reported pitch (Hz)
    int gap_ = 0;        // frames bridged since the last good one
    int octaveRun_ = 0;
    double noteRms_ = 0.0;
};

}  // namespace dsfp
