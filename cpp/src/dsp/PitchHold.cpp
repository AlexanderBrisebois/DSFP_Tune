#include "dsp/PitchHold.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dsfp {

PitchHold::PitchHold(double sampleRate, int hop, double holdMs, double levelDb, double octaveMs, int median)
    : sampleRate_(sampleRate), hop_(hop) {
    if (holdMs < 0 || octaveMs < 0 || median < 1 || median > kMaxMedian || hop < 1)
        throw std::invalid_argument("PitchHold: holdMs and octaveMs must be >= 0, median 1..15, hop >= 1");
    holdFrames_ = frames(holdMs);
    octaveFrames_ = frames(octaveMs);
    level_ = std::pow(10.0, -std::abs(levelDb) / 20.0);
    medianLen_ = median;
    reset();
}

int PitchHold::frames(double ms) const {
    return static_cast<int>(std::nearbyint(ms / 1000.0 * sampleRate_ / hop_));  // Python round(): half to even
}

void PitchHold::setHoldMs(double holdMs) { holdFrames_ = frames(std::max(0.0, holdMs)); }

void PitchHold::reset() {
    hasLast_ = false;
    last_ = 0.0;
    recentHead_ = recentCount_ = 0;
    gap_ = 0;
    octaveRun_ = 0;
    noteRms_ = 0.0;
}

bool PitchHold::isOctaveJump(double f0) const {
    const double st = 12.0 * std::log2(f0 / last_);
    return std::abs(std::abs(st) - 12.0) < 1.0;
}

double PitchHold::median() const {
    std::array<double, kMaxMedian> v{};
    for (int i = 0; i < recentCount_; ++i) v[static_cast<size_t>(i)] = recent_[static_cast<size_t>((recentHead_ + i) % medianLen_)];
    std::sort(v.begin(), v.begin() + recentCount_);
    const auto n = static_cast<size_t>(recentCount_);
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;  // numpy.median: mean of the middle two
}

PitchEstimate PitchHold::update(const PitchEstimate& est, double rms, bool* held) {
    auto result = [&](double f0, bool voiced, bool h) {
        if (held) *held = h;
        return PitchEstimate{f0, est.aperiodicity, voiced};
    };
    if (est.voiced && hasLast_ && isOctaveJump(est.f0)) {
        ++octaveRun_;
        if (octaveRun_ <= octaveFrames_) return result(last_, true, true);  // likely an octave error
        recentHead_ = recentCount_ = 0;                                     // it lasted: a real octave leap
    }
    if (est.voiced) {
        octaveRun_ = 0;
        gap_ = 0;
        if (recentCount_ == medianLen_) {  // deque(maxlen=median).append: drop the oldest
            recentHead_ = (recentHead_ + 1) % medianLen_;
            --recentCount_;
        }
        recent_[static_cast<size_t>((recentHead_ + recentCount_) % medianLen_)] = est.f0;
        ++recentCount_;
        noteRms_ = noteRms_ == 0.0 ? rms : 0.9 * noteRms_ + 0.1 * rms;
        last_ = median();
        hasLast_ = true;
        return result(last_, true, false);
    }
    if (hasLast_ && gap_ < holdFrames_ && rms >= level_ * noteRms_) {
        ++gap_;
        return result(last_, true, true);
    }
    reset();
    return result(est.f0, false, false);
}

}  // namespace dsfp
