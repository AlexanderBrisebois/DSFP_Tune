#include "dsp/PitchCorrector.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dsfp {

namespace {
const double kNaN = std::numeric_limits<double>::quiet_NaN();
}

const std::vector<ScaleDef>& scales() {
    // Same order and intervals as dsfp_tune/theory/keys.py SCALES (minus duplicates ionian/aeolian
    // and chromatic, which the plugin offers as "Nearest note").
    static const std::vector<ScaleDef> s = {
        {"major", "Major", {0, 2, 4, 5, 7, 9, 11}},
        {"minor", "Minor", {0, 2, 3, 5, 7, 8, 10}},
        {"harmonic_minor", "Harmonic minor", {0, 2, 3, 5, 7, 8, 11}},
        {"melodic_minor", "Melodic minor", {0, 2, 3, 5, 7, 9, 11}},
        {"dorian", "Dorian", {0, 2, 3, 5, 7, 9, 10}},
        {"phrygian", "Phrygian", {0, 1, 3, 5, 7, 8, 10}},
        {"lydian", "Lydian", {0, 2, 4, 6, 7, 9, 11}},
        {"mixolydian", "Mixolydian", {0, 2, 4, 5, 7, 9, 10}},
        {"locrian", "Locrian", {0, 1, 3, 5, 6, 8, 10}},
        {"major_pentatonic", "Major pentatonic", {0, 2, 4, 7, 9}},
        {"minor_pentatonic", "Minor pentatonic", {0, 3, 5, 7, 10}},
        {"blues", "Blues", {0, 3, 5, 6, 7, 10}},
    };
    return s;
}

std::array<bool, 12> chromaticPitchClasses() {
    std::array<bool, 12> a{};
    a.fill(true);
    return a;
}

std::array<bool, 12> keyPitchClasses(int tonic, int scaleIndex) {
    const auto& all = scales();
    std::array<bool, 12> a{};
    if (scaleIndex < 0 || scaleIndex >= static_cast<int>(all.size())) return chromaticPitchClasses();
    for (int iv : all[static_cast<size_t>(scaleIndex)].intervals) a[static_cast<size_t>(((tonic + iv) % 12 + 12) % 12)] = true;
    return a;
}

// ---------------------------------------------------------------------------
// NoteSnapper
// ---------------------------------------------------------------------------
void NoteSnapper::setAllowed(const std::array<bool, 12>& allowed) {
    bool any = false;
    for (bool b : allowed) any = any || b;
    allowed_ = any ? allowed : chromaticPitchClasses();
    if (hasCurrent_ && !allowed_[static_cast<size_t>(((current_ % 12) + 12) % 12)]) hasCurrent_ = false;
}

int NoteSnapper::nearest(double midi) const {
    const int base = static_cast<int>(std::nearbyint(midi));  // Python round(): half to even
    int best = 0;
    double bestDist = std::numeric_limits<double>::infinity();
    for (int n = base - 6; n <= base + 6; ++n) {
        if (!allowed_[static_cast<size_t>(((n % 12) + 12) % 12)]) continue;
        const double d = std::abs(midi - n);
        if (d < bestDist) {  // ascending n: ties keep the lower note, like min(key=(dist, n))
            bestDist = d;
            best = n;
        }
    }
    return best;
}

int NoteSnapper::update(double midi) {
    const int best = nearest(midi);
    if (!hasCurrent_ || std::abs(midi - current_) > std::abs(midi - best) + hysteresis_) {
        current_ = best;
        hasCurrent_ = true;
    }
    return current_;
}

// ---------------------------------------------------------------------------
// LowPass4
// ---------------------------------------------------------------------------
void LowPass4::design(double sampleRate, double cutoff) {
    // RBJ cookbook low-pass sections with the Butterworth Qs for 4th order.
    const double qs[2] = {0.54119610014619701, 1.3065629648763764};
    const double w0 = 2.0 * 3.14159265358979323846 * cutoff / sampleRate;
    const double cw = std::cos(w0), sw = std::sin(w0);
    for (size_t i = 0; i < 2; ++i) {
        const double alpha = sw / (2.0 * qs[i]);
        const double a0 = 1.0 + alpha;
        auto& b = s_[i];
        b.b0 = (1.0 - cw) / 2.0 / a0;
        b.b1 = (1.0 - cw) / a0;
        b.b2 = b.b0;
        b.a1 = -2.0 * cw / a0;
        b.a2 = (1.0 - alpha) / a0;
    }
    reset();
}

double LowPass4::process(double x) {
    for (auto& b : s_) {  // transposed direct form II
        const double y = b.b0 * x + b.z1;
        b.z1 = b.b1 * x - b.a1 * y + b.z2;
        b.z2 = b.b2 * x - b.a2 * y;
        x = y;
    }
    return x;
}

void LowPass4::reset() {
    for (auto& b : s_) b.z1 = b.z2 = 0.0;
}

// ---------------------------------------------------------------------------
// PitchCorrector
// ---------------------------------------------------------------------------
namespace {
int checkedDecimation(int decimation, int hop) {
    if (decimation < 1 || hop < 1 || hop % decimation != 0)
        throw std::invalid_argument("decimation must be >= 1 and divide the pitch hop");
    return decimation;
}
}  // namespace

PitchCorrector::RateSettings PitchCorrector::settingsForRate(double sampleRate) {
    int d = 1;
    while (sampleRate / (2 * d) >= 44100.0 && d < 64) d *= 2;
    return {d, 1024 * d, 256 * d};
}

PitchCorrector::PitchCorrector(double sampleRate, int nFft, int overlap, int hop, double fMin, double fMax,
                               double threshold, double maxNoteWindowMs, int decimation)
    : sampleRate_(sampleRate),
      hop_(hop),
      decimation_(checkedDecimation(decimation, hop)),
      yin_(sampleRate / decimation, hop / decimation, fMin, std::min(fMax, sampleRate / decimation / 4.0), threshold),
      pitchHold_(sampleRate, hop),
      shifter_(nFft, overlap),
      dt_(hop / sampleRate) {
    if (shifter_.hop() % hop_ != 0)
        throw std::invalid_argument("the shifter hop (nFft/overlap) must be a multiple of the pitch hop");
    // Pass the voice (YIN needs the harmonics too), stop what would alias: cutoff at 40% of the YIN rate.
    if (decimation_ > 1) antiAlias_.design(sampleRate, 0.4 * sampleRate / decimation_);
    recentCap_ = std::max(1, static_cast<int>(std::nearbyint(maxNoteWindowMs / 1000.0 / dt_)));
    recent_.assign(static_cast<size_t>(recentCap_), 0.0);
    sortScratch_.assign(static_cast<size_t>(recentCap_), 0.0);
    setParams(CorrectorParams{});
    status_.f0 = kNaN;
    status_.targetMidi = kNaN;
}

void PitchCorrector::setParams(const CorrectorParams& p) {
    params_ = p;
    params_.amount = std::clamp(p.amount, 0.0, 1.0);
    params_.retuneMs = std::max(0.0, p.retuneMs);
    params_.releaseMs = std::max(0.0, p.releaseMs);
    alphaAttack_ = params_.retuneMs == 0.0 ? 1.0 : 1.0 - std::exp(-dt_ * 1000.0 / params_.retuneMs);
    alphaRelease_ = params_.releaseMs == 0.0 ? 1.0 : 1.0 - std::exp(-dt_ * 1000.0 / params_.releaseMs);
    holdFrames_ = static_cast<int>(std::nearbyint(std::max(0.0, p.holdMs) / 1000.0 / dt_));
    pitchHold_.setHoldMs(p.pitchHoldMs);
    recentLen_ = std::clamp(static_cast<int>(std::nearbyint(std::max(0.0, p.noteWindowMs) / 1000.0 / dt_)), 1, recentCap_);
    while (recentCount_ > recentLen_) {  // shrink: drop the oldest values
        recentHead_ = (recentHead_ + 1) % recentCap_;
        --recentCount_;
    }
    snapper_.setHysteresis(std::max(0.0, p.hysteresis));
    snapper_.setAllowed(p.allowed);
}

void PitchCorrector::reset() {
    antiAlias_.reset();
    decimCount_ = 0;
    hopSumSq_ = 0.0;
    yin_.reset();
    pitchHold_.reset();
    shifter_.reset();
    snapper_.reset();
    recentHead_ = recentCount_ = 0;
    unvoicedRun_ = 0;
    desired_ = correction_ = 0.0;
    ratio_ = 1.0;
    status_ = CorrectorStatus{};
    status_.f0 = kNaN;
    status_.targetMidi = kNaN;
}

double PitchCorrector::medianRecent() {
    for (int i = 0; i < recentCount_; ++i)
        sortScratch_[static_cast<size_t>(i)] = recent_[static_cast<size_t>((recentHead_ + i) % recentCap_)];
    auto begin = sortScratch_.begin(), end = begin + recentCount_;
    std::sort(begin, end);
    const int n = recentCount_;
    return n % 2 ? sortScratch_[static_cast<size_t>(n / 2)]
                 : 0.5 * (sortScratch_[static_cast<size_t>(n / 2 - 1)] + sortScratch_[static_cast<size_t>(n / 2)]);
}

void PitchCorrector::update(const PitchEstimate& est) {
    double desired, target;
    // Defensive: a pitch that can't be a note (<= 0, NaN, Inf) counts as no pitch.
    if (est.voiced && est.f0 > 0.0 && std::isfinite(est.f0)) {
        const double midi = 69.0 + 12.0 * std::log2(est.f0 / params_.a4);
        if (snapper_.hasCurrent() && std::abs(midi - snapper_.current()) > params_.noteJump) {
            recentHead_ = recentCount_ = 0;  // a real note change: decide on the new pitch right away
        }
        // append to the note-choice window (drop the oldest when full)
        if (recentCount_ == recentLen_) {
            recentHead_ = (recentHead_ + 1) % recentCap_;
            --recentCount_;
        }
        recent_[static_cast<size_t>((recentHead_ + recentCount_) % recentCap_)] = midi;
        ++recentCount_;
        target = snapper_.update(medianRecent());
        desired = target - midi;
        if (std::abs(desired) > params_.maxCorrection) {  // likely an octave/pitch error: leave it alone
            desired = 0.0;
            target = kNaN;
        }
        desired *= params_.amount;
        unvoicedRun_ = 0;
    } else {
        ++unvoicedRun_;
        if (unvoicedRun_ > holdFrames_) {
            snapper_.reset();
            recentHead_ = recentCount_ = 0;
            desired = 0.0;
            target = kNaN;
        } else {  // brief dropout inside a note: hold the previous correction
            desired = desired_;
            target = snapper_.hasCurrent() ? snapper_.current() : kNaN;
        }
    }

    desired_ = desired;
    const double alpha = desired != 0.0 ? alphaAttack_ : alphaRelease_;  // attack toward a note, release to none
    correction_ += alpha * (desired - correction_);
    if (!std::isfinite(correction_)) correction_ = 0.0;  // never let a bad value stick
    if (desired == 0.0 && std::abs(correction_) < 0.005) correction_ = 0.0;  // < 0.5 cent: bypass exactly
    ratio_ = std::pow(2.0, correction_ / 12.0);

    status_.f0 = est.f0;
    status_.voiced = est.voiced;
    status_.targetMidi = target;
    status_.correction = correction_;
    status_.ratio = ratio_;
    ++status_.estimateIndex;
    if (cb_) cb_(cbCtx_, status_);
}

double PitchCorrector::processSample(double x) {
    PitchEstimate est;
    if (decimation_ == 1) {
        if (yin_.push(x, est)) update(pitchHold_.update(est, yin_.lastHopRms()));  // sets the ratio for the frame ending here
    } else {
        // Every decimation_-th filtered sample goes to YIN, so estimates still land at the end of each hop.
        // The pitch hold's level check uses the full-rate input (the filter removes some of the
        // energy of broadband noise, which would end holds early).
        hopSumSq_ += x * x;
        const double lp = antiAlias_.process(std::isfinite(x) ? x : 0.0);  // a NaN would stick in the filter
        if (++decimCount_ == decimation_) {
            decimCount_ = 0;
            if (yin_.push(lp, est)) {
                const double rms = std::sqrt(hopSumSq_ / hop_);
                hopSumSq_ = 0.0;
                update(pitchHold_.update(est, rms));
            }
        }
    }
    return shifter_.processSample(x, ratio_);
}

void PitchCorrector::process(const double* in, double* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = processSample(in[i]);
}

}  // namespace dsfp
