#include "plugin/PluginProcessor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "plugin/PluginEditor.h"

namespace {

juce::AudioParameterFloatAttributes withUnit(const juce::String& unit, int decimals = 0) {
    return juce::AudioParameterFloatAttributes()
        .withLabel(unit)
        .withStringFromValueFunction([unit, decimals](float v, int) { return juce::String(v, decimals) + " " + unit; })
        .withValueFromStringFunction([](const juce::String& text) { return text.retainCharacters("-0123456789.").getFloatValue(); });
}

std::unique_ptr<juce::AudioParameterFloat> floatParam(const char* id, const char* name, float lo, float hi, float step,
                                                      float def, const juce::String& unit) {
    return std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name,
                                                       juce::NormalisableRange<float>(lo, hi, step), def, withUnit(unit));
}

}  // namespace

const std::vector<int>& DSFPTuneProcessor::scaleChoices() {
    static const std::vector<int> choices = [] {
        std::vector<int> out;
        const auto& all = dsfp::scales();
        for (size_t i = 0; i < all.size(); ++i)
            if (std::strcmp(all[i].id, "chromatic") != 0) out.push_back(static_cast<int>(i));
        return out;
    }();
    return choices;
}

juce::StringArray DSFPTuneProcessor::tonicNames() {
    return {"C", "C#/Db", "D", "D#/Eb", "E", "F", "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B"};
}

const std::vector<int>& DSFPTuneProcessor::harmonyIntervalChoices() {
    static const std::vector<int> choices = {2, 3, 4, 5, 6, 7, 8, -2, -3, -4, -5, -6, -7, -8};
    return choices;
}

juce::String DSFPTuneProcessor::intervalName(int interval) {
    const int n = std::abs(interval);
    const juce::String word = n == 8 ? juce::String("Octave")
                                     : juce::String(n) + (n == 2 ? "nd" : n == 3 ? "rd" : "th");
    return word + (interval > 0 ? " above" : " below");
}

juce::AudioProcessorValueTreeState::ParameterLayout DSFPTuneProcessor::createLayout() {
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    layout.add(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"mode", 1}, "Snap to", juce::StringArray{"Nearest note", "Nearest note in key"}, 0));
    layout.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{"tonic", 1}, "Key", tonicNames(), 0));

    juce::StringArray scaleNames;
    int majorIndex = 0;
    const auto& all = dsfp::scales();
    for (int idx : scaleChoices()) {
        if (std::strcmp(all[static_cast<size_t>(idx)].id, "major") == 0) majorIndex = scaleNames.size();
        scaleNames.add(all[static_cast<size_t>(idx)].label);
    }
    layout.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{"scale", 1}, "Scale", scaleNames, majorIndex));

    layout.add(floatParam("attack", "Attack", 0.0f, 200.0f, 1.0f, 25.0f, "ms"));
    layout.add(floatParam("release", "Release", 0.0f, 500.0f, 1.0f, 25.0f, "ms"));
    layout.add(floatParam("amount", "Amount", 0.0f, 100.0f, 1.0f, 100.0f, "%"));
    layout.add(floatParam("stickiness", "Stickiness", 0.0f, 50.0f, 1.0f, 15.0f, "ct"));
    layout.add(floatParam("noteWindow", "Note window", 0.0f, 400.0f, 1.0f, 120.0f, "ms"));
    layout.add(floatParam("noteJump", "Note jump", 25.0f, 200.0f, 1.0f, 75.0f, "ct"));
    layout.add(floatParam("hold", "Hold", 0.0f, 300.0f, 1.0f, 60.0f, "ms"));
    layout.add(floatParam("pitchHold", "Pitch hold", 0.0f, 1000.0f, 10.0f, 300.0f, "ms"));
    layout.add(floatParam("maxCorrection", "Max correction", 50.0f, 1200.0f, 10.0f, 200.0f, "ct"));

    // Harmony: extra voices on other notes of the key (only with a 7-note key).
    layout.add(floatParam("harmony", "Harmony", 0.0f, 100.0f, 1.0f, 0.0f, "%"));
    juce::StringArray intervals;
    for (int n : harmonyIntervalChoices()) intervals.add(intervalName(n));
    juce::StringArray withOff{"Off"};
    withOff.addArray(intervals);
    layout.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{"voice1", 1}, "Voice 1", intervals,
                                                            intervals.indexOf("3rd above")));
    layout.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{"voice2", 1}, "Voice 2", withOff,
                                                            withOff.indexOf("5th above")));
    return layout;
}

DSFPTuneProcessor::DSFPTuneProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts_(*this, nullptr, "DSFPTune", createLayout()) {
    mode_ = apvts_.getRawParameterValue("mode");
    tonic_ = apvts_.getRawParameterValue("tonic");
    scale_ = apvts_.getRawParameterValue("scale");
    attack_ = apvts_.getRawParameterValue("attack");
    release_ = apvts_.getRawParameterValue("release");
    amount_ = apvts_.getRawParameterValue("amount");
    stickiness_ = apvts_.getRawParameterValue("stickiness");
    noteWindow_ = apvts_.getRawParameterValue("noteWindow");
    noteJump_ = apvts_.getRawParameterValue("noteJump");
    hold_ = apvts_.getRawParameterValue("hold");
    pitchHold_ = apvts_.getRawParameterValue("pitchHold");
    maxCorrection_ = apvts_.getRawParameterValue("maxCorrection");
    harmony_ = apvts_.getRawParameterValue("harmony");
    voice1_ = apvts_.getRawParameterValue("voice1");
    voice2_ = apvts_.getRawParameterValue("voice2");
    displayTargetMidi.store(std::numeric_limits<float>::quiet_NaN());
}

dsfp::CorrectorParams DSFPTuneProcessor::currentParams() const {
    dsfp::CorrectorParams p;
    p.retuneMs = static_cast<double>(attack_->load());
    p.releaseMs = static_cast<double>(release_->load());
    p.amount = static_cast<double>(amount_->load()) / 100.0;
    p.hysteresis = static_cast<double>(stickiness_->load()) / 100.0;
    p.noteWindowMs = static_cast<double>(noteWindow_->load());
    p.noteJump = static_cast<double>(noteJump_->load()) / 100.0;
    p.holdMs = static_cast<double>(hold_->load());
    p.pitchHoldMs = static_cast<double>(pitchHold_->load());
    p.maxCorrection = static_cast<double>(maxCorrection_->load()) / 100.0;
    p.allowed = allowedPitchClasses();
    p.harmony = static_cast<double>(harmony_->load()) / 100.0;
    const auto& iv = harmonyIntervalChoices();
    const int last = static_cast<int>(iv.size()) - 1;
    const int v1 = std::clamp(static_cast<int>(std::lround(voice1_->load())), 0, last);
    const int v2 = std::clamp(static_cast<int>(std::lround(voice2_->load())), 0, last + 1);  // 0 = Off
    p.harmonyIntervals = {iv[static_cast<size_t>(v1)], v2 == 0 ? 0 : iv[static_cast<size_t>(v2 - 1)], 0, 0};
    return p;
}

std::array<bool, 12> DSFPTuneProcessor::allowedPitchClasses() const {
    if (static_cast<int>(std::lround(mode_->load())) == 0) return dsfp::chromaticPitchClasses();
    const auto& choices = scaleChoices();
    const int choice = std::clamp(static_cast<int>(std::lround(scale_->load())), 0, static_cast<int>(choices.size()) - 1);
    const int tonic = std::clamp(static_cast<int>(std::lround(tonic_->load())), 0, 11);
    return dsfp::keyPitchClasses(tonic, choices[static_cast<size_t>(choice)]);
}

void DSFPTuneProcessor::clearDisplay() {
    displayF0.store(std::numeric_limits<float>::quiet_NaN());
    displayVoiced.store(false);
    displayTargetMidi.store(std::numeric_limits<float>::quiet_NaN());
    displayCorrection.store(0.0f);
    displayChordSize.store(0);
}

void DSFPTuneProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
    dspReady.store(false);
    corrector_.reset();
    clearDisplay();
    resetPending_.store(false);
    // Below ~280 Hz the YIN range (70 Hz .. sampleRate/4) is empty; such rates are host errors.
    if (std::isfinite(sampleRate) && sampleRate > 280.0) {
        try {
            const auto rs = dsfp::PitchCorrector::settingsForRate(sampleRate);
            const double fMax = std::min(1000.0, sampleRate / rs.decimation / 4.0);
            corrector_ = std::make_unique<dsfp::PitchCorrector>(sampleRate, rs.nFft, 4, rs.hop, 70.0, fMax, 0.1,
                                                                1000.0, rs.decimation);
            corrector_->setParams(currentParams());
        } catch (const std::exception&) {
            corrector_.reset();
        }
    }
    const int latency = corrector_ ? corrector_->latency() : 0;
    setLatencySamples(latency);
    mono_.assign(static_cast<size_t>(juce::jlimit(4096, 65536, samplesPerBlock)), 0.0);  // bigger blocks: chunks
    const int channels = juce::jmax(1, getTotalNumInputChannels(), getTotalNumOutputChannels());
    dryDelay_.assign(static_cast<size_t>(channels), std::vector<float>(static_cast<size_t>(juce::jmax(1, latency)), 0.0f));
    dryPos_ = 0;
    dspReady.store(corrector_ != nullptr);
}

void DSFPTuneProcessor::releaseResources() {
    // The host has stopped calling processBlock, so this is safe here.
    if (corrector_) corrector_->reset();
    for (auto& d : dryDelay_) std::fill(d.begin(), d.end(), 0.0f);
    dryPos_ = 0;
    resetPending_.store(false);
    clearDisplay();
}

void DSFPTuneProcessor::reset() {
    // May be called while audio is running (e.g. on a transport jump): processBlock resets.
    resetPending_.store(true);
}

bool DSFPTuneProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto in = layouts.getMainInputChannelSet();
    const auto out = layouts.getMainOutputChannelSet();
    if (in != out) return false;
    return out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo();
}

void DSFPTuneProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) {
    juce::ignoreUnused(midi);
    process(buffer, false);
}

void DSFPTuneProcessor::processBlockBypassed(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) {
    juce::ignoreUnused(midi);
    process(buffer, true);
}

void DSFPTuneProcessor::process(juce::AudioBuffer<float>& buffer, bool bypassed) {
    juce::ScopedNoDenormals noDenormals;

    const int numIn = getTotalNumInputChannels();
    const int numOut = getTotalNumOutputChannels();
    const int numSamples = buffer.getNumSamples();
    for (int ch = numIn; ch < numOut; ++ch) buffer.clear(ch, 0, numSamples);
    displayBypassed.store(bypassed);
    displayBlockCount.fetch_add(1, std::memory_order_relaxed);

    if (corrector_ == nullptr || numIn == 0 || mono_.empty()) return;  // unsupported rate: dry, no latency

    if (resetPending_.exchange(false)) {
        // The dry delay line is kept: JUCE's AU wrapper resets whenever bypass is switched on,
        // and clearing it would make the first ~23 ms of bypassed audio silent.
        corrector_->reset();
        clearDisplay();
    }

    dsfp::CorrectorParams params = currentParams();
    if (bypassed) {  // keep tracking the pitch, but let go of any correction at once
        params.amount = 0.0;
        params.releaseMs = 0.0;
    }
    corrector_->setParams(params);

    const int chunkMax = static_cast<int>(mono_.size());
    const int delayLen = static_cast<int>(dryDelay_.empty() ? 0 : dryDelay_[0].size());
    const int delayChannels = juce::jmin(static_cast<int>(dryDelay_.size()), juce::jmax(numIn, numOut));
    const double inScale = 1.0 / numIn;
    for (int start = 0; start < numSamples; start += chunkMax) {
        const int n = std::min(chunkMax, numSamples - start);
        // Mono sum of the inputs. A NaN/Inf sample (a broken upstream plugin) counts as silence,
        // or it would poison the pitch tracking and the shifter.
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int ch = 0; ch < numIn; ++ch) {
                const double v = static_cast<double>(buffer.getReadPointer(ch)[start + i]);
                s += std::isfinite(v) ? v : 0.0;
            }
            mono_[static_cast<size_t>(i)] = s * inScale;
        }
        corrector_->process(mono_.data(), mono_.data(), n);

        // Dry delay line (all channels in step): swap each input sample for the one from `latency` ago.
        int pos = dryPos_;
        for (int ch = 0; ch < delayChannels; ++ch) {
            float* io = buffer.getWritePointer(ch) + start;
            auto& line = dryDelay_[static_cast<size_t>(ch)];
            pos = dryPos_;
            for (int i = 0; i < n; ++i) {
                const float in = io[i];
                io[i] = line[static_cast<size_t>(pos)];
                line[static_cast<size_t>(pos)] = in;
                if (++pos == delayLen) pos = 0;
            }
        }
        dryPos_ = pos;

        if (!bypassed) {
            for (int ch = 0; ch < numOut; ++ch) {
                float* dst = buffer.getWritePointer(ch) + start;
                for (int i = 0; i < n; ++i) dst[i] = static_cast<float>(mono_[static_cast<size_t>(i)]);
            }
        }
    }

    const auto& st = corrector_->status();
    displayF0.store(static_cast<float>(st.f0));
    displayVoiced.store(st.voiced);
    displayTargetMidi.store(static_cast<float>(st.targetMidi));
    displayCorrection.store(static_cast<float>(st.correction));
    const int voices = std::clamp(st.chordSize - 1, 0, static_cast<int>(displayChord.size()));
    for (int i = 0; i < voices; ++i) displayChord[static_cast<size_t>(i)].store(st.chord[static_cast<size_t>(i + 1)]);
    displayChordSize.store(voices);
}

juce::AudioProcessorEditor* DSFPTuneProcessor::createEditor() { return new DSFPTuneEditor(*this); }

void DSFPTuneProcessor::getStateInformation(juce::MemoryBlock& destData) {
    auto st = apvts_.copyState();
    if (auto xml = st.createXml()) copyXmlToBinary(*xml, destData);
}

void DSFPTuneProcessor::setStateInformation(const void* data, int sizeInBytes) {
    if (auto xml = getXmlFromBinary(data, sizeInBytes))
        if (xml->hasTagName(apvts_.state.getType())) apvts_.replaceState(juce::ValueTree::fromXml(*xml));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new DSFPTuneProcessor(); }
