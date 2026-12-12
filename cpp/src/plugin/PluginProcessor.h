// DSFP Tune audio plugin (AU / VST3 / Standalone): wraps dsfp::PitchCorrector.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include <juce_audio_processors/juce_audio_processors.h>

#include "dsp/PitchCorrector.h"

class DSFPTuneProcessor : public juce::AudioProcessor {
public:
    DSFPTuneProcessor();
    ~DSFPTuneProcessor() override = default;

    // Indices of dsfp::scales() offered by the "scale" parameter (chromatic is a separate mode).
    static const std::vector<int>& scaleChoices();
    static juce::StringArray tonicNames();
    // Harmony voice choices: scale intervals 2..8 above, then 2..8 below ("3rd above", "Octave below").
    static const std::vector<int>& harmonyIntervalChoices();
    static juce::String intervalName(int interval);

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    void reset() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    // Host bypass: the dry input, delayed by the reported latency so nothing jumps in time. The
    // corrector keeps listening (without correcting), so un-bypassing doesn't start from cold.
    void processBlockBypassed(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using AudioProcessor::processBlock;
    using AudioProcessor::processBlockBypassed;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "DSFP Tune"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& state() { return apvts_; }
    // Notes the current Snap to / Key / Scale settings allow (safe from any thread).
    std::array<bool, 12> allowedPitchClasses() const;

    // Latest pitch estimate, published by the audio thread for the editor.
    std::atomic<float> displayF0{0.0f};
    std::atomic<bool> displayVoiced{false};
    std::atomic<float> displayTargetMidi{0.0f};  // NaN when not correcting
    std::atomic<float> displayCorrection{0.0f};  // semitones
    std::atomic<bool> displayBypassed{false};
    // Harmony notes sounding now (MIDI, not the root); displayChordSize 0 = none.
    std::array<std::atomic<int>, 2> displayChord{};
    std::atomic<int> displayChordSize{0};
    // Bumped by every processed block; the editor blanks the readout when it stops changing
    // (transport stopped, plugin not being run).
    std::atomic<uint32_t> displayBlockCount{0};
    // False when prepareToPlay couldn't set up the DSP (unsupported sample rate): audio passes through.
    std::atomic<bool> dspReady{false};

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    dsfp::CorrectorParams currentParams() const;
    void process(juce::AudioBuffer<float>&, bool bypassed);
    void clearDisplay();

    juce::AudioProcessorValueTreeState apvts_;
    std::atomic<float>* mode_ = nullptr;
    std::atomic<float>* tonic_ = nullptr;
    std::atomic<float>* scale_ = nullptr;
    std::atomic<float>* attack_ = nullptr;
    std::atomic<float>* release_ = nullptr;
    std::atomic<float>* amount_ = nullptr;
    std::atomic<float>* stickiness_ = nullptr;
    std::atomic<float>* noteWindow_ = nullptr;
    std::atomic<float>* noteJump_ = nullptr;
    std::atomic<float>* hold_ = nullptr;
    std::atomic<float>* pitchHold_ = nullptr;
    std::atomic<float>* maxCorrection_ = nullptr;
    std::atomic<float>* harmony_ = nullptr;
    std::atomic<float>* voice1_ = nullptr;
    std::atomic<float>* voice2_ = nullptr;

    std::unique_ptr<dsfp::PitchCorrector> corrector_;
    std::vector<double> mono_;
    // Dry input of each channel, delayed by the latency (for bypass). Always fed, so switching
    // bypass on mid-note plays the right audio straight away.
    std::vector<std::vector<float>> dryDelay_;
    int dryPos_ = 0;
    // reset() can come from any thread; the audio thread does the actual reset.
    std::atomic<bool> resetPending_{false};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(DSFPTuneProcessor)
};
