// dsfp_plugin_host: load a built plugin (.vst3 or .component) and render a mono file through it.
//
//   dsfp_plugin_host <plugin path> <input.f32> <output.f32> <sampleRate> [blockSize=512] [options] [param=value ...]
//
// Input and output are raw little-endian float32 mono. The output is aligned with the input
// (the plugin's reported latency is removed) and has the same length. Parameters are matched by
// ID or display name, ignoring case, spaces and punctuation ("noteWindow", "Note window" and
// "notewindow" all match). Hosted AU/VST3 plugins expose numeric IDs, so use display names for
// parameters whose ID differs from the name, e.g. "Snap to=Nearest note in key" or "Key=A".
// Values are parsed by the plugin, e.g. "amount=50"; the value the plugin reports back must
// match, or the host exits with an error (so a typo can't silently test the default).
//
// Options:
//   --right <right.f32>   stereo: this file is the right input; the output is interleaved L,R
//   --bypass-from <n> --bypass-to <m>
//                         blocks starting at input samples n <= pos < m go through the host's
//                         bypass (processBlockBypassed); either may be left out
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_events/juce_events.h>

namespace {

bool readF32(const juce::String& path, std::vector<float>& out) {
    std::ifstream f(path.toStdString(), std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto bytes = static_cast<size_t>(f.tellg());
    out.resize(bytes / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return static_cast<bool>(f);
}

bool writeF32(const juce::String& path, const std::vector<float>& data) {
    std::ofstream f(path.toStdString(), std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(f);
}

juce::String normalised(const juce::String& s) {
    return s.toLowerCase().retainCharacters("abcdefghijklmnopqrstuvwxyz0123456789");
}

// Does the value the plugin reports (`shown`, e.g. "50 %" or "Nearest note in key") match the request?
bool sameValue(const juce::String& requested, const juce::String& shown) {
    const auto req = requested.trim();
    const bool numeric = req.isNotEmpty() && req.containsOnly("-+0123456789.") && req.containsAnyOf("0123456789");
    if (numeric) {
        const auto digits = shown.retainCharacters("-0123456789.");
        if (digits.isEmpty()) return false;
        const double a = req.getDoubleValue(), b = digits.getDoubleValue();
        return std::abs(a - b) <= 1e-3 * std::max(1.0, std::abs(a));
    }
    return normalised(req) == normalised(shown);
}

juce::String paramIdOf(juce::AudioProcessorParameter* p) {
    if (auto* withId = dynamic_cast<juce::AudioProcessorParameterWithID*>(p)) return withId->paramID;
    if (auto* hosted = dynamic_cast<juce::HostedAudioProcessorParameter*>(p)) return hosted->getParameterID();
    return {};
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cerr << "usage: dsfp_plugin_host <plugin> <input.f32> <output.f32> <sampleRate> [blockSize=512] "
                     "[--right r.f32] [--bypass-from n] [--bypass-to m] [param=value ...]\n";
        return 2;
    }
    const juce::String pluginPath = juce::File::getCurrentWorkingDirectory().getChildFile(argv[1]).getFullPathName();
    const juce::String inPath(argv[2]), outPath(argv[3]);
    const double sampleRate = juce::String(argv[4]).getDoubleValue();
    int argi = 5;
    int blockSize = 512;
    if (argc > argi && !juce::String(argv[argi]).containsChar('=')) blockSize = juce::String(argv[argi++]).getIntValue();
    if (!(sampleRate > 0) || blockSize <= 0) {
        std::cerr << "bad sample rate or block size\n";
        return 2;
    }
    juce::String rightPath;
    long long bypassFrom = -1, bypassTo = -1;
    juce::StringArray paramArgs;
    for (; argi < argc; ++argi) {
        const juce::String a(argv[argi]);
        if (a.startsWith("--")) {
            if (argi + 1 >= argc) {
                std::cerr << "missing value for " << a << "\n";
                return 2;
            }
            const juce::String v(argv[++argi]);
            if (a == "--right") rightPath = v;
            else if (a == "--bypass-from") bypassFrom = v.getLargeIntValue();
            else if (a == "--bypass-to") bypassTo = v.getLargeIntValue();
            else {
                std::cerr << "unknown option " << a << "\n";
                return 2;
            }
        } else if (a.containsChar('=')) {
            paramArgs.add(a);
        } else {
            std::cerr << "expected param=value, got " << a << "\n";
            return 2;
        }
    }
    const bool anyBypass = bypassFrom >= 0 || bypassTo >= 0;
    if (anyBypass && bypassFrom < 0) bypassFrom = 0;
    if (anyBypass && bypassTo < 0) bypassTo = std::numeric_limits<long long>::max();

    juce::ScopedJuceInitialiser_GUI juceInit;

    std::vector<float> input, right;
    if (!readF32(inPath, input)) {
        std::cerr << "cannot read " << inPath << "\n";
        return 1;
    }
    const bool stereoIn = rightPath.isNotEmpty();
    if (stereoIn && (!readF32(rightPath, right) || right.size() != input.size())) {
        std::cerr << "cannot read " << rightPath << " (or its length differs from the left input)\n";
        return 1;
    }

    juce::AudioPluginFormatManager formats;
    formats.addDefaultFormats();

    juce::OwnedArray<juce::PluginDescription> types;
    for (auto* format : formats.getFormats()) {
        if (!format->fileMightContainThisPluginType(pluginPath)) continue;
        format->findAllTypesForFile(types, pluginPath);
        if (!types.isEmpty()) break;
    }
    if (types.isEmpty()) {
        std::cerr << "no plugin found in " << pluginPath << "\n";
        return 1;
    }

    juce::String error;
    auto instance = formats.createPluginInstance(*types[0], sampleRate, blockSize, error);
    if (instance == nullptr) {
        std::cerr << "could not load plugin: " << error << "\n";
        return 1;
    }
    std::cout << "plugin: " << instance->getName() << " (" << types[0]->pluginFormatName << ")\n";

    // Parameters.
    for (const auto& arg : paramArgs) {
        const auto name = normalised(arg.upToFirstOccurrenceOf("=", false, false));
        const auto value = arg.fromFirstOccurrenceOf("=", false, false).trim();
        bool applied = false;
        for (auto* p : instance->getParameters()) {
            if (normalised(paramIdOf(p)) == name || normalised(p->getName(64)) == name) {
                p->setValueNotifyingHost(p->getValueForText(value));
                const auto shown = p->getText(p->getValue(), 64);
                std::cout << "param " << p->getName(64) << " = " << shown << "\n";
                if (!sameValue(value, shown)) {
                    std::cerr << "parameter " << p->getName(64) << ": asked for \"" << value << "\", plugin has \"" << shown
                              << "\"\n";
                    return 1;
                }
                applied = true;
                break;
            }
        }
        if (!applied) {
            std::cerr << "unknown parameter " << arg.upToFirstOccurrenceOf("=", false, false) << "; available:";
            for (auto* p : instance->getParameters()) std::cerr << " \"" << p->getName(64) << "\"";
            std::cerr << "\n";
            return 1;
        }
    }

    // Bus layout: mono if accepted (and no --right), else stereo with the signal on both inputs.
    juce::AudioProcessor::BusesLayout mono, stereo;
    mono.inputBuses.add(juce::AudioChannelSet::mono());
    mono.outputBuses.add(juce::AudioChannelSet::mono());
    stereo.inputBuses.add(juce::AudioChannelSet::stereo());
    stereo.outputBuses.add(juce::AudioChannelSet::stereo());
    if (stereoIn || !instance->setBusesLayout(mono)) instance->setBusesLayout(stereo);
    const int numIn = instance->getTotalNumInputChannels();
    const int numOut = instance->getTotalNumOutputChannels();
    std::cout << "channels: " << numIn << " in, " << numOut << " out\n";
    if (stereoIn && (numIn != 2 || numOut != 2)) {
        std::cerr << "plugin did not accept a stereo layout\n";
        return 1;
    }

    instance->setRateAndBufferSizeDetails(sampleRate, blockSize);
    instance->prepareToPlay(sampleRate, blockSize);
    const int latency = instance->getLatencySamples();
    std::cout << "latency: " << latency << " samples\n";

    const size_t total = input.size() + static_cast<size_t>(latency);
    const int outChannels = stereoIn ? 2 : 1;
    std::vector<std::vector<float>> rendered(static_cast<size_t>(outChannels));
    for (auto& r : rendered) r.reserve(total);
    juce::AudioBuffer<float> buffer(juce::jmax(numIn, numOut, 1), blockSize);
    juce::MidiBuffer midi;
    int blocks = 0, bypassedBlocks = 0;
    for (size_t pos = 0; pos < total; pos += static_cast<size_t>(blockSize)) {
        const int n = static_cast<int>(std::min(static_cast<size_t>(blockSize), total - pos));
        buffer.setSize(buffer.getNumChannels(), n, false, false, true);
        buffer.clear();
        for (int ch = 0; ch < numIn; ++ch) {
            const auto& src = stereoIn && ch == 1 ? right : input;
            float* dst = buffer.getWritePointer(ch);
            for (int i = 0; i < n; ++i) {
                const size_t idx = pos + static_cast<size_t>(i);
                dst[i] = idx < src.size() ? src[idx] : 0.0f;
            }
        }
        const auto p = static_cast<long long>(pos);
        if (anyBypass && p >= bypassFrom && p < bypassTo) {
            instance->processBlockBypassed(buffer, midi);
            ++bypassedBlocks;
        } else {
            instance->processBlock(buffer, midi);
        }
        for (int ch = 0; ch < outChannels; ++ch) {
            const float* out = buffer.getReadPointer(juce::jmin(ch, buffer.getNumChannels() - 1));
            rendered[static_cast<size_t>(ch)].insert(rendered[static_cast<size_t>(ch)].end(), out, out + n);
        }
        ++blocks;
    }
    instance->releaseResources();

    std::vector<float> aligned;
    aligned.reserve(input.size() * static_cast<size_t>(outChannels));
    for (size_t i = 0; i < input.size(); ++i)
        for (int ch = 0; ch < outChannels; ++ch) aligned.push_back(rendered[static_cast<size_t>(ch)][i + static_cast<size_t>(latency)]);
    if (!writeF32(outPath, aligned)) {
        std::cerr << "cannot write " << outPath << "\n";
        return 1;
    }
    if (anyBypass) std::cout << "bypassed " << bypassedBlocks << " blocks\n";
    std::cout << "processed " << blocks << " blocks of " << blockSize << " (" << input.size() << " samples)\n";
    return 0;
}
