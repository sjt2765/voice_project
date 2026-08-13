#include "audio/framed_rnnoise_processor.h"

#include <algorithm>
#include <chrono>

namespace voice {

const char* processingModeName(ProcessingMode mode) noexcept {
    switch (mode) {
    case ProcessingMode::RawBypass:
        return "raw";
    case ProcessingMode::FramedBypass:
        return "framed";
    case ProcessingMode::Rnnoise:
        return "rnnoise";
    }
    return "unknown";
}

FramedRnnoiseProcessor::FramedRnnoiseProcessor(ProcessingMode mode)
    : mode_(mode)
{
    // 프레임 처리 모드는 첫 480샘플이 모일 때까지 출력할 무음 한 프레임을 준비한다.
    // 이 초기 큐가 추가하는 10ms는 FramedBypass와 RNNoise 양쪽에 동일하게 적용된다.
    if (mode_ != ProcessingMode::RawBypass) {
        outputFifo_.pushSilence(kFrameSize);
    }
}

void FramedRnnoiseProcessor::processPcm16(
    const std::int16_t* interleavedInput,
    int inputChannels,
    std::int16_t* interleavedOutput,
    int outputChannels,
    unsigned long framesPerBuffer,
    PaStreamCallbackFlags statusFlags) noexcept
{
    if (framesPerBuffer > deviceInputMono_.size()) {
        // 현재 실행 파일은 최대 480프레임으로 빌드된다. 예기치 않은 큰 콜백은
        // 배열 범위를 넘지 않도록 무음 처리하고 통계에 underflow로 남긴다.
        ++statistics_.callbackCount;
        statistics_.sampleCount += framesPerBuffer;
        ++statistics_.fifoUnderflowCount;
        if (interleavedOutput != nullptr && outputChannels > 0) {
            std::fill_n(interleavedOutput,
                        static_cast<std::size_t>(framesPerBuffer) *
                            static_cast<std::size_t>(outputChannels),
                        std::int16_t{0});
        }
        return;
    }

    for (unsigned long frame = 0; frame < framesPerBuffer; ++frame) {
        deviceInputMono_[frame] = audio::readMonoPcm16(
            interleavedInput, frame, inputChannels);
    }

    process(deviceInputMono_.data(),
            deviceOutputMono_.data(),
            framesPerBuffer,
            statusFlags);

    for (unsigned long frame = 0; frame < framesPerBuffer; ++frame) {
        audio::writeMonoPcm16(interleavedOutput,
                              frame,
                              outputChannels,
                              deviceOutputMono_[frame]);
    }
}

void FramedRnnoiseProcessor::process(const float* input,
                                     float* output,
                                     unsigned long framesPerBuffer,
                                     PaStreamCallbackFlags statusFlags) noexcept
{
    ++statistics_.callbackCount;
    statistics_.sampleCount += framesPerBuffer;

    if ((statusFlags & paInputOverflow) != 0) {
        ++statistics_.inputOverflowCount;
    }
    if ((statusFlags & paInputUnderflow) != 0) {
        ++statistics_.inputUnderflowCount;
    }
    if ((statusFlags & paOutputOverflow) != 0) {
        ++statistics_.outputOverflowCount;
    }
    if ((statusFlags & paOutputUnderflow) != 0) {
        ++statistics_.outputUnderflowCount;
    }
    if ((statusFlags & paPrimingOutput) != 0) {
        ++statistics_.primingOutputCount;
    }

    if (output == nullptr) {
        return;
    }

    if (mode_ == ProcessingMode::RawBypass) {
        if (input != nullptr) {
            std::copy_n(input, framesPerBuffer, output);
        } else {
            std::fill_n(output, framesPerBuffer, 0.0f);
        }
        return;
    }

    for (unsigned long i = 0; i < framesPerBuffer; ++i) {
        inputFrame_[inputFrameCount_++] = input != nullptr ? input[i] : 0.0f;

        if (inputFrameCount_ == kFrameSize) {
            processCompletedFrame();
            inputFrameCount_ = 0;
        }

        if (!outputFifo_.pop(output[i])) {
            output[i] = 0.0f;
            ++statistics_.fifoUnderflowCount;
        }
    }
}

void FramedRnnoiseProcessor::processCompletedFrame() noexcept {
    const auto start = std::chrono::steady_clock::now();

    float vadProbability = 0.0f;
    if (mode_ == ProcessingMode::Rnnoise) {
        vadProbability = enhancer_.processFrame(inputFrame_.data(), processedFrame_.data());
    } else {
        std::copy(inputFrame_.begin(), inputFrame_.end(), processedFrame_.begin());
    }

    const auto end = std::chrono::steady_clock::now();
    const double elapsedMicroseconds =
        std::chrono::duration<double, std::micro>(end - start).count();

    if (statistics_.timingCount < statistics_.processingMicroseconds.size()) {
        statistics_.processingMicroseconds[statistics_.timingCount++] = elapsedMicroseconds;
    }
    statistics_.vadSum += vadProbability;
    ++statistics_.processedFrameCount;

    if (!outputFifo_.push(processedFrame_.data(), processedFrame_.size())) {
        ++statistics_.fifoOverflowCount;
    }
}

} // namespace voice
