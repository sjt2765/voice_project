#pragma once

#include <array>
#include <cstddef>
#include <memory>

namespace voice {

// 현재 GTCRN 사전 학습 모델과 Python 기준선이 사용하는 고정 STFT 형식이다.
// 16 kHz에서 512 samples window는 32 ms, 256 samples hop은 16 ms에 해당한다.
struct StreamingStftFormat {
    static constexpr std::size_t kSampleRate = 16000;
    static constexpr std::size_t kFftSize = 512;
    static constexpr std::size_t kWindowSize = kFftSize;
    static constexpr std::size_t kHopSize = 256;
    static constexpr std::size_t kFrequencyBins = kFftSize / 2 + 1;
    static constexpr std::size_t kComplexComponents = 2;
    static constexpr std::size_t kSpectrumValueCount =
        kFrequencyBins * kComplexComponents;
};

// AudioBlock은 16 kHz mono float 파형 16 ms 분량이다.
using StreamingAudioBlock =
    std::array<float, StreamingStftFormat::kHopSize>;

// SpectrumFrame은 [1, 257, 1, 2] ONNX tensor를 연속 메모리로 표현한다.
// 각 bin은 [real, imaginary] 순서로 저장된다.
using StreamingSpectrumFrame =
    std::array<float, StreamingStftFormat::kSpectrumValueCount>;

// 256-sample 파형 블록을 causal 512-point STFT 프레임으로 변환한다.
//
// 첫 호출의 분석 프레임은 Python 구현과 동일하게
// [zero padding 256 | 첫 입력 256]으로 구성된다. center padding이나 미래
// 샘플을 사용하지 않으며, 매 호출마다 최근 512 samples만 유지한다.
class StreamingStft {
public:
    StreamingStft();
    ~StreamingStft();

    StreamingStft(const StreamingStft&) = delete;
    StreamingStft& operator=(const StreamingStft&) = delete;
    StreamingStft(StreamingStft&&) noexcept;
    StreamingStft& operator=(StreamingStft&&) noexcept;

    // 새 음성 구간을 시작할 때 입력 history와 출력 프레임을 모두 0으로 만든다.
    void reset() noexcept;

    // 입력 블록 한 개를 처리한다. 반환 참조는 다음 processBlock 또는 reset
    // 호출 전까지 유효하다. 처리 중 동적 메모리 할당은 발생하지 않는다.
    const StreamingSpectrumFrame& processBlock(
        const StreamingAudioBlock& inputBlock) noexcept;

    std::size_t processedFrames() const noexcept;
    bool stateIsFinite() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// GTCRN이 출력한 [real, imaginary] 스펙트럼을 256-sample 파형으로 합성한다.
// square-root Hann 합성 window, overlap-add, window power 정규화를 사용한다.
class StreamingIstft {
public:
    StreamingIstft();
    ~StreamingIstft();

    StreamingIstft(const StreamingIstft&) = delete;
    StreamingIstft& operator=(const StreamingIstft&) = delete;
    StreamingIstft(StreamingIstft&&) noexcept;
    StreamingIstft& operator=(StreamingIstft&&) noexcept;

    // 새 음성 구간을 시작할 때 overlap-add 신호와 정규화 상태를 초기화한다.
    void reset() noexcept;

    // 스펙트럼 한 프레임을 합성하고 확정된 256 samples를 outputBlock에 쓴다.
    // 첫 프레임의 앞쪽 절반은 STFT 시작 zero padding에 해당하므로 false를
    // 반환하고 outputBlock을 0으로 채운다. 두 번째 프레임부터 true를 반환한다.
    bool processFrame(
        const StreamingSpectrumFrame& spectrumFrame,
        StreamingAudioBlock& outputBlock) noexcept;

    // 파일 또는 유한 길이 음성의 마지막 overlap 구간을 반환한다.
    // 처리한 프레임이 없으면 false를 반환하고 outputBlock을 0으로 채운다.
    // 실시간 무한 스트림에서는 다음 프레임이 이 tail을 자동으로 완성하므로
    // 스트림 종료 시에만 한 번 호출한다.
    bool flushTail(StreamingAudioBlock& outputBlock) const noexcept;

    std::size_t processedFrames() const noexcept;
    bool stateIsFinite() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace voice
