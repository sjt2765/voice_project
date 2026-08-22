#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace voice {

// GTCRN ONNX 모델의 한 프레임 입출력은
// [batch=1, frequency=257, time=1, complex=2] 순서의 float 배열이다.
// complex 차원의 0은 실수부, 1은 허수부를 뜻한다.
class GtcrnOnnxEnhancer {
public:
    static constexpr std::size_t kFrequencyBins = 257;
    static constexpr std::size_t kComplexComponents = 2;
    static constexpr std::size_t kSpectrumValueCount =
        kFrequencyBins * kComplexComponents;

    static constexpr std::size_t kConvCacheValueCount =
        2 * 1 * 16 * 16 * 33;
    static constexpr std::size_t kTraCacheValueCount =
        2 * 3 * 1 * 1 * 16;
    static constexpr std::size_t kInterCacheValueCount =
        2 * 1 * 33 * 16;

    using SpectrumFrame = std::array<float, kSpectrumValueCount>;

    // threads는 Python 기준선의 intra_op_num_threads와 같은 값이다.
    // 작은 프레임을 순차 처리하므로 기본값은 1로 둔다.
    explicit GtcrnOnnxEnhancer(
        const std::filesystem::path& modelPath,
        int threads = 1);
    ~GtcrnOnnxEnhancer();

    GtcrnOnnxEnhancer(const GtcrnOnnxEnhancer&) = delete;
    GtcrnOnnxEnhancer& operator=(const GtcrnOnnxEnhancer&) = delete;
    GtcrnOnnxEnhancer(GtcrnOnnxEnhancer&&) = delete;
    GtcrnOnnxEnhancer& operator=(GtcrnOnnxEnhancer&&) = delete;

    // 새 음성 구간을 시작할 때 모든 recurrent/convolution cache를 0으로 만든다.
    void reset() noexcept;

    // 런타임의 최초 graph 최적화와 메모리 준비 비용이 측정에 섞이지 않도록
    // 동일 프레임을 지정 횟수만큼 실행하고 마지막에 상태를 다시 초기화한다.
    void warmUp(const SpectrumFrame& frame, std::size_t iterations);

    // 스펙트럼 한 프레임을 추론한다. 반환된 참조는 다음 processFrame 호출 전까지
    // 유효하다. 출력 cache는 내부에 복사되어 다음 프레임 입력으로 자동 사용된다.
    const SpectrumFrame& processFrame(const SpectrumFrame& inputFrame);

    double lastInferenceMilliseconds() const noexcept;
    std::size_t processedFrames() const noexcept;
    bool stateIsFinite() const noexcept;

    // 오프라인 동등성 테스트에서 Python의 최종 cache와 비교하기 위한 읽기 전용 접근자다.
    const std::vector<float>& convCache() const noexcept;
    const std::vector<float>& traCache() const noexcept;
    const std::vector<float>& interCache() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace voice
