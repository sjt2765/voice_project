#include "audio/gtcrn_onnx_enhancer.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace voice {
namespace {

using Shape = std::vector<int64_t>;

constexpr std::array<int64_t, 4> kSpectrumShape{1, 257, 1, 2};
constexpr std::array<int64_t, 5> kConvCacheShape{2, 1, 16, 16, 33};
constexpr std::array<int64_t, 5> kTraCacheShape{2, 3, 1, 1, 16};
constexpr std::array<int64_t, 4> kInterCacheShape{2, 1, 33, 16};

constexpr std::array<const char*, 4> kInputNames{
    "mix", "conv_cache", "tra_cache", "inter_cache"};
constexpr std::array<const char*, 4> kOutputNames{
    "enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"};

Ort::SessionOptions makeSessionOptions(int threads) {
    if (threads <= 0) {
        throw std::invalid_argument("ONNX Runtime thread count must be positive");
    }

    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return options;
}

std::string shapeToString(const Shape& shape) {
    std::ostringstream stream;
    stream << '[';
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            stream << ", ";
        }
        stream << shape[index];
    }
    stream << ']';
    return stream.str();
}

template <std::size_t N>
Shape toShape(const std::array<int64_t, N>& shape) {
    return Shape(shape.begin(), shape.end());
}

bool allFinite(const std::vector<float>& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

bool allFinite(const GtcrnOnnxEnhancer::SpectrumFrame& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

}  // namespace

class GtcrnOnnxEnhancer::Impl {
public:
    Impl(const std::filesystem::path& modelPath, int threads)
        : environment_(ORT_LOGGING_LEVEL_WARNING, "voice_gtcrn"),
          sessionOptions_(makeSessionOptions(threads)),
          session_(environment_, modelPath.c_str(), sessionOptions_),
          memoryInfo_(Ort::MemoryInfo::CreateCpu(
              OrtArenaAllocator, OrtMemTypeDefault)),
          convCache_(kConvCacheValueCount, 0.0F),
          traCache_(kTraCacheValueCount, 0.0F),
          interCache_(kInterCacheValueCount, 0.0F) {
        validateContract();
    }

    void reset() noexcept {
        inputFrame_.fill(0.0F);
        outputFrame_.fill(0.0F);
        std::fill(convCache_.begin(), convCache_.end(), 0.0F);
        std::fill(traCache_.begin(), traCache_.end(), 0.0F);
        std::fill(interCache_.begin(), interCache_.end(), 0.0F);
        lastInferenceMilliseconds_ = 0.0;
        processedFrames_ = 0;
    }

    const SpectrumFrame& processFrame(const SpectrumFrame& inputFrame) {
        // Ort::Value::CreateTensor는 수정 가능한 버퍼를 요구하므로 const 입력을
        // 내부 고정 버퍼에 복사한다. 이 버퍼는 session.Run이 끝날 때까지 유지된다.
        inputFrame_ = inputFrame;

        std::array<Ort::Value, 4> inputTensors{
            Ort::Value::CreateTensor<float>(
                memoryInfo_, inputFrame_.data(), inputFrame_.size(),
                kSpectrumShape.data(), kSpectrumShape.size()),
            Ort::Value::CreateTensor<float>(
                memoryInfo_, convCache_.data(), convCache_.size(),
                kConvCacheShape.data(), kConvCacheShape.size()),
            Ort::Value::CreateTensor<float>(
                memoryInfo_, traCache_.data(), traCache_.size(),
                kTraCacheShape.data(), kTraCacheShape.size()),
            Ort::Value::CreateTensor<float>(
                memoryInfo_, interCache_.data(), interCache_.size(),
                kInterCacheShape.data(), kInterCacheShape.size())};

        const auto start = std::chrono::steady_clock::now();
        std::vector<Ort::Value> outputs = session_.Run(
            Ort::RunOptions{nullptr},
            kInputNames.data(), inputTensors.data(), inputTensors.size(),
            kOutputNames.data(), kOutputNames.size());
        const auto finish = std::chrono::steady_clock::now();

        lastInferenceMilliseconds_ =
            std::chrono::duration<double, std::milli>(finish - start).count();

        if (outputs.size() != kOutputNames.size()) {
            throw std::runtime_error("GTCRN returned an unexpected output count");
        }

        copyTensor(outputs[0], outputFrame_.data(), outputFrame_.size(), "enh");
        copyTensor(
            outputs[1], convCache_.data(), convCache_.size(), "conv_cache_out");
        copyTensor(
            outputs[2], traCache_.data(), traCache_.size(), "tra_cache_out");
        copyTensor(
            outputs[3], interCache_.data(), interCache_.size(),
            "inter_cache_out");

        ++processedFrames_;
        return outputFrame_;
    }

    void warmUp(const SpectrumFrame& frame, std::size_t iterations) {
        reset();
        for (std::size_t index = 0; index < iterations; ++index) {
            processFrame(frame);
        }
        // 워밍업에서 만들어진 cache가 실제 음성의 초기 상태에 섞이지 않게 한다.
        reset();
    }

    bool stateIsFinite() const noexcept {
        return allFinite(outputFrame_) && allFinite(convCache_) &&
               allFinite(traCache_) && allFinite(interCache_);
    }

    double lastInferenceMilliseconds() const noexcept {
        return lastInferenceMilliseconds_;
    }

    std::size_t processedFrames() const noexcept {
        return processedFrames_;
    }

    const std::vector<float>& convCache() const noexcept { return convCache_; }
    const std::vector<float>& traCache() const noexcept { return traCache_; }
    const std::vector<float>& interCache() const noexcept { return interCache_; }

private:
    void validateContract() {
        if (session_.GetInputCount() != kInputNames.size() ||
            session_.GetOutputCount() != kOutputNames.size()) {
            throw std::runtime_error(
                "GTCRN ONNX model must have exactly four inputs and outputs");
        }

        const std::array<Shape, 4> expectedInputShapes{
            toShape(kSpectrumShape), toShape(kConvCacheShape),
            toShape(kTraCacheShape), toShape(kInterCacheShape)};
        const std::array<Shape, 4> expectedOutputShapes{
            toShape(kSpectrumShape), toShape(kConvCacheShape),
            toShape(kTraCacheShape), toShape(kInterCacheShape)};

        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t index = 0; index < kInputNames.size(); ++index) {
            const auto name = session_.GetInputNameAllocated(index, allocator);
            validateNode(
                session_.GetInputTypeInfo(index), name.get(),
                kInputNames[index], expectedInputShapes[index], "input");
        }
        for (std::size_t index = 0; index < kOutputNames.size(); ++index) {
            const auto name = session_.GetOutputNameAllocated(index, allocator);
            validateNode(
                session_.GetOutputTypeInfo(index), name.get(),
                kOutputNames[index], expectedOutputShapes[index], "output");
        }
    }

    static void validateNode(
        const Ort::TypeInfo& typeInfo,
        const char* actualName,
        const char* expectedName,
        const Shape& expectedShape,
        const char* direction) {
        if (actualName == nullptr || std::string(actualName) != expectedName) {
            throw std::runtime_error(
                std::string("Unexpected GTCRN ") + direction + " name: " +
                (actualName == nullptr ? "<null>" : actualName) +
                ", expected " + expectedName);
        }

        const auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
        if (tensorInfo.GetElementType() !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error(
                std::string("GTCRN ") + direction + " " + expectedName +
                " must be tensor(float)");
        }

        const Shape actualShape = tensorInfo.GetShape();
        if (actualShape != expectedShape) {
            throw std::runtime_error(
                std::string("Unexpected shape for GTCRN ") + direction +
                " " + expectedName + ": " + shapeToString(actualShape) +
                ", expected " + shapeToString(expectedShape));
        }
    }

    static void copyTensor(
        Ort::Value& tensor,
        float* destination,
        std::size_t expectedCount,
        const char* name) {
        if (!tensor.IsTensor()) {
            throw std::runtime_error(std::string(name) + " is not a tensor");
        }
        const auto info = tensor.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetElementCount() != expectedCount) {
            throw std::runtime_error(
                std::string("Unexpected tensor type or size for ") + name);
        }

        const float* source = tensor.GetTensorData<float>();
        std::copy_n(source, expectedCount, destination);
    }

    Ort::Env environment_;
    Ort::SessionOptions sessionOptions_;
    Ort::Session session_;
    Ort::MemoryInfo memoryInfo_;

    SpectrumFrame inputFrame_{};
    SpectrumFrame outputFrame_{};
    std::vector<float> convCache_;
    std::vector<float> traCache_;
    std::vector<float> interCache_;
    double lastInferenceMilliseconds_ = 0.0;
    std::size_t processedFrames_ = 0;
};

GtcrnOnnxEnhancer::GtcrnOnnxEnhancer(
    const std::filesystem::path& modelPath,
    int threads)
    : impl_(std::make_unique<Impl>(modelPath, threads)) {}

GtcrnOnnxEnhancer::~GtcrnOnnxEnhancer() = default;

void GtcrnOnnxEnhancer::reset() noexcept { impl_->reset(); }

void GtcrnOnnxEnhancer::warmUp(
    const SpectrumFrame& frame,
    std::size_t iterations) {
    impl_->warmUp(frame, iterations);
}

const GtcrnOnnxEnhancer::SpectrumFrame& GtcrnOnnxEnhancer::processFrame(
    const SpectrumFrame& inputFrame) {
    return impl_->processFrame(inputFrame);
}

double GtcrnOnnxEnhancer::lastInferenceMilliseconds() const noexcept {
    return impl_->lastInferenceMilliseconds();
}

std::size_t GtcrnOnnxEnhancer::processedFrames() const noexcept {
    return impl_->processedFrames();
}

bool GtcrnOnnxEnhancer::stateIsFinite() const noexcept {
    return impl_->stateIsFinite();
}

const std::vector<float>& GtcrnOnnxEnhancer::convCache() const noexcept {
    return impl_->convCache();
}

const std::vector<float>& GtcrnOnnxEnhancer::traCache() const noexcept {
    return impl_->traCache();
}

const std::vector<float>& GtcrnOnnxEnhancer::interCache() const noexcept {
    return impl_->interCache();
}

}  // namespace voice
