#pragma once

#include <array>
#include <cstddef>

namespace voice {

// 오디오 콜백에서 동적 메모리 할당 없이 사용하는 고정 크기 원형 FIFO이다.
template <std::size_t Capacity>
class FixedAudioFifo {
public:
    static_assert(Capacity > 0, "FIFO capacity must be greater than zero");

    bool push(float sample) noexcept {
        if (size_ == Capacity) {
            return false;
        }

        buffer_[writeIndex_] = sample;
        writeIndex_ = (writeIndex_ + 1) % Capacity;
        ++size_;
        return true;
    }

    bool push(const float* samples, std::size_t count) noexcept {
        if (samples == nullptr || count > freeSpace()) {
            return false;
        }

        for (std::size_t i = 0; i < count; ++i) {
            push(samples[i]);
        }
        return true;
    }

    bool pushSilence(std::size_t count) noexcept {
        if (count > freeSpace()) {
            return false;
        }

        for (std::size_t i = 0; i < count; ++i) {
            push(0.0f);
        }
        return true;
    }

    bool pop(float& sample) noexcept {
        if (size_ == 0) {
            sample = 0.0f;
            return false;
        }

        sample = buffer_[readIndex_];
        readIndex_ = (readIndex_ + 1) % Capacity;
        --size_;
        return true;
    }

    void clear() noexcept {
        readIndex_ = 0;
        writeIndex_ = 0;
        size_ = 0;
    }

    std::size_t size() const noexcept { return size_; }
    std::size_t freeSpace() const noexcept { return Capacity - size_; }

private:
    std::array<float, Capacity> buffer_{};
    std::size_t readIndex_ = 0;
    std::size_t writeIndex_ = 0;
    std::size_t size_ = 0;
};

} // namespace voice
