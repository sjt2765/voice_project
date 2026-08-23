from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

input_path = Path("baseline_mix.wav")
output_path = Path("baseline_mix_48k_mono_float32.bin")

# 항상 [samples, channels] 형태의 float32로 읽는다.
audio, sample_rate = sf.read(
    input_path,
    dtype="float32",
    always_2d=True,
)

# Stereo 또는 다채널 입력을 평균하여 mono로 만든다.
mono = np.mean(audio, axis=1, dtype=np.float32)

# 원본 샘플레이트가 48 kHz가 아니면 polyphase 방식으로 변환한다.
if sample_rate != 48000:
    divisor = gcd(sample_rate, 48000)
    mono = resample_poly(
        mono,
        48000 // divisor,
        sample_rate // divisor,
    ).astype(np.float32)

# C++ 테스트가 요구하는 little-endian float32 raw 파일로 저장한다.
mono.astype("<f4").tofile(output_path)

print(f"Input sample rate: {sample_rate}")
print(f"Output samples: {len(mono)}")
print(f"Saved: {output_path.resolve()}")