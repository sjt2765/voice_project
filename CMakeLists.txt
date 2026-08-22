cmake_minimum_required(VERSION 3.10)

# vcpkg 툴체인 절대 경로
set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")

project(voice_project)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

# [추가 1] MSVC 컴파일러 한글 깨짐 및 C4819 경고 완벽 방지
if(MSVC)
    add_compile_options(/utf-8)
endif()

find_package(portaudio CONFIG REQUIRED)

add_executable(voice_project src/main.cpp)

# [추가 2] 컴파일러에게 portaudio.h가 있는 실제 헤더 폴더 위치를 강제 주입
# (C:/vcpkg 부분은 본인 실제 경로로 맞출 것)
target_include_directories(voice_project PRIVATE src "C:/vcpkg/installed/x64-windows/include")

target_link_libraries(voice_project PRIVATE portaudio)

# latency_v1 측정용 실행 파일 추가
add_executable(measure_latency_v1 src/measure_latency_v1.cpp)
target_include_directories(measure_latency_v1 PRIVATE src "C:/vcpkg/installed/x64-windows/include")
target_link_libraries(measure_latency_v1 PRIVATE portaudio)

# latency_v2 측정용 실행 파일 추가
add_executable(measure_latency_wasapi src/measure_latency_wasapi.cpp)
target_include_directories(measure_latency_wasapi PRIVATE src "C:/vcpkg/installed/x64-windows/include")
target_link_libraries(measure_latency_wasapi PRIVATE portaudio)

# WASAPI 독점/이벤트 모드 지연 측정용 실행 파일
add_executable(measure_latency_wasapi_v2 src/measure_latency_wasapi_v2.cpp)
target_include_directories(measure_latency_wasapi_v2 PRIVATE src "C:/vcpkg/installed/x64-windows/include")
target_link_libraries(measure_latency_wasapi_v2 PRIVATE portaudio)

# -----------------------------------------------------------------------------
# RNNoise v0.2 (공식 소스/기본 모델을 third_party에 고정)
# vcpkg RNNoise 포트는 Windows를 지원하지 않아 프로젝트 내부 정적 라이브러리로 빌드한다.
# -----------------------------------------------------------------------------
add_library(rnnoise STATIC
    third_party/rnnoise/src/denoise.c
    third_party/rnnoise/src/rnn.c
    third_party/rnnoise/src/pitch.c
    third_party/rnnoise/src/kiss_fft.c
    third_party/rnnoise/src/celt_lpc.c
    third_party/rnnoise/src/nnet.c
    third_party/rnnoise/src/nnet_default.c
    third_party/rnnoise/src/parse_lpcnet_weights.c
    third_party/rnnoise/src/rnnoise_data.c
    third_party/rnnoise/src/rnnoise_tables.c
)

target_include_directories(rnnoise
    PUBLIC third_party/rnnoise/include
    PRIVATE third_party/rnnoise/src
)

target_compile_definitions(rnnoise PRIVATE
    RNNOISE_BUILD
    DISABLE_DEBUG_FLOAT
)

if(MSVC)
    # 업스트림 C 코드의 안전한 정수/부동소수점 변환 및 CRT 경고만 해당 타깃에서 억제한다.
    target_compile_options(rnnoise PRIVATE /wd4244 /wd4267 /wd4305 /wd4996)
endif()

add_library(rnnoise_enhancer STATIC
    src/audio/rnnoise_enhancer.cpp
)
target_include_directories(rnnoise_enhancer PUBLIC src)
target_link_libraries(rnnoise_enhancer PUBLIC rnnoise)

# 오디오 장치를 열지 않고 RNNoise 빌드/프레임 처리/처리시간을 검증한다.
add_executable(rnnoise_offline_test src/rnnoise_offline_test.cpp)
target_link_libraries(rnnoise_offline_test PRIVATE rnnoise_enhancer)

add_library(rnnoise_realtime_support STATIC
    src/audio/framed_rnnoise_processor.cpp
)
target_include_directories(rnnoise_realtime_support PUBLIC src)
target_link_libraries(rnnoise_realtime_support PUBLIC rnnoise_enhancer portaudio)

# 480프레임 버전: RNNoise 프레임과 콜백 크기를 맞춘 첫 통합 실험용.
add_executable(realtime_rnnoise_wasapi_480 src/realtime_rnnoise_wasapi.cpp)
target_compile_definitions(realtime_rnnoise_wasapi_480 PRIVATE VOICE_CALLBACK_FRAMES=480)
target_include_directories(realtime_rnnoise_wasapi_480 PRIVATE "C:/vcpkg/installed/x64-windows/include")
target_link_libraries(realtime_rnnoise_wasapi_480 PRIVATE rnnoise_realtime_support portaudio)

# 128프레임 버전: 약 2.67ms WASAPI 콜백과 10ms RNNoise 프레임을 고정 FIFO로 연결한다.
add_executable(realtime_rnnoise_wasapi_128 src/realtime_rnnoise_wasapi.cpp)
target_compile_definitions(realtime_rnnoise_wasapi_128 PRIVATE VOICE_CALLBACK_FRAMES=128)
target_include_directories(realtime_rnnoise_wasapi_128 PRIVATE "C:/vcpkg/installed/x64-windows/include")
target_link_libraries(realtime_rnnoise_wasapi_128 PRIVATE rnnoise_realtime_support portaudio)

# 실제 오디오 장치 없이 480/128프레임 경계와 FIFO 동작을 검증한다.
add_executable(rnnoise_pipeline_test src/rnnoise_pipeline_test.cpp)
target_link_libraries(rnnoise_pipeline_test PRIVATE rnnoise_realtime_support)

# -----------------------------------------------------------------------------
# GTCRN ONNX Runtime C++ baseline
#
# The prebuilt ONNX Runtime package is intentionally kept out of Git. Set
# ONNXRUNTIME_ROOT when it is installed somewhere other than the default path.
# If the package is absent, the existing RNNoise targets can still be configured.
# -----------------------------------------------------------------------------
option(VOICE_ENABLE_GTCRN_ONNX "Build the GTCRN ONNX Runtime C++ tests" ON)
set(ONNXRUNTIME_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-win-x64-1.15.1"
    CACHE PATH "Root directory of the ONNX Runtime C/C++ package")

if(VOICE_ENABLE_GTCRN_ONNX)
    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        PATHS "${ONNXRUNTIME_ROOT}/include"
        NO_DEFAULT_PATH)
    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        PATHS "${ONNXRUNTIME_ROOT}/lib"
        NO_DEFAULT_PATH)

    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        add_library(gtcrn_onnx_enhancer STATIC
            src/audio/gtcrn_onnx_enhancer.cpp)
        target_include_directories(gtcrn_onnx_enhancer
            PUBLIC src
            PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
        target_link_libraries(gtcrn_onnx_enhancer
            PUBLIC "${ONNXRUNTIME_LIBRARY}")

        add_executable(gtcrn_onnx_offline_test
            src/gtcrn_onnx_offline_test.cpp)
        target_link_libraries(gtcrn_onnx_offline_test
            PRIVATE gtcrn_onnx_enhancer)

        # Keep the executable runnable without changing PATH manually.
        add_custom_command(TARGET gtcrn_onnx_offline_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
                "$<TARGET_FILE_DIR:gtcrn_onnx_offline_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll"
                "$<TARGET_FILE_DIR:gtcrn_onnx_offline_test>")
    else()
        message(WARNING
            "ONNX Runtime C++ package was not found at ${ONNXRUNTIME_ROOT}; "
            "gtcrn_onnx_offline_test will not be built.")
    endif()
endif()
