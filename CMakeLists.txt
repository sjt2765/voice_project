cmake_minimum_required(VERSION 3.10)

# vcpkg 툴체인 절대 경로
set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")

project(voice_project)

set(CMAKE_CXX_STANDARD 17)

# [추가 1] MSVC 컴파일러 한글 깨짐 및 C4819 경고 완벽 방지
if(MSVC)
    add_compile_options(/utf-8)
endif()

find_package(portaudio CONFIG REQUIRED)

add_executable(voice_project src/main.cpp)

# [추가 2] 컴파일러에게 portaudio.h가 있는 실제 헤더 폴더 위치를 강제 주입
# (C:/vcpkg 부분은 본인 실제 경로로 맞출 것)
target_include_directories(voice_project PRIVATE "C:/vcpkg/installed/x64-windows/include")

target_link_libraries(voice_project PRIVATE portaudio)

# [추가 3] latency 측정용 실행 파일 추가
add_executable(measure_latency src/measure_latency.cpp)
target_include_directories(measure_latency PRIVATE "C:/vcpkg/installed/x64-windows/include")
target_link_libraries(measure_latency PRIVATE portaudio)