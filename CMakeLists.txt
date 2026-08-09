cmake_minimum_required(VERSION 3.10)
project(voice_project)

set(CMAKE_CXX_STANDARD 17)

find_package(unofficial-portaudio CONFIG REQUIRED)

add_executable(voice_project src/main.cpp)
target_link_libraries(voice_project PRIVATE unofficial::portAudio::portAudio)