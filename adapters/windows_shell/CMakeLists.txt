cmake_minimum_required(VERSION 3.20)
project(OmniShellHandler VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OMNI_ENABLE_DIRECTML "Enable ONNX Runtime DirectML GPU/NPU Execution Provider for Pure 2026 V4 decoders on Windows" ON)
set(OMNI_RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/rust_decoder" CACHE PATH "Path to OmniCodec V4 Rust runtime")
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional root path containing include/ and lib/ for ONNX Runtime DirectML")

add_library(OmniShellHandler SHARED
    OmniShellHandler.cpp
    OmniShellHandler.def
)

target_include_directories(OmniShellHandler PRIVATE
    "${OMNI_RUNTIME_DIR}/include"
)

if(WIN32)
    target_compile_definitions(OmniShellHandler PRIVATE
        UNICODE
        _UNICODE
        NOMINMAX
    )

    find_library(OMNI_RUNTIME_LIB
        NAMES omni_runtime omni_runtime.dll.lib libomni_runtime
        PATHS
            "${OMNI_RUNTIME_DIR}/target/release"
            "${OMNI_RUNTIME_DIR}/target/debug"
    )
    if(OMNI_RUNTIME_LIB)
        target_link_libraries(OmniShellHandler PRIVATE "${OMNI_RUNTIME_LIB}")
    else()
        message(STATUS "omni_runtime native library not built yet; build runtime/rust_decoder with 'cargo build --release' before linking.")
    endif()

    target_link_libraries(OmniShellHandler PRIVATE
        ole32
        oleaut32
        shlwapi
        shell32
        gdi32
        gdiplus
        user32
        windowscodecs
    )

    if(OMNI_ENABLE_DIRECTML)
        if(ONNXRUNTIME_ROOT)
            target_include_directories(OmniShellHandler PRIVATE "${ONNXRUNTIME_ROOT}/include")
            find_library(ORT_LIB NAMES onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib")
            if(ORT_LIB)
                target_compile_definitions(OmniShellHandler PRIVATE OMNI_ENABLE_DIRECTML=1)
                target_link_libraries(OmniShellHandler PRIVATE "${ORT_LIB}" d3d12 dxgi)
                message(STATUS "DirectML + ONNX Runtime V4 enabled: ${ORT_LIB}")
            endif()
        else()
            message(STATUS "Set -DONNXRUNTIME_ROOT=<path-to-Microsoft.ML.OnnxRuntime.DirectML> to link DirectML GPU/NPU acceleration.")
        endif()
    endif()

    install(TARGETS OmniShellHandler
        RUNTIME DESTINATION bin
        LIBRARY DESTINATION lib
    )
    install(FILES register_omni.ps1 DESTINATION .)
endif()
