cmake_minimum_required(VERSION 3.20)

# ============================================================================
# C++ DSP Core + pybind11 bindings
# Target: jpe_core (shared library / Python extension)
# ============================================================================

set(JPE_SOURCES
    src/dsp/fft_engine.cpp
    src/dsp/stft.cpp
    src/dsp/wavelet_transform.cpp
    src/dsp/spectrogram.cpp
    src/dsp/mel_filterbank.cpp
    src/dsp/bandpass_filter.cpp
    src/pattern/peak_detector.cpp
    src/pattern/pattern_extractor.cpp
    src/pattern/onset_detector.cpp
    src/pattern/modulation_tracker.cpp
    src/pattern/harmonic_analyzer.cpp
    src/similarity/cross_correlator.cpp
    src/similarity/dtw.cpp
    src/similarity/chroma_compare.cpp
    src/similarity/spectral_flux.cpp
    src/audio/audio_reader.cpp
    src/audio/audio_writer.cpp
    src/audio/resampler.cpp
    src/audio/buffer.cpp
    src/export/pattern_serializer.cpp
    src/export/image_export.cpp
)

# C++ static library (so it can be reused by tests / other binaries)
add_library(jpe_core_lib STATIC ${JPE_SOURCES})
target_include_directories(jpe_core_lib PUBLIC include)
target_compile_features(jpe_core_lib PUBLIC cxx_std_20)

# Optional external dependencies (FFTW3, libsndfile, Eigen3)
# We make them OPTIONAL so the headers compile even without them present
find_package(Eigen3 QUIET)
if(Eigen3_FOUND)
    target_link_libraries(jpe_core_lib PUBLIC Eigen3::Eigen)
endif()

find_library(FFTW3_LIB fftw3)
if(FFTW3_LIB)
    target_link_libraries(jpe_core_lib PUBLIC ${FFTW3_LIB})
endif()

find_library(SNDFILE_LIB sndfile)
if(SNDFILE_LIB)
    target_link_libraries(jpe_core_lib PUBLIC ${SNDFILE_LIB})
endif()

# pybind11 module
if(JPE_BUILD_PYBIND)
    find_package(pybind11 QUIET)
    if(pybind11_FOUND)
        pybind11_add_module(jpe_core
            src/bindings/pybind_module.cpp
        )
        target_link_libraries(jpe_core PRIVATE jpe_core_lib)
        set_target_properties(jpe_core PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/jpe"
        )
    else()
        message(WARNING "pybind11 not found - skipping Python bindings")
    endif()
endif()
