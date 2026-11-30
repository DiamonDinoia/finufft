# admiral's public span type changes with the standard, so admiral compiles at
# the pin's standard or finufft's own effective standard, whichever is newer.
set(FINUFFT_ADMIRAL_CXX_STANDARD ${ADMIRAL_PIN_CXX_STANDARD})
if(CMAKE_CXX_STANDARD GREATER FINUFFT_ADMIRAL_CXX_STANDARD)
    set(FINUFFT_ADMIRAL_CXX_STANDARD ${CMAKE_CXX_STANDARD})
endif()
if(NOT CMAKE_CXX_STANDARD AND CMAKE_CXX_STANDARD_COMPUTED_DEFAULT GREATER FINUFFT_ADMIRAL_CXX_STANDARD)
    set(FINUFFT_ADMIRAL_CXX_STANDARD ${CMAKE_CXX_STANDARD_COMPUTED_DEFAULT})
endif()

CPMAddPackage(
    NAME
    admiral
    GIT_REPOSITORY
    https://github.com/DiamonDinoia/admiral.git
    GIT_TAG
    ${ADMIRAL_VERSION}
    EXCLUDE_FROM_ALL
    YES
    SYSTEM
    YES
    OPTIONS
    # admiral's public span type changes with the standard, so it must match finufft's.
    "ADM_CXX_STANDARD ${FINUFFT_ADMIRAL_CXX_STANDARD}"
    # finufft_compat below sets the target ISA instead.
    "ADM_TARGET_ARCH none"
    # no run-time SIMD dispatch: admiral runs only the ISA of finufft_compat
    "ADM_DISPATCH OFF"
)

if(admiral_ADDED)
    # every admiral target links this interface, so admiral gets finufft's ISA and sanitizers
    target_link_libraries(admiral_optimization_flags INTERFACE $<BUILD_INTERFACE:finufft_compat>)
endif()

add_library(finufft_fftlibs INTERFACE)
target_link_libraries(finufft_fftlibs INTERFACE admiral::admiral_static)
# A static finufft bundles admiral's objects, as it does for DUCC0.
set(FINUFFT_FFT_BUNDLE admiral_engine admiral_codelets)
set(FINUFFT_FFTW_FIND_MODULE "")
set(FINUFFT_FFT_BUNDLE "${FINUFFT_FFT_BUNDLE}" PARENT_SCOPE)
set(FINUFFT_FFTW_FIND_MODULE "${FINUFFT_FFTW_FIND_MODULE}" PARENT_SCOPE)
