# Each source test file is instantiated in single and double precision
set(PERFTESTS guru_timing_test manysmallprobs spreadtestnd spreadtestndall)
# Other than that, it looks like no actual tests executed here by CMake

foreach(TEST ${PERFTESTS})
    add_executable(${TEST} ${TEST}.cpp)
    finufft_link_test(${TEST})

    add_executable(${TEST}f ${TEST}.cpp)
    target_compile_definitions(${TEST}f PRIVATE -DSINGLE)
    finufft_link_test(${TEST}f)
endforeach()

include(CheckIncludeFile)
check_include_file("getopt.h" HAVE_GETOPT_H)
if(HAVE_GETOPT_H)
    add_executable(perftest perftest.cpp)
    finufft_link_test(perftest)
endif()
