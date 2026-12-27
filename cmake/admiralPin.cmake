# Single source of truth for the admiral dependency: its git revision and the
# C++ standard it builds with. The CMake build includes this file. The GNU make
# build reads ADMIRAL_PIN_REVISION with sed, so keep that set() on one line.
set(ADMIRAL_PIN_REVISION "34b6daf256a9d824df7d547b94b70d9415204bc0")
set(ADMIRAL_PIN_CXX_STANDARD 17)
