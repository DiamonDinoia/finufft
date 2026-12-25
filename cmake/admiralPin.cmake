# Single source of truth for the admiral dependency: its git revision and the
# C++ standard it builds with. The CMake build includes this file. The GNU make
# build reads ADMIRAL_PIN_REVISION with sed, so keep that set() on one line.
set(ADMIRAL_PIN_REVISION "35e10ac07d705eb4d9c336c7721edb7009a33050")
set(ADMIRAL_PIN_CXX_STANDARD 17)
