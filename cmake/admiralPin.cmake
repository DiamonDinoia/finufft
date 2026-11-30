# Single source of truth for the admiral dependency: its git revision and the
# C++ standard it builds with. The CMake build includes this file. The GNU make
# build reads ADMIRAL_PIN_REVISION with sed, so keep that set() on one line.
set(ADMIRAL_PIN_REVISION "49e6ec2a3ca2b0bd621d92a60772828dbf1d22f3")
set(ADMIRAL_PIN_CXX_STANDARD 17)
