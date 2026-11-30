# Single source of truth for the admiral dependency: its git revision and the
# C++ standard it builds with. The CMake build includes this file and the GNU
# make build extracts the values below, so keep each set() on one line.
set(ADMIRAL_PIN_REVISION "b9a2bdfe7dcdbf4d2a653c2477810435bfb7d9f0")
set(ADMIRAL_PIN_CXX_STANDARD 17)
