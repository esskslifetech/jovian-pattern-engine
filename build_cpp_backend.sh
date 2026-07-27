#!/bin/bash
# Build the C++ DSP backend (optional - Python backend is the default)
#
# After this completes successfully, set:
#   export PYTHONPATH=python:cpp/build/python/jpe:$PYTHONPATH
# to use the C++ backend at runtime.

set -e
cd "$(dirname "$0")/cpp"

# Check dependencies
echo "=== Checking build dependencies ==="
for cmd in cmake g++ make; do
    if ! command -v $cmd > /dev/null; then
        echo "Missing: $cmd"
        echo "Install with: sudo apt-get install -y build-essential cmake"
        exit 1
    fi
done
echo "  cmake: $(cmake --version | head -1)"
echo "  g++:   $(g++ --version | head -1)"

# Check for system libs
MISSING=0
for pkg in libeigen3-dev libfftw3-dev libsndfile1-dev; do
    if dpkg -s $pkg > /dev/null 2>&1; then
        echo "  ✓ $pkg"
    else
        echo "  ✗ $pkg (missing)"
        MISSING=1
    fi
done
if [ $MISSING -eq 1 ]; then
    echo ""
    echo "Install missing deps: sudo apt-get install -y libeigen3-dev libfftw3-dev libsndfile1-dev"
    exit 1
fi

# Check for pybind11
PYBIND11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())" 2>/dev/null || echo "")
if [ -z "$PYBIND11_DIR" ]; then
    echo ""
    echo "Install pybind11: pip install pybind11"
    exit 1
fi
echo "  pybind11: $PYBIND11_DIR"

# Configure and build
echo ""
echo "=== Configuring ==="
mkdir -p build && cd build
cmake .. -Dpybind11_DIR="$PYBIND11_DIR" -DJPE_BUILD_PYBIND=ON 2>&1 | tail -3

echo ""
echo "=== Building ==="
make -j$(nproc) 2>&1 | tail -10

echo ""
echo "=== Done ==="
echo "Static lib:  $(pwd)/libjpe_core_lib.a"
echo "Python ext:  $(pwd)/python/jpe/jpe_core*.so"
echo ""
echo "To use: export PYTHONPATH=\"$(pwd)/python/jpe:\$PYTHONPATH\""
echo "Test: PYTHONPATH=\"$(pwd)/python/jpe:\$PYTHONPATH\" python3 -c 'import jpe_core; print(jpe_core.__doc__)'"
