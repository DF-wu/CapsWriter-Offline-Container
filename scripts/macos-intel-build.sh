#!/bin/bash
# Invoked by macos-intel.sh after checking the host and setting scoped paths.
set -euo pipefail
root="$(pwd -P)"
state="$root/.capswriter-macos"
backend="${1:-}"
if [[ $# != 1 || ( "$backend" != cpu && "$backend" != vulkan ) ]]; then
    echo "Usage: /bin/bash scripts/macos-intel.sh setup {cpu|vulkan}" >&2
    exit 2
fi
cd "$state"
mkdir -p downloads deps src models
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ "$(/usr/bin/xcodebuild -version | head -n 1)" != "Xcode 15.2" ]]; then
    echo "Set DEVELOPER_DIR to an existing Xcode 15.2 installation." >&2
    exit 2
fi

fetch() {
    local name="$1" digest="$2" url="$3" pending
    if [[ ! -f "downloads/$name" ]]; then
        pending="$(mktemp "downloads/$name.XXXXXXXX")"
        if ! ( /usr/bin/curl -q -fLsS --connect-timeout 15 --max-time 1500 --retry 2 -o "$pending" "$url" &&
               printf '%s  %s\n' "$digest" "$pending" | /usr/bin/shasum -a 256 -c - ); then
            rm -f "$pending"
            return 1
        fi
        mv -f "$pending" "downloads/$name"
    fi
    printf '%s  %s\n' "$digest" "downloads/$name" | /usr/bin/shasum -a 256 -c -
}

source_archive() {
    local repo="$1" rev="$2" digest="$3" target="$4"
    local name="${repo##*/}-$rev.tar.gz"
    fetch "$name" "$digest" "https://codeload.github.com/$repo/tar.gz/$rev"
    mkdir -p "$target"
    /usr/bin/tar -xf "downloads/$name" --strip-components=1 -C "$target"
}

fetch cmake.tar.gz be9f3faeeaf7921cc2d77cea711dd5e6f72c63af2810cacd9205b3ce8d1593c9 https://github.com/Kitware/CMake/releases/download/v3.31.10/cmake-3.31.10-macos-universal.tar.gz
fetch ninja.zip da7797794153629aca5570ef7c813342d0be214ba84632af886856e8f0063dd9 https://github.com/ninja-build/ninja/releases/download/v1.13.1/ninja-mac.zip
fetch python.tar.gz eb5feaf842207e374791ba5652621de61d55dacbdf765ae97f28630b33cca514 https://github.com/astral-sh/python-build-standalone/releases/download/20250818/cpython-3.11.13%2B20250818-x86_64-apple-darwin-install_only.tar.gz
/usr/bin/tar -xf downloads/cmake.tar.gz -C deps
/usr/bin/tar -xf downloads/python.tar.gz -C deps
/usr/bin/unzip -oq downloads/ninja.zip -d deps ninja
cmake="$state/deps/cmake-3.31.10-macos-universal/CMake.app/Contents/bin/cmake"
export PATH="$state/deps:$state/deps/python/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
"$state/deps/python/bin/python3" -I -m venv "$state/venv"
pip=("$state/venv/bin/python" -I -m pip --disable-pip-version-check)
lock="$root/requirements/server-macos-intel.lock"
"${pip[@]}" download --no-cache-dir --index-url https://pypi.org/simple --only-binary=:all: \
    --require-hashes -r "$lock" -d downloads/wheels
"${pip[@]}" install --no-cache-dir --no-compile --no-index --find-links downloads/wheels --require-hashes -r "$lock"
"${pip[@]}" check
source_archive CrispStrobe/CrispASR c7c452ce549859b03a99a17f300c39f36d64f638 321a7938167fae70de5c0282d5e08c688b5463e00812a3c9ce0c25d571de639c src/CrispASR
source_archive CrispStrobe/ggml b2c04a757044b418009c9ec7b36485429f0b714e de25b1f87372f4dddde1611425c50f837f435a9dac84a2743569e096168e566f src/CrispASR/ggml
source_archive CrispStrobe/c2pa-audio e40329b83f16f67bb5ddc7bb13ae18de0a9376fc 6387e20dbbc34f46645f98a7b25d39ca7caf8aa44e8d0b7df5c6105194b1f952 src/CrispASR/third_party/c2pa-audio
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0)
vk=(-DGGML_VULKAN=OFF)
if [[ "$backend" == vulkan ]]; then
    fetch MoltenVK-macos.tar f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-macos.tar
    /usr/bin/tar -xf downloads/MoltenVK-macos.tar -C deps
    molten="$state/deps/MoltenVK/MoltenVK"
    source_archive google/shaderc c4b0af6c3664cd8b33ffddf452514e02a173b4d6 ffef97c43a85dbaacc8ac3e81ff2f473c60e2cd1fa92b5de58fb8840435c59bb src/shaderc
    source_archive KhronosGroup/glslang 7a47e2531cb334982b2a2dd8513dca0a3de4373d 272d2725b140e09e85b96eecdc59c2e00c1a14cda2301767e1bf3c363a44b931 src/shaderc/third_party/glslang
    source_archive KhronosGroup/SPIRV-Headers b824a462d4256d720bebb40e78b9eb8f78bbb305 c693867f10a7760ef1bcf85419d51783586768cc2c601d03841bc6a8b2554b9c src/shaderc/third_party/spirv-headers
    source_archive KhronosGroup/SPIRV-Tools 262bdab48146c937467f826699a40da0fdfc0f1a 8f830936b057003be77e90d37068ff6066eb87a1bab0033f8f2f5feaa966ce56 src/shaderc/third_party/spirv-tools
    "$cmake" -S src/shaderc/third_party/spirv-headers -B build/spirv-headers "${flags[@]}"
    "$cmake" --install build/spirv-headers --prefix "$state/deps/spirv-headers"
    "$cmake" -S src/shaderc -B build/shaderc "${flags[@]}" \
        -DSHADERC_SKIP_TESTS=ON -DSHADERC_SKIP_EXAMPLES=ON -DSHADERC_ENABLE_WERROR_COMPILE=OFF
    "$cmake" --build build/shaderc --parallel 2 --target glslc_exe
    vk=(-DGGML_VULKAN=ON "-DVulkan_LIBRARY=$molten/dynamic/dylib/macOS/libMoltenVK.dylib"
        "-DVulkan_INCLUDE_DIR=$molten/include" "-DVulkan_GLSLC_EXECUTABLE=$state/build/shaderc/glslc/glslc"
        "-DSPIRV-Headers_DIR=$state/deps/spirv-headers/share/cmake/SPIRV-Headers"
        "-DCMAKE_BUILD_RPATH=$molten/dynamic/dylib/macOS")
    mkdir -p build/vulkan
    /usr/bin/xcrun clang -arch x86_64 -mmacosx-version-min=13.0 -Wall -Wextra \
        -I"$molten/include" "$root/scripts/macos-vulkan-device.c" \
        -L"$molten/dynamic/dylib/macOS" -lMoltenVK -Wl,-rpath,"$molten/dynamic/dylib/macOS" \
        -o build/vulkan/probe
fi
"$cmake" -S src/CrispASR -B "build/$backend" "${flags[@]}" "${vk[@]}" \
    -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_CCACHE=OFF -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON \
    -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
    -DCRISPASR_BUILD_TESTS=OFF -DCRISPASR_BUILD_EXAMPLES=ON -DCRISPASR_BUILD_SERVER=OFF \
    -DCRISPASR_OPUS=OFF -DCRISPASR_FFMPEG=OFF -DCRISPASR_CURL=OFF
"$cmake" --build "build/$backend" --parallel 2 --target crispasr-cli
