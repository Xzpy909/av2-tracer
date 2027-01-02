#!/usr/bin/env bash
# Builds all programs and packs them into dist/. It works on Linux, macOS and Windows (Git Bash).
#
# Usage: .github/build-release.sh NAME
#
# NAME is that of the system, such as Windows_x86-64.
set -euo pipefail

name=$1
programs="av2enc ppm2avif av2dec avif2ppm"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
end=
flags=
if [ "${OS:-}" = Windows_NT ]; then
    end=.exe
    # Without this, the programs need the C runtime of Visual Studio, which not every computer has.
    flags="-C target-feature=+crt-static"
fi

target=target/release-$name
RUSTFLAGS=$flags CARGO_PROFILE_RELEASE_STRIP=symbols \
    cargo build --release --locked --examples --target-dir "$target"

folder=av2-tracer-${version}_$name
rm -rf "dist/$folder"
mkdir -p "dist/$folder"
for program in $programs; do
    cp "$target/release/examples/$program$end" "dist/$folder/"
done
cp LICENSE-APACHE LICENSE-MIT NOTICE CHANGELOG.md "dist/$folder/"
# The programs contain parts of the standard library of Rust, which has licenses of its own.
cp "$(rustc --print sysroot)/share/doc/rust/COPYRIGHT-library.html" "dist/$folder/LICENSES-rust.html"

work=$target/check
mkdir -p "$work"
run="dist/$folder"
for program in $programs; do
    "$run/$program$end" --version | grep -F "$program $version \""
done
"$run/avif2ppm$end" tests/data/photo.avif "$work/photo.ppm"
"$run/ppm2avif$end" "$work/photo.ppm" "$work/photo.avif"
"$run/avif2ppm$end" "$work/photo.avif" "$work/again.ppm"
"$run/av2dec$end" tests/data/inter.ivf "$work/video.yuv"
# The same video as frames for the encoder: 7 of them, with 98x66 samples and half of that for the
# colors.
size=$((98 * 66 * 3 / 2))
printf 'YUV4MPEG2 W98 H66 F24:1 C420\n' > "$work/video.y4m"
for frame in 0 1 2 3 4 5 6; do
    printf 'FRAME\n'
    dd if="$work/video.yuv" bs=$size skip=$frame count=1 2> /dev/null
done >> "$work/video.y4m"
"$run/av2enc$end" "$work/video.y4m" "$work/video.ivf"
"$run/av2dec$end" "$work/video.ivf" "$work/again.yuv"
test -s "$work/again.ppm" && test -s "$work/again.yuv"
# All systems have to make the same files.
cksum < "$work/photo.avif"
cksum < "$work/video.ivf"

python=$(command -v python3 || command -v python)
"$python" -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "xztar", "dist", sys.argv[2])' \
    "dist/$folder" "$folder"
ls -l "dist/$folder.tar.xz"
