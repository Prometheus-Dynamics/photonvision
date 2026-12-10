#!/usr/bin/env bash
# Step (a) of route N on the PC: stock PhotonVision's AprilTag pipeline, unmodified, on the 2024
# field images, three ways, then compared (tools/replay_compare.py):
#   1. stock natives (OpenCV and apriltag)          -> stock.jsonl, frames/, index.json
#   2. today's fork, photon-styx's own detector     -> fork.txt / fork.jsonl
#   3. the native adapter in place of both          -> adapter.jsonl, fork-photon.jsonl
# Run from the PhotonVision tree through the coordinator's run.sh:
#   run.sh photonvision photon-styx/tools/replay.sh <out dir>
set -euo pipefail
out=${1:?usage: replay.sh <out dir>}
here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
root=$(dirname "$here")
mkdir -p "$out"
out=$(cd "$out" && pwd)
export GRADLE_USER_HOME=${GRADLE_USER_HOME:-/mnt/nvme-wd/agy/target/photonvision/gradle-home}
# WPILib's linuxx86-64 toolchain asks for g++-14 by name (shim on this host).
[ -d /mnt/nvme-wd/agy/target/photonvision/toolshim ] && export PATH=/mnt/nvme-wd/agy/target/photonvision/toolshim:$PATH
home=${NATIVE_CACHE_HOME:-/mnt/nvme-wd/t/photonvision/home}
G="./gradlew --no-daemon --max-workers=6"
test="--tests org.photonvision.vision.pipeline.NativeAdapterReplayTest"
rm -f "$out"/*.jsonl "$out"/fork.txt
cd "$root"
echo "== 1. stock natives"
$G photon-targeting:build -x check :photon-core:test $test -PreplayOut="$out" -PnativeCacheHome="$home"
echo "== 2. today's fork (photon-styx detector)"
(cd "$here" && REPLAY_DIR="$out" cargo test --release --lib replay_fork_reference -- --ignored --nocapture)
echo "== 3. native adapter"
$G photon-targeting:build -x check :photon-core:test $test -PreplayOut="$out" -PnativeCacheHome="$home" -PnativeAdapter
echo "== compare"
python3 "$here/tools/replay_compare.py" "$out"
