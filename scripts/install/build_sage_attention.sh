#!/usr/bin/env bash
# Build the pinned SageAttention revision with Map2SLAM's current-stream patch.
set -euo pipefail

revision=d1a57a5
root="${1:-build/SageAttention}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
patch="$script_dir/sage_current_stream.patch"

if [[ ! -e "$root" ]]; then
  mkdir -p "$(dirname "$root")"
  git clone https://github.com/thu-ml/SageAttention.git "$root"
  git -C "$root" checkout --detach "$revision"
fi

if [[ ! -d "$root/.git" ]]; then
  echo "Expected a SageAttention Git checkout at $root" >&2
  exit 1
fi

actual_revision="$(git -C "$root" rev-parse HEAD)"
if [[ "$actual_revision" != "$revision"* ]]; then
  echo "Expected SageAttention revision $revision at $root; found $actual_revision" >&2
  exit 1
fi

if git -C "$root" apply --check "$patch" 2>/dev/null; then
  git -C "$root" apply "$patch"
elif ! git -C "$root" apply --reverse --check "$patch" 2>/dev/null; then
  echo "The current-stream patch does not match the source at $root" >&2
  exit 1
fi

# Upstream detects visible GPU capabilities unless targets are explicitly set.
# Pass TORCH_CUDA_ARCH_LIST through unchanged, including multi-architecture builds.
(
  cd "$root"
  python -m pip install --no-build-isolation --no-deps .
)
