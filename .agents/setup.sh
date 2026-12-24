#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# Ensure a C++20 compiler is available on Linux sandboxes.
if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    if [ "$(id -u)" -eq 0 ]; then
      apt-get update && apt-get install -y --no-install-recommends build-essential
    elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
      sudo apt-get update && sudo apt-get install -y --no-install-recommends build-essential
    else
      echo "No C++ compiler found and non-interactive apt-get is unavailable." >&2
      exit 1
    fi
  fi
fi

# Ensure uv is installed and on PATH (including non-login shells).
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
if [ -x "$HOME/.local/bin/uv" ] && [ ! -e /usr/local/bin/uv ]; then
  if [ -w /usr/local/bin ]; then
    ln -sf "$HOME/.local/bin/uv" /usr/local/bin/uv
  elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    sudo ln -sf "$HOME/.local/bin/uv" /usr/local/bin/uv
  fi
fi

# Sync build (default), modal, and viewer Python toolchains from uv.lock.
uv sync --locked --group modal --group viewer

# Detect the Linux compiler profile and install fast CPU test deps (Eigen + Catch2).
# Use --no-sync so uv run does not strip the modal and viewer groups from .venv.
uv run --no-sync conan profile detect --force
uv run --no-sync conan install . \
  -pr:h=conan/profiles/release \
  -pr:b=default \
  -o '&:with_coal=False' \
  -o '&:with_tests=True' \
  --build=missing

# Configure the conan-release CMake build directory so builds and ctest work immediately.
uv run --no-sync cmake --preset conan-release
