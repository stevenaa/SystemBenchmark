#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

SYSTEM_INSTALL=0
UNINSTALL=0
INSTALL_DEPS=0

usage() {
    cat << 'EOF'
Usage: ./scripts/install.sh [options]

Options:
  --user         Install to ~/.local (default, no root required)
  --system       Install system-wide to /usr/local (uses sudo)
  --deps         Install build dependencies via dnf or apt-get
  --uninstall    Remove installed binary, desktop entry, and icon
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --user)
            SYSTEM_INSTALL=0
            shift
            ;;
        --system)
            SYSTEM_INSTALL=1
            shift
            ;;
        --deps)
            INSTALL_DEPS=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ "$SYSTEM_INSTALL" -eq 1 ]]; then
    PREFIX="/usr/local"
    DATA_DIR="/usr/local/share"
    SUDO="sudo"
else
    PREFIX="$HOME/.local"
    DATA_DIR="$HOME/.local/share"
    SUDO=""
fi

BIN_PATH="$PREFIX/bin/sysbench"
ICON_PATH="$DATA_DIR/icons/hicolor/256x256/apps/sysbench.png"
DESKTOP_PATH="$DATA_DIR/applications/sysbench.desktop"

if [[ "$UNINSTALL" -eq 1 ]]; then
    echo "Uninstalling sysbench from $PREFIX..."
    $SUDO rm -f "$BIN_PATH" "$ICON_PATH" "$DESKTOP_PATH"
    $SUDO update-desktop-database "$DATA_DIR/applications" 2>/dev/null || true
    $SUDO gtk-update-icon-cache -f -t "$DATA_DIR/icons/hicolor" 2>/dev/null || true
    echo "Uninstalled."
    exit 0
fi

if [[ "$INSTALL_DEPS" -eq 1 ]]; then
    if command -v dnf >/dev/null 2>&1; then
        echo "Installing build dependencies via dnf..."
        sudo dnf install -y cmake gcc-c++ git glfw-devel libglvnd-devel libpng-devel \
            wayland-devel wayland-protocols-devel libX11-devel libXrandr-devel glslc
    elif command -v apt-get >/dev/null 2>&1; then
        echo "Installing build dependencies via apt-get..."
        sudo apt-get update
        sudo apt-get install -y cmake g++ git libglfw3-dev libgl-dev libpng-dev \
            libwayland-dev wayland-protocols libx11-dev libxrandr-dev glslc
    else
        echo "Unsupported package manager. Please install dependencies manually (see README.md)." >&2
        exit 1
    fi
fi

if [[ ! -d "$REPO_ROOT/third_party/imgui" ]]; then
    echo "Dear ImGui not found in third_party/imgui; cloning v1.91.8..."
    git clone --depth 1 --branch v1.91.8 https://github.com/ocornut/imgui.git "$REPO_ROOT/third_party/imgui"
fi

echo "Configuring and building sysbench (Release)..."
cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build/obj/release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$REPO_ROOT/build/obj/release" -j"$(nproc)"

echo "Installing to $PREFIX..."
$SUDO install -Dm755 "$REPO_ROOT/build/bin/sysbench" "$BIN_PATH"
$SUDO install -Dm644 "$REPO_ROOT/assets/sysbench_icon.png" "$ICON_PATH"

TMP_DESKTOP="$(mktemp)"
sed "s|^Exec=.*|Exec=$BIN_PATH|" "$REPO_ROOT/assets/sysbench.desktop" > "$TMP_DESKTOP"
$SUDO install -Dm644 "$TMP_DESKTOP" "$DESKTOP_PATH"
rm -f "$TMP_DESKTOP"

$SUDO update-desktop-database "$DATA_DIR/applications" 2>/dev/null || true
$SUDO gtk-update-icon-cache -f -t "$DATA_DIR/icons/hicolor" 2>/dev/null || true

echo ""
echo "Installed successfully:"
echo "  Binary  : $BIN_PATH"
echo "  Icon    : $ICON_PATH"
echo "  Desktop : $DESKTOP_PATH"

if [[ ":$PATH:" != *":$PREFIX/bin:"* ]]; then
    echo ""
    echo "Note: $PREFIX/bin is not in your PATH. Add it or run: $BIN_PATH"
fi
