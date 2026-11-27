#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$ROOT_DIR/appliance"
BUILD_DIR="$APP_DIR/build"
ROOTFS="$BUILD_DIR/rootfs"
OUT_CPIO="$BUILD_DIR/qwen-appliance.cpio.zst"

SLIM=0
for arg in "$@"; do
    case "$arg" in
        --slim) SLIM=1 ;;
        *) echo "Unknown arg: $arg" >&2; exit 1 ;;
    esac
done

KVER="${KVER:-$(uname -r)}"
QWEN_BIN="$ROOT_DIR/build/qwen-cuda"
BUSYBOX_BIN="$(command -v busybox)"

if [ ! -x "$QWEN_BIN" ]; then
    echo "Building $QWEN_BIN first..."
    make -C "$ROOT_DIR" all
fi

if ! file "$BUSYBOX_BIN" | grep -q "statically linked"; then
    echo "ERROR: $BUSYBOX_BIN is not statically linked" >&2
    exit 1
fi

rm -rf "$ROOTFS"
mkdir -p "$ROOTFS"/{bin,sbin,lib,lib64,usr/lib/x86_64-linux-gnu,lib/modules,lib/firmware/nvidia/595.91.07,etc,proc,sys,dev,tmp,run,models}

# 1. BusyBox + applets + /init + qwen-cuda
cp "$BUSYBOX_BIN" "$ROOTFS/bin/busybox"
chmod 755 "$ROOTFS/bin/busybox"
for app in sh awk cat cp echo grep ip ln ls mkdir mknod mount umount poweroff ps sleep sync udhcpc; do
    ln -sf busybox "$ROOTFS/bin/$app"
done
ln -sf /bin/busybox "$ROOTFS/sbin/init"
cp "$APP_DIR/init" "$ROOTFS/init"
chmod 755 "$ROOTFS/init"

cp "$QWEN_BIN" "$ROOTFS/bin/qwen-cuda"
chmod 755 "$ROOTFS/bin/qwen-cuda"

# 2. Copy shared library deps of qwen-cuda (and libcuda userspace if not --slim)
copy_lib_and_deps() {
    local target="$1"
    local deps
    deps=$(ldd "$target" 2>/dev/null | awk '/=> \// {print $3} /^\t\// {print $1}')
    for lib in $deps; do
        [ -f "$lib" ] || continue
        local dst="$ROOTFS$lib"
        if [ ! -e "$dst" ]; then
            mkdir -p "$(dirname "$dst")"
            cp -L "$lib" "$dst"
            chmod 755 "$dst"
        fi
    done
}

copy_lib_and_deps "$QWEN_BIN"

if [ "$SLIM" -eq 0 ]; then
    for nvlib in \
        /usr/lib/x86_64-linux-gnu/libcuda.so.1 \
        /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1 \
        /usr/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.595.91.07; do
        if [ -f "$nvlib" ]; then
            cp -L "$nvlib" "$ROOTFS/usr/lib/x86_64-linux-gnu/$(basename "$nvlib")"
            copy_lib_and_deps "$nvlib"
        fi
    done
    ln -sf libcuda.so.1 "$ROOTFS/usr/lib/x86_64-linux-gnu/libcuda.so"

    # Kernel modules & GA10x (Ampere RTX 3090) GSP firmware
    NV_MOD_DIR="/lib/modules/$KVER/kernel/nvidia-595srv-open"
    for ko in nvidia.ko nvidia-uvm.ko; do
        if [ -f "$NV_MOD_DIR/$ko" ]; then
            cp "$NV_MOD_DIR/$ko" "$ROOTFS/lib/modules/$ko"
        fi
    done
    GSP_FW="/lib/firmware/nvidia/595.91.07/gsp_ga10x.bin"
    if [ -f "$GSP_FW" ]; then
        cp "$GSP_FW" "$ROOTFS/lib/firmware/nvidia/595.91.07/gsp_ga10x.bin"
    fi
fi

# Minimal /etc
cat > "$ROOTFS/etc/passwd" << 'EOF'
root:x:0:0:root:/root:/bin/sh
EOF
cat > "$ROOTFS/etc/group" << 'EOF'
root:x:0:
EOF
echo "/usr/lib/x86_64-linux-gnu" > "$ROOTFS/etc/ld.so.conf"
ldconfig -r "$ROOTFS" 2>/dev/null || true

# Pack cpio.zst deterministically
(cd "$ROOTFS" && find . -print0 | LC_ALL=C sort -z | cpio --null -o -H newc --quiet | zstd -T0 -9 -f -o "$OUT_CPIO")
ls -lh "$OUT_CPIO"
du -sh "$ROOTFS"
