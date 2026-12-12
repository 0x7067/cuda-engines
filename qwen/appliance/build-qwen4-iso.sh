#!/usr/bin/env bash
set -euo pipefail
app=$(cd "$(dirname "$0")" && pwd)
build="$app/build/qwen4"
kernel=${KERNEL:-/boot/vmlinuz-${KVER:-$(uname -r)}}
[[ -r "$kernel" ]] || { echo "Set KERNEL to a readable vmlinuz matching KVER." >&2; exit 1; }

bash "$app/build-appliance.sh" --qwen4
stage=$(mktemp -d "$build/iso.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/disc/boot/grub"
cat > "$stage/bootstrap.cfg" <<'GRUB'
search --file --set=root /boot/grub/qwen4.cfg
configfile /boot/grub/qwen4.cfg
GRUB
cat > "$stage/disc/boot/grub/qwen4.cfg" <<'GRUB'
serial --unit=0 --speed=115200
terminal_input console serial
terminal_output console serial
set timeout=5
menuentry "Qwen4 chat (display and keyboard)" {
    linux /boot/vmlinuz console=tty0 qwen.mode=chat
    initrd /boot/initrd.zst
}
menuentry "Qwen4 chat (serial)" {
    linux /boot/vmlinuz console=ttyS0,115200 qwen.mode=chat
    initrd /boot/initrd.zst
}
menuentry "Qwen4 smoke test (serial, no GPU needed)" {
    linux /boot/vmlinuz console=ttyS0,115200 quiet qwen.dryrun=1
    initrd /boot/initrd.zst
}
GRUB
grub-mkstandalone -O x86_64-efi --locales='' --fonts='' \
    -o "$stage/BOOTX64.EFI" "boot/grub/grub.cfg=$stage/bootstrap.cfg"
esp="$stage/disc/boot/efi.img"
truncate -s 32M "$esp"
mkfs.vfat "$esp" >/dev/null
mmd -i "$esp" ::/EFI ::/EFI/BOOT
mcopy -i "$esp" "$stage/BOOTX64.EFI" ::/EFI/BOOT/BOOTX64.EFI
cp "$kernel" "$stage/disc/boot/vmlinuz"
ln "$build/qwen4-appliance.cpio.zst" "$stage/disc/boot/initrd.zst"
genisoimage -quiet -R -J -V QWEN4 -eltorito-alt-boot -e boot/efi.img -no-emul-boot \
    -o "$stage/qwen4.iso" "$stage/disc"
mv "$stage/qwen4.iso" "$build/qwen4.iso"
sha256sum "$build/qwen4.iso"
