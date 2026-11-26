# Minimal Bootable Appliance (`qwen-appliance`)

Packages a minimal BusyBox Linux initramfs containing `/bin/qwen-cuda`, minimal C/C++ runtime libraries, and (by default) the host NVIDIA Ampere kernel modules (`nvidia.ko`, `nvidia-uvm.ko`), GA10x GSP firmware (`gsp_ga10x.bin`), and CUDA driver userspace (`libcuda.so.1`, `libnvidia-ptxjitcompiler.so.1`, `libnvidia-gpucomp.so.595.91.07`).

## Build

Full GPU-ready appliance:
```bash
bash appliance/build-appliance.sh
```

Tiny CPU-only dry-run image (no NVIDIA blobs):
```bash
bash appliance/build-appliance.sh --slim
```

Output: `appliance/build/qwen-appliance.cpio.zst`

## 1. QEMU KVM Dry-Run Boot Test (No GPU Passthrough Needed)

```bash
sudo qemu-system-x86_64 \
  -enable-kvm -cpu host -m 2G -smp 4 \
  -kernel "/boot/vmlinuz-$(uname -r)" \
  -initrd appliance/build/qwen-appliance.cpio.zst \
  -nographic -no-reboot \
  -append "console=ttyS0 quiet qwen.dryrun=1"
```

## 2. QEMU KVM with RTX 3090 VFIO GPU Passthrough + Model Block Device

Bind the RTX 3090 (`0000:01:00.0` + audio `0000:01:00.1`) to `vfio-pci` and attach the NVMe/raw disk or partition holding `qwen3.8-pi.qbin`:

```bash
sudo qemu-system-x86_64 \
  -enable-kvm -cpu host -m 8G -smp 8 \
  -kernel "/boot/vmlinuz-$(uname -r)" \
  -initrd appliance/build/qwen-appliance.cpio.zst \
  -device vfio-pci,host=01:00.0,multifunction=on \
  -device vfio-pci,host=01:00.1 \
  -drive file=/dev/vg0/development,format=raw,if=virtio,readonly=on \
  -netdev user,id=net0,hostfwd=tcp::8000-:8000 \
  -device virtio-net-pci,netdev=net0 \
  -nographic \
  -append "console=ttyS0 qwen.model_dev=/dev/vda qwen.qbin=/models/projects/qwen-cuda-engine/qwen3.8-pi.qbin qwen.port=8000 qwen.ctx=32768 qwen.mtp=4"
```

Pass `qwen.mode=chat` in `-append` to boot directly into an interactive serial/VGA chat REPL instead of the HTTP server.

## 3. Bare-Metal Boot (GRUB2 Entry)

Copy `vmlinuz-$(uname -r)` and `qwen-appliance.cpio.zst` to `/boot` (or a USB EFI partition) and boot directly into the appliance:

```grub
menuentry "Qwen3.8-Pi Bare Appliance (RTX 3090)" {
    linux /boot/vmlinuz-7.0.0-44-generic console=tty0 console=ttyS0,115200 qwen.model_dev=/dev/mapper/vg0-development qwen.qbin=/models/projects/qwen-cuda-engine/qwen3.8-pi.qbin qwen.port=8000
    initrd /boot/qwen-appliance.cpio.zst
}
```
