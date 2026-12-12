# Minimal Bootable Appliance (`qwen-appliance`)

Packages a minimal BusyBox Linux initramfs containing `/bin/qwen-cuda`, minimal C/C++ runtime libraries, and (by default) the host NVIDIA Ampere kernel modules (`nvidia.ko`, `nvidia-uvm.ko`), GA10x GSP firmware (`gsp_ga10x.bin`), and CUDA driver userspace (`libcuda.so.1`, `libnvidia-ptxjitcompiler.so.1`, `libnvidia-gpucomp.so.595.91.07`).

## Upstream llm.asm bare-metal image

For the upstream split-pane desktop, use the [verified ISO on denguinho-server](/data/development/model-cache/llm-asm-qwen4/llm-asm-qwen4-3090-6d37993.iso). Boot it as a UEFI optical drive with Q35, OVMF, standard VGA, 48 GiB RAM and exclusive RTX 3090 passthrough. OVMF boot and both embedded model hashes were checked. Interactive GPU inference still needs a hardware run.

For a rebuild, use upstream commit `6d3799356f1eea22c7e28828761a3c5d2a20ea40`, target `nvidia-ga10x`, and NASM 2.16.01 for the final EFI assembly. NASM 3.01 rejects the loader's interrupt-vector instructions. The Qwen4 loader skips the legacy MODEL.DAT entry and reads GSP.DAT from the EFI partition. The verified build used the published manifest sizes and CRCs, NVIDIA 610.43.02 firmware and boot blobs, and upstream's `qwen35/pack_iso.sh` with the two cached UD-IQ4_XS GGUF shards in numerical order. [Upstream build and manifest](https://github.com/alesha-pro/llm.asm/tree/6d3799356f1eea22c7e28828761a3c5d2a20ea40/00-engine/baremetal)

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

## Qwen4 UEFI chat ISO

From the repository root, run `bash qwen/appliance/build-qwen4-iso.sh` on the RTX 3090 build host. It produces `qwen/appliance/build/qwen4/qwen4.iso` and prints its SHA-256. The builder uses the host 595.91.07 driver assets, static BusyBox, jq, cpio, zstd, GRUB x86_64 EFI modules, dosfstools, mtools and genisoimage. Set `KERNEL` to a readable kernel image and `KVER` to its installed module release if the default kernel cannot be read.

Attach the ISO as a UEFI optical drive with Secure Boot disabled. The default entry opens Qwen4 chat on the display and keyboard. A second entry uses the serial console. Both start the local engine once, with INT8 KV, 8192 context and MTP disabled. The guest needs exclusive access to the RTX 3090 and sufficient RAM for the host-resident PLE table. Attach a **read-only ext4 model volume** with these files at its root:

- `qwen4-35b-a3b-w4.qbin`
- `tokenizer.json`

Both files are staged under `/data/development/llama-serving/qwen4-cuda/` on denguinho-server. For a different layout, press **e** on the GRUB entry and append `qwen.model_dev=/dev/vda qwen.qbin=/models/path/to/model.qbin` to the Linux line. The tokenizer defaults to the same directory. Use `qwen.tokenizer=/models/path/to/tokenizer.json` to override it. The guest mounts a filesystem directly and does not activate an LVM volume group.

For a CPU-only boot check, attach the same ISO to an x86-64 QEMU VM with OVMF, 2 GiB RAM and a serial console. Select **Qwen4 smoke test**. The guest runs the packaged engine's help command and jq, prints `QWEN_APPLIANCE_DRYRUN_RC=0`, then powers off. This check needs neither weights nor GPU passthrough.
