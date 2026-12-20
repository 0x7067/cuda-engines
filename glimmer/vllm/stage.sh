#!/bin/bash
# Run as the operator on denguinho-server after fetch.py.
set -euo pipefail
cd "$(dirname "$0")"
base=/data/development/llama-serving/glimmer-cuda
image=vllm/vllm-openai@sha256:fe4b7680937b391c393e30c72324cb7cf16e1c2e8955d1989d52c5aee1aaa92f
for model in target-746ae417 assistant-a1902fe6; do
  [[ -d "$base/$model" ]] || sudo -n cp -al "/data/development/model-cache/glimmer/vllm/$model" "$base/"
done
id=$(sha256sum stage.sh edit.py run.sh | sha256sum | cut -c1-16)
release=$base/vllm-$id
if [[ ! -d "$release" ]]; then
  tmp=$(sudo -n mktemp -d "$base/.vllm.XXXXXXXX")
  sudo -n chown "$(id -u):$(id -g)" "$tmp"
  curl -fsSL --retry 3 https://raw.githubusercontent.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere/35a21d21068d78f30a558e729ac46283c4f59247/vllm-patch/0001-wna16-per-group-offset.diff -o "$tmp/offset.diff"
  echo "be332d3d94481c8f107e6083d8b915d28eb7a9cbc012490bc93a0a6aaf7caac7  $tmp/offset.diff" | sha256sum -c -
  sudo -n docker run --rm --network none --log-driver none --user "$(id -u):$(id -g)" -v "$tmp:/stage" -w /usr --entrypoint cp "$image" -a --no-preserve=ownership --parents bin/python3.14 lib/python3.14 include/python3.14 include/x86_64-linux-gnu/python3.14 lib/x86_64-linux-gnu/libpython3.14.so.1.0 local/lib/python3.14/dist-packages local/bin/vllm /stage/
  ln -s python3.14 "$tmp/bin/python3"
  ln -s python3.14 "$tmp/bin/python"
  ln -s x86_64-linux-gnu/libpython3.14.so.1.0 "$tmp/lib/libpython3.14.so.1.0"
  cp "$tmp/include/x86_64-linux-gnu/python3.14/pyconfig.h" "$tmp/include/python3.14/"
  site="$tmp/local/lib/python3.14/dist-packages"
  patch --batch --fuzz=0 -d "$site" -p1 < "$tmp/offset.diff"
  python3 -B edit.py "$site/vllm/model_executor/models/muse_glimmer.py"
  install -m755 run.sh "$tmp/"
  chmod 755 "$tmp"
  sudo -n mv -T "$tmp" "$release"
fi
echo "/opt/glimmer-cuda/vllm-$id/run.sh"
