#!/bin/bash
# Wait for the Qwen2.5-VL download to finish, verify the snapshot, then run the
# VLM-filtered Stage-1 dataset build (see dataset_build/README.md).
set -e
export HF_HOME=/data_sde/lxf/cache/huggingface
export HF_HUB_CACHE=/data_sde/lxf/cache/huggingface/hub
export TRANSFORMERS_CACHE=/data_sde/lxf/cache/transformers
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1

PROJ=/data_sde/lxf/IPBench-v2
cd "$PROJ"

while pgrep -f "huggingface-cli download Qwen" > /dev/null; do
  echo "[wait] qwen download still running $(date)"
  sleep 30
done
echo "[ok] qwen download finished $(date)"

INC=$(find "$HF_HUB_CACHE/models--Qwen--Qwen2.5-VL-7B-Instruct" -name "*.incomplete" 2>/dev/null | wc -l)
if [ "$INC" -ne 0 ]; then
  echo "[FAIL] snapshot has $INC incomplete blobs; aborting build"
  exit 1
fi
echo "[ok] snapshot complete, starting filtered build $(date)"

source /data_sde/lxf/miniconda3/etc/profile.d/conda.sh
conda activate ImageProtectionBench
python dataset_build/build_dataset.py \
  --sources_root "$PROJ/sources" \
  --out "$PROJ/VID-Shield" \
  --device cuda
echo "[done] filtered build finished $(date)"
