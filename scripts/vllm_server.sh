#!/bin/bash

MODEL_NAME="Qwen3-"
MODEL_PATH="/public/models/Qwen3-32B"

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

vllm serve "${MODEL_PATH}" \
    --served-model-name "${MODEL_NAME}" \
    --task "generate" \
    --dtype "auto" \
    --trust-remote-code \
    --max-model-len 32768 \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.8 \
    --data-parallel-size 2 \
    --host 192.168.0.3 \
    --port 23333 \
    --reasoning-parser deepseek_r1
#export CUDA_VISIBLE_DEVICES="4,5,6,7"