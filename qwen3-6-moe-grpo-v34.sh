#!/bin/bash
# ================== 环境准备 ==================
unset LPAI_INPUT_MODEL_0
unset VLLM_USE_MODELSCOPE
unset LMDEPLOY_USE_MODELSCOPE

# ================== 分布式配置（4机32卡）==================
export NNODES=$1          # 节点数: 4
export NODE_RANK=$2       # 当前节点编号: 0, 1, 2, 3
export NPROC_PER_NODE=$3  # 每节点 GPU 数: 8
export MASTER_ADDR=$4     # 主节点地址（hostname 或 IP）
export MASTER_PORT=$5     # 通信端口，例如: 29500

echo "=============================="
echo "NNODES=${NNODES}"
echo "NODE_RANK=${NODE_RANK}"
echo "NPROC_PER_NODE=${NPROC_PER_NODE}"
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "MASTER_PORT=${MASTER_PORT}"
echo "=============================="

# 自动计算总进程数
export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))

# ── 将 MASTER_ADDR（可能是 hostname）解析为真实 IP ──
MASTER_IP=""
while [[ "$MASTER_IP" == "" ]]; do
  MASTER_IP=$(ping "${MASTER_ADDR}" -c 3 2>/dev/null | sed '1{s/[^(]*(//;s/).*//;q}')
  sleep 1
done
export MASTER_IP=$MASTER_IP
export MASTER_ADDR=$MASTER_IP
echo "MASTER_IP (resolved) = ${MASTER_IP}"

# ================== 通信与内存优化 ==================
#export MEGATRON_LM_PATH=/lpai/volumes/ss-sai-bd-ga/baoyuyang/CUA_train/GRPO-qwen3vl-30b-a3b-RLHF-megatron/Megatron-LM
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=INFO

# ================== 自主配置 ==================
#SFT_MODEL_DIR=/mnt/volumes/ss-sai-bd-ga/guobao/model/sft-qwen3.6-35b-a3b-26-07-06-bzyt-648
SFT_MODEL_DIR=/mnt/volumes/ss-sai-bd-ga/guobao/model/grpo-qwen3.6-35b-a3b-26-08-11-qe20-504
#DATASET_PATH=/mnt/volumes/ss-sai-bd-ga/guobao/cua/data/cua/play/raw/grpo/applemusic/data/applemusic_grpo.jsonl
DATASET_PATH=/mnt/volumes/ss-sai-bd-ga/guobao/cua/data/cua/play/raw/grpo/lpai_grpo_v3_v1_train.jsonl
VAL_DATASET_PATH=/mnt/volumes/ss-sai-bd-ga/guobao/cua/data/cua/play/raw/grpo/lpai_grpo_v3_v1_val.jsonl
OUTPUT_PATH=/lpai/output/models/GRPO-lr1-all-data-reward-v6/grpo_qwen3.6-35b-a3b-26-08-11-qe20-grop-504

# ================== 启动训练 ==================
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
megatron rlhf \
    --rlhf_type grpo \
    --tuner_type full \
    --load_from_cache_file true \
    --save_safetensors true \
    --finetune \
    \
    --model $SFT_MODEL_DIR \
    --dataset $DATASET_PATH \
    --val_dataset $VAL_DATASET_PATH \
    --output_dir $OUTPUT_PATH \
    \
    --external_plugins /mnt/volumes/ss-sai-bd-ga/guobao/cua/code/rl/reward/swift_v6.py \
    --reward_funcs enhanced_cua_reward \
    \
    --enable_thinking false \
    \
    --context_parallel_size 1 \
    --tensor_model_parallel_size 8 \
    --expert_model_parallel_size 8 \
    --pipeline_model_parallel_size 2 \
    --moe_permute_fusion true \
    \
    --num_train_epochs 3 \
    --global_batch_size 32 \
    --micro_batch_size 1 \
    --steps_per_generation 2 \
    --num_generations 8 \
    \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --vllm_tensor_parallel_size 8 \
    --vllm_max_model_len 9192 \
    --max_length 8192 \
    --max_completion_length 8192 \
    --temperature 1.0 \
    --log_completions true \
    --log_rollout_offpolicy_metrics true \
    \
    --lr 2e-6 \
    --bf16 true \
    \
    --beta 0.04 \
    --epsilon 0.2 \
    --epsilon_high 0.28 \
    \
    --dynamic_sample true \
    --overlong_filter true \
    --max_resample_times 3 \
    --soft_cache_length 4096 \
    \
    --loss_type dapo \
    \
    --offload_model true \
    --offload_bridge false \
    --offload_optimizer true \
    \
    --sleep_level 1 \
    --logging_steps 1 \
    --eval_steps 10 \
    \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    \
    --no_save_optim \
    --no_save_rng \
    \
    --save_steps 70 \
    --attention_backend flash \
    \
    --moe_expert_capacity_factor 2 \
    --padding_free false \
    --sequence_parallel true \
    --log_completions true \
    \
    --report_to tensorboard tensorboard \
    --tensorboard_dir /lpai/output/tensorboard/ 