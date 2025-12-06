# GRPO with veRL

## TL;DR

可以只看几个 `Run Scripts`

## Set Up

### Run Scripts

```shell
$ cd Chemical-CoT-Builder
$ uv sync --extra verl
```

## Dataset Preparation

### Run Scripts

```shell
$ cd samples/verl-webinstruct-grpo-qwen8b
$ uv run download_model.py 
$ uv run preprocess_data.py
$ cd data/filtered_chem
$ uv run process.py
```

运行结束后文件目录应当如下：不知道为什么服务器上没有 `tree` 命令，此处留空，诶嘿。

### Details

使用的原始数据是 `TIGER-Lab/WebInstruct-verified`，选择了这个数据集的一部分，具体而言，筛选条件如下：

1. `category` == `Chemistry`
2. `answer_type` == `Float` / `Integer`
3. `gold_answer` 只含有一个数值

在此基础上，`./data/filtered_chem/process.py` 将其转为 `parquet` 文件（以便后续读取）。在转化的过程中，将问题写为chat message的形式：

```json
[
    {
        "content": "Please reason step by step, and put your final answer within \\boxed{}.",
        "role": "system"
    },
    {
        "content": "question",
        "role": "user"
    }
]
```

## GRPO train

### Run Scripts

hardware: 1 node with 8*H100 gpus.

```shell
$ cd Chemical-CoT-Builder/samples/verl-webinstruct-grpo-qwen8b
$ . run_verl.sh
```

### Details

一些值得记录的细节：

1. 当batch_size=1024时，训练速度大约是1 step per hour，也即1 epoch per day
2. `actor_rollout_ref.model.enable_gradient_checkpointing` 对显存的影响大于 `actor_rollout_ref.actor.fsdp_config.param_offload` 加 `actor_rollout_ref.actor.fsdp_config.optimizer_offload`。换句话说，后两者都True也救不了前者为False，显存会炸的。
