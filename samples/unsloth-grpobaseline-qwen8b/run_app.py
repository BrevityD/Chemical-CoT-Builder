from reward_func import reward_func

from unsloth import FastLanguageModel
import os

from trl import GRPOConfig, GRPOTrainer

os.environ["UNSLOTH_DISABLE_STATISTICS"] = "0"

max_seq_length = 2048
max_prompt_length = 1000

prompt = """Answer the following multiple choice question. The entire content of your response should be of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of A,B,C,D.
"""

lora_rank = 4  # Larger rank = smarter, but slowermax_prompt_length
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "/public/home/dzj/models/Qwen3-8B",
    max_seq_length = max_seq_length,
    # load_in_4bit = True, # False for LoRA 16bit
    # offload_embedding = True, # Reduces VRAM by 1GB
    fast_inference=True,
    gpu_memory_utilization=0.6
)

model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = 32, # *2 speeds up training
    use_gradient_checkpointing = "unsloth", # Reduces memory usage
    random_state = 3407,
)

training_args = GRPOConfig(
    learning_rate=5e-6,
    adam_beta1=0.9,
    adam_beta2=0.99,
    weight_decay=0.1,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    logging_steps=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,  # Increase to 4 for smoother training
    num_generations=6,  # Decrease if out of memory
    max_prompt_length=max_prompt_length,
    max_completion_length=max_seq_length - max_prompt_length,
    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps=250,
    save_steps=250,
    max_grad_norm=0.1,
    report_to="none",  # Can use Weights & Biases
    output_dir="outputs",
)

from datasets import load_dataset

def get_questions(split="train"):
    data = load_dataset("json", data_files = "scibench_sol_alter.jsonl", split="train")
    data = data.map(
        lambda x: {
            "prompt": prompt + x["problem_text"],
            "answer": x["ground_truth"],
        }
    )
    return data

dataset = get_questions()


trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[
        reward_func,
    ],
    args=training_args,
    train_dataset=dataset,
)

trainer.train()


