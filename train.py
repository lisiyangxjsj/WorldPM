"""
train_reward_model_lora.py

说明:
- 使用 LoRA/PEFT (peft 库) 只训练低秩权重 + 一个 reward head。
- 支持可选的 8-bit/4-bit 加载（需要 bitsandbytes）。
- 输入数据格式: train_formatted.jsonl（每行 JSON 包含 messages_chosen 与 messages_rejected）
- 针对显存受限 (4GB) 的设定：冻结主模型参数，仅训练 LoRA 权重与 reward_head。
"""

import os
import json
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModelForCausalLM
from accelerate import Accelerator

# PEFT / LoRA
try:
    from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
    PEFT_AVAILABLE = True
except Exception:
    PEFT_AVAILABLE = False

# modelscope 可选支持（保持兼容）
try:
    from modelscope.msdatasets import MsDataset
    MODELSCOPE_AVAILABLE = True
except Exception:
    MODELSCOPE_AVAILABLE = False

# --------------------------
# 环境与缓存设置（如需）
# --------------------------
os.environ['HF_DATASETS_CACHE'] = 'D:/huggingface_cache/datasets'
os.environ['TRANSFORMERS_CACHE'] = 'D:/huggingface_cache/transformers'
os.environ['HF_HOME'] = 'D:/huggingface_cache'
os.makedirs('D:/huggingface_cache/datasets', exist_ok=True)
os.makedirs('D:/huggingface_cache/transformers', exist_ok=True)


# --------------------------
# Jsonl -> PyTorch Dataset（和之前一致）
# --------------------------
class JsonlPreferenceDataset(Dataset):
    def __init__(self, jsonl_path):
        assert os.path.exists(jsonl_path), f"{jsonl_path} 不存在"
        self.data = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                try:
                    chosen = obj["messages_chosen"]
                    rejected = obj["messages_rejected"]
                    system_prompt = chosen[0]["content"]
                    user_prompt = chosen[1]["content"]
                    chosen_resp = chosen[2]["content"]
                    rejected_resp = rejected[2]["content"]
                except Exception:
                    continue

                prompt = (
                    f"<|im_start|>system\n{system_prompt}<|im_end|>"
                    f"<|im_start|>user\n{user_prompt}<|im_end|>"
                    f"<|im_start|>assistant\n"
                )
                chosen_input = prompt + chosen_resp + "<|im_end|>"
                rejected_input = prompt + rejected_resp + "<|im_end|>"

                self.data.append({
                    "chosen_input": chosen_input,
                    "rejected_input": rejected_input
                })

        if len(self.data) == 0:
            raise RuntimeError("加载 jsonl 后没有数据，请检查文件格式（messages_chosen/messages_rejected）")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            "chosen_inputs": self.data[idx]["chosen_input"],
            "rejected_inputs": self.data[idx]["rejected_input"]
        }


# --------------------------
# RewardModel: 包装 base_model + reward_head
# 注意: base_model 可能是带有 PEFT 的模型
# --------------------------
class RewardModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        hidden_size = getattr(base_model.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("无法从 base_model.config 获取 hidden_size")
        self.reward_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )
        last_hidden = outputs.hidden_states[-1]  # (batch, seq_len, hidden)
        batch_size = last_hidden.size(0)
        last_token_indices = attention_mask.sum(dim=1) - 1
        last_token_indices = last_token_indices.clamp(min=0)
        last_token_hidden = last_hidden[torch.arange(batch_size), last_token_indices]
        reward = self.reward_head(last_token_hidden)
        return reward.view(-1)


# --------------------------
# bt_loss 与辅助函数
# --------------------------
def bt_loss(chosen_rewards, rejected_rewards, eps=1e-8):
    diff = chosen_rewards - rejected_rewards
    diff = torch.clamp(diff, min=-8.0, max=8.0)
    sigmoid_diff = torch.sigmoid(diff)
    sigmoid_diff = torch.clamp(sigmoid_diff, min=eps, max=1 - eps)
    loss = -torch.log(sigmoid_diff).mean()
    if torch.isnan(loss):
        return torch.tensor(1e-6, device=loss.device, requires_grad=True)
    return loss


# --------------------------
# 初始化模型：支持 LoRA/PEFT + 可选 8-bit/4-bit（若安装 bitsandbytes）
# --------------------------
tokenizer = None

def init_model_and_components(
    dataset,
    model_name="Qwen/Qwen1.5-0.5B",
    use_bnb=False,        # 是否使用 bitsandbytes 进行 8/4-bit 加载
    bnb_4bit=False,      # 使用 4-bit 而非 8-bit（需 bitsandbytes 支持）
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05
):
    global tokenizer
    if not PEFT_AVAILABLE:
        raise RuntimeError("peft 库不可用，请先安装 peft：pip install peft")

    use_fp16 = torch.cuda.is_available()
    mixed_precision = "fp16" if use_fp16 else "no"
    accelerator = Accelerator(mixed_precision=mixed_precision, gradient_accumulation_steps=4)
    device = accelerator.device
    print(f"Accelerator device: {device}, mixed_precision={mixed_precision}")

    # tokenizer
    print("加载 tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right",
        cache_dir=os.environ.get('TRANSFORMERS_CACHE')
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # base model 加载参数
    model_kwargs = {
        "trust_remote_code": True,
        "use_cache": False,
        "low_cpu_mem_usage": True
    }

    # 如果选择使用 bitsandbytes（8-bit/4-bit），设置 load_in_8bit 或 load_in_4bit
    if use_bnb:
        # 需要 bitsandbytes 安装
        if bnb_4bit:
            model_kwargs["load_in_4bit"] = True
            model_kwargs["bnb_4bit_compute_dtype"] = torch.float16 if use_fp16 else torch.float32
            model_kwargs["bnb_4bit_use_double_quant"] = True
        else:
            model_kwargs["load_in_8bit"] = True
    else:
        # 若不使用 bitsandbytes，尽量用 low_cpu_mem_usage 来降低 RAM 峰值
        model_kwargs["low_cpu_mem_usage"] = True

    print(f"加载基础模型（可能较大）: {model_name} ... 这一步可能很慢")
    base_model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # prepare model for kbit training（若使用 8/4bit 并配合 PEFT 需要）
    try:
        base_model = prepare_model_for_kbit_training(base_model)
    except Exception:
        # 如果 prepare_model_for_kbit_training 不适用也不强制
        pass

    # 配置 LoRA
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2", "dense", "layernorm"],  # 尝试覆盖常见组件
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        lora_dropout=lora_dropout
    )

    print("将 LoRA 应用到 base_model（PEFT）...")
    peft_model = get_peft_model(base_model, lora_config)

    # 冻结主模型参数（只训练 LoRA 参数与 reward_head）
    for name, p in peft_model.named_parameters():
        # 保留 LoRA 参数 (包含 'lora' 在参数名内) 可训练
        if "lora_" in name or "alpha" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False

    # 包装 RewardModel
    reward_model = RewardModel(peft_model)
    reward_model.train()

    # 只把可训练参数传给 optimizer
    trainable = [p for p in reward_model.parameters() if p.requires_grad]
    print(f"可训练参数数量: {sum(p.numel() for p in trainable)}")

    optimizer = optim.AdamW(trainable, lr=1e-4)

    # DataLoader
    train_loader = DataLoader(dataset, batch_size=1, shuffle=True, pin_memory=torch.cuda.is_available())

    # accelerator.prepare
    reward_model, optimizer, train_loader = accelerator.prepare(reward_model, optimizer, train_loader)

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**2
            reserved = torch.cuda.memory_reserved(i) / 1024**2
            print(f"GPU {i}: 已分配 {allocated:.1f}MB / 预留 {reserved:.1f}MB")

    return accelerator, reward_model, optimizer, train_loader


# --------------------------
# 训练循环
# --------------------------
def train_model(reward_model, train_loader, optimizer, accelerator, num_epochs, log_dir, model_dir):
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    metrics = {"epoch_losses": [], "batch_losses": []}
    print("\n开始训练 ...")
    for epoch in range(num_epochs):
        total_loss = 0.0
        step = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", disable=not accelerator.is_main_process)
        for batch_idx, batch in enumerate(progress_bar):
            try:
                chosen_list = batch["chosen_inputs"]
                rejected_list = batch["rejected_inputs"]

                chosen_encoding = tokenizer(
                    chosen_list,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                )
                rejected_encoding = tokenizer(
                    rejected_list,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                )

                device = accelerator.device
                chosen_input_ids = chosen_encoding.input_ids.to(device)
                chosen_attention_mask = chosen_encoding.attention_mask.to(device)
                rejected_input_ids = rejected_encoding.input_ids.to(device)
                rejected_attention_mask = rejected_encoding.attention_mask.to(device)

                chosen_rewards = reward_model(chosen_input_ids, chosen_attention_mask)
                rejected_rewards = reward_model(rejected_input_ids, rejected_attention_mask)

                loss = bt_loss(chosen_rewards, rejected_rewards)

                accelerator.backward(loss)
                accelerator.clip_grad_norm_(reward_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                batch_loss = loss.item()
                total_loss += batch_loss
                step += 1

                if accelerator.is_main_process:
                    metrics["batch_losses"].append({"epoch": epoch+1, "batch_idx": batch_idx, "loss": batch_loss})
                    progress_bar.set_postfix({"batch_loss": f"{batch_loss:.4f}", "avg_loss": f"{(total_loss/step):.4f}"})

            except Exception as e:
                print(f"\n处理批次 {batch_idx} 时出错: {e}")
                continue

        if accelerator.is_main_process:
            avg_loss = total_loss / max(step, 1)
            metrics["epoch_losses"].append({"epoch": epoch+1, "avg_loss": avg_loss})
            print(f"\nEpoch {epoch+1} 完成, avg_loss={avg_loss:.4f}")
            with open(os.path.join(log_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)

            # 保存 LoRA 权重 (peft 提供 save / load)
            unwrapped = accelerator.unwrap_model(reward_model)
            # 保存 reward_head state_dict
            torch.save(unwrapped.reward_head.state_dict(), os.path.join(model_dir, f"reward_head_epoch_{epoch+1}.pth"))
            # 保存 peft (LoRA) 权重
            try:
                # peft 模型保存在 base_model.peft_config.target... 直接调用 save_pretrained
                # 注意：unwrapped.base_model 可能是原始 base model 包装了 peft hook，使用 save_pretrained 保存 LoRA 权重
                peft_save_dir = os.path.join(model_dir, f"peft_lora_epoch_{epoch+1}")
                unwrapped.base_model.save_pretrained(peft_save_dir)
                print(f"已保存 LoRA 权重到: {peft_save_dir}")
            except Exception as e:
                print(f"保存 LoRA 权重时出错: {e}")

    if accelerator.is_main_process:
        print("所有训练 epoch 完成")
    return metrics


# --------------------------
# main
# --------------------------
def main():
    try:
        jsonl_path = "train_formatted_local.jsonl"
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"{jsonl_path} 未找到。请先生成或放置格式化的 jsonl 文件。")

        dataset = JsonlPreferenceDataset(jsonl_path)
        print(f"样本数: {len(dataset)}")

        # 配置：如果你的环境装了 bitsandbytes（建议），可以把 use_bnb=True 以减少显存
        use_bnb = False
        bnb_4bit = False

        accelerator, reward_model, optimizer, train_loader = init_model_and_components(
            dataset,
            model_name="Qwen/Qwen1.5-0.5B",
            use_bnb=use_bnb,
            bnb_4bit=bnb_4bit,
            lora_r=8,
            lora_alpha=16,
            lora_dropout=0.05
        )

        log_dir = "help_logs_Qwen1.5-0.5B_lora"
        model_dir = "help_models_Qwen1.5-0.5B_lora"
        num_epochs = 1

        metrics = train_model(
            reward_model=reward_model,
            train_loader=train_loader,
            optimizer=optimizer,
            accelerator=accelerator,
            num_epochs=num_epochs,
            log_dir=log_dir,
            model_dir=model_dir
        )

        print("训练完成！")
        print("metrics:", metrics)

    except Exception as e:
        print(f"训练过程出错: {e}")
        raise

if __name__ == "__main__":
    main()
