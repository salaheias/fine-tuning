import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer

# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================
# 注意：这里我们使用 Qwen2.5 作为示例，这是目前最新的稳定开源版本
# 如果 Qwen3 发布，只需替换 model_id 即可
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct" 
OUTPUT_DIR = "./qwen_finetuned_result"

# ==========================================
# 2. 定义微调数据集 (Define Dataset)
# ==========================================
# 模拟一个“智能家居助手”的微调场景
# 目标是让模型学会以特定的JSON格式控制设备
train_data = [
    {
        "instruction": "用户想通过语音控制灯光。",
        "input": "把客厅的灯打开。",
        "output": "{\"device\": \"living_room_light\", \"action\": \"turn_on\"}"
    },
    {
        "instruction": "用户想通过语音控制灯光。",
        "input": "关闭卧室的主灯。",
        "output": "{\"device\": \"bedroom_main_light\", \"action\": \"turn_off\"}"
    },
    {
        "instruction": "用户想调节温度。",
        "input": "把空调调到26度。",
        "output": "{\"device\": \"ac\", \"action\": \"set_temp\", \"value\": 26}"
    },
    {
        "instruction": "用户想控制窗帘。",
        "input": "打开书房的窗帘。",
        "output": "{\"device\": \"study_curtain\", \"action\": \"open\"}"
    },
    # 在真实场景中，这里的列表应该包含成百上千条数据
    # 为了代码演示可运行，我们复制这些数据多次以模拟训练过程
] * 20 

dataset = Dataset.from_list(train_data)

def format_instruction(sample):
    """
    将数据格式化为 Qwen 的 Chat 模版或者 SFTTrainer 需要的格式。
    这里我们使用简单的 Prompt 拼接。
    """
    return f"""Instruction: {sample['instruction']}
Input: {sample['input']}
Response: {sample['output']}"""

# ==========================================
# 3. 加载模型与分词器 (Load Model & Tokenizer)
# ==========================================
print(f"Loading {MODEL_ID}...")

# 4-bit 量化配置 (QLoRA)，大幅降低显存需求
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token # Qwen 的 pad token 设置

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# ==========================================
# 4. 配置 LoRA (Configure LoRA)
# ==========================================
# LoRA 让我们只需要训练极少量的参数
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    inference_mode=False, 
    r=8,            # LoRA 秩，通常 8, 16, 32
    lora_alpha=32,  # LoRA 缩放因子，通常是 r 的 2 倍
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"] # 指定要微调的模块
)

# ==========================================
# 5. 训练参数设置 (Training Arguments)
# ==========================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2, # 显存小可以调小，例如 1
    gradient_accumulation_steps=4,
    learning_rate=2e-4,            # LoRA 学习率通常比全量微调大
    logging_steps=5,
    num_train_epochs=1,            # 演示只跑 1 epoch
    save_steps=50,
    fp16=True,                     # 开启混合精度加速
    optim="paged_adamw_32bit",     # 节省显存的优化器
    report_to="none"               # 不上传日志到 wandb
)

# ==========================================
# 6. 开始训练 (Start Fine-tuning)
# ==========================================
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    formatting_func=format_instruction, # 使用我们定义的格式化函数
    args=training_args,
)

print("Starting training...")
trainer.train()

# 保存微调后的适配器(Adapter)权重
trainer.model.save_pretrained(OUTPUT_DIR)
print(f"Fine-tuning complete. Adapter saved to {OUTPUT_DIR}")

# ==========================================
# 7. 模型推理演示 (Inference Demo)
# ==========================================
# 为了演示，我们直接使用当前内存中的模型进行推理
# 在实际应用中，你通常会重新加载 Base Model + Adapter

def generate_response(prompt_text):
    # 构造符合训练格式的输入
    full_prompt = f"""Instruction: 用户想通过语音控制灯光。
Input: {prompt_text}
Response: """
    
    inputs = tokenizer(full_prompt, return_tensors="pt").to("cuda")
    
    # 使用 torch.no_grad() 避免计算梯度
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=64,
            pad_token_id=tokenizer.eos_token_id
        )
    
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 提取 Response 部分
    return decoded.split("Response:")[-1].strip()

print("-" * 30)
test_input = "帮我把厨房的灯关掉。"
print(f"Test Input: {test_input}")
print(f"Model Output: {generate_response(test_input)}")
print("-" * 30)
