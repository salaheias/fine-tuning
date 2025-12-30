import torch
from torch.utils.data import Dataset
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ==========================================
# 1. 定义数据集 (Define Dataset)
# ==========================================
# 这里定义一个简单的中文情感分类数据集
# 1 = 正面 (Positive), 0 = 负面 (Negative)
raw_data = [
    ("这个产品非常好用，强烈推荐！", 1),
    ("质量太差了，刚用两天就坏了。", 0),
    ("物流很快，服务态度也不错。", 1),
    ("根本不值这个价，避雷。", 0),
    ("还可以，中规中矩吧。", 1),
    ("包装很简陋，东西也有划痕。", 0),
    ("非常满意的一次购物体验。", 1),
    ("以后再也不会来这家店买了。", 0),
    ("设计很人性化，使用流畅。", 1),
    ("客服半天不回消息，差评。", 0)
] * 10 # 复制数据以模拟更多样本

class SentimentDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text, label = self.data[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long)
        }

# ==========================================
# 2. 初始化环境 (Initialize Environment)
# ==========================================
model_name = "bert-base-chinese"
tokenizer = BertTokenizer.from_pretrained(model_name)
dataset = SentimentDataset(raw_data, tokenizer)

# 划分训练集和验证集
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

# 加载 BERT 模型，指定分类数为 2 (正面/负面)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

# ==========================================
# 3. 定义评估指标 (Define Metrics)
# ==========================================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

# ==========================================
# 4. 训练设置 (Training Setup)
# ==========================================
training_args = TrainingArguments(
    output_dir="./bert_finetuned_result",
    num_train_epochs=3,              # 训练轮数
    per_device_train_batch_size=8,   # 批次大小
    per_device_eval_batch_size=16,
    warmup_steps=10,                 # 预热步数
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    evaluation_strategy="epoch",     # 每个 epoch 结束后评估
    save_strategy="epoch",           # 每个 epoch 结束后保存
    load_best_model_at_end=True,     # 训练结束后加载效果最好的模型
    no_cuda=False if torch.cuda.is_available() else True # 有显卡用显卡，没有用CPU
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

# ==========================================
# 5. 开始训练 (Start Training)
# ==========================================
print("Starting BERT fine-tuning...")
trainer.train()

# ==========================================
# 6. 预测演示 (Prediction Demo)
# ==========================================
print("-" * 30)
test_texts = ["这东西真不错", "太失望了，完全是浪费钱"]
print(f"Test Texts: {test_texts}")

model.eval() # 切换到评估模式
with torch.no_grad():
    for text in test_texts:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        # 如果有显卡，把输入移到显卡上
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
            model = model.cuda()
            
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_label = torch.argmax(probs, dim=1).item()
        
        label_map = {1: "正面 (Positive)", 0: "负面 (Negative)"}
        print(f"Text: '{text}' -> Prediction: {label_map[pred_label]}")
print("-" * 30)
