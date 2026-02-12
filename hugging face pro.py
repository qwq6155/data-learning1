import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import numpy as np

# ==========================================
# 1. 准备"金融领域"数据 (Financial Data)
# ==========================================
# 假设这是你公司整理的标注数据
# 1 = 利好 (Positive), 0 = 利空 (Negative)
data = [
    {"text": "Company revenue soared by 50% this quarter.", "label": 1},  # 营收大涨 -> 好
    {"text": "The merger brings huge synergy to the market.", "label": 1}, # 合并带来协同 -> 好
    {"text": "Profit margins are shrinking due to high costs.", "label": 0}, # 利润缩水 -> 坏
    {"text": "The stock price plunged after the scandal.", "label": 0},      # 股价暴跌 -> 坏
    {"text": "New product launch was a total failure.", "label": 0},        # 产品失败 -> 坏
    {"text": "Beat earnings expectations significantly.", "label": 1}       # 超出预期 -> 好
]

# 把 list 变成 Hugging Face 的 Dataset 对象
dataset = Dataset.from_list(data)

# ==========================================
# 2. 预处理：分词 (Tokenization)
# ==========================================
# 加载分词器 (必须和模型配套)
model_name = "distilbert-base-uncased"
tokenizer = DistilBertTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    # padding="max_length": 补齐到最长
    # truncation=True: 太长了就截断
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=32)

# map: 对数据集里每一条数据都执行这个函数
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# ==========================================
# 3. 加载模型 (The Student)
# ==========================================
# num_labels=2: 我们要做二分类 (利好/利空)
model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)

# ==========================================
# 4. 定义训练参数 (The Syllabus)
# ==========================================
training_args = TrainingArguments(
    output_dir="./my_financial_bert",  # 结果存哪里
    num_train_epochs=5,                # 训练 5 轮 (因为数据少，多练几轮)
    per_device_train_batch_size=2,     # 每次喂 2 条数据
    learning_rate=2e-5,                # 学习率 (微调通常要很小，防止把原来学坏了)
    logging_steps=1,                   # 每步都打印日志
    use_cpu=not torch.cuda.is_available() # 有显卡用显卡，没显卡用 CPU
)

# ==========================================
# 5. 开始微调 (The Training)
# ==========================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
)

print("🚀 开始微调金融 BERT...")
trainer.train()

# ==========================================
# 6. 保存你的专属模型
# ==========================================
model.save_pretrained("./my_financial_bert")
tokenizer.save_pretrained("./my_financial_bert")
print("✅ 模型已保存！现在它是一个金融专家了。")

# ==========================================
# 7. 验证：它学会了吗？
# ==========================================
from transformers import pipeline

# 加载刚才保存的模型
fin_classifier = pipeline("text-classification", model="./my_financial_bert")

# 测试一句比较隐晦的金融黑话
test_text = "Liabilities increased significantly." # 负债显著增加 (这对普通人只是陈述，对金融是坏事)
result = fin_classifier(test_text)

print(f"\n🔮 测试句子: '{test_text}'")
# LABEL_0 是负面，LABEL_1 是正面
label_map = {"LABEL_0": "利空 (Negative)", "LABEL_1": "利好 (Positive)"}
print(f"结论: {label_map[result[0]['label']]} | 置信度: {result[0]['score']:.4f}")