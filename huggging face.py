from transformers import pipeline

# ==========================================
# 1. 召唤法拉利 (加载模型)
# ==========================================
# pipeline 是 Hugging Face 最无脑的接口
# 它会自动下载一个叫 "distilbert" 的模型 (约 260MB)
# 这个模型已经被 Google 训练好，专门做情感分析
print("📥 正在下载模型 (第一次运行需要一点时间)...")
classifier = pipeline("sentiment-analysis")

# ==========================================
# 2. 直接使用 (Inference)
# ==========================================
# 我们随便写几句话
sentences = [
    "I absolutely love this movie! It's a masterpiece.",  # 夸爆
    "The food was cold and the service was terrible.",    # 骂爆
    "The weather is okay, not great but not bad."         # 中立/纠结
]

print("\n🔮 预测结果：")
results = classifier(sentences)

for sent, res in zip(sentences, results):
    print(f"句子: {sent}")
    print(f"结论: {res['label']} | 置信度: {res['score']:.4f}")
    print("-" * 30)