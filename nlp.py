import torch
import torch.nn as nn

# ==========================================
# 1. 模拟一个微型字典
# ==========================================
# 假设我们的世界里只有这 4 个单词
word_to_ix = {"hello": 0, "world": 1, "goodbye": 2, "AI": 3}

# 要处理的句子: "hello AI"
sentence = ["hello", "AI"]

# ==========================================
# 2. 预处理：把单词变成 ID (Tokenization)
# ==========================================
# 电脑看不懂 "hello"，它只看懂 0
idxs = [word_to_ix[w] for w in sentence]
input_tensor = torch.tensor(idxs, dtype=torch.long) # 必须是 long 类型 (整数)

print(f"原始句子: {sentence}")
print(f"转换后的 ID: {input_tensor}")

# ==========================================
# 3. 词嵌入层 (Embedding Layer)
# ==========================================
# num_embeddings=4: 字典里一共只有 4 个词
# embedding_dim=5: 每个词用 5 个数字来表示 (维度)
embeds = nn.Embedding(num_embeddings=4, embedding_dim=5)

# 让电脑查表
output_vector = embeds(input_tensor)

print("\n✨ 魔法时刻：单词变成了向量！")
print(output_vector)
print(f"向量形状: {output_vector.shape}")
# 结果应该是 [2, 5] -> 2个单词，每个单词5个特征