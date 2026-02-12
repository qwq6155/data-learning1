import torch
import torch.nn as nn
import torch.optim as optim
import json # 👈 新朋友：用来保存字典

# ==========================================
# 1. 准备数据 & 构建词表
# ==========================================
raw_data = [
    ("The movie was good", 1), ("I love this film", 1), ("Best movie ever", 1),
    ("Totally waste of time", 0), ("Disgusting and bad", 0), ("I hate this movie", 0)
]

# 0 是填充位 (<PAD>)
word_to_ix = {"<PAD>": 0}
for sentence, tag in raw_data:
    for word in sentence.lower().split():
        if word not in word_to_ix:
            word_to_ix[word] = len(word_to_ix)

# ==========================================
# 2. 定义模型结构 (必须保持一致)
# ==========================================
class LSTMSentiment(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size):
        super(LSTMSentiment, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embeds = self.embedding(x)
        lstm_out, (h_n, c_n) = self.lstm(embeds)
        return self.sigmoid(self.fc(h_n[-1]))

# ==========================================
# 3. 训练模型
# ==========================================
EMBEDDING_DIM = 6
HIDDEN_DIM = 6
model = LSTMSentiment(EMBEDDING_DIM, HIDDEN_DIM, len(word_to_ix))
loss_function = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.1)

# 数据预处理函数
def make_sequence(sentence, word_to_ix):
    idxs = [word_to_ix[w] for w in sentence.lower().split()]
    # 填充到长度 4
    if len(idxs) < 4: idxs += [0] * (4 - len(idxs))
    return torch.tensor(idxs, dtype=torch.long)

X_train = torch.stack([make_sequence(s, word_to_ix) for s, _ in raw_data])
y_train = torch.tensor([tag for _, tag in raw_data], dtype=torch.float)

print("🚀 正在快速训练...")
for epoch in range(100):
    model.zero_grad()
    loss = loss_function(model(X_train).squeeze(), y_train)
    loss.backward()
    optimizer.step()
print("✅ 训练完成！")

# ==========================================
# 4. 关键步骤：保存模型 和 字典
# ==========================================
# A. 保存模型参数
torch.save(model.state_dict(), 'lstm_model.pth')
print("💾 模型已保存为 lstm_model.pth")

# B. 保存字典 (非常重要！)
with open('vocab.json', 'w') as f:
    json.dump(word_to_ix, f)
print("📖 字典已保存为 vocab.json")