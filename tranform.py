import torch
import torch.nn as nn
import torch.optim as optim
import math


# ==========================================
# 1. 定义 Transformer 模型结构
# ==========================================
class TransformerSentiment(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, hidden_dim, num_layers, max_len):
        super(TransformerSentiment, self).__init__()

        # A. 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # B. 位置编码 (Positional Encoding) - 简单版
        # 我们让 AI 自己去学习位置关系，而不是用复杂的正弦波公式
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, embed_dim))

        # C. Transformer 核心层 (Encoder)
        # batch_first=True: 让输入变成我们习惯的 [Batch, Seq, Feature]
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # D. 分类层
        self.fc = nn.Linear(embed_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [Batch, Seq_Len]

        # 1. 词嵌入
        # [Batch, Seq_Len] -> [Batch, Seq_Len, Embed_Dim]
        x = self.embedding(x)

        # 2. 加上位置编码 (广播机制)
        # 告诉模型：虽然我是并行处理，但这些词是有顺序的
        # x.size(1) 是当前句子的实际长度
        x = x + self.pos_embedding[:, :x.size(1), :]

        # 3. 过 Transformer 大脑
        # output shape: [Batch, Seq_Len, Embed_Dim]
        x = self.transformer_encoder(x)

        # 4. 池化 (Pooling) - 获取整句话的特征
        # LSTM 我们取最后一个 h_n[-1]，Transformer 通常取所有词的平均值
        x = x.mean(dim=1)

        # 5. 分类
        x = self.fc(x)
        return self.sigmoid(x)


# ==========================================
# 2. 准备数据 (和之前一样)
# ==========================================
raw_data = [
    ("The movie was good", 1), ("I love this film", 1), ("Best movie ever", 1),
    ("Totally waste of time", 0), ("Disgusting and bad", 0), ("I hate this movie", 0)
]

word_to_ix = {"<PAD>": 0}
for sentence, tag in raw_data:
    for word in sentence.lower().split():
        if word not in word_to_ix:
            word_to_ix[word] = len(word_to_ix)

max_len = 4  # 强行把句子补齐到长度 4


def make_sequence(sentence, word_to_ix):
    idxs = [word_to_ix[w] for w in sentence.lower().split()]
    if len(idxs) < max_len: idxs += [0] * (max_len - len(idxs))
    return torch.tensor(idxs, dtype=torch.long)


X_train = torch.stack([make_sequence(s, word_to_ix) for s, _ in raw_data])
y_train = torch.tensor([tag for _, tag in raw_data], dtype=torch.float)

# ==========================================
# 3. 实例化与训练
# ==========================================
# --- 超参数 (调参重地) ---
VOCAB_SIZE = len(word_to_ix)
EMBED_DIM = 16  # 词向量维度 (必须能被 num_heads 整除)
NUM_HEADS = 2  # "多头"注意力：用 2 双眼睛看句子
HIDDEN_DIM = 32  # 内部全连接层的大小
NUM_LAYERS = 1  # 叠几层 Transformer (ChatGPT 有 96 层!)

model = TransformerSentiment(VOCAB_SIZE, EMBED_DIM, NUM_HEADS, HIDDEN_DIM, NUM_LAYERS, max_len)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

print("🚀 启动 Transformer 引擎...")
for epoch in range(50):
    model.zero_grad()
    output = model(X_train).squeeze()
    loss = criterion(output, y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1} | Loss: {loss.item():.4f}")

# ==========================================
# 4. 预测
# ==========================================
test_sent = "movie was bad"
test_vec = make_sequence(test_sent, word_to_ix).unsqueeze(0)

with torch.no_grad():
    score = model(test_vec).item()
    print(f"\n🔮 Transformer 觉得: '{test_sent}'")
    print(f"分数: {score:.4f} ({'好评' if score > 0.5 else '差评'})")