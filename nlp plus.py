import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# 1. 准备“微型”数据 (Data Preparation)
# ==========================================
# 0 = Negative (负面), 1 = Positive (正面)
raw_data = [
    ("The movie was good", 1),
    ("I love this film", 1),
    ("Best movie ever", 1),
    ("Totally waste of time", 0),
    ("Disgusting and bad", 0),
    ("I hate this movie", 0)
]

# --- A. 构建词表 (Build Vocabulary) ---
# 我们需要把单词变成数字 ID
word_to_ix = {"<PAD>": 0}  # 0 用来填充短句子
for sentence, tag in raw_data:
    for word in sentence.lower().split():
        if word not in word_to_ix:
            word_to_ix[word] = len(word_to_ix)

print(f"📖 词表大小: {len(word_to_ix)}")
print(f"词表内容: {word_to_ix}")

# --- B. 转换与填充 (Encoding & Padding) ---
# 为了让 GPU 批量处理，所有句子长度必须一样 (比如最长是 4)
# 短的句子用 <PAD> (0) 补齐
max_len = 4


def make_sequence(sentence, word_to_ix):
    # 1. 分词并转小写
    words = sentence.lower().split()
    # 2. 转 ID
    idxs = [word_to_ix[w] for w in words]
    # 3. 填充 (Padding)
    if len(idxs) < max_len:
        # 如果短了，后面补 0
        idxs += [0] * (max_len - len(idxs))
    return torch.tensor(idxs, dtype=torch.long)


# 准备训练数据
X_train = []
y_train = []

for sentence, tag in raw_data:
    X_train.append(make_sequence(sentence, word_to_ix))
    y_train.append(tag)

# 转成 Tensor 并堆叠 (Stack)
X_train = torch.stack(X_train)
y_train = torch.tensor(y_train, dtype=torch.float)  # 分类标签

print("\n🔢 转换后的数据矩阵 (Batch Input):")
print(X_train)


# 你会看到一堆数字，那就是机器眼里的"句子"

# ==========================================
# 2. 搭建 LSTM 模型 (Model Architecture)
# ==========================================
class LSTMSentiment(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size):
        super(LSTMSentiment, self).__init__()

        # 1. 词嵌入层: 把 ID (比如 5) 变成向量 (比如 [0.1, -0.9...])
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # 2. LSTM 层: 核心大脑
        # batch_first=True: 意思是输入格式是 [batch, seq_len, feature]
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)

        # 3. 全连接层: 这里的输入是 hidden_dim (LSTM 的记忆容量)
        self.fc = nn.Linear(hidden_dim, 1)  # 输出 1 个值 (0-1之间的概率)
        self.sigmoid = nn.Sigmoid()  # 把输出压缩到 0-1 之间

    def forward(self, x):
        # x 形状: [batch_size, seq_len] -> [6, 4]

        # Step 1: 查字典，变成向量
        # out 形状: [6, 4, embedding_dim]
        embeds = self.embedding(x)

        # Step 2: 扔进 LSTM
        # lstm_out: 每个单词的输出
        # (h_n, c_n): 最后时刻的记忆状态 (我们只需要这个)
        lstm_out, (h_n, c_n) = self.lstm(embeds)

        # Step 3: 取最后一步的记忆
        # h_n[-1] 代表最后读完句子的那一刻，大脑里的想法
        final_memory = h_n[-1]

        # Step 4: 分类
        y = self.fc(final_memory)
        return self.sigmoid(y)


# 实例化模型
EMBEDDING_DIM = 6  # 每个词用 6 个数字表示
HIDDEN_DIM = 6  # LSTM 的记忆容量
model = LSTMSentiment(EMBEDDING_DIM, HIDDEN_DIM, len(word_to_ix))

# ==========================================
# 3. 训练 (Training Loop)
# ==========================================
loss_function = nn.BCELoss()  # 二分类交叉熵 (Binary Cross Entropy)
optimizer = optim.Adam(model.parameters(), lr=0.1)

print("\n🚀 开始训练 NLP 模型...")
for epoch in range(100):  # 训练 100 次
    model.zero_grad()

    # 1. 预测
    predictions = model(X_train).squeeze()  # squeeze把 [6,1] 变成 [6]

    # 2. 算误差
    loss = loss_function(predictions, y_train)

    # 3. 反向传播
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1} | Loss: {loss.item():.4f}")

# ==========================================
# 4. 测试 (Inference)
# ==========================================
print("\n🔮 测试时刻：")
test_sent = "movie was bad"  # 这是一个新句子
test_vec = make_sequence(test_sent, word_to_ix).unsqueeze(0)  # 增加 batch 维度

with torch.no_grad():
    score = model(test_vec).item()
    print(f"句子: '{test_sent}'")
    print(f"正面概率: {score:.4f}")
    if score > 0.5:
        print("✅ 结论: 正面评价 (Positive)")
    else:
        print("❌ 结论: 负面评价 (Negative)")