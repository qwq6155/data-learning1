import torch
import torch.nn as nn
import json


# ==========================================
# 1. 必须重新定义模型结构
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
        # 这里为了防止单字输入报错，增加一个维度检查
        lstm_out, (h_n, c_n) = self.lstm(embeds)
        return self.sigmoid(self.fc(h_n[-1]))


# ==========================================
# 2. 加载资源 (Load Resources)
# ==========================================
print("📂 正在加载字典和模型...")

# A. 加载字典
try:
    with open('vocab.json', 'r') as f:
        word_to_ix = json.load(f)
except FileNotFoundError:
    print("❌ 找不到 vocab.json，请先运行第一步的代码！")
    exit()

# B. 加载模型
# 参数必须和训练时一样！(6, 6)
EMBEDDING_DIM = 6
HIDDEN_DIM = 6
model = LSTMSentiment(EMBEDDING_DIM, HIDDEN_DIM, len(word_to_ix))

try:
    model.load_state_dict(torch.load('lstm_model.pth'))
    model.eval()  # 切换到评估模式
    print("✅ 加载成功！")
except FileNotFoundError:
    print("❌ 找不到 lstm_model.pth")
    exit()


# ==========================================
# 3. 定义预测函数 (处理未知单词)
# ==========================================
def predict_sentiment(sentence):
    # 1. 分词
    words = sentence.lower().split()
    idxs = []

    # 2. 查字典 (关键：处理没见过的词)
    unknown_words = []
    for w in words:
        if w in word_to_ix:
            idxs.append(word_to_ix[w])
        else:
            unknown_words.append(w)
            # 遇到没见过的词，可以选择跳过，或者用 <PAD> (0) 代替
            # 这里我们选择跳过，只看认识的词

    if len(unknown_words) > 0:
        print(f"⚠️ 警告：模型不认识这些词，已自动忽略: {unknown_words}")

    if len(idxs) == 0:
        return None, "句子里的词模型一个都不认识..."

    # 3. 填充或截断 (这里为了简单，至少保证长度为1)
    # 真实项目中通常需要 padding 到固定长度
    tensor_input = torch.tensor(idxs, dtype=torch.long).unsqueeze(0)  # 增加 batch 维度

    # 4. 预测
    with torch.no_grad():
        score = model(tensor_input).item()

    return score, "Success"


# ==========================================
# 4. 互动测试
# ==========================================
# 你可以在这里修改 sentence
input_sentence = "waste time"

print(f"\n🔮 正在分析句子: \"{input_sentence}\"")
score, msg = predict_sentiment(input_sentence)

if score is not None:
    print(f"📊 正面概率: {score:.4f}")

    if score > 0.5:
        print("😄 结论: 正面评价 (Positive)")
    else:
        print("😡 结论: 负面评价 (Negative)")
else:
    print(f"❌ 错误: {msg}")