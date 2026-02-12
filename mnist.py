import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ==========================================
# 1. 准备数据 (Data)
# ==========================================
# 定义一个变换：把图片变成 PyTorch 能懂的 Tensor (张量)，并归一化
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

# 下载训练集 (6万张) 和 测试集 (1万张)
print("📥 正在下载 MNIST 数据集 (第一次运行较慢)...")
trainset = datasets.MNIST('~/.pytorch/MNIST_data/', download=True, train=True, transform=transform)
testset = datasets.MNIST('~/.pytorch/MNIST_data/', download=True, train=False, transform=transform)

# DataLoader: 这是一个"发牌员"，每次发 64 张牌(图片)给模型去学习
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=True)


# ==========================================
# 2. 搭建神经网络 (Build the Brain)
# ==========================================
# 我们定义一个简单的全连接网络 (Feed-Forward Network)
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 这里的逻辑是：
        # 输入层: 28x28像素 = 784个特征
        # 隐藏层: 128个神经元 (你可以随便改，比如64或256)
        # 输出层: 10个神经元 (代表数字 0-9 的概率)

        self.fc1 = nn.Linear(784, 128)  # 第一层：784 -> 128
        self.fc2 = nn.Linear(128, 64)  # 第二层：128 -> 64
        self.fc3 = nn.Linear(64, 10)  # 第三层：64 -> 10 (结果)
        self.relu = nn.ReLU()  # 激活函数：相当于神经元的"点火"开关

    def forward(self, x):
        # x 是输入的图片张量
        x = x.view(x.shape[0], -1)  # 展平：把 28x28 的二维图片拉直成 784 的一维向量

        x = self.relu(self.fc1(x))  # 第一层处理 + 激活
        x = self.relu(self.fc2(x))  # 第二层处理 + 激活
        x = self.fc3(x)  # 第三层输出 (最后不需要激活，直接看分数)
        return x


model = SimpleNet()  # 实例化模型

# ==========================================
# 3. 定义训练规则 (Loss & Optimizer)
# ==========================================
criterion = nn.CrossEntropyLoss()  # 损失函数：专门做分类任务的
optimizer = optim.SGD(model.parameters(), lr=0.01)  # 优化器：SGD(随机梯度下降)，学习率 0.01

# ==========================================
# 4. 开始训练 (Training Loop)
# ==========================================
epochs = 3  # 训练 3 轮 (把所有书读 3 遍)
print(f"\n🚀 开始训练 (共 {epochs} 轮)...")

for e in range(epochs):
    running_loss = 0
    for images, labels in trainloader:
        # --- 核心训练三部曲 ---
        optimizer.zero_grad()  # 1. 梯度清零 (把之前的垃圾倒掉)
        output = model(images)  # 2. 前向传播 (模型猜结果)
        loss = criterion(output, labels)  # 3. 计算错误 (Loss)
        loss.backward()  # 4. 反向传播 (找出是谁犯的错)
        optimizer.step()  # 5. 更新参数 (改正错误)

        running_loss += loss.item()
    print(f"第 {e + 1} 轮完成 - 平均误差: {running_loss / len(trainloader):.4f}")

print("✅ 训练完成！")

# ==========================================
# 5. 测试与可视化 (Inference)
# ==========================================
# 从测试集里随便拿一批图片
images, labels = next(iter(testloader))

# 让模型预测
with torch.no_grad():  # 测试时不需要计算梯度，省内存
    logits = model(images)

# 取出概率最大的那个数字
ps = torch.exp(logits)
top_p, top_class = ps.topk(1, dim=1)

# 画图看看它猜对没有
print("\n🔮 随机抽取一张测试图片：")
img = images[0]
plt.imshow(img.numpy().squeeze(), cmap='gray_r')
plt.title(f'True: {labels[0].item()} | Predicted: {top_class[0].item()}')
plt.show()
# 这里的 .pth 是 PyTorch 模型的标准后缀
# model.state_dict() 就是把所有神经元的权重打包成一个字典
torch.save(model.state_dict(), 'mnist_model.pth')

print("✅ 模型参数已保存为 mnist_model.pth")
if labels[0].item() == top_class[0].item():
    print("🎉 猜对了！AI 认出了这个数字。")
else:
    print("💩 猜错了... 还需要多练练。")

