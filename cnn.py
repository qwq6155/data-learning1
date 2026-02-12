import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ==========================================
# 1. 自动检测装备 (GPU/CPU)
# ==========================================
# 这行代码是深度学习的标配：有显卡用显卡，没显卡用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 当前使用的计算设备: {device}")

# ==========================================
# 2. 准备数据 (Data Pipeline)
# ==========================================
# 转换器：转 Tensor + 归一化
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

print("📥 正在读取数据...")
# 下载/读取数据
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 封装成批次 (Batch)
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=1000, shuffle=False)


# ==========================================
# 3. 搭建 CNN 网络 (Model Architecture)
# ==========================================
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        # --- 卷积层 1 ---
        # 输入: 1(黑白) -> 输出: 16(特征图)
        # kernel_size=5, padding=2 -> 保证图片大小不变 (28x28)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)  # 图片变一半 (14x14)

        # --- 卷积层 2 ---
        # 输入: 16 -> 输出: 32
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)  # 图片再变一半 (7x7)

        # --- 全连接层 ---
        # 32个通道 * 7 * 7 = 1568
        self.fc = nn.Linear(32 * 7 * 7, 10)  # 直接输出 10 个分类

    def forward(self, x):
        # 第一轮卷积：Conv -> ReLU -> Pool
        # x: [Batch, 1, 28, 28] -> [Batch, 16, 14, 14]
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.pool1(out)

        # 第二轮卷积
        # x: [Batch, 16, 14, 14] -> [Batch, 32, 7, 7]
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.pool2(out)

        # 展平 (Flatten)
        # x: [Batch, 32, 7, 7] -> [Batch, 1568]
        out = out.view(out.size(0), -1)

        # 全连接分类
        out = self.fc(out)
        return out


# 实例化模型并搬到 GPU 上
model = CNN().to(device)

# ==========================================
# 4. 定义训练规则
# ==========================================
criterion = nn.CrossEntropyLoss()
# 使用 Adam 优化器 (比 SGD 更快更稳)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# 5. 开始训练 (Training Loop)
# ==========================================
epochs = 3  # 训练 3 轮
print(f"\n🚀 开始训练 CNN 模型 (共 {epochs} 轮)...")

for epoch in range(epochs):
    model.train()  # 切换到训练模式
    running_loss = 0.0

    for i, (images, labels) in enumerate(train_loader):
        # 关键：把数据也搬到 GPU 上
        images, labels = images.to(device), labels.to(device)

        # 1. 清零
        optimizer.zero_grad()
        # 2. 前向
        outputs = model(images)
        # 3. 算 Loss
        loss = criterion(outputs, labels)
        # 4. 反向
        loss.backward()
        # 5. 更新
        optimizer.step()

        running_loss += loss.item()

        if (i + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

print("✅ 训练完成！")

# ==========================================
# 6. 测试准确率 (Evaluation)
# ==========================================
model.eval()  # 切换到评估模式 (关闭 Dropout 等)
correct = 0
total = 0

print("\n📊 正在进行期末考试 (测试集评估)...")
with torch.no_grad():  # 不算梯度，省内存
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"🏆 CNN 在 10000 张测试图上的准确率: {accuracy:.2f}%")

# ==========================================
# 7. 保存模型
# ==========================================
torch.save(model.state_dict(), 'cnn_mnist.pth')
print("💾 模型已保存为 'cnn_mnist.pth'")

# ==========================================
# 8. 随机抽查一张看效果
# ==========================================
dataiter = iter(test_loader)
images, labels = next(dataiter)
images, labels = images.to(device), labels.to(device)

# 预测
output = model(images)
_, preds = torch.max(output, 1)

# 画图 (要把数据搬回 CPU 才能画)
img = images[0].cpu().squeeze()
label = labels[0].item()
pred = preds[0].item()

plt.imshow(img, cmap='gray')
plt.title(f"True: {label} | Predicted: {pred}")
plt.show()