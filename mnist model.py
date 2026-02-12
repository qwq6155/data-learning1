import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageOps  # 专门处理图片的库


# ==========================================
# 0. 定义模型结构 (必须和训练时一模一样)
# ==========================================
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ==========================================
# 1. 准备工作：加载模型
# ==========================================
model = SimpleNet()
try:
    model.load_state_dict(torch.load('mnist_model.pth'))
    model.eval()  # 开启评估模式
    print("✅ 模型加载成功！")
except:
    print("❌ 没找到模型文件，请先运行上一段代码保存模型！")
    exit()


# ==========================================
# 2. 核心：处理你的图片 (Image Preprocessing)
# ==========================================
def predict_image(image_path):
    # A. 打开图片
    try:
        img = Image.open(image_path)
    except:
        print(f"❌ 找不到图片: {image_path}")
        return

    # B. 变成灰度图 (L模式) - 只要黑白，不要彩色
    img = img.convert('L')

    # C. 颜色反转！(关键步骤)
    # 如果你的图是"白底黑字"(比如画图板画的)，必须反转成"黑底白字"
    # 怎么判断？MNIST 的背景是 0 (黑)，字是 255 (白)。
    img = ImageOps.invert(img)

    # D. 缩放 (Resize)
    # 必须强制变成 28x28 像素，这是模型唯一认识的大小
    img = img.resize((28, 28))

    # E. 变成 Tensor 并归一化
    # 和训练时一样的 Transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    img_tensor = transform(img)

    # F. 增加一个维度 (Batch Dimension)
    # 模型期望看到的是 [一批, 通道, 高, 宽]，即 [N, 1, 28, 28]
    # 但现在是 [1, 28, 28]，所以要变成 [1, 1, 28, 28]
    img_tensor = img_tensor.unsqueeze(0)

    # ==========================================
    # 3. 预测 (Inference)
    # ==========================================
    with torch.no_grad():
        output = model(img_tensor)
        # 取出概率最大的那个
        prob, predicted = torch.max(output, 1)

    print(f"🖼️ 图片: {image_path}")
    print(f"🤖 AI 觉得它是数字：【{predicted.item()}】")


# ==========================================
# 4. 测试
# ==========================================
# 请在你的电脑上用"画图"工具画一个数字，保存为 my_digit.png
# 记得画大一点，粗一点，居中一点！
predict_image('my_digit.png')