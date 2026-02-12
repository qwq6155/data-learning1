import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageOps  # 导入专门处理图片的库
import matplotlib.pyplot as plt


# ==========================================
# 0. 必须先定义 CNN 网络结构
# ==========================================
# 【重要】这里必须和你训练时的代码一模一样！
# PyTorch 保存的只是参数，没有保存网络结构。
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        out = self.pool1(self.relu1(self.conv1(x)))
        out = self.pool2(self.relu2(self.conv2(out)))
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


# ==========================================
# 1. 加载模型
# ==========================================
# 检测设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 推理设备: {device}")

# 实例化网络结构
model = CNN().to(device)

model_path = 'cnn_mnist.pth'  # 你的模型文件路径
try:
    # 加载参数
    # map_location 确保即使在没显卡的电脑上也能加载 GPU 训练的模型
    model.load_state_dict(torch.load(model_path, map_location=device))
    # 切换到评估模式 (必做!)
    model.eval()
    print(f"✅ 成功加载模型: {model_path}")
except FileNotFoundError:
    print(f"❌ 错误：找不到模型文件 '{model_path}'，请确认路径正确。")
    exit()


# ==========================================
# 2. 定义图像预处理流程 (核心!)
# ==========================================
def process_image(image_path):
    """
    读取图片，并把它变成模型能看懂的样子 (黑底白字, 28x28, Tensor)
    """
    try:
        # A. 打开图片并转为灰度图 ('L'模式)
        img = Image.open(image_path).convert('L')

        # B. 颜色反转！(关键)
        # 因为我们画的是白底黑字，模型要看黑底白字
        # 如果你的图片本身就是黑底白字，把这行注释掉
        img = ImageOps.invert(img)

        # C. 缩放到 28x28
        img = img.resize((28, 28), Image.BILINEAR)

        # 看看处理完的图片长什么样 (调试用)
        # plt.imshow(img, cmap='gray')
        # plt.show()

        # D. 定义转换器 (必须和训练时一致)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        # E. 应用转换并升维
        # transform 后形状是 [1, 28, 28]
        img_tensor = transform(img)
        # unsqueeze(0) 增加一个批次维度，变成 [1, 1, 28, 28]
        img_tensor = img_tensor.unsqueeze(0)

        return img_tensor.to(device)

    except Exception as e:
        print(f"❌ 处理图片时出错: {e}")
        return None


# ==========================================
# 3. 开始预测
# ==========================================
image_path = 'my_digit.png'  # 你自己画的图片名字

print(f"\n🖼️ 正在处理图片: {image_path} ...")
processed_image = process_image(image_path)

if processed_image is not None:
    # 不需要计算梯度，加速推理
    with torch.no_grad():
        # 模型推理
        outputs = model(processed_image)

        # 获取概率和预测结果
        # torch.nn.functional.softmax 把输出变成概率分布
        probs = torch.nn.functional.softmax(outputs, dim=1)
        # 取出最大的概率值和对应的数字索引
        top_prob, top_class = torch.max(probs, 1)

        prediction = top_class.item()
        probability = top_prob.item()

    print("\n" + "=" * 30)
    print(f"🤖 AI 的预测结果是：【 {prediction} 】")
    print(f"📊 置信度 (概率)：{probability:.2%}")
    print("=" * 30)

    # 如果置信度太低，提示一下
    if probability < 0.6:
        print("⚠️ 提示：AI 对这个结果不太确定。")
        print("可能原因：图片线条太细、数字没居中、或者背景不纯净。")