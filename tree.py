import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. 数据生成 (Data Generation)
# ==========================================
print("--- 1. 正在生成模拟数据... ---")
np.random.seed(42) # 保证每次运行结果一致
n_samples = 1000

# 创建原始 DataFrame
data = {
    'CustomerID': range(1000, 2000),
    # 特征: 入网时长 (1-72个月)
    'Tenure': np.random.randint(1, 72, n_samples),
    # 特征: 月租费 (30-100元)
    'MonthlyCharges': np.random.normal(70, 30, n_samples),
    # 特征: 合约类型
    'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
    # 特征: 是否有伴侣
    'Partner': np.random.choice(['Yes', 'No'], n_samples),
}
df = pd.DataFrame(data)

# 模拟真实世界的流失逻辑 (用于生成 Label)
# 逻辑：月租越贵(MonthlyCharges高) + 入网时间短(Tenure低) + 月付合约(Month-to-month) = 容易流失
churn_prob = (df['MonthlyCharges'] * 0.03) - (df['Tenure'] * 0.05)
churn_prob += np.where(df['Contract'] == 'Month-to-month', 2, 0)
churn_prob += np.random.normal(0, 0.5, n_samples) # 加点随机噪音

# 设定阈值生成 0/1 标签 (1=流失 Churn, 0=留存 Stay)
threshold = np.percentile(churn_prob, 70)
df['Churn'] = (churn_prob > threshold).astype(int)

print("原始数据预览：")
print(df.head())

# ==========================================
# 2. 特征工程 (Feature Engineering)
# ==========================================
print("\n--- 2. 正在翻译数据给机器看... ---")

# A. 简单的二选一：Yes/No -> 1/0
df['Partner'] = df['Partner'].map({'Yes': 1, 'No': 0})

# B. 复杂的分类：One-Hot Encoding (独热编码)
# drop_first=True 是为了防止"多重共线性" (比如知道了不是A也不是B，那肯定是C，所以C列可以省掉)
df_encoded = pd.get_dummies(df, columns=['Contract'], drop_first=True)

# C. 准备考试题 (X) 和答案 (y)
# Drop掉 ID (没用) 和 Churn (答案)
X = df_encoded.drop(['CustomerID', 'Churn'], axis=1)
y = df_encoded['Churn']

print("处理后的特征矩阵 (X)：")
print(X.head())

# ==========================================
# 3. 划分训练集与测试集 (Train/Test Split)
# ==========================================
# 80% 训练，20% 考试
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 4. 模型训练 (Model Training)
# ==========================================
print("\n--- 3. 正在训练决策树模型... ---")

# 初始化模型 (max_depth=3 限制树高，方便画图看清)
model = DecisionTreeClassifier(max_depth=3, random_state=42)

# 喂数据，开始学习
model.fit(X_train, y_train)

# ==========================================
# 5. 模型评估 (Evaluation)
# ==========================================
print("\n--- 4. 考试成绩单 ---")

# 让模型做题 (预测测试集)
y_pred = model.predict(X_test)

# 算分
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ 准确率 (Accuracy): {accuracy:.2%}")

# 详细报告 (Precision, Recall, F1-Score)
print("\n📊 详细分类报告:")
print(classification_report(y_test, y_pred, target_names=['Stay (0)', 'Churn (1)']))

# ==========================================
# 6. 可视化决策树 (Visualization)
# ==========================================
print("\n--- 5. 正在绘制决策树... ---")
plt.figure(figsize=(20, 10)) # 设置画布大小，宽20高10

plot_tree(model,
          feature_names=X.columns,  # 特征名字
          class_names=['Stay', 'Churn'], # 类别名字
          filled=True, # 填充颜色 (颜色越深代表分类越纯)
          rounded=True, # 圆角框框
          fontsize=12)

plt.title("Customer Churn Prediction Decision Tree")
plt.show()