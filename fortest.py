import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier  # <--- 唯一的区别在这里！
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. 准备数据 (和之前一样)
# ==========================================
print("--- 1. 生成模拟数据... ---")
np.random.seed(42)
n_samples = 1000

data = {
    'Tenure': np.random.randint(1, 72, n_samples),      # 入网时长
    'MonthlyCharges': np.random.normal(70, 30, n_samples), # 月租
    'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
    'Partner': np.random.choice(['Yes', 'No'], n_samples),
    'TechSupport': np.random.choice(['Yes', 'No'], n_samples) # 新增一个特征：是否买了技术支持
}
df = pd.DataFrame(data)

# 模拟流失逻辑 (生成 Label)
prob = (df['MonthlyCharges'] * 0.03) - (df['Tenure'] * 0.05)
prob += np.where(df['Contract'] == 'Month-to-month', 2, 0)
prob += np.where(df['TechSupport'] == 'No', 1, 0) # 没买技术支持的容易跑
prob += np.random.normal(0, 0.5, n_samples)
df['Churn'] = (prob > np.percentile(prob, 70)).astype(int)

# ==========================================
# 2. 特征工程 (Encoding)
# ==========================================
# 把文字变成数字
df_encoded = pd.get_dummies(df, columns=['Contract', 'Partner', 'TechSupport'], drop_first=True)

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# 切分数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. 训练随机森林 (Training)
# ==========================================
print("\n--- 2. 正在种植森林 (100棵树)... ---")

# n_estimators=100 表示我们要种 100 棵树
# random_state=42 保证结果可复现
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

rf_model.fit(X_train, y_train)

# ==========================================
# 4. 评估模型
# ==========================================
y_pred = rf_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ 随机森林准确率: {acc:.2%}")

# ==========================================
# 5. 核心亮点：特征重要性 (Feature Importance)
# ==========================================



# ==========================================
print("\n--- 3. 正在分析流失原因... ---")

importances = rf_model.feature_importances_
feature_names = X.columns

feature_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_df = feature_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))

# ✨ 修正点在这里：加上 hue 和 legend=False
sns.barplot(x='Importance', y='Feature', hue='Feature', data=feature_df, palette='viridis', legend=False)

plt.title('Why do customers churn? (Random Forest Feature Importance)')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.show()

print("\n💡 分析结论：")
# iloc[0] 取第一行，也就是重要性最高的那个特征
print(f"对客户流失影响最大的因素是：【{feature_df.iloc[0]['Feature']}】")