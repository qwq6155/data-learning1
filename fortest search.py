import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib  # 专门用来保存 sklearn 模型的库
# ==========================================
# 1. 快速准备数据 (和之前一样)
# ==========================================
# 为了方便你直接运行，我把数据生成简化写在这里
np.random.seed(42)
n_samples = 1000
df = pd.DataFrame({
    'Tenure': np.random.randint(1, 72, n_samples),
    'MonthlyCharges': np.random.normal(70, 30, n_samples),
    'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
    'Partner': np.random.choice(['Yes', 'No'], n_samples)
})
# 简单的模拟标签
df['Churn'] = np.random.randint(0, 2, n_samples)

# 特征工程
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 2. 定义我们要试的“菜单” (Parameter Grid)
# ==========================================
# 我们想试这几种组合：
# 树的数量: 50棵, 100棵, 200棵
# 树的深度: 不限制(None), 最深10层, 最深20层
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20]
}

# ==========================================
# 3. 初始化网格搜索器
# ==========================================
# 这是一个"超级模型"，它肚子里包含了随机森林
# cv=5: 意思是每组参数要考 5 次试 (5折交叉验证)，取平均分，防止偶然性
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, verbose=1)

# ==========================================
# 4. 开始暴力搜索 (Fitting)
# ==========================================
print("⏳ 电脑正在疯狂尝试各种组合... (请稍等)")
grid_search.fit(X_train, y_train)

# ==========================================
# 5. 公布结果
# ==========================================
print("\n🏆 搜索结束！")
print(f"最佳参数组合是: {grid_search.best_params_}")
print(f"最佳模型的平均准确率: {grid_search.best_score_:.2%}")

# 这一步很关键：它自动把表现最好的那个模型给你了
best_model = grid_search.best_estimator_

# 用最好的模型去最后考试
final_pred = best_model.predict(X_test)
print(f"最终考试成绩 (Test Set): {accuracy_score(y_test, final_pred):.2%}")



# ==========================================
# 1. 存档 (Save Model)
# ==========================================
# 假设 best_model 是刚才 GridSearch 跑出来的冠军模型
print("💾 正在保存模型...")

# 语法: joblib.dump(要把谁存下来, '存成什么文件名')
joblib.dump(best_model, 'my_churn_model.pkl')

print("✅ 模型已保存为 'my_churn_model.pkl'")
print("现在你可以把这个文件发给同事，或者关掉 Python 了。")

# ==========================================
# 2. 读档 (Load Model)
# ==========================================
# 模拟：假设这是第二天，或者是另一台电脑
print("\n--- 模拟第二天早上 ---")
print("📂 正在读取模型文件...")

# 语法: 变量名 = joblib.load('文件名')
loaded_model = joblib.load('my_churn_model.pkl')

print("✅ 模型加载成功！")

# ==========================================
# 3. 验证 (Verify)
# ==========================================
# 用读取回来的模型，预测几个新客户试试
# 假设来了两个新客户的数据 (特征必须和训练时一样)
# 这里为了方便，我们直接从测试集里偷两行数据
new_customers = X_test.iloc[:2]

print("\n🔮 对新客户进行预测：")
predictions = loaded_model.predict(new_customers)
probs = loaded_model.predict_proba(new_customers)

for i, pred in enumerate(predictions):
    result = "流失 (Churn)" if pred == 1 else "留存 (Stay)"
    probability = probs[i][pred] # 拿到该类别的概率
    print(f"客户 {i+1}: 预测结果是 【{result}】，概率是 {probability:.2%}")