import joblib
import pandas as pd
import numpy as np

# ==========================================
# 1. 复活模型 (Load)
# ==========================================
print("📂 正在加载模型...")
try:
    # 确保你的 .pkl 文件在当前目录下，或者改成绝对路径
    model = joblib.load('my_churn_model.pkl')
    print("✅ 模型加载成功！")
except FileNotFoundError:
    print("❌ 找不到 'my_churn_model.pkl' 文件，请确认文件路径正确！")
    exit()

# ==========================================
# 2. 准备新数据 (New Data) - 已修复
# ==========================================
# 这里的 Key 必须和训练后的列名完全一致
# 报错提示我们：模型想要 'Partner_Yes'，不认识 'Partner'
# 报错还提示：模型不认识 'TechSupport' (说明这个模型是没加该特征前训练的)

data_dict = {
    'Tenure': [12],  # 入网时长
    'MonthlyCharges': [50],  # 月租

    # --- 修复点 A: 修改列名 ---
    # 训练时用了 get_dummies，所以 'Partner' 变成了 'Partner_Yes'
    'Partner_Yes': [1],  # 1代表有伴侣

    # 训练时的 Contract 变成了这两列
    'Contract_One year': [0],
    'Contract_Two year': [0],

    # --- 修复点 B: 删除多余特征 ---
    # 报错说 'TechSupport_Yes' 是 unseen (没见过的)，所以这里不要写它
    # 'TechSupport_Yes': [0]
}

new_customer = pd.DataFrame(data_dict)

# ==========================================
# 3. 核心修复：自动对齐 (Auto-Align)
# ==========================================
# 这步是"防报错"的终极绝招！
# 它会自动检查模型需要什么列：
# 1. 如果你给多了(比如 TechSupport)，它自动删掉。
# 2. 如果你给少了(比如忘了写 Contract)，它自动补 0。

if hasattr(model, 'feature_names_in_'):
    # 获取模型“记忆中”的列名标准列表
    expected_columns = model.feature_names_in_

    # 强制让新数据和标准列表保持一致
    # fill_value=0 表示如果缺了什么列，就默认填 0
    final_data = new_customer.reindex(columns=expected_columns, fill_value=0)
    print("✅ 数据列名已自动对齐。")
else:
    final_data = new_customer
    print("⚠️ 警告：该模型版本较老，无法自动对齐列名，请确保字典 Key 完全正确。")

# ==========================================
# 4. 预测 (Predict)
# ==========================================
print("\n🔮 预测结果：")

try:
    # 预测类别
    prediction = model.predict(final_data)[0]
    # 预测概率
    probability = model.predict_proba(final_data)[0][1]

    if prediction == 1:
        print(f"⚠️ 结果：流失 (Churn) | 概率: {probability:.1%}")
    else:
        print(f"✅ 结果：留存 (Stay)  | 流失概率仅: {probability:.1%}")

except Exception as e:
    print(f"❌ 还是报错了，原因：{e}")
    print("请检查上面 data_dict 里的列名是否拼写错误。")