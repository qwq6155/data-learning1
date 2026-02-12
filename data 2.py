import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

# ==========================================
# 第一步：数据加载 (Data Loading)
# ==========================================
print("--- 1. 正在生成模拟数据... ---")

# 模拟 CSV 文件内容
csv_data = """
OrderID,Date,Product,Category,Price,Quantity,City
1001,2023-01-01,Apple,Fruit,5.0,10,Beijing
1002,2023-01-02,Milk,Dairy,12.5,5,Shanghai
1003,2023-01-02,,Fruit,5.0,20,Beijing
1004,2023-01-03,Bread,Bakery,7.0,,Shenzhen
1005,2023-01-03,Apple,Fruit,5.0,15,Shanghai
1006,2023-01-04,Banana,Fruit,3.5,10,Beijing
1007,2023-01-05,Water,Beverage,2.0,50,
1008,2023-01-05,Milk,Dairy,12.5,8,Shanghai
1009,2023-01-06,Bread,Bakery,7.0,20,Shenzhen
1010,2023-01-07,Banana,Fruit,3.5,20,Beijing
"""

# 读取数据
df = pd.read_csv(io.StringIO(csv_data))
print("原始数据预览：")
print(df.head())
print("\n" + "="*30 + "\n")


# ==========================================
# 第二步：数据清洗与特征工程 (Cleaning & Feature Engineering)
# ==========================================
print("--- 2. 正在清洗数据... ---")
df_clean = df.copy()

# 1. 处理缺失值 (Missing Values)
# 策略：数量缺失直接删除，其他缺失填 Unknown
df_clean = df_clean.dropna(subset=['Quantity'])
df_clean['Product'] = df_clean['Product'].fillna('Unknown')
df_clean['City'] = df_clean['City'].fillna('Unknown')

# 2. 类型转换 (Type Conversion)
# 把字符串日期变成真正的 datetime 对象
df_clean['Date'] = pd.to_datetime(df_clean['Date'])

# 3. 特征工程 (Create New Columns)
# 计算总销售额
df_clean['Sales'] = df_clean['Price'] * df_clean['Quantity']
# 提取时间特征：月份和星期几
df_clean['Month'] = df_clean['Date'].dt.month_name()
df_clean['DayOfWeek'] = df_clean['Date'].dt.day_name()

print("清洗后的数据预览：")
print(df_clean[['Date', 'Product', 'Sales', 'City', 'DayOfWeek']].head())
print("\n" + "="*30 + "\n")


# ==========================================
# 第三步：数据分析 (Analysis)
# ==========================================
print("--- 3. 正在进行聚合分析... ---")

# 分析 1：哪个城市卖得最好？(Group by City)
city_sales = df_clean.groupby('City')['Sales'].sum().sort_values(ascending=False)
print("各城市销售总额排名：")
print(city_sales)

# 分析 2：哪天卖得最好？(Time Series Analysis)
daily_sales = df_clean.groupby('Date')['Sales'].sum()

print("\n" + "="*30 + "\n")


# ==========================================
# 第四步：数据可视化 (Visualization)
# ==========================================
print("--- 4. 正在生成图表... ---")

# 设置画布大小：宽12，高5，包含两个子图 (1行2列)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- 图表 1：各城市销售额对比 (柱状图) ---
# 使用 Seaborn 绘制
# 注意：这里加了 hue='City' 和 legend=False 来消除 FutureWarning
sns.barplot(
    x='City',
    y='Sales',
    data=city_sales.reset_index(),
    hue='City',
    legend=False,
    palette='viridis',
    ax=axes[0]  # 画在左边
)
axes[0].set_title('Total Sales by City')
axes[0].set_xlabel('City')
axes[0].set_ylabel('Sales Amount ($)')

# --- 图表 2：每日销售趋势 (折线图) ---
# 使用 Matplotlib 绘制
axes[1].plot(daily_sales.index, daily_sales.values, marker='o', linestyle='-', color='b')
axes[1].set_title('Daily Sales Trend')
axes[1].set_xlabel('Date')
axes[1].set_ylabel('Sales Amount ($)')
axes[1].grid(True) # 加网格
# 旋转 x 轴日期标签，防止重叠
axes[1].tick_params(axis='x', rotation=45)

# 自动调整布局，防止标签重叠
plt.tight_layout()

# 显示图表
plt.show()

print("✅ 分析完成！图表已生成。")
