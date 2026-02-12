import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import requests
# ==========================================
# 1. 准备工作：生成数据 (Data Prep)
# ==========================================
# 这里的逻辑和之前一样，为了保证能跑通，我们生成模拟数据
dates = pd.date_range(start='2023-01-01', periods=100, freq='D')

# --- A. 生成股价数据 (DataFrame A) ---
np.random.seed(42)
price_path = 100 * (1 + np.random.normal(0.001, 0.02, len(dates))).cumprod()
df_stock = pd.DataFrame({'Close': price_path}, index=dates)

# 计算均线
df_stock['MA5'] = df_stock['Close'].rolling(window=5).mean()
df_stock['MA20'] = df_stock['Close'].rolling(window=20).mean()

# --- B. 生成新闻数据 (DataFrame B) ---
# 模拟每天的新闻标题。有些天是利好，有些天是利空。
headlines_pool = [
    "Revenue grew by 20% this quarter",          # 利好
    "CEO resigns amid scandal",                  # 利空
    "Product launch delayed due to bugs",        # 利空
    "Partnership announced with Google",         # 利好
    "Market is stable, waiting for fed news",    # 中性
    "Competitor launches better product"         # 利空
]
# 随机给每一天分配一个新闻
random_headlines = np.random.choice(headlines_pool, size=len(dates))
df_news = pd.DataFrame({'Headline': random_headlines}, index=dates)

# ==========================================
# 2. NLP 情感分析 (Sentiment Analysis)
# ==========================================
nltk.download('vader_lexicon', quiet=True) # 静默下载词典
sia = SentimentIntensityAnalyzer()

# 计算情感分数 (Compound Score)
df_news['Sentiment'] = df_news['Headline'].apply(lambda x: sia.polarity_scores(x)['compound'])

print("--- 数据预览 ---")
print("股价表：\n", df_stock.head(3))
print("新闻表：\n", df_news.head(3))

# ==========================================
# 3. 核心步骤：合并数据 (Data Merging)
# ==========================================
# 这就是 Pandas 最强大的功能之一：把两张表按“索引(日期)”拼在一起
# left_index=True, right_index=True 表示左右两张表都用日期对齐
df_full = pd.merge(df_stock, df_news, left_index=True, right_index=True)

# ==========================================
# 4. 策略逻辑：双重过滤 (Dual Filter)
# ==========================================
df_full['Signal'] = 0 # 初始化

# --- 逻辑 A: 技术面金叉 ---
tech_buy = (df_full['MA5'] > df_full['MA20']) & (df_full['MA5'].shift(1) < df_full['MA20'].shift(1))

# --- 逻辑 B: 基本面利好 (情感分 > 0.05) ---
fund_buy = df_full['Sentiment'] > 0.05

# --- 最终信号: 既要金叉，又要利好 (AND) ---
# 只有当两个条件都为 True 时，Signal 才设为 1
df_full.loc[tech_buy & fund_buy, 'Signal'] = 1

# ==========================================
# 5. 可视化 (Visualization)
# ==========================================
plt.figure(figsize=(12, 6))

# 画股价
plt.plot(df_full.index, df_full['Close'], label='Price', color='gray', alpha=0.5)
plt.plot(df_full.index, df_full['MA5'], label='MA5', linestyle='--')
plt.plot(df_full.index, df_full['MA20'], label='MA20', linestyle='--')

# 画出“双重确认”后的买入点
# 只画 Signal=1 的点
buy_dates = df_full[df_full['Signal'] == 1].index
buy_prices = df_full.loc[buy_dates, 'Close']

plt.scatter(buy_dates, buy_prices, marker='^', color='red', s=100, label='Dual Buy Signal', zorder=5)

plt.title('Multi-Factor Strategy: MA Golden Cross + Positive News Sentiment')
plt.legend()
plt.grid(True)
plt.show()

# 看看我们过滤掉了多少信号？
raw_gold_cross = tech_buy.sum()
final_signals = df_full['Signal'].sum()
print(f"\n📊 统计结果：")
print(f"原始金叉数量: {raw_gold_cross} 次")
print(f"双重确认后买入: {final_signals} 次")
print(f"📉 过滤掉了 {raw_gold_cross - final_signals} 次可能是'假突破'的信号！")

def send_wechat_msg(title, content):
    """
    发送微信通知
    :param title: 消息标题 (比如：今日交易信号)
    :param content: 消息内容 (比如：出现金叉！建议买入！)
    """
    # 填入你在 PushPlus 获取的 Token
    token = '4b59b9d82b6e4472891cefec3a9cbe84'

    url = 'http://www.pushplus.plus/send'
    data = {
        "token": token,
        "title": title,
        "content": content
    }

    # 发送请求
    response = requests.post(url, json=data)
    print("微信推送结果:", response.text)


# --- 模拟：在你的策略跑完后调用 ---

# 假设这是你策略算出来的结果
final_signal = 1  # 1=买, -1=卖, 0=不动

if final_signal == 1:
    msg = "🚀 老板！策略触发【买入】信号！MA5金叉且新闻利好，快冲！"
    send_wechat_msg("【量化机器人】买入提醒", msg)
elif final_signal == -1:
    msg = "🔻 警告！策略触发【卖出】信号！快跑！"
    send_wechat_msg("【量化机器人】卖出提醒", msg)
else:
    print("今天无操作，不发微信打扰老板。")