import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd

# 1. 第一次运行需要下载词典 (只需运行一次)
print("📥 正在下载 VADER 情感词典...")
nltk.download('vader_lexicon')

# 2. 初始化打分器
sia = SentimentIntensityAnalyzer()

# 3. 模拟一些财经新闻标题
news_data = {
    'Date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
    'Headline': [
        "Apple announces record-breaking profits for Q4",  # 显而易见的利好
        "Supply chain issues cause delays for iPhone 16",  # 利空
        "Apple stock remains stable amid market volatility", # 中性
        "New lawsuit filed against Apple regarding privacy", # 利空
        "Analysts upgrade Apple target price to $200"      # 利好
    ]
}

df_news = pd.DataFrame(news_data)

# 4. 核心魔法：计算情感分数
# 我们定义一个简单的函数，输入一句话，返回一个分数
def get_sentiment(text):
    return sia.polarity_scores(text)['compound']

# Apply: 把这个函数应用到每一行的 Headline 上
df_news['Sentiment_Score'] = df_news['Headline'].apply(get_sentiment)

# 5. 生成交易信号 (策略逻辑)
# 逻辑：如果分数 > 0.05 算利好(1)，< -0.05 算利空(-1)，中间算震荡(0)
df_news['News_Signal'] = 0
df_news.loc[df_news['Sentiment_Score'] > 0.05, 'News_Signal'] = 1
df_news.loc[df_news['Sentiment_Score'] < -0.05, 'News_Signal'] = -1

print("\n" + "="*40)
print("📰 新闻情感分析结果")
print("="*40)
print(df_news)