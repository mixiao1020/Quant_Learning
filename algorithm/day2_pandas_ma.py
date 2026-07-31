# 第二天：用Pandas处理时间序列，批量计算移动平均线

# 1. 导入三大工具包
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 2. 生成模拟数据（假设这是某只股票100天的收盘价）
# 设置随机种子，保证你运行的结果和我一致
np.random.seed(42)

"np.random.seed(42)"
# 生成从2025年1月1日开始的100个交易日
dates = pd.date_range(start='2025-01-01', periods=100, freq='D')

"dates = pd.date_range(start='2025-01-01',periods=100,freq='D')"
# 生成一个“随机游走”的价格序列（从100元开始，每天微幅波动）
prices = 100 + np.cumsum(np.random.randn(100) * 0.5)

"prices = 100 + np.cumsum(np.random.randn(100) * 0.5)"
# 3. 创建Pandas的核心数据结构：DataFrame（数据表格）
# 把日期设为索引（行标签），把价格放在一列里，列名为 'Close'
df = pd.DataFrame({'Close': prices}, index=dates)
"df = pd.DataFrame({'Close':prices},index=dates)"

# 4. 批量计算移动平均线（这就是Pandas的魔法！）
# rolling(窗口).mean() 会自动计算过去N天的平均值
df['MA5'] = df['Close'].rolling(window=5).mean()   # 5日均线
df['MA20'] = df['Close'].rolling(window=20).mean() # 20日均线
"df['MA5'] = df['Close'].rolling(window=5).mean()"

# 5. 看看表格长什么样（打印最后10行）
print("===== 数据表的后10行 =====")
print(df.tail(10))

# 6. 打印一个统计摘要
print("\n===== 数据统计摘要 =====")
print(df.describe())

# ===== 解决中文乱码（固定写法，记住就行）=====
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False   # 解决负号 '-' 显示为方块的问题
# ============================================


# 7. 把收盘价和两条均线画在一张图上
plt.figure(figsize=(12, 6))  # 设置图片大小（宽12，高6）

# 画三条线：'Close'是蓝色，'MA5'是橙色，'MA20'是绿色
plt.plot(df.index, df['Close'], label='收盘价', color='blue', linewidth=1)
plt.plot(df.index, df['MA5'], label='5日均线', color='orange', linestyle='--', linewidth=1.5)
plt.plot(df.index, df['MA20'], label='20日均线', color='green', linestyle='-.', linewidth=1.5)

# 添加图例和标题
plt.legend()
plt.title('模拟股票价格与移动平均线', fontsize=14)
plt.xlabel('日期')
plt.ylabel('价格（元）')
plt.grid(True, alpha=0.3)  # 加个浅色网格，方便看数据

# 显示图片（会弹出一个新窗口）
plt.show()