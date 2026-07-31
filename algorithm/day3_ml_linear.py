# 第三天：机器学习入门 - 用线性回归预测股价趋势
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 导入机器学习核心库
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# 设置随机种子（保证结果可复现）
np.random.seed(42)
# 1. 生成模拟时间序列数据（沿用昨天的逻辑）
dates = pd.date_range(start='2025-01-01', periods=100, freq='D')
prices = 100 + np.cumsum(np.random.randn(100) * 0.5)
df = pd.DataFrame({'Close': prices}, index=dates)

# 2. 核心操作：构造特征（X）和目标（y）
# 我们要用前3天的价格（t-3, t-2, t-1）去预测当天的价格（t）
# 方法：在数据框里创建三列新数据，把数据“向后平移”3天
df['Lag1'] = df['Close'].shift(1)   # 前1天的价格
df['Lag2'] = df['Close'].shift(2)   # 前2天的价格
df['Lag3'] = df['Close'].shift(3)   # 前3天的价格
print("数据框前5行：")
print(df.head(5))  # 打印前5行，查看新特征列

# 3. 删除含有空值（NaN）的行（因为前3行凑不齐特征，没法预测）
df_clean = df.dropna()


# 4. 定义 X（特征）和 y（目标）
# 特征：Lag1, Lag2, Lag3 这三列；目标：Close（当天价格）
X = df_clean[['Lag1', 'Lag2', 'Lag3']]  # 注意：这里是双括号，表示取多列
y = df_clean['Close']

print(f"特征矩阵 X 的形状: {X.shape}")  # 应该输出 (97, 3)，因为丢了3行
print(f"目标向量 y 的形状: {y.shape}")

# 5. 拆分数据集（训练集 70%，测试集 30%）
# 注意：时间序列数据最好按顺序切分，不能打乱顺序！这里用 shuffle=False
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=False, random_state=42)

print(f"训练集大小: {X_train.shape[0]} 天")
print(f"测试集大小: {X_test.shape[0]} 天")

# 6. 创建线性回归模型（这只是个空壳子）
model = LinearRegression()

# 7. 训练模型（用训练集数据去拟合出一条最佳直线）
print("\n正在训练模型...")
model.fit(X_train, y_train)

# 8. 在测试集上做预测（模型没见过的数据）
y_pred = model.predict(X_test)

# 9. 看看到底学出了个什么公式？

# ===== 解决中文乱码（固定写法，记住就行）=====
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False   # 解决负号 '-' 显示为方块的问题
# ============================================


print("\n===== 模型参数（回归系数）=====")
print(f"截距 (Intercept): {model.intercept_:.4f}")
print(f"系数 (Coefficients): {model.coef_}")
print(f"公式: y = {model.coef_[0]:.4f}*Lag1 + {model.coef_[1]:.4f}*Lag2 + {model.coef_[2]:.4f}*Lag3 + {model.intercept_:.4f}")


# 10. 计算评估指标
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n===== 模型在测试集上的表现 =====")
print(f"R² (决定系数): {r2:.4f}")  # 越接近 1 越好，代表模型解释了 多少% 的波动
print(f"均方根误差 RMSE: {rmse:.4f}")  # 代表平均预测偏差多少元

# 11. 可视化：画出真实值与预测值的对比
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test, label='真实价格', color='blue', linewidth=1.5)
plt.plot(y_test.index, y_pred, label='预测价格', color='red', linestyle='--', linewidth=1.5)
plt.legend()
plt.title('机器学习线性回归：真实价格 vs 预测价格', fontsize=14)
plt.xlabel('日期')
plt.ylabel('价格（元）')
plt.grid(True, alpha=0.3)
plt.show()

# 挑战你的猜想：验证多重共线性
# 1. 构造 Lag1 到 Lag10
for i in range(1, 11):
    df[f'Lag{i}'] = df['Close'].shift(i)
df_large = df.dropna()

X_large = df_large[[f'Lag{i}' for i in range(1, 11)]]
y_large = df_large['Close']

# 2. 计算特征之间的相关系数矩阵（看看它们是不是长得太像了）
import seaborn as sns
plt.figure(figsize=(10, 8))
corr_matrix = X_large.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Lag1~Lag10 的特征相关性热力图（如果颜色越红，共线性越严重）')
plt.show()

# 3. 用这10个特征重新训练模型，看看系数会发生什么剧烈变化
model_large = LinearRegression()
model_large.fit(X_large, y_large)
print("\n===== 加入 Lag1~Lag10 后的回归系数 =====")
print(model_large.coef_)
# 你会发现这些系数开始疯狂跳动，甚至出现正负交替，这就是多重共线性的症状！