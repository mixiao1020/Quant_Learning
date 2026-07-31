# 第四天：Lasso回归（自动筛选特征，解决共线性）
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, Ridge  # 对比学习
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
# ===== 解决中文乱码（固定写法，记住就行）=====
# === 解决中文和负号乱码（把这两行加上，终身免疫）===
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']  # 按优先级找
plt.rcParams['axes.unicode_minus'] = False
# ============================================
np.random.seed(42)

"plt.rcParams['font.sans-serif'] = ['SimHei']"
"plt.rcParams['axes.unicode_minus'] = False"

dates = pd.date_range(start = '2025-01-01',periods = 200,freq = 'D')
prices = 100 + np.cumsum(np.random.randn(200) * 0.5)
df = pd.DataFrame({'Close':prices},index = dates)

#2.构造lag1-10
for i in range (1,11):
    df[f'Lag{i}'] = df['Close'].shift(i)
df_clean = df.dropna()

X = df_clean[[f'Lag{i}' for i in range(1,11)]]
y = df_clean['Close']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.3,shuffle = False,random_state = 42)

# 3. 普通线性回归（作为基准，看看系数有多混乱）
from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(X_train, y_train)
print("===== 普通线性回归（OLS）系数（容易过拟合）=====")
print(pd.Series(lr.coef_, index=X.columns).round(4))

# 4. Lasso回归（关键！alpha 是惩罚力度，越大越狠）
lasso = Lasso(alpha=0.01, max_iter=10000)  # alpha 是惩罚系数
lasso.fit(X_train, y_train)
print("\n===== Lasso 回归系数（特征筛选）=====")
print(pd.Series(lasso.coef_, index=X.columns).round(4))

# 看看哪些系数被压成了 0
print(f"\nLasso 自动保留的特征个数: {np.sum(lasso.coef_ != 0)}")

# 5. 在测试集上评估
y_pred_lr = lr.predict(X_test)
y_pred_lasso = lasso.predict(X_test)

print("\n===== 测试集评估对比 =====")
print(f"OLS  R²: {r2_score(y_test, y_pred_lr):.4f}, RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_lr)):.4f}")
print(f"Lasso R²: {r2_score(y_test, y_pred_lasso):.4f}, RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_lasso)):.4f}")

# 6. 绘制 Lasso 系数路径图（看哪些变量先被踢出局）
alphas = np.logspace(-4, 1, 50)  # 从 0.0001 到 10
coefs = []
for a in alphas:
    lasso_temp = Lasso(alpha=a, max_iter=10000)
    lasso_temp.fit(X_train, y_train)
    coefs.append(lasso_temp.coef_)

plt.figure(figsize=(10, 6))
for i in range(10):
    plt.plot(alphas, [c[i] for c in coefs], label=f'Lag{i+1}')
plt.xscale('log')
plt.xlabel('惩罚参数 alpha（越大惩罚越重）')
plt.ylabel('回归系数')
plt.title('Lasso 变量筛选路径图（系数随惩罚增大逐渐归零）')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.savefig('lasso_path.png', dpi=300)
print("路径图已保存为 lasso_path.png，查看它就能明白哪个变量最坚挺！")