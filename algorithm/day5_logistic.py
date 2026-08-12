import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,classification_report,roc_auc_score,roc_curve
# === 解决中文和负号乱码（把这两行加上，终身免疫）===
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']  # 按优先级找
plt.rcParams['axes.unicode_minus'] = False
# ============================================
np.random.seed(42)

#1.生成数据
dates = pd.date_range(start='2025-01-01',periods=200,freq='D')
prices = 100+np.cumsum(np.random.randn(200)*0.5)
df = pd.DataFrame({'Close':prices},index= dates)

#2.构造特征lag1-5
for i in range(1,6):
    df[f'Lag{i}'] = df['Close'].shift(i)
df_clean = df.dropna()

#3.构造目标变量y：如果今天收盘价大于昨天收盘价，就涨1，否则跌0
#注意因为是预测未来，这里用shift（-1）来把明天的涨跌作为今天目标
df_clean['Target'] = (df_clean['Close'].shift(-1) > df_clean['Close']).astype(int)
df_clean = df_clean.dropna()  # 删除最后一行，因为最后一天没有明天的涨跌

X = df_clean[[f'Lag{i}' for i in range(1,6)]]
y = df_clean['Target']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,shuffle=False,random_state=42)

model = LogisticRegression(C=1.0, max_iter=1000,solver='lbfgs')
model.fit(X_train, y_train)
y_pred_prob = model.predict_proba(X_test)[:,1]  # 预测概率
y_pred = model.predict(X_test)  # 预测结果

# 混淆矩阵
print("\n===== 混淆矩阵 (Confusion Matrix) =====")
print(confusion_matrix(y_test, y_pred))

# 分类报告（精确率、召回率、F1-score）
print("\n===== 分类报告 =====")
print(classification_report(y_test, y_pred, target_names=['跌', '涨']))

# AUC（面积越大，模型区分涨跌的能力越强，0.5 是随机猜）
auc = roc_auc_score(y_test, y_pred_prob)
print(f"\nAUC (ROC曲线下面积): {auc:.4f}")

# 画 ROC 曲线
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'Logistic (AUC = {auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测 (AUC=0.5)')
plt.xlabel('假正率 (False Positive Rate)')
plt.ylabel('真正率 (True Positive Rate)')
plt.title('ROC 曲线——衡量模型对涨跌的区分能力')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('roc_curve.png', dpi=300)
print("ROC 曲线已保存为 roc_curve.png")