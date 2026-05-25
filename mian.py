import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, classification_report, roc_curve

plt.rcParams['font.sans-serif'] = ['SimHei']

print("=== Adult Census Income 数据集预测模型 ===")
print("使用训练集: adult.data")
print("使用测试集: adult.test (独立测试集)")

# 1. 读取训练数据
print("\n1. 读取训练数据...")
train_path = r"D:\python\机器学习期末作业\adult.data"
train_df = pd.read_csv(train_path, header=None)

# 设置列名
columns = [
    'age', 'workclass', 'fnlwgt', 'education', 'education.num',
    'marital.status', 'occupation', 'relationship', 'race', 'sex',
    'capital.gain', 'capital.loss', 'hours.per.week', 'native.country', 'income'
]
train_df.columns = columns

# 2. 读取测试数据
print("2. 读取测试数据...")
test_path = r"D:\python\机器学习期末作业\adult.test"
test_df = pd.read_csv(test_path, header=None, skiprows=1)  # skiprows=1 跳过第一行说明
test_df.columns = columns

print(f"训练集大小: {train_df.shape}")
print(f"测试集大小: {test_df.shape}")


# 3. 数据预处理函数
def preprocess_data(df):
    """预处理数据函数"""
    df = df.copy()

    # 去除空格
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].str.strip()

    # 处理目标变量
    df['income'] = df['income'].str.strip()

    # 处理测试集中可能存在的点号
    df['income'] = df['income'].str.replace('.', '', regex=False)

    # 创建目标变量
    df.loc[df['income'].str.contains('>50K'), 'target'] = 1
    df.loc[df['income'].str.contains('<=50K'), 'target'] = 0

    # 删除原始income列
    if 'income' in df.columns:
        df = df.drop(columns='income')

    # 处理缺失值
    df = df.replace('?', np.nan)
    df = df.dropna()

    return df


# 4. 预处理训练集和测试集
print("\n3. 预处理数据...")
train_df = preprocess_data(train_df)
test_df = preprocess_data(test_df)

print(f"预处理后训练集大小: {train_df.shape}")
print(f"预处理后测试集大小: {test_df.shape}")

# 5. 数据探索性分析
print("\n4. 数据探索性分析...")

print(f"\n训练集目标变量分布:")
train_target_dist = train_df['target'].value_counts()
print(train_target_dist)
print(f"训练集正负样本比例: {train_target_dist[1] / len(train_df):.2%} : {train_target_dist[0] / len(train_df):.2%}")

print(f"\n测试集目标变量分布:")
test_target_dist = test_df['target'].value_counts()
print(test_target_dist)
print(f"测试集正负样本比例: {test_target_dist[1] / len(test_df):.2%} : {test_target_dist[0] / len(test_df):.2%}")

# 6. 特征工程
print("\n5. 特征工程...")
num_columns = ['age', 'fnlwgt', 'education.num', 'capital.gain', 'capital.loss', 'hours.per.week']
cat_columns = ['workclass', 'education', 'marital.status', 'occupation', 'relationship', 'race', 'sex',
               'native.country']
target_column = 'target'

# 确保数值列是数值类型
for col in num_columns:
    train_df[col] = pd.to_numeric(train_df[col])
    test_df[col] = pd.to_numeric(test_df[col])

# 对训练集进行独热编码
print("对训练集进行独热编码...")
train_encode_df = pd.get_dummies(train_df, columns=cat_columns)

# 对测试集进行独热编码（使用与训练集相同的列）
print("对测试集进行独热编码（对齐特征）...")
test_encode_df = pd.get_dummies(test_df, columns=cat_columns)

# 确保训练集和测试集的特征对齐
print("对齐训练集和测试集特征...")
train_features = train_encode_df.drop(columns=target_column).columns
test_features = test_encode_df.drop(columns=target_column).columns

# 添加测试集有但训练集没有的特征（设为0）
for col in test_features:
    if col not in train_features:
        train_encode_df[col] = 0

# 添加训练集有但测试集没有的特征（设为0）
for col in train_features:
    if col not in test_features:
        test_encode_df[col] = 0

# 按训练集的顺序重新排列测试集特征
train_encode_df = train_encode_df.reindex(sorted(train_encode_df.columns), axis=1)
test_encode_df = test_encode_df.reindex(sorted(test_encode_df.columns), axis=1)

# 分割特征和目标
train_x = train_encode_df.drop(columns=target_column)
train_y = train_encode_df[target_column].values

test_x = test_encode_df.drop(columns=target_column)
test_y = test_encode_df[target_column].values

print(f"训练集特征形状: {train_x.shape}")
print(f"测试集特征形状: {test_x.shape}")

# 7. 数据标准化
print("\n6. 数据标准化...")
# 只在训练集上计算统计量
scaler_mean = train_x[num_columns].mean()
scaler_std = train_x[num_columns].std()
scaler_std = scaler_std.replace(0, 1)  # 防止除以0

# 标准化训练集
train_x_num_normalized = (train_x[num_columns] - scaler_mean) / scaler_std
train_x = train_x.drop(columns=num_columns)
train_x = pd.concat([train_x, train_x_num_normalized], axis=1)

# 用训练集的统计量标准化测试集
test_x_num_normalized = (test_x[num_columns] - scaler_mean) / scaler_std
test_x = test_x.drop(columns=num_columns)
test_x = pd.concat([test_x, test_x_num_normalized], axis=1)

# 转换为numpy数组
train_x = train_x.values
test_x = test_x.values

# 8. 模型训练
print("\n7. 模型训练...")
lr = SGDClassifier(
    loss='log_loss',
    max_iter=1000,
    random_state=42,
    tol=1e-3,
    learning_rate='optimal',
    class_weight='balanced'  # 处理类别不平衡
)
lr.fit(train_x, train_y)
print("模型训练完成！")

# 9. 模型评估
print("\n8. 模型评估...")

# 训练集表现
train_pred = lr.predict(train_x)
train_accuracy = lr.score(train_x, train_y)
print(f"训练集准确率: {train_accuracy:.4f}")

# 测试集表现
test_pred_proba = lr.predict_proba(test_x)[:, 1]
test_pred_labels = lr.predict(test_x)
test_accuracy = lr.score(test_x, test_y)

print("\n" + "=" * 60)
print("独立测试集评估结果".center(60))
print("=" * 60)
print(f"\n测试集准确率: {test_accuracy:.4f}")
print(f"ROC AUC Score: {roc_auc_score(test_y, test_pred_proba):.4f}")

print("\n详细分类报告:")
print(classification_report(test_y, test_pred_labels, target_names=['<=50K', '>50K']))

# 10. 模型对比（训练集分割 vs 独立测试集）
print("\n" + "=" * 60)
print("模型验证方式对比".center(60))
print("=" * 60)
print(f"使用训练集分割验证: 测试集来自训练集的划分")
print(f"使用独立测试集验证: 测试集完全独立，更具说服力")
print(f"\n独立测试集样本数: {len(test_y)}")
print(f"正样本(>50K)比例: {(test_y == 1).sum() / len(test_y):.2%}")

# 11. 特征重要性分析
print("\n" + "=" * 60)
print("Top 10 特征重要性".center(60))
print("=" * 60)

# 获取特征名称
feature_names = train_encode_df.drop(columns=target_column).columns.tolist()

# 使用模型系数作为特征重要性
if hasattr(lr, 'coef_'):
    coefficients = np.abs(lr.coef_[0])
    top_indices = np.argsort(coefficients)[-10:][::-1]

    print("\nTop 10 最重要特征:")
    for i, idx in enumerate(top_indices, 1):
        if idx < len(feature_names):
            print(f"{i:2d}. {feature_names[idx]:30s} : {coefficients[idx]:.4f}")

# 12. 绘制评估图表
print("\n9. 生成评估图表...")
fig, axes = plt.subplots(2, 2, figsize=(15,12))

# 1. 混淆矩阵
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(test_y, test_pred_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['<=50K', '>50K'])
disp.plot(ax=axes[0, 0], cmap='Blues')
axes[0, 0].set_title('混淆矩阵')

# 2. PR曲线
precision, recall, _ = precision_recall_curve(test_y, test_pred_proba)
axes[0, 1].plot(recall, precision)
axes[0, 1].set_xlabel('召回率 (Recall)')
axes[0, 1].set_ylabel('精确率 (Precision)')
axes[0, 1].set_title('精确率-召回率曲线 (PR Curve)')
axes[0, 1].grid(True)

# 3. ROC曲线
fpr, tpr, _ = roc_curve(test_y, test_pred_proba)
roc_auc = roc_auc_score(test_y, test_pred_proba)
axes[1, 0].plot(fpr, tpr, label=f'ROC曲线 (AUC = {roc_auc:.3f})')
axes[1, 0].plot([0, 1], [0, 1], 'k--', label='随机猜测')
axes[1, 0].set_xlabel('假正率 (False Positive Rate)')
axes[1, 0].set_ylabel('真正率 (True Positive Rate)')
axes[1, 0].set_title('ROC曲线')
axes[1, 0].legend()
axes[1, 0].grid(True)

# 4. 预测概率分布
axes[1, 1].hist(test_pred_proba[test_y == 0], bins=30, alpha=0.5, label='<=50K', color='blue')
axes[1, 1].hist(test_pred_proba[test_y == 1], bins=30, alpha=0.5, label='>50K', color='red')
axes[1, 1].set_xlabel('预测概率 (>50K)')
axes[1, 1].set_ylabel('频数')
axes[1, 1].set_title('预测概率分布')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.suptitle('Adult Census Income 数据集预测模型评估', fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

# 13. 项目总结
print("\n" + "=" * 70)
print("项目总结报告".center(70))
print("=" * 70)

print(f"""
项目概述：
------------
本项目基于Adult Census Income数据集，构建了一个用于预测个人年收入是否超过5万美元的
机器学习模型。使用了独立的训练集和测试集进行模型开发和验证。

数据概况：
------------
• 训练集样本数: {len(train_df):,}
• 测试集样本数: {len(test_df):,}
• 特征总数（编码后）: {train_x.shape[1]:,}
• 正样本比例（训练集）: {(train_y == 1).sum() / len(train_y):.2%}
• 正样本比例（测试集）: {(test_y == 1).sum() / len(test_y):.2%}

模型表现：
------------
• 训练集准确率: {train_accuracy:.2%}
• 独立测试集准确率: {test_accuracy:.2%}
• ROC AUC分数: {roc_auc_score(test_y, test_pred_proba):.2%}

关键发现：
------------
1. 数据集存在明显的类别不平衡问题
2. 使用独立测试集验证，模型具有良好的泛化能力
3. 模型对高收入人群的识别能力有待提高

模型优势：
------------
✓ 使用独立测试集，避免数据泄露
✓ 处理了类别不平衡问题
✓ 进行了完整的特征工程和预处理
✓ 提供了全面的评估指标和可视化

应用价值：
------------
此模型可用于：
• 金融机构的信用评估
• 人力资源的薪资预测
• 社会经济学研究
• 个性化职业规划建议
""")