from sklearn import tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# 特征（Features） 身高(cm), 体重(kg), 鞋码(EU)，用来判断的输入数据
X = [[181, 80, 44], [177, 70, 43], [160, 60, 38], [154, 54, 37], [166, 65, 40],
     [190, 90, 47], [175, 64, 39], [177, 70, 40], [159, 55, 37], [171, 75, 42],
     [181, 85, 43]]
# 对应的性别标签（Labels），我们要预测的结果
Y = ['male', 'male', 'female', 'female', 'male', 'male', 'female', 'female',
     'female', 'male', 'male']

# 定义分类器
"""
四个分类器详解：
1️. 决策树（Decision Tree）
问题：身高 > 170cm？
    ├─ 是 → 问题：体重 > 75kg？
    │       ├─ 是 → 男性
    │       └─ 否 → 女性
    └─ 否 → 女性
2️. K近邻（KNN - K-Nearest Neighbors）
新来一个人：身高175，体重70，鞋码42
找到距离最近的 3 个"邻居"：
- 邻居1：男性
- 邻居2：男性  
- 邻居3：女性
投票结果：2票男性 vs 1票女性 → 预测为男性
n_neighbors=3：看最近的 3 个邻居投票
3️. 支持向量机（SVM - Support Vector Machine）
想象在纸上画点（男性红色，女性蓝色）
SVM 找一条"分界线"，让两边离分界线最近的点（支持向量）距离最远
4️. 朴素贝叶斯（Naive Bayes）
服从高斯分布的朴素贝叶斯
基于概率：已知身高180cm的人中，80%是男性
公式：P(男|特征) = P(特征|男) × P(男) / P(特征)
"朴素" 的原因：假设各个特征之间没有关系（实际上可能有关系，所以说是"天真的"假设）
"""
classifiers = {
    'Decision Tree': tree.DecisionTreeClassifier(),
    'KNN': KNeighborsClassifier(n_neighbors=3),
    'SVM': SVC(),
    'Naive Bayes': GaussianNB()
}

# 训练并预测
predictions = {}
for name, clf in classifiers.items():
    clf.fit(X, Y) # 用全部数据训练当前分类器
    pred = clf.predict([[190, 70, 43]])
    predictions[name] = pred[0]
    print(f"{name} 预测结果: {pred[0]}")

# 简单评估：用训练数据自身计算准确率
print("\n--- 在训练集上的准确率 ---")
best_name = None
best_acc = 0
for name, clf in classifiers.items():
    clf.fit(X, Y)
    y_pred = clf.predict(X)
    acc = accuracy_score(Y, y_pred)
    print(f"{name} 准确率: {acc:.2f}")
    if acc > best_acc:
        best_acc = acc
        best_name = name

print(f"\n最佳分类器是: {best_name} (准确率 {best_acc:.2f})")
