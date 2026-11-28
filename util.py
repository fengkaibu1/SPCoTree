from math import sqrt, log2, log

import numpy as np
from sklearn.datasets import make_classification
#------------------------------------------------------------
# 添加在其他函数之前
FEATURE_FUNCTIONS = {
    'linear': lambda x: ((-1)**x) * x,            # f(i) = (-1)^i * i
    'log': lambda x: ((-1)**x) * np.log(x+1),     # f(i) = (-1)^i * log(i), 加1避免log(0)
    'square': lambda x: ((-1)**x) * x**2          # f(i) = (-1)^i * i^2
}
#----------------------------------------------------------------
def create_grid(random=False, count=1, **kwargs, ):
    """Parameters:  VFDT:   delta, tau, step, restructure_interval=0!
                    DFDT:   delta, tau, delta2?, restructure interval, step
    """

    if not random or np.product([len(i) for i in kwargs.values()])<count:
        grid = [{}]
        new_grid = []
        for key in kwargs.keys():
            for entry in grid:
                for value in kwargs[key]:
                    add = entry.copy()
                    add[key] = value
                    new_grid.append(add)

            grid = new_grid.copy()
            new_grid = []
    else:
        grid = []
        while len(grid) < count:
            entry = dict()
            for key in kwargs.keys():
                entry[key] = np.random.choice(kwargs[key])
            grid.append(entry)
            grid = [dict(t) for t in {tuple(d.items()) for d in grid}]
    return grid


def add(a,b):
    a = a.copy()
    b = b.copy()
    a_s = a.shape
    b_s = b.shape
    if a_s[0] < b_s[0]:
        shape = (b_s[0] - a_s[0], a_s[1], a_s[2])
        appendix = np.zeros(shape=shape)
        a = np.append(arr=a, values=appendix, axis=0)
    a[0:b_s[0]] = a[0:b_s[0]] + b
    return a


def make_testset(n=1000, tot_f=2, start_f=2, end_f=2, test_size=1000, labels=2, steps=10, fn=lambda x: ((-1) ** x) * x):
    n_tot = n + steps * test_size
    X = np.random.choice([True, False], size=(n_tot, tot_f))

    mult = fn(np.arange(1, tot_f + 1))

    row_sums = np.sum(np.multiply(X, mult), axis=1)
    y = np.zeros_like(row_sums)
    for i in range(1, labels):
        q = np.quantile(row_sums, i / labels)
        y = y + (row_sums > q)

    # 确保y的类型是整数
    y = y.astype(int)

    np.random.shuffle(np.transpose(X))
    batch_size = int(n / steps)
    train = []
    test = []

    idx = 0

    for i in range(0, steps):
        features = min(int(np.ceil(start_f + (end_f - start_f+1) * i / steps)), end_f)

        train.append((X[idx:idx + batch_size, 0:features], y[idx:idx + batch_size]))
        idx += batch_size
        test.append((X[idx:idx + test_size, 0:features], y[idx:idx + test_size]))
        idx += test_size

    return (train, test)

def make_test_dataset_with_deletion(n=500000, tot_f=100, start_f=50, end_f=99, steps=40, test_size=5000, labels=3,
                                    fn=lambda x: ((-1) ** x) * x * x):
    """
    生成带特征删除的测试数据集

    Returns:
        train: 训练数据序列
        test: 测试数据序列
        delete: 每个步骤要删除的特征的字典
    """
    # 基础数据生成
    n_tot = n + steps * test_size
    X = np.random.choice([True, False], size=(n_tot, tot_f))

    # 计算特征权重
    mult = fn(np.arange(1, tot_f + 1))
    row_sums = np.sum(np.multiply(X, mult), axis=1)

    # 生成标签
    y = np.zeros_like(row_sums)
    for i in range(1, labels):
        q = np.quantile(row_sums, i / labels)
        y = y + (row_sums > q)

    # 确保y的类型是整数
    y = y.astype(int)

    # 分割数据并设置删除特征
    batch_size = int(n / steps)
    train = []
    test = []
    delete = {}  # 记录每个步骤要删除的特征
    idx = 0

    current_features = start_f
    for i in range(0, steps):
        # 计算要增加和删除的特征
        if i < steps * 0.75:  # 在前75%的步骤中动态变化特征
            # 随机选择一个已有特征删除
            if current_features > start_f and np.random.random() < 0.3:  # 30%的概率删除特征
                delete_feature = np.random.randint(0, current_features)
                delete[i] = delete_feature

            # 增加新特征
            features_to_add = min(2, end_f - current_features)  # 每步最多增加2个特征
            if features_to_add > 0:
                current_features += features_to_add

        # 保存训练和测试数据
        train.append((X[idx:idx + batch_size, 0:current_features], y[idx:idx + batch_size]))
        idx += batch_size
        test.append((X[idx:idx + test_size, 0:current_features], y[idx:idx + test_size]))
        idx += test_size

    return (train, test, delete)


def make_test_dataset_control(n=500000, tot_f=100, features=99, steps=40, test_size=5000, labels=3,
                              fn=lambda x: ((-1) ** x) * x * x):
    """
    生成控制组数据集 - 所有特征从一开始就存在

    Parameters:
        n: 训练样本总数
        tot_f: 总特征数
        features: 使用的特征数(固定不变)
        steps: 数据分块数
        test_size: 测试集大小
        labels: 类别数
        fn: 特征权重函数

    Returns:
        tuple: (train, test) 训练集和测试集序列
    """
    # 基础数据生成
    n_tot = n + steps * test_size
    X = np.random.choice([True, False], size=(n_tot, tot_f))

    # 计算特征权重
    mult = fn(np.arange(1, tot_f + 1))
    row_sums = np.sum(np.multiply(X, mult), axis=1)

    # 生成标签
    y = np.zeros_like(row_sums)
    for i in range(1, labels):
        q = np.quantile(row_sums, i / labels)
        y = y + (row_sums > q)

    # 分割数据
    batch_size = int(n / steps)
    train = []
    test = []
    idx = 0

    # 这里不同于原始数据集,features数量保持不变
    for i in range(0, steps):
        train.append((X[idx:idx + batch_size, 0:features], y[idx:idx + batch_size]))
        idx += batch_size
        test.append((X[idx:idx + test_size, 0:features], y[idx:idx + test_size]))
        idx += test_size

    return (train, test)



def mk_data(n, labels = 2, drift = True, steps = 20, test_size = 5000, start_features = 10, tot_features = 20):


    def cdrift(i, n, sign=1):
        return sign * ((2 * i / n) - 1)

    n_tot = n + test_size * steps
    X = np.random.choice([True, False], size=(n_tot, tot_features))

    if drift:
        drift_c = np.arange(0, tot_features)[
            np.random.choice(range(0, tot_features), size=(int(tot_features / 3)), replace=False)]
        c = len(drift_c)
        X_f = X * 1.
        rng = np.arange(0, n_tot).reshape((n_tot, 1)).repeat(c, axis=1)
        X_f[:, drift_c] = cdrift(rng, n_tot, np.random.choice([1, -1], size=(1, c)))

    else:
        X_f = X

    mult = np.arange(1, tot_features + 1)
    mult[np.arange(1, tot_features, 2)] *= -1
    row_sums = np.sum(np.multiply(X_f, mult), axis=1)

    train = []
    test = []
    idx = 0
    batch_size = int(n / steps)
    for i in range(0, steps):
        row_sums_now = row_sums[idx:idx + batch_size + test_size]

        y = np.zeros_like(row_sums_now, dtype=np.int)
        for i in range(1, labels):
            q = np.quantile(row_sums_now, i / labels)
            y = y + (row_sums_now > q)

        features = min(int(start_features + (tot_features - start_features) * i / (steps * .75)), tot_features)

        train.append((X[idx:idx + batch_size, 0:features], y[0:batch_size]))
        idx += batch_size
        test.append((X[idx:idx + test_size, 0:features], y[batch_size:]))
        idx += test_size

    return (train, test)


def make_testset2(n=100, m=2, labels=2, drift=False):
    def cdrift(i, n, sign=1):
        return sign * ((2 * i / n) - 1)

    X = np.random.choice([True, False], size=(n, m))

    if drift:
        drift_c = np.arange(0, m)[np.random.choice(range(0, m), size=(int(m / 3)), replace=False)]
        c = len(drift_c)
        X_f = X * 1.
        rng = np.arange(0, n).reshape((n, 1)).repeat(c, axis=1)
        X_f[:, drift_c] = cdrift(rng, n, np.random.choice([1, -1], size=(1, c)))

    else:
        X_f = X



    mult = np.arange(1, m + 1)
    mult[np.arange(1, m, 2)] *= -1

    row_sums = np.sum(np.multiply(X_f, mult), axis=1)
    y = np.zeros_like(row_sums, dtype=np.int)
    for i in range(1, labels):
        q = np.quantile(row_sums, i / labels)
        y = y + (row_sums > q)
    return (X, y)

def entropy(counts):
    if counts.sum() == 0:
        return 0
    p = np.divide(counts, counts.sum())
    # replace 0 with 1 to avoid log(0), no difference because log(1)=0
    p[p == 0.0] = 1
    return np.sum(-p * np.log2(p.astype(np.float64)))


def information_gain(lhs, rhs):
        # vectors of values
        l = np.sum(lhs)
        r = np.sum(rhs)
        both = l + r
        child_entropy = l / both * entropy(lhs) + r / both * entropy(rhs)
        return entropy(lhs+rhs) - child_entropy


def matrix_information_gain(n_ijk):

    # calculate entropy of parents
    par_counts = n_ijk[0, :, :].sum(axis=0)
    par_entropy = entropy(par_counts)

    # children counts to percentage and then entropies
    sums = n_ijk.sum(axis=2)[:, :, None]
    p = np.divide(n_ijk, sums, out=np.zeros(n_ijk.shape), where=sums != 0)
    p[p == 0] = 1

    # calculate entropies of each leaf and their weighted average
    if n_ijk[0, :, :].sum() == 0:
        return np.zeros(shape=(n_ijk.shape[0]))
    entropies = np.multiply(
        np.sum(np.multiply(-p, np.log2(p)), axis=2),
        np.divide(n_ijk.sum(axis=2), n_ijk[0, :, :].sum())
    ).sum(axis=1)
    return np.subtract(par_entropy, entropies)


def hoeffding_bound(label_count, delta, n):
    # range: log(#labels)
    if n==0: return float("inf")
    return sqrt((log2(label_count)**2) * log(1 / delta) / (2 * n))
