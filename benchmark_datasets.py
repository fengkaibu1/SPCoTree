import warnings

import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import MinMaxScaler

BASE_SEED = 42

DATASET_GROUPS = {
    'Mixed-Feature Complexity': ['simple_mixed', 'medium_mixed', 'complex_mixed'],
    'Concept Drift': ['sea_concepts', 'hyperplane_drift', 'weather_forecast',
                      'electricity_market', 'airlines_dataset', 'credit_fraud_dataset'],
    'Distribution Robustness': ['simple_longtail', 'mixed_longtail', 'dynamic_longtail'],
}
DATASET_NAMES = [name for group in DATASET_GROUPS.values() for name in group]


def river_available():
    try:
        from river.datasets import synth
        return True
    except ImportError:
        return False


class DatasetGenerator:
    def __init__(self, seed=BASE_SEED, sample_limit=18000, dynamic_longtail_batches=None, verbose=False):
        self.seed = seed
        self.seed_offset = seed - BASE_SEED
        self.sample_limit = sample_limit
        self.dynamic_longtail_batches = dynamic_longtail_batches
        self.verbose = verbose
        np.random.seed(seed)

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def generate(self, name):
        if name not in DATASET_NAMES:
            raise ValueError(f"未知数据集 {name!r}，可选：{DATASET_NAMES}")
        return getattr(self, f'_generate_{name}')()

    def generate_all(self, names=None):
        names = DATASET_NAMES if names is None else list(names)
        return {name: self.generate(name) for name in names}

    def _convert_to_streaming_format(self, X, y, batch_size=1000):
        n_batches = len(X) // batch_size
        train_stream, test_stream = [], []

        for i in range(n_batches):
            start = i * batch_size
            end = min((i + 1) * batch_size, len(X))

            batch_X = X[start:end]
            batch_y = y[start:end]

            split = int(0.8 * len(batch_X))
            train_stream.append((batch_X[:split], batch_y[:split]))
            test_stream.append((batch_X[split:], batch_y[split:]))

        return train_stream, test_stream

    def _create_mixed_features(self, X, binary_cols=None, categorical_cols=None):
        X = X.copy()
        if binary_cols:
            for col in binary_cols:
                X[:, col] = (X[:, col] > np.median(X[:, col])).astype(int)
        if categorical_cols:
            for col in categorical_cols:
                levels = 3 + (col % 3)
                quantiles = np.linspace(0, 1, levels + 1)
                thresholds = np.quantile(X[:, col], quantiles[1:-1])
                X[:, col] = np.clip(np.searchsorted(thresholds, X[:, col]),
                                    0, levels - 1)
        return X

    def _generate_simple_mixed(self):
        self._log("生成数据集：simple_mixed")
        X, y = make_classification(
            n_samples=15000, n_features=8, n_classes=2, n_informative=6,
            n_redundant=1, n_clusters_per_class=1, class_sep=1.2, random_state=42 + self.seed_offset
        )
        X = self._create_mixed_features(X, binary_cols=[0, 1], categorical_cols=[2, 3])
        return self._convert_to_streaming_format(X, y, batch_size=750)

    def _generate_medium_mixed(self):
        self._log("生成数据集：medium_mixed")
        X, y = make_classification(
            n_samples=18000, n_features=20, n_classes=3, n_informative=16,
            n_redundant=2, n_clusters_per_class=2, class_sep=1.0, random_state=123 + self.seed_offset
        )
        X = self._create_mixed_features(
            X, binary_cols=[0, 1, 2], categorical_cols=[3, 4, 5, 6]
        )
        return self._convert_to_streaming_format(X, y, batch_size=900)

    def _generate_complex_mixed(self):
        self._log("生成数据集：complex_mixed")
        X, y = make_classification(
            n_samples=20000, n_features=28, n_classes=4, n_informative=20,
            n_redundant=3, n_clusters_per_class=3, class_sep=0.8, random_state=456 + self.seed_offset
        )
        X = self._create_mixed_features(
            X, binary_cols=list(range(5)), categorical_cols=list(range(5, 12))
        )
        return self._convert_to_streaming_format(X, y, batch_size=500)

    def _generate_sea_concepts(self):
        self._log("生成数据集：sea_concepts")
        try:
            from river.datasets import synth
            dataset = synth.SEA(variant=3, noise=0.6, seed=42 + self.seed_offset)
            X_all, y_all = [], []
            for x, y in dataset.take(16000):
                X_all.append([x[k] for k in sorted(x.keys())])
                y_all.append(int(y))
            X = self._create_mixed_features(
                np.array(X_all), binary_cols=[], categorical_cols=[]
            )
            return self._convert_to_streaming_format(X, np.array(y_all), batch_size=400)
        except ImportError:
            warnings.warn("river未安装，sea_concepts 改用内置合成版本（4特征、有漂移，与 river 版本不同）")
            return self._generate_sea_fallback()

    def _generate_sea_fallback(self):
        n = 16000
        X = np.random.uniform(0, 10, (n, 4))
        y = np.array([
            1 if (X[i, 0] + X[i, 1]) > 6.0 else 0 if i < n // 2
            else 1 if (X[i, 0] + X[i, 2]) > 8.0 else 0
            for i in range(n)
        ])
        noise = np.random.choice(n, n // 10, replace=False)
        y[noise] = 1 - y[noise]
        return self._convert_to_streaming_format(X, y, batch_size=800)

    def _generate_hyperplane_drift(self):
        self._log("生成数据集：hyperplane_drift")
        try:
            from river.datasets import synth
            dataset = synth.Hyperplane(n_features=10, n_drift_features=4, seed=123 + self.seed_offset)
            X_all, y_all = [], []
            for x, y in dataset.take(18000):
                X_all.append([x[k] for k in sorted(x.keys())])
                y_all.append(int(y))
            return self._convert_to_streaming_format(
                np.array(X_all), np.array(y_all), batch_size=400
            )
        except ImportError:
            warnings.warn("river未安装，hyperplane_drift 改用内置合成版本，与 river 版本不同")
            return self._generate_hyperplane_fallback()

    def _generate_hyperplane_fallback(self):
        n = 18000
        X = np.random.uniform(-1, 1, (n, 10))
        w0 = np.array([1, 0.5, -0.8, 0.3, -0.6, 0.4, -0.2, 0.7, -0.9, 0.1])
        w1 = np.array([-0.5, 1, 0.3, -0.8, 0.2, -0.7, 0.9, -0.4, 0.6, -0.3])
        y = np.array([
            1 if np.dot(X[i], w0 * (1 - i / n) + w1 * (i / n)) > 0 else 0
            for i in range(n)
        ])
        noise = np.random.choice(n, int(0.15 * n), replace=False)
        y[noise] = 1 - y[noise]
        return self._convert_to_streaming_format(X, y, batch_size=900)

    def _generate_weather_forecast(self):
        self._log("生成数据集：weather_forecast")
        n = min(self.sample_limit, 20000)
        t = np.linspace(0, 4 * np.pi, n)
        rng = np.random.default_rng(42 + self.seed_offset)

        mintemp = 10 + 15 * np.sin(t) + rng.normal(0, 3, n)
        maxtemp = mintemp + 10 + rng.normal(0, 2, n)
        hum9am = np.clip(70 - 20 * np.sin(t) + rng.normal(0, 10, n), 0, 100)
        hum3pm = np.clip(hum9am - 5 + rng.normal(0, 8, n), 0, 100)
        prs9am = 1013 + 10 * np.sin(t * 0.7) + rng.normal(0, 5, n)
        prs3pm = prs9am + rng.normal(0, 3, n)
        wind9am = np.abs(rng.normal(15, 8, n))
        wind3pm = np.abs(rng.normal(18, 10, n))
        cloud9am = np.clip(rng.beta(2, 5, n) * 9, 0, 9)
        cloud3pm = np.clip(cloud9am + rng.normal(0, 1, n), 0, 9)
        sunshine = np.clip(12 - cloud9am + rng.normal(0, 2, n), 0, 14)
        evap = np.clip(rng.gamma(2, 2, n), 0, 20)
        rainfall = np.clip(rng.exponential(2, n), 0, 50)
        raintoday = rng.binomial(1, 0.3 + 0.2 * np.sin(t), n)

        X = np.column_stack([
            mintemp, maxtemp, hum9am, hum3pm,
            prs9am, prs3pm, wind9am, wind3pm,
            cloud9am, cloud3pm, sunshine, evap, rainfall, raintoday,
            (maxtemp - mintemp)
        ])

        shift = t / (4 * np.pi)
        prob = (0.25
                + (hum3pm - 70) / 100 * (0.2 + 0.15 * shift)
                + (1013 - prs3pm) / 60 * (0.15 + 0.1 * np.sin(shift * 3 * np.pi))
                + raintoday * (0.08 + 0.2 * shift))
        prob = np.clip(prob, 0.1, 0.8)
        y = rng.binomial(1, prob).astype(np.int32)

        return self._convert_to_streaming_format(X.astype(np.float32), y, batch_size=600)

    def _generate_electricity_market(self):
        self._log("生成数据集：electricity_market")
        n = min(self.sample_limit, 20000)
        t = np.linspace(0, 8 * np.pi, n)
        rng = np.random.default_rng(42 + self.seed_offset)

        day = (np.arange(n) % 7 > 4).astype(int)
        period = np.clip(((np.sin(t * 24) + 0.5) * 12 + 12).astype(int), 1, 24)
        nswprice = 20 + 15 * np.sin(t / 4) + rng.normal(0, 5, n)
        nswdemand = (6000 + 1000 * np.sin(t / 2)
                     + (nswprice - 20) * 50 - 500 * day
                     + rng.normal(0, 200, n))
        vicprice = 25 + 10 * np.sin(t / 3 + np.pi / 4) + rng.normal(0, 3, n)
        vicdemand = (5500 + 800 * np.sin(t / 2.5)
                     + (vicprice - 25) * 40 - 400 * day
                     + rng.normal(0, 180, n))
        transfer = (nswdemand - vicdemand) * 0.1 + rng.normal(0, 50, n)

        X = np.column_stack([day, period, nswprice, nswdemand,
                             vicprice, vicdemand, transfer,
                             nswprice - vicprice])

        shift = t / (8 * np.pi)
        prob = (0.5
                + (nswprice > 25) * (0.2 + 0.1 * shift)
                + (nswdemand > 6500) * (0.15 + 0.1 * np.sin(shift * 2 * np.pi)))
        prob = np.clip(prob, 0.1, 0.9)
        y = rng.binomial(1, prob).astype(np.int32)

        return self._convert_to_streaming_format(X.astype(np.float32), y, batch_size=400)

    def _generate_airlines_dataset(self):
        self._log("生成数据集：airlines_dataset")
        n = 20000
        rng = np.random.default_rng(42 + self.seed_offset)

        X = np.column_stack([
            rng.integers(1, 8, n),
            rng.integers(1, 13, n),
            rng.normal(12, 4, n),
            rng.exponential(1000, n),
            rng.integers(1, 6, n),
            rng.gamma(2, 5, n),
            rng.beta(2, 2, n),
            rng.uniform(0.3, 1.0, n),
        ]).astype(np.float32)

        X = MinMaxScaler().fit_transform(X)
        X = self._create_mixed_features(X, binary_cols=[0, 1], categorical_cols=[2, 3])

        drift = np.arange(n) / n
        prob = np.where(
            drift < 0.5,
            0.3 * (1 - X[:, 6]) + 0.2 * (X[:, 3] > 0.7) + 0.1 * (X[:, 0] > 0.6),
            0.4 * (X[:, 4] > 0.6) + 0.3 * X[:, 7] + 0.2 * (X[:, 5] > 0.5)
        )
        y = (rng.uniform(0, 1, n) < prob).astype(np.int32)

        return self._convert_to_streaming_format(X, y, batch_size=500)

    def _generate_credit_fraud_dataset(self):
        self._log("生成数据集：credit_fraud_dataset")
        n = 20000
        d = 15
        rng = np.random.default_rng(42 + self.seed_offset)

        n_normal = int(n * 0.99)
        n_fraud = n - n_normal

        X_normal = rng.multivariate_normal(np.zeros(d), np.eye(d), n_normal)
        X_fraud = rng.multivariate_normal(np.ones(d) * 2, np.eye(d) * 0.5, n_fraud)

        X = np.vstack([X_normal, X_fraud]).astype(np.float32)
        y = np.hstack([np.zeros(n_normal), np.ones(n_fraud)]).astype(np.int32)

        idx = rng.permutation(n)
        X, y = X[idx], y[idx]

        X = MinMaxScaler().fit_transform(X)
        X = self._create_mixed_features(
            X, binary_cols=[0, 1], categorical_cols=[2, 3, 4]
        )

        return self._convert_to_streaming_format(X, y, batch_size=400)

    def _generate_simple_longtail(self):
        self._log("生成数据集：simple_longtail")
        n = min(self.sample_limit, 24000)
        d = 20
        rng = np.random.default_rng(self.seed)
        X = np.zeros((n, d))

        for i in range(d):
            mask = rng.random(n) < (0.9 if i < 12 else 0.7)
            if i < 8:
                X[mask, i] = rng.uniform(0.85, 1.00, mask.sum())
                X[~mask, i] = rng.uniform(0.00, 0.85, (~mask).sum())
            elif i < 12:
                X[mask, i] = rng.uniform(0.00, 0.15, mask.sum())
                X[~mask, i] = rng.uniform(0.15, 1.00, (~mask).sum())
            else:
                X[mask, i] = rng.uniform(0.6, 0.8, mask.sum())
                X[~mask, i] = rng.uniform(0.0, 1.0, (~mask).sum())

        y = self._generate_longtail_target(X, 'simple', rng=rng)
        return self._convert_to_streaming_format(X, y, batch_size=600)

    def _generate_mixed_longtail(self):
        self._log("生成数据集：mixed_longtail")
        n = min(self.sample_limit, 18000)
        d = 18
        rng = np.random.default_rng(self.seed)
        X = np.zeros((n, d))

        for i in range(d):
            if i < 6:
                mask = rng.random(n) < 0.95
                X[mask, i] = rng.uniform(0.9, 1.0, mask.sum())
                X[~mask, i] = rng.uniform(0.0, 0.9, (~mask).sum())
            elif i < 12:
                mask = rng.random(n) < 0.95
                X[mask, i] = rng.uniform(0.0, 0.1, mask.sum())
                X[~mask, i] = rng.uniform(0.1, 1.0, (~mask).sum())
            elif i < 15:
                X[:, i] = rng.beta(0.3, 3, n)
            else:
                raw = rng.pareto(0.5, n) + 1
                X[:, i] = (raw - 1) / (raw.max() - 1)

        y = self._generate_longtail_target(X, 'mixed', rng=rng)
        return self._convert_to_streaming_format(X, y, batch_size=750)

    def _generate_dynamic_longtail(self):
        self._log("生成数据集：dynamic_longtail")
        n = self.sample_limit
        d = 20
        rng = np.random.default_rng(self.seed)
        t = np.linspace(0, 4 * np.pi, n)
        X = np.zeros((n, d))

        for feat in range(d):
            tf = (np.sin(t + feat * np.pi / 4) + 1) / 2
            if feat < 10:
                center = 0.1 + 0.8 * tf
                concentrated = rng.random(n) < 0.85
                X[concentrated, feat] = np.clip(
                    rng.normal(center[concentrated], 0.05), 0, 1
                )
                X[~concentrated, feat] = rng.uniform(0, 1, (~concentrated).sum())
            else:
                right_tail = tf < 0.5
                high_prob = rng.random(n) < 0.9
                X[right_tail & high_prob, feat] = rng.uniform(0.8, 1.0, (right_tail & high_prob).sum())
                X[right_tail & ~high_prob, feat] = rng.uniform(0.0, 0.8, (right_tail & ~high_prob).sum())
                X[~right_tail & high_prob, feat] = rng.uniform(0.0, 0.2, (~right_tail & high_prob).sum())
                X[~right_tail & ~high_prob, feat] = rng.uniform(0.2, 1.0, (~right_tail & ~high_prob).sum())

        y = self._generate_longtail_target(X, 'dynamic', time_progression=t, rng=rng)
        batch_size = 600
        if self.dynamic_longtail_batches:
            batch_size = n // self.dynamic_longtail_batches
            self._log(f"  [dynamic_longtail] 自定义 batch 数 = {self.dynamic_longtail_batches}，"
                  f"batch_size = {batch_size}（样本总数 {n} 不变）")
        return self._convert_to_streaming_format(X, y, batch_size=batch_size)

    def _generate_longtail_target(self, X, target_type, time_progression=None, rng=None):
        if rng is None:
            rng = np.random.default_rng(self.seed)

        n = X.shape[0]
        prob = np.full(n, 0.5)

        if target_type == 'simple':
            for j in range(8):
                prob += 0.15 * (X[:, j] < 0.3)
            for j in range(8, 12):
                prob += 0.12 * (X[:, j] > 0.7)
            prob += 0.2 * ((X[:, 0] > 0.9) & (X[:, 8] < 0.1))

        elif target_type == 'mixed':
            eh = (X[:, :6] > 0.95).sum(axis=1)
            el = (X[:, 6:12] < 0.05).sum(axis=1)
            prob += 0.20 * (eh >= 2)
            prob += 0.15 * (el >= 2)
            prob += 0.25 * ((eh >= 1) & (el >= 1))
            prob += 0.10 * ((X[:, 12:15] > 0.8).sum(axis=1) >= 2)

        elif target_type == 'dynamic':
            tf = ((np.sin(time_progression) + 1) / 2
                  if time_progression is not None
                  else np.full(n, 0.5))
            early = tf < 0.3
            late = tf > 0.7
            middle = ~early & ~late
            prob[early] += 0.10 * (X[early, :5] > 0.95).sum(axis=1)
            prob[late] += 0.10 * (X[late, 5:10] < 0.05).sum(axis=1)
            interaction = ((X[:, :5] > 0.9).sum(axis=1)
                           + (X[:, 5:10] < 0.1).sum(axis=1))
            prob[middle] += 0.15 * (interaction[middle] >= 3)

        prob += rng.normal(0, 0.1, n)
        prob = np.clip(prob, 0.1, 0.9)
        return rng.binomial(1, prob).astype(np.int32)


def load_dataset(name, seed=BASE_SEED, sample_limit=18000, dynamic_longtail_batches=None, verbose=False):
    return DatasetGenerator(seed, sample_limit, dynamic_longtail_batches, verbose).generate(name)


def load_all(names=None, seed=BASE_SEED, sample_limit=18000, dynamic_longtail_batches=None, verbose=False):
    return DatasetGenerator(seed, sample_limit, dynamic_longtail_batches, verbose).generate_all(names)


def dataset_info(name, train_stream, test_stream):
    sizes = {len(tr[1]) + len(te[1]) for tr, te in zip(train_stream, test_stream)}
    n_train = sum(len(tr[1]) for tr in train_stream)
    n_test = sum(len(te[1]) for te in test_stream)
    labels = np.concatenate([b[1] for b in train_stream] + [b[1] for b in test_stream])
    return {
        'dataset': name,
        'total_samples': n_train + n_test,
        'n_batches': len(train_stream),
        'batch_size': sizes.pop() if len(sizes) == 1 else sorted(sizes),
        'train_per_batch': len(train_stream[0][1]),
        'test_per_batch': len(test_stream[0][1]),
        'total_train': n_train,
        'total_test': n_test,
        'n_features': train_stream[0][0].shape[1],
        'n_classes': len(np.unique(labels)),
    }


def main():
    import argparse
    import csv
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')

    p = argparse.ArgumentParser(description="生成 12 个流式基准数据集并打印数据量表")
    p.add_argument('--datasets', default=None, help="逗号分隔的数据集名，默认全部")
    p.add_argument('--seed', type=int, default=BASE_SEED)
    p.add_argument('--sample_limit', type=int, default=18000)
    p.add_argument('--dynamic_longtail_batches', type=int, default=None)
    p.add_argument('--csv', default=None, help="把数据量表另存为这个 csv 文件")
    args = p.parse_args()

    names = [n.strip() for n in args.datasets.split(',') if n.strip()] if args.datasets else None
    gen = DatasetGenerator(args.seed, args.sample_limit, args.dynamic_longtail_batches)
    rows = [dataset_info(name, *streams) for name, streams in gen.generate_all(names).items()]

    print(f"seed={args.seed} sample_limit={args.sample_limit} "
          f"dynamic_longtail_batches={args.dynamic_longtail_batches} river={river_available()}")
    cols = list(rows[0])
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    if args.csv:
        with open(args.csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f"已保存：{args.csv}")


if __name__ == '__main__':
    main()
