# simplified_experiment.py
# Bootstrap-then-Refine Framework Experiment
# Five-way comparison: True Hoeffding Tree vs EFDT vs Original GradTree vs Bootstrap-Refine

import numpy as np
import pandas as pd
import sys
import os
import time
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings('ignore')

# Add the VFDT directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from demo_util import train_tree_bootstrap_refine, train_tree, BOOTSTRAP_REFINE_AVAILABLE
    from util import make_testset

    print("✅ Bootstrap-Refine framework loaded")
except ImportError as e:
    print(f"❌ Failed to import required modules: {e}")
    sys.exit(1)

# Try to import River for online decision trees
try:
    from river.tree import HoeffdingTreeClassifier, ExtremelyFastDecisionTreeClassifier
    from river import metrics

    RIVER_AVAILABLE = True
    print("✅ River framework available")
except ImportError:
    RIVER_AVAILABLE = False
    print("⚠️  River framework not available")


class SimplifiedExperiment:
    """
    Five-way comparison experiment for mixed-feature streaming datasets.

    Methods compared:
    1. True Hoeffding Tree (classical online decision tree)
    2. EFDT (modern online decision tree)
    3. Original GradTree (parameter optimization)
    4. Bootstrap-Refine (our two-stage framework)
    """

    def __init__(self):
        self.results = {}
        print("🚀 Bootstrap-Refine Experiment")
        print("=" * 50)

    # =============================================================================
    # DATASET GENERATION
    # =============================================================================

    def generate_mixed_feature_datasets(self):
        """Generate five mixed-feature datasets with increasing complexity."""
        print("📊 Generating datasets...")
        datasets = {}

        # Dataset 1: Simple Mixed Features
        print("   Simple Mixed (8 features, 2 classes)")
        X1, y1 = make_classification(
            n_samples=15000, n_features=8, n_classes=2, n_informative=6,
            n_redundant=1, n_clusters_per_class=1, class_sep=1.2, random_state=42
        )
        X1 = self._create_mixed_features(X1, binary_cols=[0, 1], categorical_cols=[2, 3])
        datasets['simple_mixed'] = self._convert_to_streaming_format(X1, y1, batch_size=750)

        # Dataset 2: Medium Mixed Features
        print("   Medium Mixed (15 features, 3 classes)")
        X2, y2 = make_classification(
            n_samples=18000, n_features=20, n_classes=3, n_informative=16,
            n_redundant=2, n_clusters_per_class=2, class_sep=1.0, random_state=123
        )
        X2 = self._create_mixed_features(X2, binary_cols=[0, 1, 2], categorical_cols=[3, 4, 5, 6])
        datasets['medium_mixed'] = self._convert_to_streaming_format(X2, y2, batch_size=900)

        # Dataset 3: Complex Mixed Features
        print("   Complex Mixed (25 features, 4 classes)")
        X3, y3 = make_classification(
            n_samples=20000, n_features=28, n_classes=4, n_informative=20,
            n_redundant=3, n_clusters_per_class=3, class_sep=0.8, random_state=456
        )
        X3 = self._create_mixed_features(X3, binary_cols=list(range(5)), categorical_cols=list(range(5, 12)))
        datasets['complex_mixed'] = self._convert_to_streaming_format(X3, y3, batch_size=1000)

        # Dataset 4: SEA Concepts (streaming with concept drift)
        print("   SEA Concepts (4 features, concept drift)")
        datasets['sea_concepts'] = self._generate_sea_concepts_dataset()

        # Dataset 5: Hyperplane Drift (streaming with complex drift)
        print("   Hyperplane Drift (10+ features, complex drift)")
        datasets['hyperplane_drift'] = self._generate_hyperplane_drift_dataset()

        print(f"   ✅ Generated {len(datasets)} datasets")
        return datasets

    def _create_mixed_features(self, X, binary_cols=None, categorical_cols=None):
        """Convert numerical features to mixed types."""
        X = X.copy()

        if binary_cols:
            for col in binary_cols:
                X[:, col] = (X[:, col] > np.median(X[:, col])).astype(int)

        if categorical_cols:
            for col in categorical_cols:
                levels = 3 + (col % 3)  # 3-5 levels
                quantiles = np.linspace(0, 1, levels + 1)
                thresholds = np.quantile(X[:, col], quantiles[1:-1])
                X[:, col] = np.clip(np.searchsorted(thresholds, X[:, col]), 0, levels - 1)

        return X

    def _generate_sea_concepts_dataset(self):
        """Generate SEA Concepts streaming dataset."""
        try:
            from river.datasets import synth
            dataset = synth.SEA(variant=3, noise=0.6#, seed=42
                                )

            X_all, y_all = [], []
            for x, y in dataset.take(16000):
                feature_values = [x[key] for key in sorted(x.keys())]
                X_all.append(feature_values)
                y_all.append(int(y))

            return self._convert_to_streaming_format(np.array(X_all), np.array(y_all), batch_size=200)
        except ImportError:
            return self._generate_synthetic_sea_like()

    def _generate_synthetic_sea_like(self):
        """Fallback: synthetic SEA-like data."""
        #np.random.seed(42)
        n_samples, n_features = 16000, 4
        X = np.random.uniform(0, 10, (n_samples, n_features))
        y = np.zeros(n_samples, dtype=int)

        for i in range(n_samples):
            if i < n_samples // 2:
                y[i] = 1 if (X[i, 0] + X[i, 1]) > 6.0 else 0
            else:
                y[i] = 1 if (X[i, 0] + X[i, 2]) > 8.0 else 0

        # Add noise
        noise_indices = np.random.choice(n_samples, int(0.1 * n_samples), replace=False)
        y[noise_indices] = 1 - y[noise_indices]

        return self._convert_to_streaming_format(X, y, batch_size=800)

    def _generate_hyperplane_drift_dataset(self):
        """Generate Hyperplane drift dataset."""
        try:
            from river.datasets import synth
            try:
                dataset = synth.Hyperplane(n_features=10, n_drift_features=4#, seed=42
                                           )
            except TypeError:
                dataset = synth.Hyperplane(seed=42)

            X_all, y_all = [], []
            for x, y in dataset.take(18000):
                feature_values = [x[key] for key in sorted(x.keys())]
                X_all.append(feature_values)
                y_all.append(int(y))

            return self._convert_to_streaming_format(np.array(X_all), np.array(y_all), batch_size=400)
        except ImportError:
            return self._generate_synthetic_hyperplane_like()

    def _generate_synthetic_hyperplane_like(self):
        """Fallback: synthetic hyperplane-like data."""
        #np.random.seed(42)
        n_samples, n_features = 18000, 10
        X = np.random.uniform(-1, 1, (n_samples, n_features))
        y = np.zeros(n_samples, dtype=int)

        w_initial = np.array([1, 0.5, -0.8, 0.3, -0.6, 0.4, -0.2, 0.7, -0.9, 0.1])
        w_drift = np.array([-0.5, 1, 0.3, -0.8, 0.2, -0.7, 0.9, -0.4, 0.6, -0.3])

        for i in range(n_samples):
            drift_factor = i / n_samples
            w = w_initial * (1 - drift_factor) + w_drift * drift_factor
            y[i] = 1 if np.dot(X[i], w) > 0 else 0

        # Add noise
        noise_indices = np.random.choice(n_samples, int(0.15 * n_samples), replace=False)
        y[noise_indices] = 1 - y[noise_indices]

        return self._convert_to_streaming_format(X, y, batch_size=900)

    def _convert_to_streaming_format(self, X, y, batch_size=1000):
        """Convert static dataset to streaming format."""
        n_batches = len(X) // batch_size
        train_stream, test_stream = [], []

        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(X))

            batch_X = X[start_idx:end_idx]
            batch_y = y[start_idx:end_idx]

            # 80% training, 20% testing per batch
            split_point = int(0.8 * len(batch_X))
            train_stream.append((batch_X[:split_point], batch_y[:split_point]))
            test_stream.append((batch_X[split_point:], batch_y[split_point:]))

        return train_stream, test_stream

    # =============================================================================
    # BASELINE METHODS
    # =============================================================================

    def run_true_hoeffding_tree(self, train_data, test_data, dataset_name):
        """Run True Hoeffding Tree baseline."""
        if not RIVER_AVAILABLE:
            return self._failed_result('True Hoeffding Tree', dataset_name, 'River not available')

        try:
            start_time = time.time()

            model = HoeffdingTreeClassifier(
                grace_period=50, delta=0.1, tau=0.05,
                nb_threshold=-1, leaf_prediction='mc', merit_preprune=False
            )

            predictions, true_labels = [], []

            for (train_X, train_y), (test_X, test_y) in zip(train_data, test_data):
                # Train on current batch
                for x, y in zip(train_X, train_y):
                    x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
                    model.learn_one(x_dict, int(y))

                # Test on current batch
                for x, y in zip(test_X, test_y):
                    x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
                    pred = model.predict_one(x_dict)
                    predictions.append(pred if pred is not None else 0)
                    true_labels.append(int(y))

            accuracy = accuracy_score(true_labels, predictions)
            training_time = time.time() - start_time

            return self._success_result('True Hoeffding Tree', dataset_name, accuracy, training_time)

        except Exception as e:
            return self._failed_result('True Hoeffding Tree', dataset_name, str(e))

    def run_efdt_tree(self, train_data, test_data, dataset_name):
        """Run EFDT (Extremely Fast Decision Tree) baseline."""
        if not RIVER_AVAILABLE:
            return self._failed_result('EFDT', dataset_name, 'River not available')

        try:
            start_time = time.time()

            model = ExtremelyFastDecisionTreeClassifier(
                grace_period=50, delta=0.1, tau=0.05, binary_split=False,
                remove_poor_attrs=False, merit_preprune=False,
                max_size=float("inf"), leaf_prediction='mc'
            )

            # 替换为正确的在线评估：
            predictions, true_labels = [], []

            for (train_X, train_y), (test_X, test_y) in zip(train_data, test_data):
                # Train on current batch
                for x, y in zip(train_X, train_y):
                    x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
                    model.learn_one(x_dict, int(y))

                # Test on current batch immediately
                for x, y in zip(test_X, test_y):
                    x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
                    try:
                        prediction = model.predict_one(x_dict)
                        predictions.append(prediction if prediction is not None else 0)
                        true_labels.append(int(y))
                    except:
                        predictions.append(0)
                        true_labels.append(int(y))

            accuracy = accuracy_score(true_labels, predictions)

            training_time = time.time() - start_time

            return self._success_result('EFDT', dataset_name, accuracy, training_time)

        except Exception as e:
            return self._failed_result('EFDT', dataset_name, str(e))

    def run_gradtree_baseline(self, train_data, test_data, dataset_name):
        """Run GradTree baseline."""
        try:
            from GradTree import GradTree
            start_time = time.time()

            # Combine all data
            all_train_X = np.vstack([train_X for train_X, _ in train_data])
            all_train_y = np.hstack([train_y for _, train_y in train_data])
            all_test_X = np.vstack([test_X for test_X, _ in test_data])
            all_test_y = np.hstack([test_y for _, test_y in test_data])

            # Ensure continuous labels starting from 0
            unique_labels = np.unique(np.concatenate([all_train_y, all_test_y]))
            label_mapping = {old: new for new, old in enumerate(unique_labels)}
            all_train_y = np.array([label_mapping[label] for label in all_train_y])
            all_test_y = np.array([label_mapping[label] for label in all_test_y])
            n_classes = len(unique_labels)

            # GradTree configuration
            gradtree_params = {
                'objective': 'binary' if n_classes == 2 else 'classification',
                'depth': 3, 'learning_rate_index': 0.0001, 'learning_rate_values': 0.0001,
                'learning_rate_leaf': 0.001, 'optimizer': 'SWA', 'epochs': 1,
                'batch_size': 2, 'early_stopping_epochs': 1
            }

            gradtree = GradTree(gradtree_params, {})
            gradtree.cat_idx = []
            gradtree.fit(all_train_X, all_train_y, epochs=30, verbose=0)

            predictions = gradtree.predict(all_test_X)
            if n_classes == 2:
                y_pred = (predictions[:, 1] > 0.5).astype(int)
            else:
                y_pred = np.argmax(predictions, axis=1)

            accuracy = accuracy_score(all_test_y, y_pred)
            training_time = time.time() - start_time

            return self._success_result('GradTree', dataset_name, accuracy, training_time)

        except Exception as e:
            return self._failed_result('GradTree', dataset_name, str(e))

    def run_bootstrap_refine(self, train_data, test_data, dataset_name):
        """Run our Bootstrap-then-Refine framework."""
        try:
            start_time = time.time()

            # Framework parameters
            transition_params = {'hconv': 4, 'wconv': 14}
            stage_2_params = {
                'epochs': 1, 'learning_rate_index': 0.0001, 'learning_rate_values': 0.0001,
                'learning_rate_leaf': 0.001, 'early_stopping_epochs': 1, 'batch_size': 2
            }
            dfdt_params = {
                'delta': 0.05, 'tau': 0.1, 'rho': 0.5,
                'n_min': 50, 'restructure_interval': 200
            }

            results = train_tree_bootstrap_refine(
                train_data, test_data, preprocessing_params={},
                transition_params=transition_params, stage_2_params=stage_2_params,
                use_naive_bayes=False, **dfdt_params
            )

            training_time = time.time() - start_time

            if isinstance(results, pd.DataFrame):
                results_dict = results.iloc[0].to_dict()
            else:
                results_dict = results

            all_accuracies = []

            # Collect Stage 2 accuracies if available
            stage2_keys = [key for key in results_dict.keys() if 'stage2_acc' in key]
            if stage2_keys:
                for key in sorted(stage2_keys, key=lambda x: int(x.split('_')[2])):
                    acc_value = results_dict.get(key, 0.0)
                    if acc_value > 0:  # Only valid accuracies
                        all_accuracies.append(acc_value)

            # If no Stage 2, collect Stage 1 accuracies
            if not all_accuracies:
                accuracy_keys = [key for key in results_dict.keys() if 'acc_' in key]
                for key in sorted(accuracy_keys, key=lambda x: int(x.split('_')[1])):
                    acc_value = results_dict.get(key, 0.0)
                    if acc_value > 0:
                        all_accuracies.append(acc_value)

            # Compute average accuracy across all time steps
            final_accuracy = np.mean(all_accuracies) if all_accuracies else 0.0

            return self._success_result('Bootstrap-Refine', dataset_name, final_accuracy, training_time)

        except Exception as e:
            return self._failed_result('Bootstrap-Refine', dataset_name, str(e))

    # =============================================================================
    # EXPERIMENT EXECUTION
    # =============================================================================

    def run_complete_experiment(self):
        """Execute the complete five-way comparison experiment."""
        print("🔬 Starting Five-Way Comparison")

        datasets = self.generate_mixed_feature_datasets()
        all_results = []

        methods = [
            ('True Hoeffding Tree', self.run_true_hoeffding_tree),
            ('EFDT', self.run_efdt_tree),
            ('GradTree', self.run_gradtree_baseline),
            ('Bootstrap-Refine', self.run_bootstrap_refine)
        ]

        for dataset_name, (train_data, test_data) in datasets.items():
            print(f"\n📊 Testing {dataset_name}:")
            print(f"   Steps: {len(train_data)}, Samples/step: ~{len(train_data[0][0])}")

            for method_name, method_func in methods:
                print(f"   🔄 {method_name}...")
                result = method_func(train_data, test_data, dataset_name)
                all_results.append(result)

                if result['success']:
                    print(f"      ✅ Accuracy: {result['final_accuracy']:.3f}, Time: {result['training_time']:.1f}s")
                else:
                    print(f"      ❌ Failed: {result.get('error', 'Unknown')}")

        self._display_results(all_results)
        return all_results

    # =============================================================================
    # RESULTS AND UTILITIES
    # =============================================================================

    def _display_results(self, all_results):
        """Display comprehensive results."""
        print("\n" + "=" * 70)
        print("📊 FIVE-WAY COMPARISON RESULTS")
        print("=" * 70)

        df_results = pd.DataFrame(all_results)
        successful_results = df_results[df_results['success'] == True]

        if len(successful_results) == 0:
            print("❌ No successful experiments to report")
            return

        # Create pivot tables
        pivot_accuracy = successful_results.pivot(index='dataset', columns='method', values='final_accuracy')
        pivot_time = successful_results.pivot(index='dataset', columns='method', values='training_time')

        print("\n🎯 Final Accuracy Comparison:")
        print(pivot_accuracy.round(3))
        print("\n⏱️ Training Time Comparison (seconds):")
        print(pivot_time.round(1))

        # Bootstrap-Refine improvements
        if 'Bootstrap-Refine' in pivot_accuracy.columns:
            print("\n📈 Bootstrap-Refine Improvements:")
            for dataset in pivot_accuracy.index:
                bootstrap_acc = pivot_accuracy.loc[dataset, 'Bootstrap-Refine']
                baselines = ['True Hoeffding Tree', 'EFDT', 'GradTree']
                for baseline in baselines:
                    if baseline in pivot_accuracy.columns:
                        baseline_acc = pivot_accuracy.loc[dataset, baseline]
                        improvement = bootstrap_acc - baseline_acc
                        print(f"   vs {baseline} ({dataset}): {improvement:+.3f}")

        # Overall performance summary
        print(f"\n📊 Overall Performance Summary:")
        for method in pivot_accuracy.columns:
            method_mean = pivot_accuracy[method].mean()
            print(f"   {method} Average: {method_mean:.3f}")

        print("=" * 70)

    def _success_result(self, method, dataset, accuracy, time_cost):
        """Create success result dictionary."""
        return {
            'method': method, 'dataset': dataset, 'final_accuracy': accuracy,
            'training_time': time_cost, 'success': True
        }

    def _failed_result(self, method, dataset, error):
        """Create failure result dictionary."""
        return {
            'method': method, 'dataset': dataset, 'final_accuracy': 0.0,
            'training_time': 0.0, 'success': False, 'error': error
        }


class MultiRunExperiment:
    """Multi-run experiment wrapper for statistical analysis."""

    def __init__(self, n_runs=5):
        self.n_runs = n_runs
        self.all_results = []

    def run_multiple_experiments(self):
        """Run multiple independent experiments."""
        print(f"\n🔄 Running {self.n_runs} independent experiments...")

        for run_i in range(self.n_runs):
            print(f"\n🎯 Run {run_i + 1}/{self.n_runs}")

            # Set different random seed for independence
            #np.random.seed(42)

            experiment = SimplifiedExperiment()
            results = experiment.run_complete_experiment()

            run_results = self._extract_accuracies(results)
            self.all_results.append(run_results)

        self._display_statistical_results()

    def _extract_accuracies(self, results):
        """Extract accuracy data from experiment results."""
        accuracies = {}
        for result in results:
            if result.get('success', False):
                key = f"{result['method']}_{result['dataset']}"
                accuracies[key] = result['final_accuracy']
        return accuracies

    def _display_statistical_results(self):
        """Display statistical results across multiple runs."""
        print("\n" + "=" * 70)
        print(f"📊 Statistical Results ({self.n_runs} runs)")
        print("=" * 70)

        # Collect statistics
        methods = ['Bootstrap-Refine', 'EFDT', 'GradTree', 'True Hoeffding Tree']
        datasets = ['simple_mixed', 'medium_mixed', 'complex_mixed', 'sea_concepts', 'hyperplane_drift']

        stats_table = {}
        for method in methods:
            stats_table[method] = {}
            for dataset in datasets:
                key = f"{method}_{dataset}"
                values = [run_result.get(key, None) for run_result in self.all_results]
                values = [v for v in values if v is not None]

                if values:
                    stats_table[method][dataset] = {
                        'mean': np.mean(values), 'std': np.std(values), 'values': values
                    }

        # Display results table
        print("\n🎯 Accuracy Results (Mean ± Std):")
        header = "Method".ljust(20)
        for dataset in datasets:
            header += f"{dataset}".ljust(20)
        print(header)
        print("-" * (20 + 20 * len(datasets)))

        for method in methods:
            if method in stats_table:
                row = f"{method}".ljust(20)
                for dataset in datasets:
                    if dataset in stats_table[method]:
                        stats = stats_table[method][dataset]
                        mean_str = f"{stats['mean']:.3f}±{stats['std']:.3f}"
                        row += mean_str.ljust(20)
                    else:
                        row += "N/A".ljust(20)
                print(row)

        print(f"\n🎉 Statistical analysis completed ({self.n_runs} runs)")


# =============================================================================
# MAIN FUNCTIONS
# =============================================================================

def run_single_dataset_experiment():
    """Run experiment on a single dataset with multiple runs."""
    print("\n🎯 Single Dataset Testing")

    dataset_map = {
        1: 'simple_mixed', 2: 'medium_mixed', 3: 'complex_mixed',
        4: 'sea_concepts', 5: 'hyperplane_drift'
    }

    # Configuration
    dataset_choice = 2  # Change this: 1,2,3,4,5
    n_runs = 5  # Change this for multiple runs

    target_dataset = dataset_map.get(dataset_choice, 'simple_mixed')
    print(f"Dataset: {target_dataset}, Runs: {n_runs}")

    all_results = []

    for run_i in range(n_runs):
        if n_runs > 1:
            print(f"\n--- Run {run_i + 1}/{n_runs} ---")

        np.random.seed(42 + (run_i-1) * 1000
                       )

        experiment = SimplifiedExperiment()
        datasets = experiment.generate_mixed_feature_datasets()

        if target_dataset not in datasets:
            print(f"❌ Dataset {target_dataset} not found")
            return

        train_data, test_data = datasets[target_dataset]

        methods = [
            ('True Hoeffding Tree', experiment.run_true_hoeffding_tree),
            ('EFDT', experiment.run_efdt_tree),
            ('GradTree', experiment.run_gradtree_baseline),
            ('Bootstrap-Refine', experiment.run_bootstrap_refine)
        ]

        run_results = {}
        for method_name, method_func in methods:
            print(f"🔄 {method_name}...")
            result = method_func(train_data, test_data, target_dataset)

            if result['success']:
                accuracy = result['final_accuracy']
                time_cost = result['training_time']
                run_results[method_name] = {'accuracy': accuracy, 'time': time_cost}
                print(f"   ✅ {accuracy:.3f} ({time_cost:.1f}s)")
            else:
                run_results[method_name] = {'accuracy': 0.0, 'time': 0.0}
                print(f"   ❌ Failed: {result.get('error', 'Unknown')}")

        all_results.append(run_results)

    # Display summary
    if n_runs > 1:
        print(f"\n📊 {target_dataset} Summary ({n_runs} runs):")
        methods = ['True Hoeffding Tree', 'EFDT', 'GradTree', 'Bootstrap-Refine']
        for method in methods:
            accuracies = [r[method]['accuracy'] for r in all_results if method in r]
            if accuracies:
                mean_acc = np.mean(accuracies)
                std_acc = np.std(accuracies)
                print(f"   {method}: {mean_acc:.3f} ± {std_acc:.3f}")

    print(f"\n🎉 {target_dataset} testing completed!")


def run_ablation_study():
    """
    Ablation study on Hyperplane Drift dataset
    """
    print("🔬 Running Ablation Study on Hyperplane Drift")

    # Generate Hyperplane Drift dataset
    experiment = SimplifiedExperiment()
    datasets = experiment.generate_mixed_feature_datasets()
    train_data, test_data = datasets['hyperplane_drift']

    methods = [
        ("Baseline (Basic Hoeffding)", run_baseline_hoeffding),
        ("Preprocessing Only", run_preprocessing_only_hoeffding),
        ("Stage 1 Only", run_stage1_only_dfdt),
        ("Full Framework", experiment.run_bootstrap_refine)
    ]

    results = []
    for method_name, method_func in methods:
        print(f"🔄 Testing {method_name}...")
        result = method_func(train_data, test_data, 'hyperplane_drift')
        results.append({
            'method': method_name,
            'accuracy': result['final_accuracy'],
            'success': result['success']
        })
        print(f"   Accuracy: {result['final_accuracy']:.3f}")

    # Calculate contributions
    print("\n📊 Component Contributions:")
    if len(results) == 4 and all(r['success'] for r in results):
        baseline = results[0]['accuracy']
        preprocessing = results[1]['accuracy']
        stage1 = results[2]['accuracy']
        full = results[3]['accuracy']

        print(f"Preprocessing contribution: +{preprocessing - baseline:.3f}")
        print(f"Stage 1 DFDT contribution: +{stage1 - preprocessing:.3f}")
        print(f"Stage 2 contribution: +{full - stage1:.3f}")
        print(f"Total improvement: +{full - baseline:.3f}")


def run_baseline_hoeffding(train_data, test_data, dataset_name):
    """Baseline: Basic Hoeffding Tree on raw data"""
    # 直接使用原始数据，不进行预处理
    model = HoeffdingTreeClassifier(
        grace_period=50, delta=0.1, tau=0.05,
        leaf_prediction='mc'
    )

    predictions, true_labels = [], []
    for (train_X, train_y), (test_X, test_y) in zip(train_data, test_data):
        for x, y in zip(train_X, train_y):
            x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
            model.learn_one(x_dict, int(y))

        for x, y in zip(test_X, test_y):
            x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
            pred = model.predict_one(x_dict)
            predictions.append(pred if pred is not None else 0)
            true_labels.append(int(y))

    accuracy = accuracy_score(true_labels, predictions)
    return {'final_accuracy': accuracy, 'success': True}


def run_preprocessing_only_hoeffding(train_data, test_data, dataset_name):
    """Preprocessing + Basic Hoeffding Tree"""
    from bootstrap_refine import preprocess_bootstrap_refine_dataset

    # Apply our preprocessing
    processed_train, processed_test, _ = preprocess_bootstrap_refine_dataset(
        train_data, test_data
    )

    # Use Basic Hoeffding Tree on preprocessed data
    model = HoeffdingTreeClassifier(
        grace_period=50, delta=0.01, tau=0.05,
        leaf_prediction='mc',merit_preprune=False
    )

    predictions, true_labels = [], []
    for (train_X, train_y), (test_X, test_y) in zip(processed_train, processed_test):
        for x, y in zip(train_X, train_y):
            x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
            model.learn_one(x_dict, int(y))

        for x, y in zip(test_X, test_y):
            x_dict = {f'feature_{i}': float(val) for i, val in enumerate(x)}
            pred = model.predict_one(x_dict)
            predictions.append(pred if pred is not None else 0)
            true_labels.append(int(y))

    accuracy = accuracy_score(true_labels, predictions)
    return {'final_accuracy': accuracy, 'success': True}


def run_stage1_only_dfdt(train_data, test_data, dataset_name):
    """Stage 1 Only: DFDT with preprocessing, no Stage 2"""
    from demo_util import train_tree_with_preprocessing_only

    # Use existing function for preprocessing + DFDT
    results = train_tree_with_preprocessing_only(
        train_data, test_data,
        delta=0.05, tau=0.1, rho=0.5,
        n_min=50, restructure_interval=200
    )

    # Extract average accuracy across all time steps
    if isinstance(results, pd.DataFrame):
        results_dict = results.iloc[0].to_dict()
        accuracy_keys = [key for key in results_dict.keys() if 'acc_' in key]
        accuracies = [results_dict[key] for key in accuracy_keys if results_dict[key] > 0]
        final_accuracy = np.mean(accuracies) if accuracies else 0.0
    else:
        final_accuracy = 0.0

    return {'final_accuracy': final_accuracy, 'success': True}


def main():
    """Main function with different execution modes."""
    if not BOOTSTRAP_REFINE_AVAILABLE:
        print("❌ Bootstrap-Refine framework not available")
        return

    # Configuration
    mode = 4  # 1: Single run, 2: Multi-run, 3: Single dataset
    n_runs = 10  # For multi-run mode

    if mode == 1:
        experiment = SimplifiedExperiment()
        results = experiment.run_complete_experiment()
        print("\n🎉 Single experiment completed!")

    elif mode == 2:
        multi_experiment = MultiRunExperiment(n_runs=n_runs)
        multi_experiment.run_multiple_experiments()
        print(f"\n🎉 {n_runs} multi-run experiments completed!")

    elif mode == 3:
        run_single_dataset_experiment()

    elif mode == 4:
        print("🔬 Running Ablation Study...")
        run_ablation_study()

    return True


if __name__ == "__main__":
    results = main()