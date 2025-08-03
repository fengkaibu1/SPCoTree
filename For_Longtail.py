# longtail_dataset_benchmark.py
# Long-tail Distribution Dataset Benchmark for Four-Way Comparison
# Tests: True Hoeffding Tree vs EFDT vs GradTree vs Bootstrap-Refine
# Focus: Features with long-tail distributions to test binning robustness

import numpy as np
import pandas as pd
import sys
import os
import time
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import warnings
import river.tree
from river.tree.splitter import histogram_splitter, gaussian_splitter
warnings.filterwarnings('ignore')

# Add the VFDT directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from demo_util import train_tree_bootstrap_refine, train_tree, BOOTSTRAP_REFINE_AVAILABLE

    print("✅ Bootstrap-Refine framework loaded")
except ImportError as e:
    print(f"❌ Failed to import required modules: {e}")
    sys.exit(1)

# Try to import River for online decision trees
try:
    from river.tree import HoeffdingTreeClassifier, ExtremelyFastDecisionTreeClassifier

    RIVER_AVAILABLE = True
    print("✅ River framework available")
except ImportError:
    RIVER_AVAILABLE = False
    print("⚠️  River framework not available")


class LongTailDistributionBenchmark:
    """
    Specialized benchmark for testing long-tail distribution robustness.

    This benchmark generates datasets where features follow heavy long-tail distributions:
    - Most values concentrated in small intervals (e.g., 90% in [0.9, 1.0])
    - Few values scattered in remaining space (e.g., 10% in [0.0, 0.9])

    This tests whether traditional decision tree binning strategies fail
    when faced with extremely unbalanced feature distributions.
    """

    def __init__(self, n_runs=3, sample_limit=18000):
        self.n_runs = n_runs
        self.sample_limit = sample_limit
        self.results = []
        print("📊 Long-tail Distribution Dataset Benchmark Initialized")
        print(f"   Runs: {n_runs}, Sample limit: {sample_limit}")

    # =============================================================================
    # LONG-TAIL DATA GENERATION
    # =============================================================================

    def generate_longtail_datasets(self, run_seed=None):
        """
        Generate multiple long-tail distribution datasets with different complexities.

        Returns:
            Dictionary of datasets with varying long-tail characteristics
        """
        # if run_seed is not None:
        #     np.random.seed(run_seed)
        # else:
        #     np.random.seed(42)

        print("📊 Generating Long-tail Distribution Datasets...")
        datasets = {}

        # Dataset 1: Simple Long-tail (testing basic binning issues)
        print("   📈 Simple Long-tail (15 features, extreme concentration)")
        datasets['simple_longtail'] = self._generate_simple_longtail_data()

        # # Dataset 2: Mixed Long-tail (different tail directions)
        # print("   📈 Mixed Long-tail (18 features, mixed tail directions)")
        # datasets['mixed_longtail'] = self._generate_mixed_longtail_data()

        # Dataset 3: Dynamic Long-tail (tails shift over time)
        print("   📈 Dynamic Long-tail (20 features, concept drift)")
        datasets['dynamic_longtail'] = self._generate_dynamic_longtail_data()

        print(f"   ✅ Generated {len(datasets)} long-tail datasets")
        return datasets

    def _generate_simple_longtail_data(self):
        """
        Generate simple long-tail dataset where most features are heavily skewed.
        90% of values in [0.85, 1.0], 10% in [0.0, 0.85]
        """
        n_samples = min(self.sample_limit, 18000)
        n_features = 20 # default 15

        print(f"      🎲 Generating {n_samples} samples with extreme concentration...")

        # Generate features with extreme long-tail distribution
        X = np.zeros((n_samples, n_features))

        for i in range(n_features):
            if i < 8:  # First 8 features: right-tailed (concentrated near 1.0)
                # 90% of data in [0.85, 1.0], 10% in [0.0, 0.85]
                concentrate_mask = np.random.random(n_samples) < 0.9
                X[concentrate_mask, i] = np.random.uniform(0.85, 1.0, np.sum(concentrate_mask))
                X[~concentrate_mask, i] = np.random.uniform(0.0, 0.85, np.sum(~concentrate_mask))

            elif i < 12:  # Features 8-11: left-tailed (concentrated near 0.0)
                # 90% of data in [0.0, 0.15], 10% in [0.15, 1.0]
                concentrate_mask = np.random.random(n_samples) < 0.9
                X[concentrate_mask, i] = np.random.uniform(0.0, 0.15, np.sum(concentrate_mask))
                X[~concentrate_mask, i] = np.random.uniform(0.15, 1.0, np.sum(~concentrate_mask))

            else:  # Features 12-14: moderate concentration (for comparison)
                # 70% in [0.6, 0.8], 30% elsewhere
                concentrate_mask = np.random.random(n_samples) < 0.7
                X[concentrate_mask, i] = np.random.uniform(0.6, 0.8, np.sum(concentrate_mask))
                X[~concentrate_mask, i] = np.random.uniform(0.0, 1.0, np.sum(~concentrate_mask))

        # Generate target based on long-tail feature interactions
        y = self._generate_longtail_target(X, target_type='simple')

        return self._convert_to_streaming_format(X, y, batch_size=600)

    # def _generate_mixed_longtail_data(self):
    #     """
    #     Generate mixed long-tail dataset with different tail directions and shapes.
    #     """
    #     n_samples = min(self.sample_limit, 18000)
    #     n_features = 18
    #
    #     print(f"      🎲 Generating {n_samples} samples with mixed tail patterns...")
    #
    #     X = np.zeros((n_samples, n_features))
    #
    #     for i in range(n_features):
    #         if i < 6:  # Extreme right concentration
    #             # 95% in [0.9, 1.0], 5% elsewhere
    #             concentrate_mask = np.random.random(n_samples) < 0.95
    #             X[concentrate_mask, i] = np.random.uniform(0.9, 1.0, np.sum(concentrate_mask))
    #             X[~concentrate_mask, i] = np.random.uniform(0.0, 0.9, np.sum(~concentrate_mask))
    #
    #         elif i < 12:  # Extreme left concentration
    #             # 95% in [0.0, 0.1], 5% elsewhere
    #             concentrate_mask = np.random.random(n_samples) < 0.95
    #             X[concentrate_mask, i] = np.random.uniform(0.0, 0.1, np.sum(concentrate_mask))
    #             X[~concentrate_mask, i] = np.random.uniform(0.1, 1.0, np.sum(~concentrate_mask))
    #
    #         elif i < 15:  # Beta distribution (heavily skewed)
    #             # Use Beta(0.3, 3) for left-skewed
    #             X[:, i] = np.random.beta(0.3, 3, n_samples)
    #
    #         else:  # Features 15-17: Power law distribution
    #             # Generate power law, then normalize to [0,1]
    #             power_samples = np.random.pareto(0.5, n_samples) + 1
    #             X[:, i] = (power_samples - 1) / (np.max(power_samples) - 1)
    #
    #     # Generate complex target based on long-tail interactions
    #     y = self._generate_longtail_target(X, target_type='mixed')
    #
    #     return self._convert_to_streaming_format(X, y, batch_size=750)

    def _generate_dynamic_longtail_data(self):
        """
        Generate dynamic long-tail dataset where concentration points shift over time.
        This creates concept drift in the long-tail distributions.
        """
        n_samples = min(self.sample_limit, 18000)
        n_features = 20

        print(f"      🎲 Generating {n_samples} samples with shifting tail patterns...")

        X = np.zeros((n_samples, n_features))
        time_progression = np.linspace(0, 4 * np.pi, n_samples)

        for i in range(n_features):
            for j in range(n_samples):
                # Concentration point shifts over time
                time_factor = (np.sin(time_progression[j] + i * np.pi / 4) + 1) / 2  # [0, 1]

                if i < 10:  # First 10 features: shifting concentration
                    # Concentration point moves from 0.1 to 0.9 over time
                    concentration_center = 0.1 + 0.8 * time_factor
                    concentration_width = 0.05  # Narrow window

                    if np.random.random() < 0.85:  # 85% concentrated
                        X[j, i] = np.clip(
                            np.random.normal(concentration_center, concentration_width), 0, 1
                        )
                    else:  # 15% scattered
                        X[j, i] = np.random.uniform(0, 1)

                else:  # Features 10-19: changing tail direction
                    # Tail direction changes over time
                    if time_factor < 0.5:  # First half: right-tailed
                        if np.random.random() < 0.9:
                            X[j, i] = np.random.uniform(0.8, 1.0)
                        else:
                            X[j, i] = np.random.uniform(0.0, 0.8)
                    else:  # Second half: left-tailed
                        if np.random.random() < 0.9:
                            X[j, i] = np.random.uniform(0.0, 0.2)
                        else:
                            X[j, i] = np.random.uniform(0.2, 1.0)

        # Generate target with concept drift
        y = self._generate_longtail_target(X, target_type='dynamic', time_progression=time_progression)

        return self._convert_to_streaming_format(X, y, batch_size=900)

    def _generate_longtail_target(self, X, target_type='simple', time_progression=None):
        """
        Generate target labels based on long-tail feature interactions.

        The key insight: traditional binning struggles with long-tail features,
        so we create decision boundaries that depend on these edge cases.
        """
        n_samples = X.shape[0]
        n_features = X.shape[1]
        y = np.zeros(n_samples, dtype=int)

        for i in range(n_samples):
            prob = 0.5  # Base probability

            if target_type == 'simple':
                # Decision depends on extreme values (where binning fails)

                # Rule 1: If any right-tailed feature is in the rare low region
                for j in range(8):  # Right-tailed features
                    if X[i, j] < 0.3:  # Rare region
                        prob += 0.15

                # Rule 2: If any left-tailed feature is in the rare high region
                for j in range(8, 12):  # Left-tailed features
                    if X[i, j] > 0.7:  # Rare region
                        prob += 0.12

                # Rule 3: Interaction between concentrated features
                if X[i, 0] > 0.9 and X[i, 8] < 0.1:
                    prob += 0.2

            elif target_type == 'mixed':
                # More complex rules involving multiple tail types

                # Count features in extreme regions
                extreme_high = np.sum(X[i, :6] > 0.95)  # Right-concentrated
                extreme_low = np.sum(X[i, 6:12] < 0.05)  # Left-concentrated

                if extreme_high >= 2:
                    prob += 0.2
                if extreme_low >= 2:
                    prob += 0.15
                if extreme_high >= 1 and extreme_low >= 1:
                    prob += 0.25  # Interaction bonus

                # Beta and power law features
                beta_high = np.sum(X[i, 12:15] > 0.8)
                if beta_high >= 2:
                    prob += 0.1

            elif target_type == 'dynamic':
                # Rules change over time
                time_factor = (np.sin(time_progression[i]) + 1) / 2 if time_progression is not None else 0.5

                # Early time: focus on right concentration
                if time_factor < 0.3:
                    for j in range(5):
                        if X[i, j] > 0.95:
                            prob += 0.1

                # Late time: focus on left concentration
                elif time_factor > 0.7:
                    for j in range(5, 10):
                        if X[i, j] < 0.05:
                            prob += 0.1

                # Middle time: interaction effects
                else:
                    high_features = np.sum(X[i, :5] > 0.9)
                    low_features = np.sum(X[i, 5:10] < 0.1)
                    if high_features + low_features >= 3:
                        prob += 0.15

            # Add some noise to make it realistic
            prob += np.random.normal(0, 0.1)

            # Clip and generate binary label
            prob = np.clip(prob, 0.1, 0.9)
            y[i] = np.random.binomial(1, prob)

        return y

    def _convert_to_streaming_format(self, X, y, batch_size=600):
        """Convert data to streaming format for online learning."""
        # Create streaming batches
        n_batches = len(X) // batch_size
        train_stream = []
        test_stream = []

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
                nb_threshold=-1, leaf_prediction='mc', merit_preprune=False,
                splitter=histogram_splitter.HistogramSplitter(n_bins=5, n_splits=5)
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

            # GradTree configuration (adapted for long-tail distributions)
            gradtree_params = {
                'objective': 'binary' if n_classes == 2 else 'classification',
                'depth': 4, 'learning_rate_index': 0.001, 'learning_rate_values': 0.001,
                'learning_rate_leaf': 0.01, 'optimizer': 'SWA', 'epochs': 1,
                'batch_size': 2, 'early_stopping_epochs': 2
            }

            gradtree = GradTree(gradtree_params, {})
            gradtree.cat_idx = []
            gradtree.fit(all_train_X, all_train_y, epochs=25, verbose=0)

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
        """Run Bootstrap-then-Refine framework."""
        try:
            start_time = time.time()

            # Long-tail specific parameters
            transition_params = {'hconv': 3, 'wconv': 10}
            stage_2_params = {
                'epochs': 1, 'learning_rate_index': 0.0001, 'learning_rate_values': 0.0001,
                'learning_rate_leaf': 0.005, 'early_stopping_epochs': 2, 'batch_size': 2
            }
            dfdt_params = {
                'delta': 0.05, 'tau': 0.03, 'rho': 0.3,
                'n_min': 30, 'restructure_interval': 150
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

    def run_complete_experiment(self, run_seed=None):
        """Execute the complete long-tail distribution experiment."""
        print("\n🔬 Starting Long-tail Distribution Experiment")
        print("=" * 60)

        datasets = self.generate_longtail_datasets(run_seed)
        all_results = []

        methods = [
            ('True Hoeffding Tree', self.run_true_hoeffding_tree),
            ('EFDT', self.run_efdt_tree),
            ('GradTree', self.run_gradtree_baseline),
            ('Bootstrap-Refine', self.run_bootstrap_refine)
        ]

        for dataset_name, (train_data, test_data) in datasets.items():
            print(f"\n📊 Testing {dataset_name}:")
            print(f"   Steps: {len(train_data)}, Features: {train_data[0][0].shape[1]}")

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

    def run_multiple_experiments(self):
        """Run multiple experiments with statistical analysis."""
        print(f"\n🔄 Running {self.n_runs} independent experiments...")

        all_experiments_results = []
        for run_i in range(self.n_runs):
            print(f"\n🎯 Run {run_i + 1}/{self.n_runs}")
            run_seed = 42 + run_i * 1000
            results = self.run_complete_experiment(run_seed)
            all_experiments_results.append(results)

        # Add statistical analysis
        self._display_statistical_analysis(all_experiments_results)
        return all_experiments_results

    def _display_statistical_analysis(self, all_experiments_results):
        """Display statistical analysis across multiple runs."""
        print("\n" + "=" * 70)
        print(f"📊 STATISTICAL ANALYSIS ({self.n_runs} RUNS)")
        print("=" * 70)

        # Organize results by method and dataset
        methods = ['True Hoeffding Tree', 'EFDT', 'GradTree', 'Bootstrap-Refine']
        datasets = ['simple_longtail', 'mixed_longtail', 'dynamic_longtail']

        # Collect all results
        method_dataset_results = {}
        method_dataset_times = {}

        for method in methods:
            method_dataset_results[method] = {}
            method_dataset_times[method] = {}
            for dataset in datasets:
                method_dataset_results[method][dataset] = []
                method_dataset_times[method][dataset] = []

        # Process all experiment results
        for experiment_results in all_experiments_results:
            for result in experiment_results:
                if result['success']:
                    method = result['method']
                    dataset = result['dataset']
                    if method in method_dataset_results and dataset in method_dataset_results[method]:
                        method_dataset_results[method][dataset].append(result['final_accuracy'])
                        method_dataset_times[method][dataset].append(result['training_time'])

        # Display accuracy results table
        print("\n🎯 Accuracy Results (Mean ± Std):")
        print("-" * 70)
        header = "Dataset".ljust(20)
        for method in methods:
            header += f"{method}".ljust(18)
        print(header)
        print("-" * 70)

        for dataset in datasets:
            row = f"{dataset}".ljust(20)
            for method in methods:
                results = method_dataset_results[method][dataset]
                if results:
                    mean_acc = np.mean(results)
                    std_acc = np.std(results)
                    row += f"{mean_acc:.3f}±{std_acc:.3f}".ljust(18)
                else:
                    row += "N/A".ljust(18)
            print(row)

        # Display timing results table
        print("\n⏱️ Training Time Results (Mean ± Std seconds):")
        print("-" * 70)
        header = "Dataset".ljust(20)
        for method in methods:
            header += f"{method}".ljust(18)
        print(header)
        print("-" * 70)

        for dataset in datasets:
            row = f"{dataset}".ljust(20)
            for method in methods:
                times = method_dataset_times[method][dataset]
                if times:
                    mean_time = np.mean(times)
                    std_time = np.std(times)
                    row += f"{mean_time:.1f}±{std_time:.1f}".ljust(18)
                else:
                    row += "N/A".ljust(18)
            print(row)

        # Performance ranking analysis
        print("\n🏆 Performance Ranking Summary:")
        print("-" * 50)

        # Calculate wins/losses for Bootstrap-Refine
        bootstrap_wins = 0
        bootstrap_total = 0

        for dataset in datasets:
            bootstrap_results = method_dataset_results['Bootstrap-Refine'][dataset]
            if bootstrap_results:
                bootstrap_mean = np.mean(bootstrap_results)

                print(f"\n{dataset}:")
                dataset_means = []
                for method in methods:
                    method_results = method_dataset_results[method][dataset]
                    if method_results:
                        method_mean = np.mean(method_results)
                        dataset_means.append((method, method_mean))

                # Sort by performance
                dataset_means.sort(key=lambda x: x[1], reverse=True)

                for i, (method, mean_acc) in enumerate(dataset_means, 1):
                    marker = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
                    print(f"   {marker} {i}. {method}: {mean_acc:.3f}")

                    if method == 'Bootstrap-Refine' and i == 1:
                        bootstrap_wins += 1
                    if method == 'Bootstrap-Refine':
                        bootstrap_total += 1

        # Overall summary
        print(f"\n📊 Bootstrap-Refine Overall Performance:")
        print(f"   Wins: {bootstrap_wins}/{bootstrap_total} datasets")
        print(
            f"   Win rate: {bootstrap_wins / bootstrap_total * 100:.1f}%" if bootstrap_total > 0 else "   Win rate: N/A")

        # Stability analysis
        print(f"\n📈 Stability Analysis (Standard Deviation):")
        for dataset in datasets:
            bootstrap_results = method_dataset_results['Bootstrap-Refine'][dataset]
            if bootstrap_results and len(bootstrap_results) > 1:
                std_acc = np.std(bootstrap_results)
                stability = "Stable" if std_acc < 0.05 else "Moderate" if std_acc < 0.15 else "Unstable"
                print(f"   {dataset}: {std_acc:.3f} ({stability})")

        print("=" * 70)

    def _display_results(self, all_results):
        """Display comprehensive results."""
        print("\n" + "=" * 70)
        print("📊 LONG-TAIL DISTRIBUTION EXPERIMENT RESULTS")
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

        # Analyze long-tail robustness
        print("\n📈 Long-tail Distribution Robustness Analysis:")
        for dataset in pivot_accuracy.index:
            print(f"\n   {dataset}:")
            dataset_results = pivot_accuracy.loc[dataset].sort_values(ascending=False)
            for i, (method, acc) in enumerate(dataset_results.items(), 1):
                if not pd.isna(acc):
                    print(f"      {i}. {method}: {acc:.3f}")

        print("=" * 70)

    # =============================================================================
    # UTILITY METHODS
    # =============================================================================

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


def main():
    """Main function to run long-tail distribution benchmark."""
    print("📊 Long-tail Distribution Robustness Benchmark")
    print("Testing decision tree binning robustness with extreme distributions")
    print("=" * 70)

    # Configuration
    n_runs = 10  # Number of independent runs
    sample_limit = 18000

    # Create and run benchmark
    benchmark = LongTailDistributionBenchmark(n_runs=n_runs, sample_limit=sample_limit)

    if n_runs == 1:
        print("🎯 Running single experiment...")
        results = benchmark.run_complete_experiment()
    else:
        print(f"🎯 Running {n_runs} independent experiments...")
        results = benchmark.run_multiple_experiments()

    print(f"\n🎉 Long-tail distribution benchmark completed!")
    return results


if __name__ == "__main__":
    results = main()

