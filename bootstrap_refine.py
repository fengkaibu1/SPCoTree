# bootstrap_refine.py
# Unified Bootstrap-then-Refine Framework for DFDT Enhancement
#
# This module contains all components needed for the two-stage learning framework:
# Stage 1: Structure learning with DFDT + preprocessing + transition detection
# Stage 2: Parameter optimization with GradTree (to be implemented)
#
# Architecture Overview:
# - Data Preprocessing: Convert mixed-type features to [0,1] bounded format
# - Structure Learning: Enhanced DFDT with 0.5 threshold logic
# - Transition Detection: Multi-criteria approach to determine stage switching
# - Parameter Optimization: GradTree integration (future implementation)

import numpy as np
import pandas as pd
import category_encoders as ce
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List, Dict, Any, Optional
from collections import deque
import warnings


# ============================================================================
# PHASE 1A: DATA PREPROCESSING PIPELINE
# ============================================================================

class BootstrapRefinPreprocessor:
    """
    Unified preprocessing pipeline for mixed-type features in Bootstrap-then-Refine framework.

    This class implements the four-step preprocessing strategy:
    1. Binary feature normalization (True/False → 1/0, etc.)
    2. Categorical encoding (LeaveOneOut ≥10 categories, OneHot <10 categories)
    3. Min-max scaling to [0,1] range
    4. Maintain semantic meaning (no binary conversion at this stage)

    The output is compatible with DFDT's unified 0.5 threshold logic.
    """

    def __init__(self, high_cardinality_threshold: int = 100):
        """
        Initialize preprocessor with encoding strategies.

        Args:
            high_cardinality_threshold: Threshold for LeaveOneOut vs OneHot encoding
        """
        self.high_cardinality_threshold = high_cardinality_threshold
        self.feature_types_ = {}
        self.binary_features_ = []
        self.categorical_features_ = []
        self.numerical_features_ = []

        # Encoders - these will be fitted during the fit() process
        self.loo_encoder = None
        self.ohe_encoder = None
        self.scaler = MinMaxScaler()

        # Mapping information for consistency between train/test
        self.original_feature_names_ = None
        self.processed_feature_names_ = None
        self.is_fitted_ = False

    def _identify_feature_types(self, X: pd.DataFrame) -> None:
        """
        Identify and categorize feature types for appropriate preprocessing.

        This method acts like a data detective, examining each feature to determine
        its nature and the most appropriate preprocessing strategy.
        """
        self.binary_features_ = []
        self.categorical_features_ = []
        self.numerical_features_ = []
        self.feature_types_ = {}

        for col in X.columns:
            unique_vals = X[col].dropna().unique()
            n_unique = len(unique_vals)

            # Check if binary feature - this is crucial for preserving semantics
            if n_unique == 2:
                sorted_vals = sorted(unique_vals)
                if self._is_binary_pattern(sorted_vals):
                    self.binary_features_.append(col)
                    self.feature_types_[col] = 'binary'
                    continue

            # Check if numerical - pandas provides reliable type detection
            if pd.api.types.is_numeric_dtype(X[col]):
                self.numerical_features_.append(col)
                self.feature_types_[col] = 'numerical'
            else:
                # Everything else is categorical
                self.categorical_features_.append(col)
                self.feature_types_[col] = 'categorical'

    def _is_binary_pattern(self, sorted_vals) -> bool:
        """
        Detect various binary representation patterns in data.

        This method recognizes common ways that binary data appears in real datasets,
        from the obvious (0/1) to the subtle (yes/no, true/false variants).
        """
        # Common binary patterns found in real-world data
        binary_patterns = [
            [0, 1], [0.0, 1.0], [False, True],
            ['0', '1'], ['false', 'true'], ['False', 'True'],
            ['no', 'yes'], ['No', 'Yes'], ['n', 'y'], ['N', 'Y']
        ]

        # Convert to lowercase strings for robust comparison
        str_vals = [str(v).lower() for v in sorted_vals]

        for pattern in binary_patterns:
            pattern_str = [str(p).lower() for p in pattern]
            if str_vals == pattern_str:
                return True
        return False

    def _normalize_binary_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Convert all binary features to strict 0/1 integer format.

        This ensures consistency regardless of how binary data was originally encoded.
        Think of this as translating different languages into a common tongue.
        """
        X_processed = X.copy()

        for col in self.binary_features_:
            unique_vals = sorted(X[col].dropna().unique())

            if len(unique_vals) == 2:
                # Create mapping: first value → 0, second value → 1
                # This maintains the natural ordering while standardizing format
                mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
                X_processed[col] = X[col].map(mapping).fillna(0).astype(int)

        return X_processed

    def _prepare_categorical_encoding(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> Tuple[List, List]:
        """
        Categorize categorical features based on cardinality for optimal encoding strategy.

        High cardinality features get LeaveOneOut encoding (preserves target relationship)
        Low cardinality features get OneHot encoding (avoids spurious ordering)
        """
        low_cardinality = []
        high_cardinality = []

        for col in self.categorical_features_:
            n_unique = X[col].nunique()
            if n_unique < self.high_cardinality_threshold:
                low_cardinality.append(col)
            else:
                high_cardinality.append(col)

        return low_cardinality, high_cardinality

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> 'BootstrapRefinPreprocessor':
        """
        Fit the preprocessing pipeline on training data.

        This method learns the transformations needed without applying them yet.
        Like a teacher studying the class before designing the curriculum.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        self.original_feature_names_ = list(X.columns)

        # Step 1: Understand the data structure
        self._identify_feature_types(X)

        # Step 2: Normalize binary features to consistent format
        X_binary_normalized = self._normalize_binary_features(X)

        # Step 3: Plan categorical encoding strategy
        low_card_cats, high_card_cats = self._prepare_categorical_encoding(X, y)

        # Step 4: Fit categorical encoders with appropriate strategies
        if high_card_cats:
            self.loo_encoder = ce.LeaveOneOutEncoder(cols=high_card_cats, handle_missing='return_nan')
            if y is not None:
                self.loo_encoder.fit(X_binary_normalized, y)
            else:
                warnings.warn("No target provided for LeaveOneOut encoding. Using fallback strategy.")
                # Use a dummy target for fitting - not ideal but functional
                self.loo_encoder.fit(X_binary_normalized, np.zeros(len(X)))

        if low_card_cats:
            self.ohe_encoder = ce.OneHotEncoder(cols=low_card_cats, handle_missing='return_nan')
            self.ohe_encoder.fit(X_binary_normalized)

        # Step 5: Apply encodings to determine final feature space
        X_encoded = self._apply_categorical_encodings(X_binary_normalized, y)

        # Step 6: Fit the min-max scaler to ensure [0,1] output range
        self.scaler.fit(X_encoded)

        # Store metadata for consistency
        self.processed_feature_names_ = list(X_encoded.columns)
        self.is_fitted_ = True

        return self

    def _apply_categorical_encodings(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Apply the fitted categorical encodings to transform the data."""
        X_encoded = X.copy()

        # Apply LeaveOneOut encoding for high-cardinality features
        if self.loo_encoder is not None:
            if y is not None:
                X_encoded = self.loo_encoder.transform(X_encoded, y)
            else:
                X_encoded = self.loo_encoder.transform(X_encoded)

        # Apply OneHot encoding for low-cardinality features
        if self.ohe_encoder is not None:
            X_encoded = self.ohe_encoder.transform(X_encoded)

        # Handle missing values with domain-appropriate strategies
        for col in X_encoded.columns:
            if X_encoded[col].isnull().any():
                if col in self.numerical_features_ or col in self.binary_features_:
                    # Use median for numerical/binary features
                    X_encoded[col].fillna(X_encoded[col].median(), inplace=True)
                else:
                    # Use zero for encoded categorical features
                    X_encoded[col].fillna(0, inplace=True)

        return X_encoded

    # 在bootstrap_refine.py的BootstrapRefinPreprocessor类中添加/修改transform方法

    def transform(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Transform input data through the fitted preprocessing pipeline.
        修复版本：确保输出严格在[0,1]范围内
        """
        if not self.is_fitted_:
            raise ValueError("Preprocessor must be fitted before transform.")

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.original_feature_names_)

        # Apply the full preprocessing pipeline
        X_binary_normalized = self._normalize_binary_features(X)
        X_encoded = self._apply_categorical_encodings(X_binary_normalized, y)
        X_scaled = self.scaler.transform(X_encoded)

        # 修复：强制裁剪到[0,1]范围，避免浮点精度问题
        X_scaled = np.clip(X_scaled, 0.0, 1.0)

        # 验证结果范围
        if X_scaled.min() < -0.001 or X_scaled.max() > 1.001:  # 允许小的浮点误差
            print(f"⚠️  Warning: Scaled features outside [0,1]: [{X_scaled.min():.6f}, {X_scaled.max():.6f}]")
            print("   Applying corrective clipping...")
            X_scaled = np.clip(X_scaled, 0.0, 1.0)

        return X_scaled

    def fit_transform(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit and transform in one step - convenient for training data."""
        return self.fit(X, y).transform(X, y)

    def get_feature_info(self) -> Dict[str, Any]:
        """
        Provide comprehensive information about the preprocessing pipeline.

        This is invaluable for understanding what transformations were applied
        and debugging any issues that might arise.
        """
        if not self.is_fitted_:
            return {"status": "not_fitted"}

        return {
            "status": "fitted",
            "original_features": len(self.original_feature_names_),
            "processed_features": len(self.processed_feature_names_),
            "binary_features": len(self.binary_features_),
            "categorical_features": len(self.categorical_features_),
            "numerical_features": len(self.numerical_features_),
            "feature_types": self.feature_types_,
            "high_cardinality_threshold": self.high_cardinality_threshold
        }


# ============================================================================
# PHASE 2: STAGE TRANSITION DETECTION
# ============================================================================

class StageTransitionDetector:
    """
    Multi-criteria detector for determining when to transition from Stage 1 to Stage 2.

    This class implements a sophisticated monitoring system that watches for signs
    that the structure learning phase has stabilized and is ready for parameter
    optimization. Think of it as an experienced coach who knows when an athlete
    is ready to move from basic training to advanced techniques.
    """

    def __init__(self,
                 hconv: int = 2,
                 wconv: int = 3):
        """
        Initialize transition detector with configurable criteria.

        The default parameters are conservative to ensure we don't transition
        prematurely, which could hurt the final model quality.
        """
        self.hconv = hconv  # 检查的上层层数
        self.wconv = wconv  # 需要连续稳定的次数

        # State tracking - only what we need
        self.step_count = 0
        self.upper_layer_history = deque(maxlen=wconv + 1)
        self.transition_triggered = False
        self.transition_step = None

        # Simple status tracking
        self.last_upper_features = None
        self.consecutive_stable_count = 0

    def update_tree_state(self, tree_size: int, tree_structure_info: Dict) -> None:
        """
        Update detector state with current tree information.

        Args:
            tree_size: Current number of nodes in tree (kept for compatibility)
            tree_structure_info: Tree structure information from TreeStateTracker
        """
        self.step_count += 1

        # Extract upper layer features (only what we need)
        upper_layer_splits = self._extract_upper_layer_splits(tree_structure_info)
        self.upper_layer_history.append(upper_layer_splits)

        # Update consecutive stability counter
        self._update_stability_counter(upper_layer_splits)

    def _extract_upper_layer_splits(self, tree_structure_info: Dict) -> List[int]:
        """
        Extract split feature indices from the tree's upper layers.
        """
        upper_splits = tree_structure_info.get("upper_layer_splits", [])
        return upper_splits[:self.hconv] if upper_splits else []  # 使用self.hconv而不是hardcoded的convergence_depth

    def _update_stability_counter(self, current_upper_features: List[int]) -> None:
        """
        Update the consecutive stability counter based on current upper layer features.

        Args:
            current_upper_features: Feature indices from upper layers of current tree
        """
        if self.last_upper_features is None:
            # First time seeing features
            self.last_upper_features = current_upper_features
            self.consecutive_stable_count = 1
        elif current_upper_features == self.last_upper_features:
            # Features unchanged, increment counter
            self.consecutive_stable_count += 1
        else:
            # Features changed, reset counter
            self.last_upper_features = current_upper_features
            self.consecutive_stable_count = 1

    def _check_upper_layer_consistency(self) -> bool:
        """
        Check if upper layer features have been consistent for wconv steps.

        Returns:
            True if features have been stable for required number of steps
        """
        return self.consecutive_stable_count >= self.wconv

    def should_transition(self) -> bool:
        """
        Determine if transition should occur based on upper layer consistency.

        Returns:
            True if upper layer features have been stable for wconv consecutive steps
        """
        if self.transition_triggered:
            return False  # Prevent multiple triggers

        should_transition = self._check_upper_layer_consistency()

        if should_transition:
            self.transition_triggered = True
            self.transition_step = self.step_count

        return should_transition

    def get_status_report(self) -> Dict[str, Any]:
        """Generate simplified status report for monitoring and debugging."""
        return {
            "step_count": self.step_count,
            "transition_triggered": self.transition_triggered,
            "transition_step": self.transition_step,
            "upper_layer_consistency": self._check_upper_layer_consistency(),
            "consecutive_stable_count": self.consecutive_stable_count,
            "current_upper_features": self.last_upper_features,
            "parameters": {
                "hconv": self.hconv,
                "wconv": self.wconv
            }
        }


class DriftTransitionDetector:
    """
    Detects concept drift during Stage 2 (parameter refinement) and signals a
    transition back to Stage 1 (structure learning).

    While ``StageTransitionDetector`` watches the *structure* for convergence
    (Stage 1 -> Stage 2), this class watches *predictive accuracy* during
    Stage 2 for a statistically significant degradation that indicates the
    frozen structure learned in Stage 1 no longer fits the data (Stage 2 ->
    Stage 1). It follows the design in the paper's drift-detection criterion:

        A_global - A_recent >= eps_drift,
        eps_drift = sqrt( ln(1/delta_drift) / (2 * w) )

    where ``A_recent`` is the accuracy over the most recent ``w`` instances
    and ``A_global`` is the cumulative accuracy since the current Stage 2
    segment began. Unlike the information-gain Hoeffding bound used for
    splitting/pruning, this bound is applied to a plain accuracy difference
    (a quantity bounded in [0, 1]), so no log2(num_classes) range factor is
    applied here -- that factor is specific to entropy-based information
    gain, not to raw accuracy.

    A fresh instance of this detector should be created each time Stage 2
    begins (i.e., do not reuse one across multiple Stage 1 <-> Stage 2
    cycles), since both the recent-window buffer and the global accuracy
    accumulator are defined relative to "since Stage 2 began".
    """

    def __init__(self, w: int = 500, delta_drift: float = 0.01):
        if w <= 0:
            raise ValueError("w (window size) must be positive")
        if not (0 < delta_drift < 1):
            raise ValueError("delta_drift must be in (0, 1)")

        self.w = w
        self.delta_drift = delta_drift

        # Sliding window of the most recent w per-instance correctness
        # indicators (1 = correct, 0 = incorrect), used for A_recent.
        self._recent_window = deque(maxlen=w)

        # Running totals since this Stage 2 segment began, used for
        # A_global. Kept separately from the window so A_global reflects
        # *all* instances seen in Stage 2, not just the last w.
        self._global_correct = 0
        self._global_count = 0

        self.reverted = False
        self.revert_step = None  # instance index (within this Stage 2 segment) at which reversion triggered
        self._step_count = 0

    def update(self, correctness) -> None:
        """
        Record the correctness of one or more predictions made during Stage 2.

        Args:
            correctness: a single 0/1 (or bool) value, or an array-like of
                per-instance 0/1 values (e.g. ``(y_pred == y_true).astype(int)``
                for a whole batch), appended to the stream in order.
        """
        values = np.atleast_1d(np.asarray(correctness, dtype=float))
        for v in values:
            v = float(v)
            self._recent_window.append(v)
            self._global_correct += v
            self._global_count += 1
            self._step_count += 1

    def _epsilon_drift(self) -> float:
        return float(np.sqrt(np.log(1.0 / self.delta_drift) / (2.0 * self.w)))

    def should_revert(self) -> bool:
        """
        Check whether the drift criterion is met.

        Returns False during the warm-up period (fewer than w instances
        seen since Stage 2 began, i.e. the recent window is not yet full)
        since A_recent is not yet a reliable w-sample estimate, and the
        comparison would also be biased by overlap with A_global.
        """
        if self.reverted:
            return False  # a detector instance only ever fires once
        if len(self._recent_window) < self.w:
            return False  # warm-up: window not yet full

        a_recent = float(np.mean(self._recent_window))
        a_global = self._global_correct / self._global_count
        eps_drift = self._epsilon_drift()

        if (a_global - a_recent) >= eps_drift:
            self.reverted = True
            self.revert_step = self._step_count
            return True
        return False

    def get_status_report(self) -> Dict[str, Any]:
        """Generate a status report for monitoring/debugging, mirroring the
        style of StageTransitionDetector.get_status_report()."""
        a_recent = float(np.mean(self._recent_window)) if self._recent_window else None
        a_global = (self._global_correct / self._global_count) if self._global_count else None
        return {
            "step_count": self._step_count,
            "window_filled": len(self._recent_window) >= self.w,
            "a_recent": a_recent,
            "a_global": a_global,
            "epsilon_drift": self._epsilon_drift(),
            "reverted": self.reverted,
            "revert_step": self.revert_step,
            "parameters": {
                "w": self.w,
                "delta_drift": self.delta_drift,
            },
        }


class TreeStateTracker:
    """
    Interface for extracting relevant state information from DFDT Tree objects.

    This class acts as a bridge between the DFDT implementation and our transition
    detection logic, providing a clean abstraction that doesn't require modifying
    the core DFDT code.
    """

    def __init__(self):
        self.previous_splits = {}

    def extract_tree_structure_info(self, tree) -> Dict[str, Any]:
        """
        Extract comprehensive structure information from a Tree object.

        This method understands the internal structure of DFDT trees and
        extracts the information needed for transition detection.
        """
        structure_info = {
            "size": tree.size,
            "upper_layer_splits": self._get_upper_layer_splits(tree),
            "depth": self._estimate_tree_depth(tree),
            "feature_count": getattr(tree, 'feature_count', 0)
        }

        return structure_info

    def _get_upper_layer_splits(self, tree, max_depth: int = 2) -> List[int]:
        """
        Extract split feature indices from tree's upper layers using depth-limited traversal.

        We use a controlled traversal to avoid examining the entire tree,
        focusing only on the structurally most important decisions.
        """
        upper_splits = []

        def traverse_upper_layers(node, current_depth):
            if current_depth > max_depth or node.is_leaf:
                return

            # Record this node's split feature if it exists
            if hasattr(node, 'split_column') and node.split_column is not None:
                upper_splits.append(node.split_column)

            # Recursively examine children within depth limit
            if not node.is_leaf:
                if node.lhs:
                    traverse_upper_layers(node.lhs, current_depth + 1)
                if node.rhs:
                    traverse_upper_layers(node.rhs, current_depth + 1)

        # Begin traversal from the root
        traverse_upper_layers(tree, 0)
        return upper_splits

    def _estimate_tree_depth(self, tree) -> int:
        """
        Calculate the maximum depth of the tree through recursive traversal.

        This provides insight into tree complexity and helps validate that
        our convergence detection is operating on meaningful structures.
        """

        def get_depth(node):
            if node.is_leaf:
                return 0
            left_depth = get_depth(node.lhs) if node.lhs else 0
            right_depth = get_depth(node.rhs) if node.rhs else 0
            return 1 + max(left_depth, right_depth)

        return get_depth(tree)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def preprocess_bootstrap_refine_dataset(train_data: List[Tuple], test_data: List[Tuple],target_col: str = None) -> Tuple[List[Tuple], List[Tuple], BootstrapRefinPreprocessor]:
    """
    Preprocess entire dataset for Bootstrap-then-Refine framework.

    This function provides a convenient interface for preprocessing streaming
    data in the format expected by DFDT training functions.
    """
    if not train_data:
        raise ValueError("Training data cannot be empty")

    # Understand data structure from first batch
    first_X, first_y = train_data[0]
    if not isinstance(first_X, pd.DataFrame):
        first_X = pd.DataFrame(first_X)

    # Use first few batches for fitting to balance quality and efficiency
    fitting_batches = min(3, len(train_data))
    combined_X_list = []
    combined_y_list = []

    for i in range(fitting_batches):
        X_batch, y_batch = train_data[i]
        if not isinstance(X_batch, pd.DataFrame):
            X_batch = pd.DataFrame(X_batch, columns=first_X.columns)
        combined_X_list.append(X_batch)
        combined_y_list.append(y_batch)

    combined_X = pd.concat(combined_X_list, ignore_index=True)
    combined_y = np.concatenate(combined_y_list)

    # Fit preprocessor on representative sample
    preprocessor = BootstrapRefinPreprocessor()
    preprocessor.fit(combined_X, combined_y)

    # Transform all training batches
    processed_train = []
    for X_batch, y_batch in train_data:
        if not isinstance(X_batch, pd.DataFrame):
            X_batch = pd.DataFrame(X_batch, columns=first_X.columns)
        X_processed = preprocessor.transform(X_batch, y_batch)
        processed_train.append((X_processed, y_batch))

    # Transform all test batches
    processed_test = []
    for X_batch, y_batch in test_data:
        if not isinstance(X_batch, pd.DataFrame):
            X_batch = pd.DataFrame(X_batch, columns=first_X.columns)
        X_processed = preprocessor.transform(X_batch, y_batch)
        processed_test.append((X_processed, y_batch))

    return processed_train, processed_test, preprocessor


# ============================================================================
# DEMONSTRATION AND TESTING
# ============================================================================

"""
TreeStructureAnalyzer - Phase 1 of Tree-to-Parameters Extractor

This module analyzes Stage 1 DFDT tree structure and provides fundamental topology
information for the Bootstrap-then-Refine framework. It serves as the foundation
for converting irregular DFDT structures to regular GradTree matrix representations.

Key Responsibilities:
- Calculate actual maximum depth of DFDT tree
- Build bidirectional mapping between DFDT nodes and GradTree indices
- Identify node roles (active internal nodes vs logical leaf nodes)
- Handle edge cases like single-node trees and unbalanced structures
"""

import numpy as np
from collections import deque
from typing import Dict, Any, Tuple, Optional


class TreeStructureAnalyzer:
    """
    Analyzes DFDT tree structure to extract topology information needed for
    Stage 2 GradTree initialization.

    This class implements the "detective work" phase of our extraction process,
    understanding the natural structure of Stage 1 results and preparing the
    groundwork for matrix-based representation.
    """

    def __init__(self):
        # Initialize debugging and validation flags
        self.debug_mode = False
        self.validation_enabled = True

    def analyze_tree_structure(self, dfdt_tree) -> Dict[str, Any]:
        """
        Main analysis workflow that extracts all structural information from DFDT tree.

        Args:
            dfdt_tree: The DFDT tree object from Stage 1

        Returns:
            Dict containing:
            - depth: Maximum depth needed for GradTree structure
            - node_mapping: Bidirectional mapping between DFDT nodes and GradTree indices
            - node_roles: Role classification for each GradTree position
            - tree_metadata: Additional structural information
        """
        # Validate input tree
        if dfdt_tree is None:
            raise ValueError("DFDT tree cannot be None")

        # Handle edge case: completely empty tree
        if not hasattr(dfdt_tree, 'is_leaf'):
            raise ValueError("Invalid DFDT tree structure - missing required attributes")

        # Step 1: Calculate the maximum depth needed for GradTree structure
        max_depth = self._calculate_max_depth(dfdt_tree)

        # Step 2: Build bidirectional node mapping using BFS traversal
        dfdt_to_gradtree, gradtree_to_dfdt = self._build_node_mapping_bfs(dfdt_tree)

        # Step 3: Identify role of each position in GradTree structure
        node_roles = self._identify_node_roles(dfdt_tree, dfdt_to_gradtree)

        # Step 4: Generate additional metadata for debugging and validation
        tree_metadata = self._extract_tree_metadata(dfdt_tree, dfdt_to_gradtree, max_depth)

        # Step 5: Perform validation if enabled
        if self.validation_enabled:
            self._validate_analysis_results(dfdt_tree, max_depth, dfdt_to_gradtree, node_roles)

        analysis_result = {
            'depth': max_depth,
            'node_mapping': {
                'dfdt_to_gradtree': dfdt_to_gradtree,
                'gradtree_to_dfdt': gradtree_to_dfdt
            },
            'node_roles': node_roles,
            'tree_metadata': tree_metadata
        }

        if self.debug_mode:
            self._print_analysis_debug_info(analysis_result)

        return analysis_result

    def _calculate_max_depth(self, node, current_depth=0) -> int:
        """
        Recursively calculate maximum depth of DFDT tree.

        This method handles various tree structures including unbalanced trees,
        single-node trees, and trees with missing branches.

        Args:
            node: Current DFDT node being examined
            current_depth: Current depth from root (0-based)

        Returns:
            Maximum depth found in any path from root to leaf
        """
        # Base case: if this is a leaf node, return current depth + 1
        if node.is_leaf:
            return current_depth + 1

        # Initialize with current depth as minimum
        max_child_depth = current_depth + 1

        # Recursively check left child (lhs)
        if hasattr(node, 'lhs') and node.lhs is not None:
            left_depth = self._calculate_max_depth(node.lhs, current_depth + 1)
            max_child_depth = max(max_child_depth, left_depth)

        # Recursively check right child (rhs)
        if hasattr(node, 'rhs') and node.rhs is not None:
            right_depth = self._calculate_max_depth(node.rhs, current_depth + 1)
            max_child_depth = max(max_child_depth, right_depth)

        return max_child_depth

    def _build_node_mapping_bfs(self, dfdt_tree) -> Tuple[Dict[object, int], Dict[int, object]]:
        """
        Build bidirectional mapping between DFDT nodes and GradTree indices using BFS.

        This implements the core mapping strategy: traverse DFDT tree in breadth-first
        order and assign consecutive GradTree indices (0, 1, 2, ...) to maintain
        structural consistency with GradTree's standard indexing scheme.

        Args:
            dfdt_tree: Root node of DFDT tree

        Returns:
            Tuple of (dfdt_to_gradtree_dict, gradtree_to_dfdt_dict)
        """
        dfdt_to_gradtree = {}
        gradtree_to_dfdt = {}

        # Initialize BFS queue with root node
        queue = deque([(dfdt_tree, 0)])  # (dfdt_node, gradtree_index)
        dfdt_to_gradtree[dfdt_tree] = 0
        gradtree_to_dfdt[0] = dfdt_tree

        while queue:
            current_dfdt_node, current_gradtree_index = queue.popleft()

            # Skip if this is a leaf node (no children to process)
            if current_dfdt_node.is_leaf:
                continue

            # Process left child (lhs) - gets index 2*parent + 1
            if hasattr(current_dfdt_node, 'lhs') and current_dfdt_node.lhs is not None:
                left_gradtree_index = 2 * current_gradtree_index + 1
                dfdt_to_gradtree[current_dfdt_node.lhs] = left_gradtree_index
                gradtree_to_dfdt[left_gradtree_index] = current_dfdt_node.lhs
                queue.append((current_dfdt_node.lhs, left_gradtree_index))

            # Process right child (rhs) - gets index 2*parent + 2
            if hasattr(current_dfdt_node, 'rhs') and current_dfdt_node.rhs is not None:
                right_gradtree_index = 2 * current_gradtree_index + 2
                dfdt_to_gradtree[current_dfdt_node.rhs] = right_gradtree_index
                gradtree_to_dfdt[right_gradtree_index] = current_dfdt_node.rhs
                queue.append((current_dfdt_node.rhs, right_gradtree_index))

        return dfdt_to_gradtree, gradtree_to_dfdt

    def _identify_node_roles(self, dfdt_tree, dfdt_to_gradtree) -> Dict[int, str]:
        """
        Identify the role of each GradTree position based on DFDT node properties.

        Key insight: We classify positions based on DFDT's natural structure:
        - Active internal nodes: DFDT nodes where is_leaf=False (have split_column)
        - Logical leaf nodes: DFDT nodes where is_leaf=True (have category_p)

        Args:
            dfdt_tree: Root node of DFDT tree
            dfdt_to_gradtree: Mapping from DFDT nodes to GradTree indices

        Returns:
            Dict mapping GradTree indices to role strings
        """
        node_roles = {}

        # Traverse all mapped DFDT nodes and classify their roles
        for dfdt_node, gradtree_index in dfdt_to_gradtree.items():
            if dfdt_node.is_leaf:
                # Logical leaf: contains prediction logic (category_p)
                node_roles[gradtree_index] = 'logical_leaf'
            else:
                # Active internal node: contains split logic (split_column)
                node_roles[gradtree_index] = 'active_internal'

                # Validation: ensure internal nodes have required attributes
                if not hasattr(dfdt_node, 'split_column') or dfdt_node.split_column is None:
                    raise ValueError(f"Internal node at GradTree index {gradtree_index} "
                                     f"missing split_column information")

        return node_roles

    def _extract_tree_metadata(self, dfdt_tree, dfdt_to_gradtree, max_depth) -> Dict[str, Any]:
        """
        Extract additional metadata for debugging and validation purposes.

        Args:
            dfdt_tree: Root node of DFDT tree
            dfdt_to_gradtree: Node mapping dictionary
            max_depth: Calculated maximum depth

        Returns:
            Dictionary containing tree metadata
        """
        # Count different types of nodes
        internal_count = 0
        leaf_count = 0

        for dfdt_node in dfdt_to_gradtree.keys():
            if dfdt_node.is_leaf:
                leaf_count += 1
            else:
                internal_count += 1

        # Calculate theoretical GradTree structure requirements
        theoretical_internal_nodes = 2 ** max_depth - 1
        theoretical_leaf_nodes = 2 ** max_depth

        metadata = {
            'original_tree_size': dfdt_tree.size if hasattr(dfdt_tree, 'size') else len(dfdt_to_gradtree),
            'mapped_nodes_count': len(dfdt_to_gradtree),
            'internal_nodes_count': internal_count,
            'leaf_nodes_count': leaf_count,
            'max_depth': max_depth,
            'theoretical_internal_positions': theoretical_internal_nodes,
            'theoretical_leaf_positions': theoretical_leaf_nodes,
            'structure_efficiency': len(dfdt_to_gradtree) / theoretical_internal_nodes,
            'is_balanced': self._check_tree_balance(dfdt_tree),
            'has_single_node': (len(dfdt_to_gradtree) == 1)
        }

        return metadata

    def _check_tree_balance(self, dfdt_tree) -> bool:
        """
        Check if the DFDT tree is balanced (difference in subtree depths <= 1).

        Args:
            dfdt_tree: Root node of DFDT tree

        Returns:
            True if tree is balanced, False otherwise
        """

        def get_height(node):
            if node is None or node.is_leaf:
                return 0

            left_height = 0
            right_height = 0

            if hasattr(node, 'lhs') and node.lhs is not None:
                left_height = get_height(node.lhs)

            if hasattr(node, 'rhs') and node.rhs is not None:
                right_height = get_height(node.rhs)

            # Check balance condition
            if abs(left_height - right_height) > 1:
                return -1  # Indicates unbalanced

            return max(left_height, right_height) + 1

        return get_height(dfdt_tree) != -1

    def _validate_analysis_results(self, dfdt_tree, max_depth, dfdt_to_gradtree, node_roles):
        """
        Perform validation checks on analysis results to ensure correctness.

        Args:
            dfdt_tree: Original DFDT tree
            max_depth: Calculated depth
            dfdt_to_gradtree: Node mapping
            node_roles: Role classifications
        """
        # Validation 1: Depth should be reasonable
        if max_depth < 1:
            raise ValueError(f"Invalid max_depth: {max_depth}. Should be at least 1.")

        if max_depth > 20:  # Reasonable upper bound for practical trees
            raise ValueError(f"Suspiciously large max_depth: {max_depth}. "
                             f"This may indicate a problem with depth calculation.")

        # Validation 2: Root node should always be mapped to index 0 (improved check)
        # Instead of relying on object identity, check if index 0 exists and corresponds to a valid node
        if 0 not in dfdt_to_gradtree.values():
            raise ValueError("No node is mapped to GradTree index 0 (root position)")

        # Additional check: verify that exactly one node is mapped to index 0
        nodes_mapped_to_zero = [node for node, idx in dfdt_to_gradtree.items() if idx == 0]
        if len(nodes_mapped_to_zero) != 1:
            raise ValueError(f"Expected exactly 1 node mapped to index 0, found {len(nodes_mapped_to_zero)}")

        # Enhanced check: if we can safely check object identity, do it as additional validation
        try:
            if dfdt_tree in dfdt_to_gradtree:
                if dfdt_to_gradtree[dfdt_tree] != 0:
                    print(f"⚠️ Warning: Root object mapped to index {dfdt_to_gradtree[dfdt_tree]} instead of 0")
            else:
                print("⚠️ Warning: Root object identity check failed, but structural validation passed")
        except (TypeError, AttributeError):
            # Object might not be hashable or have comparison issues - skip identity check
            print("ℹ️ Skipping object identity validation due to object properties")

        # Validation 3: All mapped indices should have corresponding roles
        for gradtree_index in dfdt_to_gradtree.values():
            if gradtree_index not in node_roles:
                raise ValueError(f"GradTree index {gradtree_index} missing role classification")

        # Validation 4: Role classifications should be valid
        valid_roles = {'active_internal', 'logical_leaf'}
        for role in node_roles.values():
            if role not in valid_roles:
                raise ValueError(f"Invalid node role: {role}. Must be one of {valid_roles}")

        # Validation 5: At least one node should exist
        if len(dfdt_to_gradtree) == 0:
            raise ValueError("No nodes found in DFDT tree")

        # Validation 6: Structural consistency checks
        # Verify that all indices are within reasonable range
        max_expected_nodes = 2 ** max_depth - 1
        for gradtree_index in dfdt_to_gradtree.values():
            if gradtree_index < 0 or gradtree_index >= max_expected_nodes:
                raise ValueError(f"GradTree index {gradtree_index} out of expected range [0, {max_expected_nodes})")

        # Validation 7: Role distribution sanity check
        role_counts = {}
        for role in node_roles.values():
            role_counts[role] = role_counts.get(role, 0) + 1

        # Every tree should have at least one logical leaf
        if 'logical_leaf' not in role_counts:
            raise ValueError("Tree must have at least one logical leaf node")

    def _print_analysis_debug_info(self, analysis_result):
        """Print detailed debug information about the analysis results."""
        print("\n" + "=" * 60)
        print("🔍 TreeStructureAnalyzer Debug Information")
        print("=" * 60)

        depth = analysis_result['depth']
        node_mapping = analysis_result['node_mapping']
        node_roles = analysis_result['node_roles']
        metadata = analysis_result['tree_metadata']

        print(f"📐 Tree Depth: {depth}")
        print(f"🗺️  Mapped Nodes: {len(node_mapping['dfdt_to_gradtree'])}")
        print(f"📊 Structure Efficiency: {metadata['structure_efficiency']:.2%}")
        print(f"⚖️  Balanced: {metadata['is_balanced']}")

        print(f"\n📋 Node Role Distribution:")
        role_counts = {}
        for role in node_roles.values():
            role_counts[role] = role_counts.get(role, 0) + 1

        for role, count in role_counts.items():
            print(f"   {role}: {count}")

        print(f"\n🏗️  GradTree Structure Requirements:")
        print(f"   Internal positions needed: {metadata['theoretical_internal_positions']}")
        print(f"   Leaf positions needed: {metadata['theoretical_leaf_positions']}")

        print("=" * 60)

    def enable_debug_mode(self):
        """Enable detailed debug output for analysis process."""
        self.debug_mode = True

    def disable_validation(self):
        """Disable validation checks (use with caution)."""
        self.validation_enabled = False


class StatisticsCollector:
    """
    Collects and organizes statistical information from DFDT nodes for Stage 2 initialization.

    This class serves as the "data harvesting specialist" of our extraction pipeline,
    gathering the rich statistical information that DFDT has accumulated during Stage 1
    and organizing it in a format suitable for intelligent GradTree initialization.

    Key responsibilities:
    - Extract n_ijk statistics from each node for information gain calculations
    - Collect split_column information from internal nodes
    - Gather category_p distributions from logical leaf nodes
    - Compute information gains using existing DFDT utility functions
    """

    def __init__(self):
        # Configuration for numerical stability and edge case handling
        self.min_samples_threshold = 1  # Minimum samples to consider statistics valid
        self.epsilon = 1e-10  # Small value for numerical stability
        self.debug_mode = False

    def collect_node_statistics(self, dfdt_tree, node_mapping) -> Dict[str, Any]:
        """
        Main collection workflow that gathers all statistical information from DFDT tree.

        This method orchestrates the complete data harvesting process, extracting
        different types of information based on node roles and organizing them
        for efficient access by subsequent modules.

        Args:
            dfdt_tree: The DFDT tree object from Stage 1
            node_mapping: Node mapping info from TreeStructureAnalyzer

        Returns:
            Dict containing:
            - internal_node_stats: Statistics for active internal nodes
            - leaf_node_stats: Statistics for logical leaf nodes
            - global_stats: Aggregated statistics across the entire tree
            - collection_metadata: Information about the collection process
        """
        dfdt_to_gradtree = node_mapping['dfdt_to_gradtree']
        gradtree_to_dfdt = node_mapping['gradtree_to_dfdt']

        # Initialize storage for different types of statistics
        internal_node_stats = {}
        leaf_node_stats = {}

        # Track global statistics for analysis and validation
        total_samples_processed = 0
        total_features_encountered = set()

        if self.debug_mode:
            print(f"\n📊 StatisticsCollector: Processing {len(dfdt_to_gradtree)} nodes")

        # Iterate through all mapped DFDT nodes and extract their statistics
        for dfdt_node, gradtree_index in dfdt_to_gradtree.items():
            try:
                if dfdt_node.is_leaf:
                    # Extract statistics from logical leaf nodes
                    leaf_stats = self._extract_leaf_node_stats(dfdt_node, gradtree_index)
                    leaf_node_stats[gradtree_index] = leaf_stats

                    # Update global tracking
                    if 'sample_count' in leaf_stats:
                        total_samples_processed += leaf_stats['sample_count']

                else:
                    # Extract statistics from active internal nodes
                    internal_stats = self._extract_internal_node_stats(dfdt_node, gradtree_index)
                    internal_node_stats[gradtree_index] = internal_stats

                    # Track encountered features
                    if 'split_column' in internal_stats and internal_stats['split_column'] is not None:
                        total_features_encountered.add(internal_stats['split_column'])

                if self.debug_mode:
                    node_type = "leaf" if dfdt_node.is_leaf else "internal"
                    print(f"   ✅ Processed {node_type} node at GradTree index {gradtree_index}")

            except Exception as e:
                print(f"⚠️  Warning: Failed to extract statistics from node at index {gradtree_index}: {e}")
                continue

        # Compute global aggregated statistics for validation and analysis
        global_stats = self._compute_global_statistics(dfdt_tree, internal_node_stats, leaf_node_stats)

        # Generate collection metadata
        collection_metadata = {
            'total_internal_nodes': len(internal_node_stats),
            'total_leaf_nodes': len(leaf_node_stats),
            'total_samples_processed': total_samples_processed,
            'unique_features_used': len(total_features_encountered),
            'features_encountered': sorted(list(total_features_encountered)),
            'collection_successful': True
        }

        collection_result = {
            'internal_node_stats': internal_node_stats,
            'leaf_node_stats': leaf_node_stats,
            'global_stats': global_stats,
            'collection_metadata': collection_metadata
        }

        if self.debug_mode:
            self._print_collection_debug_info(collection_result)

        return collection_result

    def _extract_internal_node_stats(self, dfdt_node, gradtree_index) -> Dict[str, Any]:
        """
        Extract comprehensive statistics from an active internal node.

        Internal nodes contain the decision-making logic of the tree, so we focus
        on extracting information about split decisions, feature usage, and the
        quality of the splits as measured by information gain.

        Args:
            dfdt_node: DFDT internal node object
            gradtree_index: Corresponding GradTree index

        Returns:
            Dictionary containing internal node statistics
        """
        internal_stats = {
            'gradtree_index': gradtree_index,
            'node_type': 'internal',
            'split_column': None,
            'n_ijk_matrix': None,
            'information_gains': {},
            'sample_count': 0,
            'feature_count': 0,
            'split_quality_metrics': {}
        }

        # Extract split column information
        if hasattr(dfdt_node, 'split_column') and dfdt_node.split_column is not None:
            internal_stats['split_column'] = dfdt_node.split_column
        else:
            print(f"⚠️  Warning: Internal node at index {gradtree_index} missing split_column")
            return internal_stats

        # Extract n_ijk statistics matrix if available
        if hasattr(dfdt_node, 'n_ijk') and dfdt_node.n_ijk is not None:
            internal_stats['n_ijk_matrix'] = dfdt_node.n_ijk.copy()
            internal_stats['feature_count'] = dfdt_node.n_ijk.shape[0]
            internal_stats['sample_count'] = int(dfdt_node.n_ijk.sum())

            # Calculate information gains for all features using existing utilities
            internal_stats['information_gains'] = self._calculate_feature_information_gains(dfdt_node.n_ijk)

            # Compute split quality metrics for the chosen feature
            internal_stats['split_quality_metrics'] = self._compute_split_quality_metrics(
                dfdt_node.n_ijk, dfdt_node.split_column
            )
        else:
            print(f"⚠️  Warning: Internal node at index {gradtree_index} missing n_ijk statistics")

        return internal_stats

    def _extract_leaf_node_stats(self, dfdt_node, gradtree_index) -> Dict[str, Any]:
        """
        Extract comprehensive statistics from a logical leaf node.

        Leaf nodes contain the prediction logic of the tree, so we focus on
        extracting class distribution information and any accumulated statistics
        that can inform the initialization of Stage 2 leaf parameters.

        Args:
            dfdt_node: DFDT leaf node object
            gradtree_index: Corresponding GradTree index

        Returns:
            Dictionary containing leaf node statistics
        """
        leaf_stats = {
            'gradtree_index': gradtree_index,
            'node_type': 'leaf',
            'category_p': None,
            'n_ijk_matrix': None,
            'sample_count': 0,
            'class_distribution': {},
            'prediction_confidence': 0.0,
            'entropy': 0.0
        }

        # Extract category probability distribution
        if hasattr(dfdt_node, 'category_p') and dfdt_node.category_p is not None:
            leaf_stats['category_p'] = dfdt_node.category_p.copy()

            # Calculate prediction confidence (max probability)
            leaf_stats['prediction_confidence'] = float(np.max(dfdt_node.category_p))

            # Calculate entropy for diversity measurement
            leaf_stats['entropy'] = self._calculate_entropy(dfdt_node.category_p)

            # Create detailed class distribution
            for class_idx, prob in enumerate(dfdt_node.category_p):
                leaf_stats['class_distribution'][class_idx] = float(prob)
        else:
            print(f"⚠️  Warning: Leaf node at index {gradtree_index} missing category_p")

        # Extract n_ijk statistics if available (some leaf nodes may still have them)
        if hasattr(dfdt_node, 'n_ijk') and dfdt_node.n_ijk is not None:
            leaf_stats['n_ijk_matrix'] = dfdt_node.n_ijk.copy()
            leaf_stats['sample_count'] = int(dfdt_node.n_ijk.sum())

        # Calculate sample count from category probabilities if n_ijk not available
        if leaf_stats['sample_count'] == 0 and hasattr(dfdt_node, 'n_samples'):
            leaf_stats['sample_count'] = dfdt_node.n_samples

        return leaf_stats

    def _calculate_feature_information_gains(self, n_ijk_matrix) -> Dict[int, float]:
        """
        Calculate information gain for each feature using DFDT's existing utilities.

        This method leverages the proven information gain calculation logic
        from DFDT, ensuring consistency with Stage 1's decision-making process.

        Args:
            n_ijk_matrix: The n_ijk statistics matrix from DFDT

        Returns:
            Dictionary mapping feature indices to their information gains
        """
        information_gains = {}

        if n_ijk_matrix is None or n_ijk_matrix.size == 0:
            return information_gains

        try:
            # Import the information gain calculation from existing utilities
            from c_util import matrix_information_gain

            # Calculate information gains for all features at once
            ig_array = matrix_information_gain(n_ijk_matrix)

            # Convert to dictionary format for easier access
            for feature_idx, ig_value in enumerate(ig_array):
                information_gains[feature_idx] = float(ig_value)

        except ImportError:
            # Fallback to manual calculation if c_util is not available
            print("⚠️  Warning: c_util not available, using fallback IG calculation")
            information_gains = self._calculate_information_gains_fallback(n_ijk_matrix)

        return information_gains

    def _calculate_information_gains_fallback(self, n_ijk_matrix) -> Dict[int, float]:
        """
        Fallback method for calculating information gains without c_util.

        This provides a pure Python implementation for cases where the
        C extension is not available, ensuring robustness of our system.
        """
        information_gains = {}

        for feature_idx in range(n_ijk_matrix.shape[0]):
            try:
                # Extract the 2x2 confusion matrix for this feature
                feature_matrix = n_ijk_matrix[feature_idx]  # Shape: [2, n_classes]

                # Calculate information gain using basic entropy formula
                ig_value = self._compute_information_gain_basic(feature_matrix)
                information_gains[feature_idx] = float(ig_value)

            except Exception as e:
                print(f"⚠️  Warning: Failed to calculate IG for feature {feature_idx}: {e}")
                information_gains[feature_idx] = 0.0

        return information_gains

    def _compute_information_gain_basic(self, feature_matrix) -> float:
        """
        Basic information gain calculation using entropy reduction.

        Args:
            feature_matrix: 2D matrix [2, n_classes] representing split outcomes

        Returns:
            Information gain value
        """
        # Calculate total samples
        total_samples = np.sum(feature_matrix)
        if total_samples == 0:
            return 0.0

        # Calculate parent entropy
        parent_distribution = np.sum(feature_matrix, axis=0) / total_samples
        parent_entropy = self._calculate_entropy(parent_distribution)

        # Calculate weighted child entropies
        weighted_child_entropy = 0.0
        for split_outcome in range(2):  # 0 and 1 (binary split)
            child_samples = np.sum(feature_matrix[split_outcome])
            if child_samples > 0:
                child_distribution = feature_matrix[split_outcome] / child_samples
                child_entropy = self._calculate_entropy(child_distribution)
                weight = child_samples / total_samples
                weighted_child_entropy += weight * child_entropy

        # Information gain = parent entropy - weighted child entropies
        return parent_entropy - weighted_child_entropy

    def _calculate_entropy(self, probability_distribution) -> float:
        """
        Calculate Shannon entropy of a probability distribution.

        Args:
            probability_distribution: Array of probabilities that sum to 1

        Returns:
            Entropy value
        """
        # Handle edge cases
        if probability_distribution is None or len(probability_distribution) == 0:
            return 0.0

        # Add small epsilon to avoid log(0)
        probs = np.array(probability_distribution) + self.epsilon
        probs = probs / np.sum(probs)  # Renormalize

        # Calculate entropy: -sum(p * log2(p))
        entropy = -np.sum(probs * np.log2(probs))
        return float(entropy)

    def _compute_split_quality_metrics(self, n_ijk_matrix, split_column) -> Dict[str, float]:
        """
        Compute additional quality metrics for the chosen split.

        Args:
            n_ijk_matrix: Statistics matrix
            split_column: Index of the feature used for splitting

        Returns:
            Dictionary of quality metrics
        """
        metrics = {
            'information_gain': 0.0,
            'split_balance': 0.0,  # How balanced the split is (0.5 = perfect balance)
            'confidence': 0.0,  # How confident we are in this split
            'sample_coverage': 0.0  # What fraction of samples this split covers
        }

        if n_ijk_matrix is None or split_column >= n_ijk_matrix.shape[0]:
            return metrics

        try:
            # Extract split information
            split_matrix = n_ijk_matrix[split_column]
            total_samples = np.sum(split_matrix)

            if total_samples > 0:
                # Calculate information gain for this specific split
                metrics['information_gain'] = self._compute_information_gain_basic(split_matrix)

                # Calculate split balance (closer to 0.5 is more balanced)
                left_samples = np.sum(split_matrix[0])
                right_samples = np.sum(split_matrix[1])
                if total_samples > 0:
                    left_ratio = left_samples / total_samples
                    metrics['split_balance'] = min(left_ratio, 1 - left_ratio)

                # Simple confidence metric based on sample count and information gain
                metrics['confidence'] = min(1.0, (total_samples / 100.0) * metrics['information_gain'])

                # Sample coverage (this could be enhanced with global context)
                metrics['sample_coverage'] = 1.0  # Placeholder - needs global sample count

        except Exception as e:
            print(f"⚠️  Warning: Failed to compute split quality metrics: {e}")

        return metrics

    def _compute_global_statistics(self, dfdt_tree, internal_stats, leaf_stats) -> Dict[str, Any]:
        """
        Compute aggregated statistics across the entire tree for analysis and validation.

        Args:
            dfdt_tree: Original DFDT tree
            internal_stats: Statistics from internal nodes
            leaf_stats: Statistics from leaf nodes

        Returns:
            Dictionary of global statistics
        """
        global_stats = {
            'total_samples': 0,
            'total_features': 0,
            'average_information_gain': 0.0,
            'tree_purity': 0.0,
            'feature_usage_distribution': {},
            'class_balance': {},
            'overall_entropy': 0.0
        }

        try:
            # Aggregate sample counts
            for stats in internal_stats.values():
                global_stats['total_samples'] += stats.get('sample_count', 0)

            for stats in leaf_stats.values():
                global_stats['total_samples'] += stats.get('sample_count', 0)

            # Calculate average information gain
            all_igs = []
            for stats in internal_stats.values():
                igs = stats.get('information_gains', {})
                all_igs.extend(igs.values())

            if all_igs:
                global_stats['average_information_gain'] = float(np.mean(all_igs))

            # Analyze feature usage
            feature_usage = {}
            for stats in internal_stats.values():
                split_col = stats.get('split_column')
                if split_col is not None:
                    feature_usage[split_col] = feature_usage.get(split_col, 0) + 1

            global_stats['feature_usage_distribution'] = feature_usage
            global_stats['total_features'] = len(feature_usage)

            # Calculate overall class balance from leaf nodes
            total_class_counts = {}
            for stats in leaf_stats.values():
                class_dist = stats.get('class_distribution', {})
                sample_count = stats.get('sample_count', 0)

                for class_idx, prob in class_dist.items():
                    estimated_samples = prob * sample_count
                    total_class_counts[class_idx] = total_class_counts.get(class_idx, 0) + estimated_samples

            # Normalize to get global class balance
            total_class_samples = sum(total_class_counts.values())
            if total_class_samples > 0:
                for class_idx, count in total_class_counts.items():
                    global_stats['class_balance'][class_idx] = count / total_class_samples

                # Calculate overall entropy
                class_probs = list(global_stats['class_balance'].values())
                global_stats['overall_entropy'] = self._calculate_entropy(class_probs)

        except Exception as e:
            print(f"⚠️  Warning: Failed to compute some global statistics: {e}")

        return global_stats

    def _print_collection_debug_info(self, collection_result):
        """Print detailed debug information about the statistics collection process."""
        print("\n" + "=" * 60)
        print("📊 StatisticsCollector Debug Information")
        print("=" * 60)

        internal_stats = collection_result['internal_node_stats']
        leaf_stats = collection_result['leaf_node_stats']
        global_stats = collection_result['global_stats']
        metadata = collection_result['collection_metadata']

        print(f"📈 Collection Summary:")
        print(f"   Internal nodes processed: {metadata['total_internal_nodes']}")
        print(f"   Leaf nodes processed: {metadata['total_leaf_nodes']}")
        print(f"   Total samples: {metadata['total_samples_processed']}")
        print(f"   Features encountered: {metadata['unique_features_used']}")

        print(f"\n🎯 Feature Usage Analysis:")
        feature_usage = global_stats.get('feature_usage_distribution', {})
        for feature_idx, usage_count in sorted(feature_usage.items()):
            print(f"   Feature {feature_idx}: used {usage_count} times")

        print(f"\n📊 Information Gain Summary:")
        print(f"   Average IG: {global_stats.get('average_information_gain', 0):.4f}")

        print(f"\n🎲 Class Balance:")
        class_balance = global_stats.get('class_balance', {})
        for class_idx, balance in class_balance.items():
            print(f"   Class {class_idx}: {balance:.3f}")

        print(f"\n📏 Overall Entropy: {global_stats.get('overall_entropy', 0):.4f}")
        print("=" * 60)

    def enable_debug_mode(self):
        """Enable detailed debug output for collection process."""
        self.debug_mode = True

    def set_min_samples_threshold(self, threshold: int):
        """Set minimum sample threshold for considering statistics valid."""
        self.min_samples_threshold = max(1, threshold)


class MatrixInitializer:
    """
    Converts Stage 1 DFDT information into Stage 2 GradTree matrix format.

    This class serves as the core "translator" of our extraction pipeline, taking
    the structural and statistical information gathered from Stage 1 and converting
    it into the dense matrix representations that GradTree requires for Stage 2
    parameter optimization.

    Key responsibilities:
    - Initialize I matrix (feature selection) using intelligent weighting strategies
    - Initialize T matrix (thresholds) based on unified 0.5 threshold approach
    - Initialize L matrix (leaf predictions) using statistical information and logit conversion
    - Generate M matrix (activation mask) to control which nodes participate in optimization
    """

    def __init__(self, initialization_strategy="one_hot"):
        """
        Initialize the matrix initializer with specified strategy.

        Args:
            initialization_strategy: Either "softmax_weighted" or "one_hot"
                - "softmax_weighted": Uses information gain based weighting with temperature
                - "one_hot": Direct expert decision mode trusting Stage 1 choices
        """
        self.strategy = initialization_strategy
        self.temperature = 2.0  # Temperature for softmax weighting (higher = more exploration)
        self.epsilon = 1e-10  # Small value for numerical stability
        self.confidence_threshold = 0.1  # Minimum confidence for adaptive scaling
        self.debug_mode = False

        # Validate strategy
        valid_strategies = ["softmax_weighted", "one_hot"]
        if self.strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy: {self.strategy}. Must be one of {valid_strategies}")

    def initialize_matrices(self, tree_info, stats_info, depth, n_features, n_classes) -> Dict[str, np.ndarray]:
        """
        Main initialization workflow that creates all four GradTree matrices.

        This orchestrates the complete conversion process, ensuring that all matrices
        are properly sized, correctly initialized, and mutually consistent.

        Args:
            tree_info: Structure information from TreeStructureAnalyzer
            stats_info: Statistical information from StatisticsCollector
            depth: Maximum tree depth for GradTree structure
            n_features: Number of features in the dataset
            n_classes: Number of classes for classification

        Returns:
            Dictionary containing initialized I, T, L, M matrices in GradTree format
        """
        if self.debug_mode:
            print(f"\n🔧 MatrixInitializer: Starting matrix initialization")
            print(f"   Strategy: {self.strategy}")
            print(f"   Target structure: depth={depth}, features={n_features}, classes={n_classes}")

        # Calculate matrix dimensions based on GradTree requirements
        n_estimators = 1  # Single tree for now
        internal_nodes = 2 ** depth - 1
        leaf_nodes = 2 ** depth

        # Extract organized information for initialization
        internal_node_stats = stats_info['internal_node_stats']
        leaf_node_stats = stats_info['leaf_node_stats']
        node_roles = tree_info['node_roles']

        # Initialize each matrix using specialized methods
        I_matrix = self._initialize_I_matrix(internal_node_stats, node_roles,
                                             n_estimators, internal_nodes, n_features)

        T_matrix = self._initialize_T_matrix(internal_node_stats, node_roles,
                                             n_estimators, internal_nodes, n_features)

        L_matrix = self._initialize_L_matrix(leaf_node_stats, node_roles,
                                             n_estimators, leaf_nodes, n_classes, depth)

        M_matrix = self._initialize_M_matrix(node_roles, n_estimators, internal_nodes)

        # Validate matrix shapes and consistency
        self._validate_matrix_compatibility(I_matrix, T_matrix, L_matrix, M_matrix,
                                            n_estimators, internal_nodes, leaf_nodes,
                                            n_features, n_classes)

        matrices = {
            'I': I_matrix,  # Feature selection matrix [n_estimators, internal_nodes, n_features]
            'T': T_matrix,  # Threshold matrix [n_estimators, internal_nodes, n_features]
            'L': L_matrix,  # Leaf prediction matrix [n_estimators, leaf_nodes, n_classes]
            'M': M_matrix  # Activation mask [n_estimators, internal_nodes]
        }

        if self.debug_mode:
            self._print_initialization_debug_info(matrices, tree_info, stats_info)

        return matrices

    def _initialize_I_matrix(self, internal_node_stats, node_roles,
                             n_estimators, internal_nodes, n_features) -> np.ndarray:
        """
        Initialize feature selection matrix using intelligent weighting strategies.

        The I matrix determines which features are considered at each internal node.
        This is where we transfer the "expert knowledge" from Stage 1's feature
        selection decisions into Stage 2's optimization starting point.

        Args:
            internal_node_stats: Statistics from active internal nodes
            node_roles: Role classification for each position
            n_estimators: Number of estimators (typically 1)
            internal_nodes: Number of internal node positions
            n_features: Number of features in dataset

        Returns:
            I matrix of shape [n_estimators, internal_nodes, n_features]
        """
        # Initialize with small random values for numerical stability
        I_matrix = np.random.normal(0, 0.01, (n_estimators, internal_nodes, n_features))

        if self.debug_mode:
            print(f"   🎯 Initializing I matrix with {self.strategy} strategy")

        # Apply strategy-specific initialization for active internal nodes
        for gradtree_index, role in node_roles.items():
            if role == 'active_internal' and gradtree_index in internal_node_stats:
                node_stats = internal_node_stats[gradtree_index]

                if self.strategy == "one_hot":
                    # Expert decision mode: trust Stage 1's feature choice completely
                    feature_weights = self._compute_one_hot_weights(node_stats, n_features)
                else:  # softmax_weighted
                    # Democratic mode: weight features by their information gains
                    feature_weights = self._compute_softmax_weights(node_stats, n_features)

                # Apply weights to this node's row in I matrix
                I_matrix[0, gradtree_index, :] = feature_weights

        return I_matrix.astype(np.float32)

    def _compute_one_hot_weights(self, node_stats, n_features) -> np.ndarray:
        """
        Generate one-hot feature weights trusting Stage 1's expert decision.

        This approach represents complete confidence in Stage 1's feature selection,
        giving the chosen feature weight 1.0 and all others weight 0.0.
        """
        weights = np.zeros(n_features)
        split_column = node_stats.get('split_column')

        if split_column is not None and split_column < n_features:
            weights[split_column] = 1.0
        else:
            # Fallback: uniform small weights if split_column is invalid(every feature is low confidence)
            weights.fill(0.1 / n_features)

        return weights

    def _compute_softmax_weights(self, node_stats, n_features) -> np.ndarray:
        """
        Generate softmax-weighted feature weights based on information gains.

        This approach creates a probability distribution over features based on
        their relative information gains, allowing Stage 2 to explore alternatives
        while still biasing toward Stage 1's preferred choices.
        """
        information_gains = node_stats.get('information_gains', {})

        # Create array of information gains for all features
        ig_values = np.zeros(n_features)
        for feature_idx, ig_value in information_gains.items():
            if feature_idx < n_features:
                ig_values[feature_idx] = max(0, ig_value)  # Ensure non-negative

        # Handle case where all information gains are zero or very small
        if np.max(ig_values) < self.epsilon:
            # Fallback to uniform distribution with slight bias toward split_column
            weights = np.ones(n_features) / n_features
            split_column = node_stats.get('split_column')
            if split_column is not None and split_column < n_features:
                weights[split_column] *= 2.0  # Give 2x weight to Stage 1's choice
                weights /= np.sum(weights)  # Renormalize
            return weights

        # Apply temperature-scaled softmax to information gains
        scaled_gains = ig_values / self.temperature
        exp_gains = np.exp(scaled_gains - np.max(scaled_gains))  # Subtract max for stability
        weights = exp_gains / np.sum(exp_gains)

        return weights

    def _initialize_T_matrix(self, internal_node_stats, node_roles,
                             n_estimators, internal_nodes, n_features) -> np.ndarray:
        """
        Initialize threshold matrix based on unified 0.5 threshold strategy.

        The T matrix stores split thresholds for each feature at each internal node.
        Following our Bootstrap-then-Refine design, we use the unified 0.5 threshold
        for all features, representing the "coarse tuning" from Stage 1.

        Args:
            internal_node_stats: Statistics from active internal nodes
            node_roles: Role classification for each position
            n_estimators: Number of estimators
            internal_nodes: Number of internal node positions
            n_features: Number of features

        Returns:
            T matrix of shape [n_estimators, internal_nodes, n_features]
        """
        # Initialize all thresholds to 0.5 (our unified threshold strategy)
        T_matrix = np.full((n_estimators, internal_nodes, n_features), 0.5, dtype=np.float32)

        if self.debug_mode:
            print(f"   ⚖️  Initializing T matrix with unified 0.5 threshold strategy")
            active_internal_count = sum(1 for role in node_roles.values() if role == 'active_internal')
            print(f"   📊 Applied to {active_internal_count} active internal nodes")

        # Note: We maintain uniform 0.5 thresholds as this represents the deliberate
        # "coarse parameter" strategy from Stage 1. Stage 2 optimization will refine
        # these thresholds based on gradient information.

        return T_matrix

    def _initialize_L_matrix(self, leaf_node_stats, node_roles,
                             n_estimators, leaf_nodes, n_classes, depth) -> np.ndarray:
        """
        Initialize leaf prediction matrix using enhanced logit conversion.

        The L matrix contains the actual prediction values for each leaf node.
        This is where we convert Stage 1's category_p probability distributions
        into logit values suitable for Stage 2's gradient-based optimization.

        Args:
            leaf_node_stats: Statistics from logical leaf nodes
            node_roles: Role classification for each position
            n_estimators: Number of estimators
            leaf_nodes: Number of leaf node positions
            n_classes: Number of classes
            depth: Tree depth for logical-to-physical mapping

        Returns:
            L matrix of shape [n_estimators, leaf_nodes, n_classes] for multi-class
                    or [n_estimators, leaf_nodes] for binary classification
        """
        if self.debug_mode:
            print(f"   🍃 Initializing L matrix with enhanced logit conversion")
            print(f"   🎯 Target: {n_classes} classes, {leaf_nodes} leaf positions")

        # Determine matrix shape based on classification type
        if n_classes == 2:
            # Binary classification: single logit per leaf
            L_matrix = np.zeros((n_estimators, leaf_nodes), dtype=np.float32)
        else:
            # Multi-class: log probability vector per leaf
            L_matrix = np.zeros((n_estimators, leaf_nodes, n_classes), dtype=np.float32)

        # Build logical-to-physical mapping for leaf placement
        logical_to_physical = self._build_logical_to_physical_mapping(node_roles, depth)

        # Initialize values for logical leaf nodes using statistical information
        for gradtree_index, role in node_roles.items():
            if role == 'logical_leaf' and gradtree_index in leaf_node_stats:
                node_stats = leaf_node_stats[gradtree_index]
                physical_leaf_idx = logical_to_physical.get(gradtree_index)

                if physical_leaf_idx is not None and physical_leaf_idx < leaf_nodes:
                    leaf_values = self._convert_category_p_to_logits(
                        node_stats, n_classes, gradtree_index
                    )

                    if n_classes == 2:
                        L_matrix[0, physical_leaf_idx] = leaf_values[0]
                    else:
                        L_matrix[0, physical_leaf_idx, :] = leaf_values

        # Initialize unmapped physical leaves with neutral values
        self._initialize_unmapped_leaves(L_matrix, logical_to_physical.values(), n_classes)

        return L_matrix

    def _convert_category_p_to_logits(self, node_stats, n_classes, node_index) -> np.ndarray:
        """
        Convert Stage 1 category probabilities to Stage 2 logit values.

        This is a critical conversion that bridges the probabilistic representation
        of Stage 1 with the logit-based optimization of Stage 2, incorporating
        confidence-based adaptive scaling for intelligent inheritance.
        """
        category_p = node_stats.get('category_p')
        confidence = node_stats.get('prediction_confidence', 0.5)

        if category_p is None or len(category_p) != n_classes:
            # Fallback to neutral initialization
            if n_classes == 2:
                return np.array([0.0])  # Neutral logit (50% probability)
            else:
                return np.log(np.ones(n_classes) / n_classes + self.epsilon)

        # Apply confidence-based adaptive scaling
        # Higher confidence = stronger initial signal, lower confidence = closer to neutral
        confidence_factor = max(confidence, self.confidence_threshold)

        if n_classes == 2:
            # Binary classification: convert to single logit
            prob_positive = category_p[1]
            prob_positive = np.clip(prob_positive, self.epsilon, 1 - self.epsilon)

            # Calculate base logit
            base_logit = np.log(prob_positive / (1 - prob_positive))

            # Scale by confidence: high confidence preserves strong signal,
            # low confidence moves toward neutral (0.0)
            scaled_logit = base_logit * confidence_factor

            return np.array([scaled_logit])

        else:
            # Multi-class: convert to log probabilities
            category_p_stable = np.clip(category_p, self.epsilon, 1.0)
            category_p_normalized = category_p_stable / np.sum(category_p_stable)

            # Calculate base log probabilities
            base_log_probs = np.log(category_p_normalized)

            # Apply confidence scaling: interpolate between confident prediction
            # and uniform distribution based on confidence level
            uniform_log_probs = np.log(np.ones(n_classes) / n_classes)
            scaled_log_probs = (confidence_factor * base_log_probs +
                                (1 - confidence_factor) * uniform_log_probs)

            return scaled_log_probs

    def _build_logical_to_physical_mapping(self, node_roles, depth) -> Dict[int, int]:
        """
        Build mapping from logical leaf nodes to physical leaf positions.

        This implements the "consistent left traversal" strategy: when a sample
        reaches a logical leaf, it continues down the tree by always taking the
        left branch until it reaches a physical leaf at maximum depth.
        """
        logical_to_physical = {}

        for gradtree_index, role in node_roles.items():
            if role == 'logical_leaf':
                # Calculate current depth of this logical leaf
                logical_depth = int(np.floor(np.log2(gradtree_index + 1)))

                # Calculate how many levels to descend to reach physical leaves
                levels_remaining = depth - logical_depth

                # Always go left: multiply by 2 and add 1 for each remaining level
                physical_index = gradtree_index
                for _ in range(levels_remaining):
                    physical_index = 2 * physical_index + 1

                # Convert internal node index to physical leaf index
                # Physical leaves start at index (2^depth - 1)
                leaf_start_index = 2 ** depth - 1
                physical_leaf_index = physical_index - leaf_start_index

                logical_to_physical[gradtree_index] = physical_leaf_index

        return logical_to_physical

    def _initialize_unmapped_leaves(self, L_matrix, mapped_physical_indices, n_classes):
        """
        Initialize physical leaf positions that don't correspond to logical leaves.

        These positions need neutral initialization since they represent "unused"
        parts of the complete tree structure.
        """
        total_leaves = L_matrix.shape[1]
        mapped_set = set(mapped_physical_indices)

        for leaf_idx in range(total_leaves):
            if leaf_idx not in mapped_set:
                if n_classes == 2:
                    # Binary: neutral logit (0.0 = 50% probability)
                    L_matrix[0, leaf_idx] = 0.0
                else:
                    # Multi-class: uniform log probabilities
                    uniform_log_prob = np.log(1.0 / n_classes)
                    L_matrix[0, leaf_idx, :] = uniform_log_prob

    def _initialize_M_matrix(self, node_roles, n_estimators, internal_nodes) -> np.ndarray:
        """
        Generate activation mask to control which nodes participate in optimization.

        The M matrix is the bridge between Stage 1's irregular structure and
        Stage 2's regular structure. Only positions corresponding to actual
        internal nodes from Stage 1 should be marked as active.

        Args:
            node_roles: Role classification for each position
            n_estimators: Number of estimators
            internal_nodes: Number of internal node positions

        Returns:
            M matrix of shape [n_estimators, internal_nodes] with 1.0 for active nodes
        """
        M_matrix = np.zeros((n_estimators, internal_nodes), dtype=np.float32)

        active_count = 0
        for gradtree_index, role in node_roles.items():
            if role == 'active_internal' and gradtree_index < internal_nodes:
                M_matrix[0, gradtree_index] = 1.0
                active_count += 1

        if self.debug_mode:
            print(f"   🎭 Generated activation mask: {active_count}/{internal_nodes} nodes active")
            efficiency = active_count / internal_nodes if internal_nodes > 0 else 0
            print(f"   📊 Activation efficiency: {efficiency:.2%}")

        return M_matrix

    def _validate_matrix_compatibility(self, I_matrix, T_matrix, L_matrix, M_matrix,
                                       n_estimators, internal_nodes, leaf_nodes,
                                       n_features, n_classes):
        """
        Validate that all matrices have correct shapes and are mutually consistent.

        This comprehensive validation ensures our matrices will be compatible
        with GradTree's expectations and internal consistency requirements.
        """
        # Validate I matrix shape and properties
        expected_I_shape = (n_estimators, internal_nodes, n_features)
        if I_matrix.shape != expected_I_shape:
            raise ValueError(f"I matrix shape {I_matrix.shape} != expected {expected_I_shape}")

        # Validate T matrix shape
        expected_T_shape = (n_estimators, internal_nodes, n_features)
        if T_matrix.shape != expected_T_shape:
            raise ValueError(f"T matrix shape {T_matrix.shape} != expected {expected_T_shape}")

        # Validate L matrix shape (depends on classification type)
        if n_classes == 2:
            expected_L_shape = (n_estimators, leaf_nodes)
        else:
            expected_L_shape = (n_estimators, leaf_nodes, n_classes)

        if L_matrix.shape != expected_L_shape:
            raise ValueError(f"L matrix shape {L_matrix.shape} != expected {expected_L_shape}")

        # Validate M matrix shape
        expected_M_shape = (n_estimators, internal_nodes)
        if M_matrix.shape != expected_M_shape:
            raise ValueError(f"M matrix shape {M_matrix.shape} != expected {expected_M_shape}")

        # Validate numerical properties
        if not np.all(np.isfinite(I_matrix)):
            raise ValueError("I matrix contains non-finite values")

        if not np.all(np.isfinite(T_matrix)):
            raise ValueError("T matrix contains non-finite values")

        if not np.all(np.isfinite(L_matrix)):
            raise ValueError("L matrix contains non-finite values")

        # Validate activation mask properties
        if not np.all((M_matrix == 0) | (M_matrix == 1)):
            raise ValueError("M matrix should only contain 0.0 and 1.0 values")

        if self.debug_mode:
            print(f"   ✅ Matrix validation passed - all shapes and properties correct")

    def _print_initialization_debug_info(self, matrices, tree_info, stats_info):
        """Print detailed debug information about the matrix initialization process."""
        print("\n" + "=" * 60)
        print("🔧 MatrixInitializer Debug Information")
        print("=" * 60)

        I_matrix = matrices['I']
        T_matrix = matrices['T']
        L_matrix = matrices['L']
        M_matrix = matrices['M']

        print(f"🎯 Matrix Shapes:")
        print(f"   I (feature selection): {I_matrix.shape}")
        print(f"   T (thresholds): {T_matrix.shape}")
        print(f"   L (leaf predictions): {L_matrix.shape}")
        print(f"   M (activation mask): {M_matrix.shape}")

        print(f"\n📊 Activation Analysis:")
        active_nodes = int(np.sum(M_matrix))
        total_positions = M_matrix.shape[1]
        print(f"   Active internal nodes: {active_nodes}/{total_positions}")
        print(f"   Activation efficiency: {active_nodes / total_positions:.2%}")

        print(f"\n🎲 Matrix Value Ranges:")
        print(f"   I matrix: [{np.min(I_matrix):.4f}, {np.max(I_matrix):.4f}]")
        print(f"   T matrix: [{np.min(T_matrix):.4f}, {np.max(T_matrix):.4f}]")
        print(f"   L matrix: [{np.min(L_matrix):.4f}, {np.max(L_matrix):.4f}]")

        print(f"\n🔍 Initialization Strategy Effects:")
        if self.strategy == "softmax_weighted":
            avg_entropy = np.mean([-np.sum(row * np.log(row + self.epsilon))
                                   for row in I_matrix[0] if np.sum(row) > 0])
            print(f"   Average feature selection entropy: {avg_entropy:.4f}")
            print(f"   Temperature setting: {self.temperature}")
        else:
            one_hot_count = np.sum([np.max(row) > 0.9 for row in I_matrix[0]])
            print(f"   One-hot encoded nodes: {one_hot_count}")

        print("=" * 60)

    def enable_debug_mode(self):
        """Enable detailed debug output for initialization process."""
        self.debug_mode = True

    def set_temperature(self, temperature: float):
        """Set temperature parameter for softmax weighting strategy."""
        self.temperature = max(0.1, temperature)  # Ensure reasonable minimum

    def set_confidence_threshold(self, threshold: float):
        """Set minimum confidence threshold for adaptive scaling."""
        self.confidence_threshold = np.clip(threshold, 0.0, 1.0)


class TreeToParametersExtractor:
    """
    Unified entry point for the complete Tree-to-Parameters extraction pipeline.

    This class serves as the "project manager" that orchestrates the entire
    conversion process from Stage 1 DFDT results to Stage 2 GradTree initialization.
    It coordinates the work of all three specialist modules and provides a clean,
    simple interface for the Bootstrap-then-Refine framework.

    The extraction process follows a carefully designed workflow:
    1. Analyze the tree structure to understand topology and node relationships
    2. Collect statistical information from each node to capture Stage 1 learning
    3. Convert all information into GradTree-compatible matrix format
    4. Package everything for seamless Stage 2 integration
    """

    def __init__(self, initialization_strategy="one_hot",
                 enable_debug=False, temperature=2.0):
        """
        Initialize the unified extractor with configurable parameters.

        Args:
            initialization_strategy: Strategy for I matrix initialization
                - "softmax_weighted": Democratic approach using IG-based weighting
                - "one_hot": Expert decision approach trusting Stage 1 choices
            enable_debug: Whether to show detailed debug information during extraction
            temperature: Temperature parameter for softmax weighting (higher = more exploration)
        """
        # Initialize the three core modules with coordinated settings
        self.structure_analyzer = TreeStructureAnalyzer()
        self.statistics_collector = StatisticsCollector()
        self.matrix_initializer = MatrixInitializer(initialization_strategy)

        # Configure debug mode across all modules for consistent output
        if enable_debug:
            self.structure_analyzer.enable_debug_mode()
            self.statistics_collector.enable_debug_mode()
            self.matrix_initializer.enable_debug_mode()

        # Set temperature for softmax weighting strategy
        self.matrix_initializer.set_temperature(temperature)

        # Track extraction state for validation and debugging
        self.last_extraction_result = None
        self.extraction_count = 0

        print(f"🚀 TreeToParametersExtractor initialized")
        print(f"   Strategy: {initialization_strategy}")
        print(f"   Temperature: {temperature}")
        print(f"   Debug mode: {enable_debug}")

    def extract_and_initialize(self, dfdt_tree, n_features, n_classes) -> Dict[str, Any]:
        """
        Execute the complete extraction pipeline in one unified call.

        This is the main interface method that external code should use. It takes
        a trained DFDT tree from Stage 1 and produces everything needed to
        initialize Stage 2 GradTree optimization.

        Args:
            dfdt_tree: The trained DFDT tree object from Stage 1
            n_features: Number of features in the dataset
            n_classes: Number of classes for classification task

        Returns:
            Comprehensive extraction result containing:
            - matrices: All four GradTree matrices (I, T, L, M)
            - tree_info: Structural analysis results
            - stats_info: Statistical information from all nodes
            - extraction_metadata: Detailed information about the extraction process
        """
        self.extraction_count += 1

        print(f"\n🔄 Starting Tree-to-Parameters Extraction #{self.extraction_count}")
        print("=" * 60)

        try:
            # Step 1: Analyze the tree structure to understand topology
            print("📐 Phase 1: Analyzing tree structure...")
            tree_info = self.structure_analyzer.analyze_tree_structure(dfdt_tree)

            # Extract key structural information for subsequent phases
            depth = tree_info['depth']
            node_mapping = tree_info['node_mapping']
            tree_metadata = tree_info['tree_metadata']

            print(f"   ✅ Structure analysis complete")
            print(f"   📊 Tree depth: {depth}, mapped nodes: {len(node_mapping['dfdt_to_gradtree'])}")

            # Step 2: Collect statistical information from all nodes
            print("\n📊 Phase 2: Collecting node statistics...")
            stats_info = self.statistics_collector.collect_node_statistics(dfdt_tree, node_mapping)

            # Validate that we have sufficient statistical information
            internal_count = len(stats_info['internal_node_stats'])
            leaf_count = len(stats_info['leaf_node_stats'])

            print(f"   ✅ Statistics collection complete")
            print(f"   📈 Processed: {internal_count} internal nodes, {leaf_count} leaf nodes")

            # Step 3: Initialize all GradTree matrices using collected information
            print("\n🔧 Phase 3: Initializing GradTree matrices...")
            matrices = self.matrix_initializer.initialize_matrices(
                tree_info, stats_info, depth, n_features, n_classes
            )

            print(f"   ✅ Matrix initialization complete")
            print(f"   🎯 Generated matrices: {list(matrices.keys())}")

            # Step 4: Package comprehensive results for Stage 2 integration
            extraction_result = self._package_extraction_results(
                matrices, tree_info, stats_info, dfdt_tree, n_features, n_classes
            )

            # Store result for potential debugging and validation
            self.last_extraction_result = extraction_result

            print("\n🎉 Extraction pipeline completed successfully!")
            self._print_extraction_summary(extraction_result)

            return extraction_result

        except Exception as e:
            print(f"\n❌ Extraction failed with error: {e}")
            print("🔍 Check debug output above for detailed error information")
            raise

    def _package_extraction_results(self, matrices, tree_info, stats_info,
                                    dfdt_tree, n_features, n_classes) -> Dict[str, Any]:
        """
        Package all extraction results into a comprehensive structure.

        This method creates the final output format that will be consumed by
        Stage 2 integration. It includes not just the matrices, but also all
        the metadata needed for debugging, validation, and performance analysis.
        """
        extraction_metadata = {
            # Basic extraction information
            'extraction_timestamp': self.extraction_count,
            'stage_1_tree_size': dfdt_tree.size if hasattr(dfdt_tree, 'size') else len(
                tree_info['node_mapping']['dfdt_to_gradtree']),
            'final_depth': tree_info['depth'],
            'n_features': n_features,
            'n_classes': n_classes,

            # Strategy and configuration information
            'initialization_strategy': self.matrix_initializer.strategy,
            'temperature_setting': self.matrix_initializer.temperature,
            'confidence_threshold': self.matrix_initializer.confidence_threshold,

            # Structural efficiency metrics
            'structure_efficiency': tree_info['tree_metadata']['structure_efficiency'],
            'is_balanced_tree': tree_info['tree_metadata']['is_balanced'],
            'mapped_nodes_count': tree_info['tree_metadata']['mapped_nodes_count'],

            # Statistical summary information
            'total_samples_processed': stats_info['collection_metadata']['total_samples_processed'],
            'unique_features_used': stats_info['collection_metadata']['unique_features_used'],
            'average_information_gain': stats_info['global_stats']['average_information_gain'],

            # Matrix characteristics
            'matrix_shapes': {
                'I': matrices['I'].shape,
                'T': matrices['T'].shape,
                'L': matrices['L'].shape,
                'M': matrices['M'].shape
            },
            'activation_efficiency': float(np.sum(matrices['M'])) / matrices['M'].size,

            # Quality indicators for Stage 2 initialization
            'initialization_quality_score': self._calculate_initialization_quality_score(
                matrices, stats_info, tree_info
            )
        }

        return {
            'matrices': matrices,
            'tree_info': tree_info,
            'stats_info': stats_info,
            'extraction_metadata': extraction_metadata,

            # Convenience accessors for common use cases
            'gradtree_matrices': {
                'feature_selection': matrices['I'],
                'thresholds': matrices['T'],
                'leaf_predictions': matrices['L'],
                'activation_mask': matrices['M']
            },

            # Stage 2 integration helpers
            'integration_ready': True,
            'target_framework': 'GradTree',
            'compatibility_version': '1.0'
        }

    def _calculate_initialization_quality_score(self, matrices, stats_info, tree_info) -> float:
        """
        Calculate a quality score for the initialization based on multiple factors.

        This score provides a quantitative assessment of how well the extraction
        process preserved and utilized Stage 1 information. Higher scores indicate
        better initialization quality for Stage 2 optimization.
        """
        try:
            # Factor 1: Information gain utilization (higher average IG = better)
            avg_ig = stats_info['global_stats']['average_information_gain']
            ig_score = min(1.0, avg_ig / 0.5)  # Normalize assuming 0.5 as good IG

            # Factor 2: Structure efficiency (how well we utilize the tree structure)
            structure_efficiency = tree_info['tree_metadata']['structure_efficiency']

            # Factor 3: Feature diversity (using more features is generally better)
            feature_usage = len(stats_info['collection_metadata']['features_encountered'])
            feature_diversity_score = min(1.0, feature_usage / 5.0)  # Normalize to 5 features

            # Factor 4: Activation mask efficiency (balanced trees are often better)
            activation_efficiency = float(np.sum(matrices['M'])) / matrices['M'].size

            # Factor 5: Statistical coverage (how much data we have for initialization)
            total_samples = stats_info['collection_metadata']['total_samples_processed']
            sample_score = min(1.0, total_samples / 1000.0)  # Normalize to 1000 samples

            # Weighted combination of all factors
            quality_score = (
                    0.3 * ig_score +  # Information gain is most important
                    0.2 * structure_efficiency +  # Structure utilization
                    0.2 * feature_diversity_score +  # Feature diversity
                    0.15 * activation_efficiency +  # Activation balance
                    0.15 * sample_score  # Statistical coverage
            )

            return float(np.clip(quality_score, 0.0, 1.0))

        except Exception as e:
            print(f"⚠️  Warning: Failed to calculate quality score: {e}")
            return 0.5  # Default moderate score

    def _print_extraction_summary(self, extraction_result):
        """Print a concise summary of the extraction results."""
        metadata = extraction_result['extraction_metadata']

        print("\n📋 Extraction Summary:")
        print(f"   🌳 Stage 1 tree size: {metadata['stage_1_tree_size']} nodes")
        print(f"   📐 Final depth: {metadata['final_depth']}")
        print(f"   🎯 Features: {metadata['n_features']}, Classes: {metadata['n_classes']}")
        print(f"   📊 Structure efficiency: {metadata['structure_efficiency']:.1%}")
        print(f"   🔥 Activation efficiency: {metadata['activation_efficiency']:.1%}")
        print(f"   ⭐ Quality score: {metadata['initialization_quality_score']:.3f}")
        print("=" * 60)

    def get_extraction_summary(self) -> Dict[str, Any]:
        """
        Get summary information about the last extraction for debugging.

        Returns:
            Dictionary containing key metrics and information about the last extraction
        """
        if self.last_extraction_result is None:
            return {"status": "no_extractions_performed"}

        metadata = self.last_extraction_result['extraction_metadata']

        return {
            "extraction_count": self.extraction_count,
            "last_extraction_quality": metadata['initialization_quality_score'],
            "last_tree_size": metadata['stage_1_tree_size'],
            "last_depth": metadata['final_depth'],
            "structure_efficiency": metadata['structure_efficiency'],
            "activation_efficiency": metadata['activation_efficiency'],
            "strategy_used": metadata['initialization_strategy'],
            "matrices_generated": list(self.last_extraction_result['matrices'].keys())
        }

    def validate_extraction_result(self, extraction_result=None) -> Dict[str, bool]:
        """
        Perform basic validation on extraction results.

        Args:
            extraction_result: Result to validate (uses last extraction if None)

        Returns:
            Dictionary of validation check results
        """
        if extraction_result is None:
            extraction_result = self.last_extraction_result

        if extraction_result is None:
            return {"status": False, "error": "no_extraction_to_validate"}

        validation_results = {}

        try:
            matrices = extraction_result['matrices']
            metadata = extraction_result['extraction_metadata']

            # Check matrix presence and basic properties
            validation_results['matrices_present'] = all(
                key in matrices for key in ['I', 'T', 'L', 'M']
            )

            validation_results['matrices_finite'] = all(
                np.all(np.isfinite(matrix)) for matrix in matrices.values()
            )

            validation_results['activation_mask_valid'] = np.all(
                (matrices['M'] == 0) | (matrices['M'] == 1)
            )

            validation_results['quality_score_reasonable'] = (
                    0.0 <= metadata['initialization_quality_score'] <= 1.0
            )

            validation_results['structure_efficiency_valid'] = (
                    0.0 <= metadata['structure_efficiency'] <= 1.0
            )

            # Overall validation status
            validation_results['overall_valid'] = all(validation_results.values())

        except Exception as e:
            validation_results['validation_error'] = str(e)
            validation_results['overall_valid'] = False

        return validation_results


# Convenience function for simple usage
def extract_dfdt_to_gradtree_matrices(dfdt_tree, n_features, n_classes,strategy="softmax_weighted", debug=False):
    """
    Convenience function for simple one-line extraction.

    This provides a simplified interface for users who want to perform
    extraction without dealing with the full extractor class configuration.

    Args:
        dfdt_tree: Trained DFDT tree from Stage 1
        n_features: Number of features in dataset
        n_classes: Number of classes
        strategy: Initialization strategy ("softmax_weighted" or "one_hot")
        debug: Whether to show debug output

    Returns:
        Dictionary containing GradTree matrices ready for Stage 2 initialization
    """
    extractor = TreeToParametersExtractor(strategy, debug)
    result = extractor.extract_and_initialize(dfdt_tree, n_features, n_classes)
    return result['matrices']


if __name__ == "__main__":
    # Run demonstrations for all modules

    # Demo for MatrixInitializer
    print("\n🔧 MatrixInitializer Demo")
    print("=" * 50)

    initializer = MatrixInitializer("softmax_weighted")
    initializer.enable_debug_mode()

    print("✅ MatrixInitializer initialized and ready for use")
    print("📋 To use with analyzed tree structure and statistics:")
    print("   matrices = initializer.initialize_matrices(tree_info, stats_info, depth, n_features, n_classes)")
    print("   # Returns: {'I': I_matrix, 'T': T_matrix, 'L': L_matrix, 'M': M_matrix}")

    # Demo for unified TreeToParametersExtractor
    print("\n🚀 TreeToParametersExtractor Demo")
    print("=" * 50)

    extractor = TreeToParametersExtractor("softmax_weighted", enable_debug=True)

    print("✅ Unified extractor initialized and ready for use")
    print("📋 Simple usage:")
    print("   result = extractor.extract_and_initialize(dfdt_tree, n_features, n_classes)")
    print("   matrices = result['matrices']")
    print("\n📋 Or use convenience function:")
    print("   matrices = extract_dfdt_to_gradtree_matrices(dfdt_tree, n_features, n_classes)")
    print("\n🎯 Ready for Stage 2 GradTree integration!")

