# demo_util.py with Bootstrap-then-Refine Integration
#
# This file extends the original demo_util.py to support the Bootstrap-then-Refine framework
# while maintaining complete backward compatibility with existing code.
#
# Integration Strategy:
# 1. Preserve all original functions unchanged
# 2. Add new Bootstrap-Refine aware functions with clear naming
# 3. Provide migration utilities to help users transition
# 4. Include comprehensive examples and documentation
#
# 2026-11-28 update: `train_tree_bootstrap_refine` was rewritten to actually implement
# the bidirectional Stage 1 <-> Stage 2 cycling described in the paper
# (Sec. "Concept Drift Detection", Eq. drift_detection). The previous version only ever
# transitioned Stage 1 -> Stage 2 once and then ran Stage 2 to the end of the stream;
# the Stage 2 -> Stage 1 reversion-on-drift mechanism that the paper describes had been
# lost from the codebase. See DriftTransitionDetector in bootstrap_refine.py for the
# reversion criterion itself; this file wires it into the main training loop as a
# state machine that can cycle between the two stages an arbitrary number of times
# over the course of a stream.

# ============================================================================
# UNIFIED IMPORT STRATEGY WITH GRACEFUL DEGRADATION
# ============================================================================

import dfdt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score as accuracy
import networkx as nx
from typing import List, Dict, Tuple, Optional, Any


# Initialize all availability flags with default values
BOOTSTRAP_REFINE_AVAILABLE = False
STAGE1_ENHANCED_AVAILABLE = False
FULL_INTEGRATION_AVAILABLE = False
STRUCTURE_MONITORING_AVAILABLE = False

# Attempt comprehensive import with detailed fallback strategy
try:
    # Step 1: Try complete Bootstrap-Refine framework import
    from bootstrap_refine import (
        TreeToParametersExtractor,
        BootstrapRefinPreprocessor,
        StageTransitionDetector,
        DriftTransitionDetector,
        TreeStateTracker,
        preprocess_bootstrap_refine_dataset
    )

    # Step 2: Try GradTree integration import
    import sys
    import os

    gradtree_path = os.path.join(os.path.dirname(__file__), '..', 'GradTree')
    if gradtree_path not in sys.path:
        sys.path.insert(0, gradtree_path)

    from GradTree import (
        GradTree,
        create_gradtree_with_bootstrap_refine_init
    )

    # If we reach here, full integration is available
    FULL_INTEGRATION_AVAILABLE = True
    STAGE1_ENHANCED_AVAILABLE = True
    BOOTSTRAP_REFINE_AVAILABLE = True
    print("✅ Complete Bootstrap-then-Refine integration available")

except ImportError as e:
    print(f"⚠️  Full integration not available: {e}")
    FULL_INTEGRATION_AVAILABLE = False

    # Fallback: Try Stage 1 only (Bootstrap-Refine without GradTree)
    try:
        from bootstrap_refine import (
            TreeToParametersExtractor,
            BootstrapRefinPreprocessor,
            StageTransitionDetector,
            DriftTransitionDetector,
            TreeStateTracker,
            preprocess_bootstrap_refine_dataset
        )

        STAGE1_ENHANCED_AVAILABLE = True
        BOOTSTRAP_REFINE_AVAILABLE = True
        print("⚡ Stage 1 enhanced mode available (preprocessing + transition detection)")

    except ImportError as e2:
        print(f"❌ Bootstrap-Refine framework not available: {e2}")
        print("   Falling back to original functionality only")
        STAGE1_ENHANCED_AVAILABLE = False
        BOOTSTRAP_REFINE_AVAILABLE = False

# Structure monitoring is an optional debugging aid, not required for training.
# Degrade gracefully if the module isn't present rather than failing the whole import.
try:
    from tree_structure_monitor import TreeStructureMonitor, create_simple_monitor
    STRUCTURE_MONITORING_AVAILABLE = True
except ImportError:
    STRUCTURE_MONITORING_AVAILABLE = False
    TreeStructureMonitor = None  # enable_structure_monitoring requests will be ignored with a warning

# Final status report
print(f"📊 Framework Status:")
print(f"   Bootstrap-Refine Available: {BOOTSTRAP_REFINE_AVAILABLE}")
print(f"   Stage 1 Enhanced Available: {STAGE1_ENHANCED_AVAILABLE}")
print(f"   Full Integration Available: {FULL_INTEGRATION_AVAILABLE}")
print(f"   Structure Monitoring Available: {STRUCTURE_MONITORING_AVAILABLE}")


# ============================================================================
# ORIGINAL FUNCTIONS (PRESERVED FOR BACKWARD COMPATIBILITY)
# ============================================================================

def train_tree(train, test, use_naive_bayes=False, **kwargs):
    """
    Original wrapper to feed data stream to trees.

    This function remains exactly as it was to ensure backward compatibility.
    Existing code using this function will continue to work without any changes.
    """

    dt = dfdt.Tree(use_naive_bayes=use_naive_bayes, **kwargs)
    figs = []  # 保存图形对象

    for i in range(0, len(train)):
        (X, y) = train[i]
        (X_test, y_test) = test[i]

        dt.feed(X, y)
        acc = "acc_{}".format(str(i).zfill(2))
        sz = "size_{}".format(str(i).zfill(2))

        predicted = dt.predict(X_test)
        kwargs[acc] = accuracy(y_test, predicted)
        kwargs[sz] = dt.size
        kwargs['tree'] = dt

    return pd.DataFrame(kwargs, range(0, 1))


def train_tree_del(train, test, delete, **kwargs):
    """
    Original training function with feature deletion support.

    Preserved unchanged for backward compatibility with existing experiments
    that use dynamic feature deletion scenarios.
    """
    dt = dfdt.Tree(**kwargs)
    figs = []  # 保存图形对象

    # 初始化跟踪和缓存
    current_features = list(range(train[0][0].shape[1]))  # 特征维护
    feature_cache = {}  # 特征缓存
    performance_history = []  # 性能历史
    restructure_threshold = kwargs.get('restructure_threshold', 0.05)

    for i in range(0, len(train)):
        (X, y) = train[i]
        (X_test, y_test) = test[i]

        # 特征选择和缓存
        cache_key = tuple(sorted(delete.get(j, -1) for j in range(i)))
        if cache_key in feature_cache:
            selected_features = feature_cache[cache_key]
        else:
            selected_features = current_features.copy()
            feature_cache[cache_key] = selected_features

        # 处理特征删除
        if i in delete:
            del_feature = delete[i]
            if del_feature in current_features:
                # 更新特征维护列表
                feature_idx = current_features.index(del_feature)
                current_features.remove(del_feature)
                # 更新树结构
                dt.delete(feature_idx)
                # 更新数据
                X = np.delete(X, feature_idx, axis=1)
                X_test = np.delete(X_test, feature_idx, axis=1)

        # 训练树
        dt.feed(X, y)

        # 评估性能
        predicted = dt.predict(X_test)
        current_accuracy = accuracy(y_test, predicted)
        performance_history.append(current_accuracy)

        # 自适应重构检查
        if len(performance_history) >= 3:
            recent_trend = np.mean(performance_history[-3:]) - current_accuracy
            if recent_trend > restructure_threshold:
                dt.restructure_tree()
                dt.prune()
                performance_history = []  # 重置性能历史

        # 定期重构检查
        if kwargs.get('restructure_interval', 0) > 0 and i % kwargs['restructure_interval'] == 0:
            dt.restructure_tree()

        # 记录结果
        kwargs[f"acc_{str(i).zfill(2)}"] = current_accuracy
        kwargs[f"size_{str(i).zfill(2)}"] = dt.size
        kwargs['tree'] = dt

    return pd.DataFrame(kwargs, range(0, 1))


def visualize(results):
    """Original visualization function - preserved unchanged."""
    steps = np.sum(['acc_' in str for str in pd.DataFrame(results, index=range(0, 1)).columns])
    for i in range(0, steps):
        results[i] = i

    results = pd.lreshape(results, {'acc': ['{0}_{1:02d}'.format('acc', i) for i in range(0, steps)],
                                    'sz': ['size_{0:02d}'.format(i) for i in range(0, steps)],
                                    'checkpoint': [i for i in range(0, steps)]})

    fig, axs = plt.subplots(2)
    fig.suptitle('')
    fig.set_figwidth(5)
    fig.set_figheight(5)

    axs[0].set_xticks([])
    axs[1].set_yscale('log')

    axs[0].set_ylabel('accuracy')
    axs[1].set_ylabel('size')
    axs[1].set_xlabel('steps')
    axs[0].plot('checkpoint', 'acc', color='black', data=results)
    axs[1].plot('checkpoint', 'sz', color='black', data=results)


# ============================================================================
# NEW BOOTSTRAP-REFINE ENHANCED FUNCTIONS
# ============================================================================

def _extract_and_init_gradtree(dt, X, y, n_classes, stage_2_params, enable_debug=False):
    """
    Shared helper: extract the current DFDT structure into GradTree's parameter
    matrices and construct a fresh GradTree instance from them. Used every time
    the state machine in train_tree_bootstrap_refine enters Stage 2 (which may
    now happen more than once per stream if Stage 2 -> Stage 1 reversion fires).

    Returns (gradtree, extraction_result).
    """
    extractor = TreeToParametersExtractor("one_hot", temperature=0.5, enable_debug=enable_debug)
    extraction_result = extractor.extract_and_initialize(dt, X.shape[1], n_classes)

    quality_score = extraction_result['extraction_metadata']['initialization_quality_score']
    if quality_score < 0.3:
        print(f"   ⚠️ Extraction quality low ({quality_score:.3f}), proceeding with caution...")

    gradtree_params = {
        'objective': 'binary' if n_classes == 2 else 'classification',
        'depth': extraction_result['extraction_metadata']['final_depth'],
        'learning_rate_index': 0.01,
        'learning_rate_values': 0.01,
        'learning_rate_leaf': 0.01,
        'optimizer': 'SWA',
        'epochs': 50,
        'batch_size': min(512, len(X)),
        'early_stopping_epochs': 10
    }
    if stage_2_params:
        gradtree_params.update(stage_2_params)

    gradtree = create_gradtree_with_bootstrap_refine_init(extraction_result, **gradtree_params)
    gradtree.cat_idx = []  # Empty list indicates all features are treated as numerical

    if not hasattr(gradtree, 'median_train'):
        gradtree.median_train = None
    if not hasattr(gradtree, 'normalizer'):
        gradtree.normalizer = None

    print("   ✅ GradTree initialized with current Stage 1 structure")
    print(f"   🎯 Quality score: {quality_score:.3f}")
    print(f"   📊 Active nodes: {int(np.sum(extraction_result['matrices']['M']))}/{extraction_result['matrices']['M'].size}")

    return gradtree, extraction_result


def train_tree_bootstrap_refine(train, test,
                                preprocessing_params=None,
                                transition_params=None,
                                stage_2_params=None,
                                drift_params=None,
                                use_naive_bayes=False,
                                enable_structure_monitoring=False,
                                detailed_monitoring=False,
                                enable_path_analysis=False,
                                **dfdt_kwargs):
    """
    Enhanced training function implementing the full bidirectional Bootstrap-then-Refine
    framework: Stage 1 (DFDT structure learning) transitions into Stage 2 (GradTree
    parameter refinement) once the structure stabilizes (StageTransitionDetector), and
    Stage 2 transitions back into Stage 1 if a statistically significant accuracy
    degradation is detected (DriftTransitionDetector), per the paper's drift-detection
    criterion. This can cycle an arbitrary number of times over the course of a stream.

    Args:
        drift_params: dict of kwargs for DriftTransitionDetector, e.g.
            {'w': 500, 'delta_drift': 0.01} (the paper's defaults). Pass
            drift_params=False (or any falsy value other than None) to disable
            drift detection entirely and reproduce the old one-shot behavior
            (Stage 1 -> Stage 2 once, then Stage 2 runs to the end of the stream).
            If None (default), drift detection is enabled with the paper's defaults.
        (all other args: unchanged from the previous version of this function)
    """

    import pandas as pd
    import numpy as np
    from sklearn.metrics import accuracy_score as accuracy

    if not BOOTSTRAP_REFINE_AVAILABLE:
        print("⚠️ Bootstrap-Refine components not available.")
        print("   Falling back to standard DFDT training...")
        return train_tree(train, test, **dfdt_kwargs)

    structure_monitor = None
    if enable_structure_monitoring:
        if STRUCTURE_MONITORING_AVAILABLE:
            structure_monitor = TreeStructureMonitor(enable_detailed_tracking=detailed_monitoring)
            print(f"🔍 Structure monitoring enabled (detailed: {detailed_monitoring})")
        else:
            print("⚠️ enable_structure_monitoring=True but tree_structure_monitor module is "
                  "unavailable; continuing without structure monitoring.")

    if FULL_INTEGRATION_AVAILABLE:
        framework_mode = "Full Bootstrap-then-Refine (Stage 1 <-> Stage 2, drift-aware)"
    elif STAGE1_ENHANCED_AVAILABLE:
        framework_mode = "Enhanced Stage 1 only (no GradTree integration)"

    print("🚀 Starting Bootstrap-then-Refine Training")
    print(f"   Mode: {framework_mode}")
    print("=" * 60)

    # ============================================================================
    # PHASE 1: DATA PREPROCESSING
    # ============================================================================

    print("📊 Phase 1: Data Preprocessing")
    preprocess_config = preprocessing_params or {}
    processed_train, processed_test, preprocessor = preprocess_bootstrap_refine_dataset(
        train, test, **preprocess_config
    )
    preprocessing_info = preprocessor.get_feature_info()

    # Dataset-wide class count, computed once (not per Stage-2 entry)
    n_classes = len(np.unique(np.concatenate([y for _, y in processed_train])))
    print(f"   📊 Detected {n_classes} classes across the stream")

    # ============================================================================
    # STAGE TRANSITION CONFIGURATION
    # ============================================================================

    use_transition_detection = transition_params is not None
    detector_config = transition_params or {}

    use_drift_detection = FULL_INTEGRATION_AVAILABLE and use_transition_detection and (drift_params is not False)
    drift_config = {} if (drift_params is None or drift_params is False) else dict(drift_params)
    # Paper defaults (Sec. "Concept Drift Detection"): w=500, delta_drift=0.01
    drift_config.setdefault('w', 500)
    drift_config.setdefault('delta_drift', 0.01)

    if use_transition_detection:
        print(f"   🎯 Stage-transition detection enabled with {len(processed_train)} total steps")
        if use_drift_detection:
            print(f"   🌊 Drift-based Stage 2 -> Stage 1 reversion enabled "
                  f"(w={drift_config['w']}, delta_drift={drift_config['delta_drift']})")
        else:
            print("   ⚠️ Drift-based reversion disabled; once Stage 2 is entered it will run "
                  "to the end of the stream (legacy one-shot behavior).")
    else:
        print("   ⚠️ Transition detection disabled - running Stage 1 only")

    # ============================================================================
    # STATE MACHINE: STAGE 1 (STRUCTURE LEARNING) <-> STAGE 2 (PARAMETER REFINEMENT)
    # ============================================================================

    dt = dfdt.Tree(use_naive_bayes=use_naive_bayes, **dfdt_kwargs)
    tracker = TreeStateTracker() if use_transition_detection else None
    transition_detector = StageTransitionDetector(**detector_config) if use_transition_detection else None
    drift_detector = None
    gradtree = None

    results = {}
    transition_events = []  # every Stage1->Stage2 and Stage2->Stage1 switch, in order
    state = "stage1"
    path_analysis_steps_in_segment = 0  # resets each time a new Stage 2 segment begins

    if structure_monitor:
        structure_monitor.capture_snapshot(dt, "initial", {
            "phase": "initialization",
            "total_batches": len(processed_train),
            "preprocessing_info": preprocessing_info
        })

    print("   📈 Beginning structure learning...")

    for i in range(len(processed_train)):
        (X, y) = processed_train[i]
        (X_test, y_test) = processed_test[i]

        if state == "stage1":
            dt.feed(X, y)

            if structure_monitor:
                structure_monitor.capture_snapshot(dt, "training", {
                    "batch": i + 1, "samples": len(X),
                    "classes": len(np.unique(y)), "current_step": i
                })

            predicted = dt.predict(X_test)
            current_accuracy = accuracy(y_test, predicted)
            results[f"acc_{str(i).zfill(2)}"] = current_accuracy
            results[f"size_{str(i).zfill(2)}"] = dt.size

            if structure_monitor and i % 100 == 0:
                structure_monitor.capture_snapshot(dt, "testing", {
                    "batch": i + 1, "accuracy": current_accuracy, "tree_size": dt.size
                })

            if use_transition_detection:
                tree_info = tracker.extract_tree_structure_info(dt)
                transition_detector.update_tree_state(tree_info["size"], tree_info)
                results[f"transition_status_{str(i).zfill(2)}"] = transition_detector.get_status_report()

                if transition_detector.should_transition():
                    print(f"\n   🎯 Stage 1 -> Stage 2 transition at step {i}")
                    status = transition_detector.get_status_report()
                    print(f"      upper_layer_consistency: {'✅' if status['upper_layer_consistency'] else '❌'}")
                    print(f"      consecutive_stable_count: {status['consecutive_stable_count']}/{status['parameters']['wconv']}")
                    print(f"   📋 Stage 1 tree size at transition: {dt.size}")

                    transition_events.append({
                        "step": i, "direction": "to_stage2",
                        "tree_size": dt.size, "accuracy": current_accuracy,
                        "transition_status": status,
                    })

                    if structure_monitor:
                        structure_monitor.mark_stage_transition(i + 1, {
                            "final_stage1_size": dt.size,
                            "final_stage1_accuracy": current_accuracy,
                            "transition_quality": status,
                        })
                        structure_monitor.capture_snapshot(dt, "transition", {
                            "batch": i + 1, "stage1_final_accuracy": current_accuracy,
                            "transition_triggered": True,
                        })

                    if FULL_INTEGRATION_AVAILABLE:
                        print(f"\n🔬 Stage 2: Parameter Optimization with GradTree")
                        try:
                            gradtree, extraction_result = _extract_and_init_gradtree(
                                dt, X, y, n_classes, stage_2_params
                            )
                            results.setdefault('extraction_results', []).append(extraction_result)

                            if structure_monitor:
                                structure_monitor.capture_snapshot(dt, "stage2_init", {
                                    "batch": i + 1,
                                    "active_nodes": int(np.sum(extraction_result['matrices']['M'])),
                                    "gradtree_depth": extraction_result['extraction_metadata']['final_depth'],
                                })

                            drift_detector = DriftTransitionDetector(**drift_config) if use_drift_detection else None
                            path_analysis_steps_in_segment = 0
                            state = "stage2"
                        except Exception as e:
                            print(f"   ❌ Stage 2 initialization failed with error: {e}")
                            print("   📄 Staying in Stage 1 and continuing structure learning...")
                            results.setdefault('stage_2_init_errors', []).append(
                                {"step": i, "error": str(e)}
                            )
                            gradtree = None
                            # Reset the transition detector so it doesn't immediately
                            # re-fire on the same already-converged structure next step.
                            transition_detector = StageTransitionDetector(**detector_config)
                    else:
                        print(f"\n🔬 Stage 2: GradTree integration not available; staying in Stage 1")
                        transition_detector = StageTransitionDetector(**detector_config)

        else:  # state == "stage2"
            gradtree.disable_path_analysis_mode()
            gradtree.fit(X, y, epochs=1, verbose=0)

            if enable_path_analysis and path_analysis_steps_in_segment < 30:
                gradtree.enable_path_analysis_mode()
                y_pred_stage2 = gradtree.predict(X_test, y_true=y_test)
                gradtree.disable_path_analysis_mode()
            else:
                y_pred_stage2 = gradtree.predict(X_test)

            if n_classes == 2:
                y_pred_binary = (y_pred_stage2[:, 1] > 0.5).astype(int)
                stage2_accuracy = accuracy(y_test, y_pred_binary)
                correctness = (y_pred_binary == y_test).astype(int)
            else:
                y_pred_multiclass = np.argmax(y_pred_stage2, axis=1)
                stage2_accuracy = accuracy(y_test, y_pred_multiclass)
                correctness = (y_pred_multiclass == y_test).astype(int)

            results[f"stage2_acc_{str(i).zfill(2)}"] = stage2_accuracy
            results[f"stage2_size_{str(i).zfill(2)}"] = dt.size  # Stage 2 maintains Stage 1 structure size

            path_analysis_steps_in_segment += 1

            if structure_monitor:
                structure_monitor.capture_snapshot(dt, "stage2_training", {
                    "batch": i + 1, "stage2_accuracy": stage2_accuracy,
                    "stage2_step": path_analysis_steps_in_segment,
                })

            print(f"      Step {i}: Stage 2 accuracy = {stage2_accuracy:.3f}")

            if use_drift_detection:
                drift_detector.update(correctness)
                if drift_detector.should_revert():
                    drift_status = drift_detector.get_status_report()
                    print(f"\n   🌊 Drift detected at step {i}: reverting Stage 2 -> Stage 1")
                    print(f"      A_global={drift_status['a_global']:.3f}, "
                          f"A_recent={drift_status['a_recent']:.3f}, "
                          f"epsilon_drift={drift_status['epsilon_drift']:.3f}")

                    transition_events.append({
                        "step": i, "direction": "to_stage1",
                        "drift_status": drift_status,
                    })

                    if structure_monitor:
                        structure_monitor.capture_snapshot(dt, "stage2_to_stage1", {
                            "batch": i + 1, "drift_status": drift_status,
                        })

                    # Per design: discard the current GradTree outright. The next
                    # Stage 1 -> Stage 2 transition will re-extract a fresh GradTree
                    # from whatever structure Stage 1 grows next (no warm start).
                    gradtree = None
                    drift_detector = None
                    # Fresh detectors/tracker so Stage 1 can converge and (if it does)
                    # trigger Stage 2 again later in the stream.
                    transition_detector = StageTransitionDetector(**detector_config)
                    tracker = TreeStateTracker()
                    state = "stage1"

    # ============================================================================
    # RESULTS COMPILATION
    # ============================================================================

    results['tree'] = dt
    results['preprocessor'] = preprocessor
    results['preprocessing_info'] = preprocessing_info
    results['stage_2_gradtree'] = gradtree  # the live GradTree if the stream ended in Stage 2, else None

    results['framework_availability'] = {
        'full_integration': FULL_INTEGRATION_AVAILABLE,
        'stage1_enhanced': STAGE1_ENHANCED_AVAILABLE,
        'bootstrap_refine': BOOTSTRAP_REFINE_AVAILABLE,
        'drift_detection': use_drift_detection,
    }

    to_stage2_events = [e for e in transition_events if e["direction"] == "to_stage2"]
    to_stage1_events = [e for e in transition_events if e["direction"] == "to_stage1"]

    if use_transition_detection:
        # Backward-compatible scalar: the FIRST Stage 1 -> Stage 2 transition step,
        # exactly as the previous (one-shot) version of this function reported it.
        results['transition_step'] = to_stage2_events[0]["step"] if to_stage2_events else None
        results['transition_detector'] = transition_detector
        results['final_transition_status'] = transition_detector.get_status_report()
        # Full bidirectional record, for analyses/plots that want every cycle.
        results['transition_events'] = transition_events
        results['num_stage2_entries'] = len(to_stage2_events)
        results['num_stage1_reentries'] = len(to_stage1_events)

    if FULL_INTEGRATION_AVAILABLE:
        framework_version = "bootstrap_refine_v2.0_drift_aware_cycling"
    elif STAGE1_ENHANCED_AVAILABLE:
        framework_version = "bootstrap_refine_v1.0_stage1_only_with_monitoring"
    else:
        framework_version = "bootstrap_refine_v1.0_fallback_with_monitoring"

    results['framework_version'] = framework_version
    results['stage_2_complete'] = len(to_stage2_events) > 0
    results['final_state'] = state
    results['training_paradigm'] = 'online_mini_batch_consistent'

    if structure_monitor:
        print("\n" + "=" * 60)
        structure_monitor.print_evolution_summary()
        import pandas as pd
        log_filename = f"structure_evolution_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
        structure_monitor.save_evolution_log(log_filename)
        results['structure_monitor'] = structure_monitor
        results['evolution_summary'] = structure_monitor.get_evolution_summary()

    return _pack_single_row(results)


def _pack_single_row(results: dict) -> pd.DataFrame:
    """
    Wrap any list-valued entries in `results` in an extra list layer before
    building the single-row results DataFrame.

    pd.DataFrame(some_dict, index=range(0, 1)) tries to broadcast any
    list/array-like value against the index: a list of length 1 gets
    silently unwrapped to its bare element (e.g. a single transition-event
    dict instead of a one-item list of them), and a list of length >= 2
    raises "Length of values does not match length of index" outright. Since
    this function now accumulates genuine lists (transition_events,
    extraction_results, stage_2_init_errors) that can have any length
    (0, 1, or many) depending on how many Stage1<->Stage2 cycles occurred,
    each one needs to be stored as a single opaque object per row rather
    than broadcast -- wrapping it in `[value]` achieves exactly that,
    regardless of its length.
    """
    safe = {}
    for key, value in results.items():
        if isinstance(value, list):
            safe[key] = [value]
        else:
            safe[key] = value
    return pd.DataFrame(safe, range(0, 1))


def train_tree_with_preprocessing_only(train, test, preprocessing_params=None, use_naive_bayes=False, **dfdt_kwargs):
    """
    Training function that applies only the preprocessing stage of Bootstrap-Refine.

    This is perfect for users who want to leverage our advanced mixed-type feature
    processing but aren't ready to adopt the full two-stage framework yet. It serves
    as a gentle introduction to our preprocessing capabilities.

    Think of this as a "training wheels" version that helps users experience the
    benefits of unified feature processing before committing to the full framework.
    """

    if not BOOTSTRAP_REFINE_AVAILABLE:
        raise ImportError("Bootstrap-Refine preprocessing is required for this function.")

    print("🔄 Training with Bootstrap-Refine Preprocessing Only")
    print("=" * 50)

    preprocess_config = preprocessing_params or {}
    processed_train, processed_test, preprocessor = preprocess_bootstrap_refine_dataset(
        train, test, **preprocess_config
    )

    preprocessing_info = preprocessor.get_feature_info()
    print(
        f"✅ Preprocessing completed: {preprocessing_info['original_features']} → {preprocessing_info['processed_features']} features")

    dt = dfdt.Tree(use_naive_bayes=use_naive_bayes, **dfdt_kwargs)
    results = {}

    for i in range(len(processed_train)):
        (X, y) = processed_train[i]
        (X_test, y_test) = processed_test[i]

        dt.feed(X, y)

        acc_key = f"acc_{str(i).zfill(2)}"
        size_key = f"size_{str(i).zfill(2)}"

        predicted = dt.predict(X_test)
        results[acc_key] = accuracy(y_test, predicted)
        results[size_key] = dt.size

    results['tree'] = dt
    results['preprocessor'] = preprocessor
    results['preprocessing_info'] = preprocessing_info
    results['framework_version'] = "preprocessing_only_v1.0"

    print(f"✅ Training completed with preprocessing")

    return pd.DataFrame(results, range(0, 1))


def debug_bootstrap_refine_results(results):
    """Debug function to check what's actually in the results"""
    print("\n🔍 DEBUG: Bootstrap-Refine Results Analysis")
    print("=" * 50)

    if isinstance(results, pd.DataFrame):
        results_dict = results.iloc[0].to_dict()
    else:
        results_dict = results

    print("📋 All keys in results:")
    for key in sorted(results_dict.keys()):
        if 'acc' in key.lower() or 'stage' in key.lower():
            print(f"   {key}: {results_dict[key]}")

    print("\n🎯 Stage 2 keys specifically:")
    stage2_keys = [key for key in results_dict.keys() if 'stage2_acc' in key]
    for key in sorted(stage2_keys):
        print(f"   {key}: {results_dict[key]}")

    print("\n🎯 Regular accuracy keys:")
    acc_keys = [key for key in results_dict.keys() if 'acc_' in key and 'stage2' not in key]
    for key in sorted(acc_keys):
        print(f"   {key}: {results_dict[key]}")

    if stage2_keys:
        best_stage2_key = max(stage2_keys, key=lambda x: int(x.split('_')[2]))
        best_stage2_acc = results_dict[best_stage2_key]
        print(f"\n✅ Best Stage 2 result: {best_stage2_key} = {best_stage2_acc}")

    if 'transition_events' in results_dict:
        print(f"\n🔁 Transition events: {results_dict['transition_events']}")

    print("=" * 50)
    return results_dict


def compare_training_approaches(train, test, **dfdt_kwargs):
    """
    Comprehensive comparison between different training approaches.

    This function serves as an educational tool that demonstrates the practical
    benefits of each approach. It's like conducting a controlled experiment to
    show the value of our enhancements.

    Returns:
        Dictionary with results from each approach for easy comparison
    """
    print("🔬 Comprehensive Training Approach Comparison")
    print("=" * 60)

    comparison_results = {}

    print("1️⃣  Testing Original DFDT...")
    try:
        original_results = train_tree(train, test, **dfdt_kwargs)
        comparison_results['original_dfdt'] = original_results
        print("   ✅ Original DFDT completed")
    except Exception as e:
        print(f"   ❌ Original DFDT failed: {e}")
        comparison_results['original_dfdt'] = None

    if BOOTSTRAP_REFINE_AVAILABLE:
        print("\n2️⃣  Testing with Bootstrap-Refine Preprocessing...")
        try:
            preprocessing_results = train_tree_with_preprocessing_only(train, test, **dfdt_kwargs)
            comparison_results['with_preprocessing'] = preprocessing_results
            print("   ✅ Preprocessing-enhanced training completed")
        except Exception as e:
            print(f"   ❌ Preprocessing-enhanced training failed: {e}")
            comparison_results['with_preprocessing'] = None

        print("\n3️⃣  Testing Full Bootstrap-Refine Framework...")
        try:
            transition_params = {
                'hconv': 2,
                'wconv': 2
            }
            full_results = train_tree_bootstrap_refine(
                train, test,
                transition_params=transition_params,
                **dfdt_kwargs
            )
            comparison_results['full_bootstrap_refine'] = full_results
            print("   ✅ Full Bootstrap-Refine completed")
        except Exception as e:
            print(f"   ❌ Full Bootstrap-Refine failed: {e}")
            comparison_results['full_bootstrap_refine'] = None

    print(
        f"\n📊 Comparison completed - {len([r for r in comparison_results.values() if r is not None])} approaches succeeded")

    return comparison_results


def visualize_bootstrap_refine_results(results):
    """
    Enhanced visualization for Bootstrap-Refine training results.

    This function extends the original visualization to include transition
    information and preprocessing insights, providing a comprehensive view
    of the two-stage learning process.
    """
    visualize(results)

    if 'transition_step' in results.columns:
        transition_step = results['transition_step'].iloc[0]
        if transition_step is not None:
            plt.axvline(x=transition_step, color='red', linestyle='--',
                        label=f'Stage Transition (Step {transition_step})')
            plt.legend()

    if 'transition_events' in results.columns:
        for event in (results['transition_events'].iloc[0] or []):
            color = 'red' if event['direction'] == 'to_stage2' else 'blue'
            plt.axvline(x=event['step'], color=color, linestyle=':', alpha=0.6)

    if 'preprocessing_info' in results.columns:
        preprocessing_info = results['preprocessing_info'].iloc[0]
        if preprocessing_info and preprocessing_info.get('status') == 'fitted':
            info_text = f"Features: {preprocessing_info['original_features']} → {preprocessing_info['processed_features']}\n"
            info_text += f"Binary: {preprocessing_info['binary_features']}, "
            info_text += f"Categorical: {preprocessing_info['categorical_features']}, "
            info_text += f"Numerical: {preprocessing_info['numerical_features']}"

            plt.figtext(0.02, 0.02, info_text, fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))


# ============================================================================
# MIGRATION AND UTILITY FUNCTIONS
# ============================================================================

def migrate_to_bootstrap_refine(existing_train_function, *args, **kwargs):
    """
    Helper function to ease migration from existing training functions.

    This function acts as a bridge, allowing users to gradually migrate their
    existing training code to use Bootstrap-Refine enhancements with minimal
    code changes.
    """
    print("🔄 Migration Helper: Converting to Bootstrap-Refine...")

    if existing_train_function == train_tree:
        return train_tree_with_preprocessing_only(*args, **kwargs)
    elif existing_train_function == train_tree_del:
        print("⚠️  Feature deletion scenarios not yet supported in Bootstrap-Refine")
        print("   Using original function...")
        return existing_train_function(*args, **kwargs)
    else:
        print("⚠️  Unknown training function - using Bootstrap-Refine preprocessing")
        return train_tree_with_preprocessing_only(*args, **kwargs)


def get_framework_info():
    """
    Provide comprehensive information about available framework capabilities.

    This function serves as a diagnostic tool and helps users understand
    what features are available in their current environment.
    """
    info = {
        "bootstrap_refine_available": BOOTSTRAP_REFINE_AVAILABLE,
        "original_functions": ["train_tree", "train_tree_del", "visualize"],
        "enhanced_functions": [],
        "capabilities": {
            "mixed_type_preprocessing": BOOTSTRAP_REFINE_AVAILABLE,
            "transition_detection": BOOTSTRAP_REFINE_AVAILABLE,
            "stage_2_optimization": FULL_INTEGRATION_AVAILABLE,
            "drift_based_reversion": FULL_INTEGRATION_AVAILABLE,
            "structure_monitoring": STRUCTURE_MONITORING_AVAILABLE,
        }
    }

    if BOOTSTRAP_REFINE_AVAILABLE:
        info["enhanced_functions"] = [
            "train_tree_bootstrap_refine",
            "train_tree_with_preprocessing_only",
            "compare_training_approaches",
            "visualize_bootstrap_refine_results"
        ]

    return info


# ============================================================================
# PRESERVED VISUALIZATION FUNCTIONS
# ============================================================================

def plot_tree_structure_simple(dt, step):
    """Original tree visualization function - preserved unchanged."""
    plt.figure(figsize=(15, 10))
    G = nx.DiGraph()
    max_depth = 0
    total_nodes = 0
    leaf_nodes = 0

    node_depths = {}

    def add_nodes_edges(node, node_id='0', depth=0):
        nonlocal max_depth, total_nodes, leaf_nodes
        max_depth = max(max_depth, depth)
        total_nodes += 1
        node_depths[node_id] = depth

        if node.is_leaf:
            leaf_nodes += 1
            probs = [f"{p:.2f}" for p in node.category_p]
            G.add_node(node_id, label=f"Leaf\n{probs}", type='leaf')
        else:
            G.add_node(node_id, label=f"F{node.split_column}", type='internal')

            left_id = f"{node_id}L"
            right_id = f"{node_id}R"

            add_nodes_edges(node.lhs, left_id, depth + 1)
            add_nodes_edges(node.rhs, right_id, depth + 1)

            G.add_edge(node_id, left_id, label='T')
            G.add_edge(node_id, right_id, label='F')

    add_nodes_edges(dt)

    pos = {}
    width = 2.0

    nodes_by_level = {}
    for node, depth in node_depths.items():
        if depth not in nodes_by_level:
            nodes_by_level[depth] = []
        nodes_by_level[depth].append(node)

    for depth in range(max_depth + 1):
        nodes = nodes_by_level.get(depth, [])
        n_nodes = len(nodes)
        for i, node in enumerate(sorted(nodes)):
            x = (i - (n_nodes - 1) / 2.0) * width
            y = -depth
            pos[node] = (x, y)

    node_colors = ['lightblue' if G.nodes[node]['type'] == 'internal'
                   else 'lightgreen' for node in G.nodes()]

    nx.draw_networkx_nodes(G, pos,
                           node_color=node_colors,
                           node_size=2000)

    nx.draw_networkx_edges(G, pos, edge_color='gray',
                           arrows=True, arrowsize=20)

    nx.draw_networkx_labels(G, pos,
                            labels=nx.get_node_attributes(G, 'label'),
                            font_size=8)

    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=8)

    info_text = f'Total Nodes: {total_nodes}\n' \
                f'Leaf Nodes: {leaf_nodes}\n' \
                f'Internal Nodes: {total_nodes - leaf_nodes}\n' \
                f'Max Depth: {max_depth}'

    plt.text(0.02, 0.98, info_text,
             transform=plt.gca().transAxes,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.title(f'Tree Structure at Step {step}')
    plt.axis('off')

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', label='Internal Node'),
        Patch(facecolor='lightgreen', label='Leaf Node')
    ]
    plt.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    return plt.gcf()


if __name__ == "__main__":
    framework_info = get_framework_info()
    print("🔍 Framework Capabilities:")
    for key, value in framework_info.items():
        print(f"   {key}: {value}")

    if BOOTSTRAP_REFINE_AVAILABLE:
        print("\n✅ Bootstrap-Refine framework is fully available!")
        print("   You can now use enhanced training functions.")
    else:
        print("\n⚠️  Bootstrap-Refine framework not available.")
        print("   Only original functions will work.")
