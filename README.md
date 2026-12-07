# SPCoTree

Code for SPCoTree, an online decision tree that combines structure learning (tree restructuring) with gradient-based parameter refinement.

## Files

| File | Content |
| --- | --- |
| `bootstrap_refine.py` | SPCoTree implementation (structure learning and parameter refinement) |
| `demo_util.py` | Training and evaluation routines for SPCoTree |
| `GradTree.py` | GradTree implementation used by SPCoTree and as a baseline |
| `dfdt.py` | Decision tree baseline with fixed thresholds |
| `benchmark_datasets.py` | Generators and loaders for the benchmark datasets, including the synthetic streams |
| `Simpilfied_Experiment_DraftCode_New.py` | Main experiment script |
| `Ablation.py` | Ablation experiment script |
| `For_Longtail.py` | Experiments on the longtail datasets |
| `util.py`, `c_util.py` | Helper functions |

## Requirements

Python 3, PyTorch, NumPy, scikit-learn, and River.

## Usage

Run an experiment script directly, for example:

```
python Simpilfied_Experiment_DraftCode_New.py
```
