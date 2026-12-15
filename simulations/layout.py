"""Stable result categories shared by individual commands and the full suite."""
from pathlib import Path

CATEGORIES={
    'convergence':'01_accuracy', 'evaluate':'01_accuracy',
    'snr':'02_semantic_communication', 'tradeoff':'02_semantic_communication',
    'search':'03_planning_closed_loop', 'closed_loop':'03_planning_closed_loop',
    'long_sequence':'03_planning_closed_loop',
    'ablation':'04_ablation', 'ablation_models':'04_ablation',
    'scalability':'05_scalability', 'robustness':'06_robustness',
}


def category_root(root,action):
    return Path(root)/CATEGORIES[action]


def result_root(root,action):
    """Read old flat outputs too, without moving/deleting prior experiments."""
    nested=category_root(root,action)
    return nested if nested.exists() or not (Path(root)/action).exists() else Path(root)
