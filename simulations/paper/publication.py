"""Collect manuscript-ready figures, separate from measurements and checkpoints."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
from closedloop2d.e2e.settings import save_json


NAMES={
    'baseline_convergence':'baseline_training_convergence',
    'raw_losses':'raw_mapping_training_losses',
    'semantic_seed_losses':'semantic_mapping_training_losses',
    'selected_losses':'selected_model_training_losses',
    'adaptation_1_losses':'first_adaptation_training_losses',
    'adaptation_2_losses':'second_adaptation_training_losses',
    'evaluate_rayleigh':'mapping_accuracy_comparison',
    'snr_rayleigh':'channel_robustness_comparison',
    'channel_control':'fading_channel_comparison',
    'risk_calibration':'task_risk_calibration',
    'continuous_mapping':'long_term_mapping_performance',
    'long_sequence_six_rows':'long_term_spectrum_map_comparison',
    'role_value_fields':'exploration_tracking_value_fields',
    'bo_optimization_summary':'bayesian_parameter_optimization',
    'accuracy_communication_tradeoff':'communication_accuracy_tradeoff',
    'ablation_summary':'component_ablation_comparison',
    'planner_performance':'path_planning_performance',
    'single_step_path_value':'single_step_path_value',
}

CAPTIONS={
    'long_term_spectrum_map_comparison': 'Long-term current-map reconstruction on the first predeclared test sequence and seed. Columns are separated by three decision frames (15 s); active sources follow 1–2–1–2. Rows show ground truth, the complete method, the semantic mapper with random flight, ConvNet with random-flight samples, ConvNet with instantaneous spatial samples, and Kriging with random-flight samples. All panels share a ground-truth-derived RSS scale.',
    'exploration_tracking_value_fields': 'Explorer and tracker value fields at one decision instant, with all outgoing UAV paths assigned to each role. Tracker fields are the maximum over source-specific fields. Separate labeled color ranges preserve the actual learned weights while revealing spatial variation; colors are not directly comparable across panels. Source crosses are estimated positions.',
    'single_step_path_value': 'Same-state one-step path counterfactuals with full semantic upload and paired channel draws. Panels report current-map MSE reduction, normalized task value relative to random paths, and CPU decision latency. Only the direction component of the joint PPO is used in this diagnostic.',
    'component_ablation_comparison': 'Component removals with the final model and remaining policy settings frozen. Incomplete flights retain their failure penalties in the recorded objective and are marked separately in the cost panel. This is an inference-time component sensitivity test, not a separately retrained architecture ablation.',
}


def export_figures(root):
    root=Path(root);target=root/'manuscript_figures';target.mkdir(exist_ok=True)
    records=[]
    for source in sorted(root.glob('0[1-4]_*/**/*.png')):
        if '/episodes/' in source.as_posix() or '/search/' in source.as_posix():continue
        if source.stem not in NAMES:continue
        category=source.relative_to(root).parts[0];dest=target/category/NAMES[source.stem]
        dest.parent.mkdir(parents=True,exist_ok=True)
        for suffix in ('.png','.pdf','.caption.json'):
            candidate=source.with_suffix(suffix)
            if candidate.exists():shutil.copy2(candidate,dest.with_suffix(suffix))
        caption=source.with_suffix('.caption.json')
        detail=json.loads(caption.read_text(encoding='utf-8')) if caption.exists() else {}
        notes=detail.get('descriptions',[])
        if dest.stem in CAPTIONS:notes=[CAPTIONS[dest.stem],*notes]
        records.append(dict(name=dest.stem,png=str(dest.with_suffix('.png').relative_to(target)),
            source=str(source.relative_to(root)),caption_notes=notes))
    save_json(target/'figure_manifest.json',dict(figures=records,
        policy='Measured curves and uncertainty intervals. No forced monotonicity, invented methods, or removed unfavorable results.'))
    import html
    parts=['<!doctype html><meta charset="utf-8"><title>Manuscript figures</title>',
        '<style>body{font:16px sans-serif;max-width:1400px;margin:auto}img{max-width:100%}section{margin:3em 0}</style>',
        '<h1>论文图片</h1><p>图注写入论文正文；图内保留方法图例。PDF 用于论文排版，PNG 用于预览。</p>']
    for r in records:
        stem=Path(r['png']).with_suffix('').as_posix()
        parts.append(f'<section><h2>{html.escape(r["name"])}</h2><a href="{stem}.pdf">PDF</a> | <a href="{stem}.png">PNG</a><br><img loading="lazy" src="{stem}.png"></section>')
    (target/'index.html').write_text('\n'.join(parts),encoding='utf-8')
    text='# Manuscript figure index\n\nCaptions live in the manuscript text; each panel keeps its axes, units and method legend. File names carry no experiment-version tag.\n'
    text+='\nAll panels use the configured font; axis labels 10 pt, ticks and legends 9 pt. The final layout scales them uniformly.\n'
    text+='\nOnly figures that were actually produced are listed. A stage that did not run leaves no placeholder, and ablation or duplicate methods are never mixed in to add curves.\n'
    text+='\n|图片文件|内容与图注提示|\n|---|---|\n'
    for r in records:text+=f"|{r['png']}|{'；'.join(r['caption_notes']) or r['name']}|\n"
    (target/'图片与图注.md').write_text(text,encoding='utf-8')
    return target
