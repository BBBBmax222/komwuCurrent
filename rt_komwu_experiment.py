from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

from game import Game, RandomEFGFactory, build_matching_pennies
from komwu import Komwu, KomwuEO


@dataclass
class FamilyConfig:
    family: str
    eta: float
    lambda0: float = 1.0


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def trapz(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 2:
        return ys[0] if ys else 0.0
    total = 0.0
    for i in range(1, len(xs)):
        total += 0.5 * (ys[i - 1] + ys[i]) * (xs[i] - xs[i - 1])
    return total


def family_names() -> list[str]:
    return ["komwu", "komwu_global_eo"]


def make_agents(game: Game, cfg: FamilyConfig):
    agents = {}
    for p in (0, 1):
        if cfg.family == "komwu":
            agents[p] = Komwu(game.tpxs[p], eta=cfg.eta)
        elif cfg.family == "komwu_global_eo":
            agents[p] = KomwuEO(game.tpxs[p], eta=cfg.eta, L=cfg.lambda0)
        else:
            raise ValueError(cfg.family)
    return agents


def current_profile(agents):
    return {p: agent.next_strategy() for p, agent in agents.items()}


def run_family(game: Game, cfg: FamilyConfig, iterations: int, log_every: int) -> dict:
    agents = make_agents(game, cfg)
    history = {k: [] for k in ["iteration", "exploitability", "raw_gradient_norm", "expected_payoff"]}
    for t in range(1, iterations + 1):
        profile = current_profile(agents)
        grads = {p: game.utility_gradient(p, profile) for p in (0, 1)}
        for p in (0, 1):
            agents[p].observe_gradient(grads[p])
        if t == 1 or t % log_every == 0 or t == iterations:
            profile = current_profile(agents)
            ex = game.exploitability(profile)
            history["iteration"].append(t)
            history["exploitability"].append(ex)
            raw_norm = mean([sum(v * v for v in grads[p]) ** 0.5 for p in (0, 1)])
            history["raw_gradient_norm"].append(raw_norm)
            history["expected_payoff"].append(game.expected_payoff(profile))
    first_ex = history["exploitability"][0]
    final_ex = history["exploitability"][-1]
    return {
        "config": asdict(cfg),
        "final_exploitability": final_ex,
        "initial_exploitability": first_ex,
        "exploitability_auc": trapz(history["iteration"], history["exploitability"]),
        "mean_current_profile_exploitability": mean(history["exploitability"]),
        "improvement": first_ex - final_ex,
        "history": history,
    }


def grid_for_family(family: str) -> list[FamilyConfig]:
    if family == "komwu":
        return [FamilyConfig(family, eta=e) for e in (0.1, 0.3, 0.6)]
    if family == "komwu_global_eo":
        return [FamilyConfig(family, eta=e, lambda0=l) for e, l in product((0.1, 0.3, 0.6), (0.5, 1.0, 2.0))]
    raise ValueError(family)


def choose_best(results: list[dict]) -> dict:
    return min(results, key=lambda item: item["mean_current_profile_exploitability"])


def build_games(args) -> list[Tuple[str, Game]]:
    if args.game == "matching_pennies":
        return [("matching_pennies", build_matching_pennies())]
    return [
        (
            f"random_seed_{args.seed + offset}",
            RandomEFGFactory(
                args.max_depth,
                args.chance_branching,
                args.player_branching,
                args.infoset_merge_prob,
                args.payoff_scale,
                args.seed + offset,
            ).build(),
        )
        for offset in range(args.num_random_games)
    ]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_dir(path: Path) -> None:
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _series_bounds(series: List[Tuple[str, List[float], List[float]]], logy: bool) -> tuple[float, float, float, float]:
    xs_all = [x for _, xs, _ in series for x in xs] or [0.0, 1.0]
    ys_all = [max(y, 1e-12) if logy else y for _, _, ys in series for y in ys] or [1e-12 if logy else 0.0, 1.0]
    mapped = [math.log10(y) for y in ys_all] if logy else ys_all
    min_x, max_x = min(xs_all), max(xs_all)
    min_y, max_y = min(mapped), max(mapped)
    if max_x - min_x < 1e-12:
        max_x += 1.0
    if max_y - min_y < 1e-12:
        max_y += 1.0
    return min_x, max_x, min_y, max_y


def _polyline_svg(series: List[Tuple[str, List[float], List[float]]], path: Path, title: str, y_label: str, logy: bool = False) -> None:
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    width, height = 980, 560
    pad_left, pad_right, pad_top, pad_bottom = 80, 240, 60, 70
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    min_x, max_x, min_y, max_y = _series_bounds(series, logy)

    def sx(x: float) -> float:
        return pad_left + plot_w * ((x - min_x) / (max_x - min_x))

    def sy(y: float) -> float:
        yy = math.log10(max(y, 1e-12)) if logy else y
        return pad_top + plot_h * (1.0 - (yy - min_y) / (max_y - min_y))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="22" font-weight="bold">{title}</text>',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{pad_left + plot_w}" y2="{pad_top + plot_h}" stroke="black"/>',
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + plot_h}" stroke="black"/>',
        f'<text x="{pad_left + plot_w / 2}" y="{height - 20}" text-anchor="middle" font-size="14">Iteration</text>',
        f'<text x="25" y="{pad_top + plot_h / 2}" text-anchor="middle" font-size="14" transform="rotate(-90 25 {pad_top + plot_h / 2})">{y_label}</text>',
    ]

    for tick in range(6):
        frac = tick / 5 if 5 else 0.0
        x_val = min_x + frac * (max_x - min_x)
        x_pos = sx(x_val)
        parts.append(f'<line x1="{x_pos:.1f}" y1="{pad_top + plot_h}" x2="{x_pos:.1f}" y2="{pad_top + plot_h + 6}" stroke="black"/>')
        parts.append(f'<text x="{x_pos:.1f}" y="{pad_top + plot_h + 22}" text-anchor="middle" font-size="12">{x_val:.0f}</text>')

    for tick in range(6):
        frac = tick / 5 if 5 else 0.0
        y_val = min_y + frac * (max_y - min_y)
        y_pos = pad_top + plot_h * (1.0 - frac)
        label = f'{10 ** y_val:.3g}' if logy else f'{y_val:.3g}'
        parts.append(f'<line x1="{pad_left - 6}" y1="{y_pos:.1f}" x2="{pad_left}" y2="{y_pos:.1f}" stroke="black"/>')
        parts.append(f'<text x="{pad_left - 10}" y="{y_pos + 4:.1f}" text-anchor="end" font-size="12">{label}</text>')
        parts.append(f'<line x1="{pad_left}" y1="{y_pos:.1f}" x2="{pad_left + plot_w}" y2="{y_pos:.1f}" stroke="#e5e5e5"/>')

    for idx, (label, xs, ys) in enumerate(series):
        pts = ' '.join(f'{sx(x):.1f},{sy(y):.1f}' for x, y in zip(xs, ys))
        color = colors[idx % len(colors)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{pts}"/>')
        for x, y in zip(xs, ys):
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.8" fill="{color}"/>')
        lx = pad_left + plot_w + 18
        ly = pad_top + 24 * idx + 24
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{lx + 30}" y="{ly + 4}" font-size="12">{label}</text>')

    parts.append('</svg>')
    path.write_text('\n'.join(parts), encoding='utf-8')


def _bar_svg(labels: List[str], values: List[float], path: Path, title: str, y_label: str) -> None:
    width, height = 980, 560
    pad_left, pad_right, pad_top, pad_bottom = 80, 40, 60, 110
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    max_val = max(values) if values else 1.0
    if max_val <= 0:
        max_val = 1.0
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    n = max(1, len(labels))
    bar_w = plot_w / n * 0.6
    gap = plot_w / n * 0.4
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="22" font-weight="bold">{title}</text>',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{pad_left + plot_w}" y2="{pad_top + plot_h}" stroke="black"/>',
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + plot_h}" stroke="black"/>',
        f'<text x="25" y="{pad_top + plot_h / 2}" text-anchor="middle" font-size="14" transform="rotate(-90 25 {pad_top + plot_h / 2})">{y_label}</text>',
    ]
    for tick in range(6):
        frac = tick / 5 if 5 else 0.0
        y_val = frac * max_val
        y_pos = pad_top + plot_h * (1.0 - frac)
        parts.append(f'<line x1="{pad_left - 6}" y1="{y_pos:.1f}" x2="{pad_left}" y2="{y_pos:.1f}" stroke="black"/>')
        parts.append(f'<text x="{pad_left - 10}" y="{y_pos + 4:.1f}" text-anchor="end" font-size="12">{y_val:.3g}</text>')
        parts.append(f'<line x1="{pad_left}" y1="{y_pos:.1f}" x2="{pad_left + plot_w}" y2="{y_pos:.1f}" stroke="#e5e5e5"/>')
    for idx, (label, value) in enumerate(zip(labels, values)):
        x = pad_left + idx * (bar_w + gap) + gap / 2
        h = 0.0 if max_val <= 0 else (value / max_val) * plot_h
        y = pad_top + plot_h - h
        color = colors[idx % len(colors)]
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="12">{value:.4f}</text>')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{pad_top + plot_h + 20}" text-anchor="middle" font-size="12" transform="rotate(20 {x + bar_w / 2:.1f} {pad_top + plot_h + 20})">{label}</text>')
    parts.append('</svg>')
    path.write_text('\n'.join(parts), encoding='utf-8')


def _markdown_table(headers: List[str], rows: List[List[str]]) -> List[str]:
    table = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    table.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return table


def _html_escape(value: object) -> str:
    return (
        str(value)
        .replace('&', '&amp;')
        .replace('<', '&lt;')
        .replace('>', '&gt;')
        .replace('"', '&quot;')
    )


def _html_table(headers: List[str], rows: List[List[str]]) -> str:
    head = ''.join(f'<th>{_html_escape(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>' for row in rows)
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _config_label(config: dict) -> str:
    if config['family'] == 'komwu':
        return f"eta={config['eta']}"
    return f"eta={config['eta']}, lambda0={config['lambda0']}"


def _aggregate_long_run(overall: dict) -> dict:
    aggregated = {}
    for family, results in overall['long_run'].items():
        iterations = results[0]['history']['iteration']
        exploit = [mean([r['history']['exploitability'][i] for r in results]) for i in range(len(iterations))]
        med_exploit = [statistics.median([r['history']['exploitability'][i] for r in results]) for i in range(len(iterations))]
        grad = [mean([r['history']['raw_gradient_norm'][i] for r in results]) for i in range(len(iterations))]
        payoff = [mean([r['history']['expected_payoff'][i] for r in results]) for i in range(len(iterations))]
        initial_vals = [r['initial_exploitability'] for r in results]
        final_vals = [r['final_exploitability'] for r in results]
        auc_vals = [r['exploitability_auc'] for r in results]
        improvement_vals = [r['improvement'] for r in results]
        aggregated[family] = {
            'iteration': iterations,
            'exploitability': exploit,
            'median_exploitability': med_exploit,
            'raw_gradient_norm': grad,
            'expected_payoff': payoff,
            'initial_exploitability': mean(initial_vals),
            'final_exploitability': mean(final_vals),
            'median_final_exploitability': statistics.median(final_vals),
            'exploitability_auc': mean(auc_vals),
            'improvement': mean(improvement_vals),
            'selected_config': overall['selected_configs'][family],
        }
    return aggregated


def _write_game_plots(output_dir: Path, overall: dict) -> None:
    for family, results in overall['long_run'].items():
        for result in results:
            game_dir = output_dir / family / result['game']
            history = result['history']
            iterations = history['iteration']
            _polyline_svg(
                [(family, iterations, history['exploitability'])],
                game_dir / f'{family}_exploitability_linear.svg',
                f'{family} exploitability on {result["game"]}',
                'Exploitability',
                logy=False,
            )
            _polyline_svg(
                [(family, iterations, history['exploitability'])],
                game_dir / f'{family}_exploitability_log.svg',
                f'{family} exploitability on {result["game"]} (log scale)',
                'Exploitability',
                logy=True,
            )
            _polyline_svg(
                [(family, iterations, history['raw_gradient_norm'])],
                game_dir / f'{family}_raw_gradient_norm.svg',
                f'{family} raw gradient norm on {result["game"]}',
                'Gradient norm',
                logy=False,
            )
            _polyline_svg(
                [(family, iterations, history['expected_payoff'])],
                game_dir / f'{family}_expected_payoff.svg',
                f'{family} expected payoff on {result["game"]}',
                'Expected payoff for player 0',
                logy=False,
            )


def write_final_report(output_dir: Path, overall: dict) -> None:
    overview_dir = output_dir / 'overview'
    ensure_dir(overview_dir)
    aggregated = _aggregate_long_run(overall)
    family_order = sorted(aggregated.keys(), key=lambda fam: aggregated[fam]['exploitability_auc'])

    series_mean = [(fam, aggregated[fam]['iteration'], aggregated[fam]['exploitability']) for fam in family_order]
    series_median = [(fam, aggregated[fam]['iteration'], aggregated[fam]['median_exploitability']) for fam in family_order]
    series_grad = [(fam, aggregated[fam]['iteration'], aggregated[fam]['raw_gradient_norm']) for fam in family_order]
    series_payoff = [(fam, aggregated[fam]['iteration'], aggregated[fam]['expected_payoff']) for fam in family_order]

    _polyline_svg(series_mean, overview_dir / 'comparison_exploitability_log.svg', 'Comparative exploitability (mean, log y)', 'Exploitability', logy=True)
    _polyline_svg(series_mean, overview_dir / 'comparison_exploitability_linear.svg', 'Comparative exploitability (mean)', 'Exploitability', logy=False)
    _polyline_svg(series_median, overview_dir / 'comparison_exploitability_median_log.svg', 'Comparative exploitability (median, log y)', 'Exploitability', logy=True)
    _polyline_svg(series_median, overview_dir / 'comparison_exploitability_median_linear.svg', 'Comparative exploitability (median)', 'Exploitability', logy=False)
    _polyline_svg(series_grad, overview_dir / 'comparison_raw_gradient_norm.svg', 'Comparative raw gradient norm (mean)', 'Gradient norm', logy=False)
    _polyline_svg(series_payoff, overview_dir / 'comparison_expected_payoff.svg', 'Comparative expected payoff (mean)', 'Expected payoff for player 0', logy=False)
    _bar_svg(
        family_order,
        [aggregated[fam]['final_exploitability'] for fam in family_order],
        overview_dir / 'comparison_final_exploitability_bar.svg',
        'Final exploitability by family',
        'Final exploitability',
    )

    pilot_labels = []
    pilot_values = []
    for family in family_names():
        winner = choose_best(overall['pilot'][family])
        pilot_labels.append(f"{family} ({_config_label(winner['config'])})")
        pilot_values.append(winner['mean_current_profile_exploitability'])
    _bar_svg(pilot_labels, pilot_values, output_dir / 'pilot_winners.svg', 'Pilot winners by family', 'Mean current-profile exploitability')

    overall['aggregated'] = aggregated

    best_family = family_order[0]
    best = aggregated[best_family]
    runner_up = aggregated[family_order[1]] if len(family_order) > 1 else None

    ranking_rows = []
    for rank, family in enumerate(family_order, start=1):
        agg = aggregated[family]
        ranking_rows.append([
            str(rank),
            family,
            _config_label(agg['selected_config']),
            f"{agg['initial_exploitability']:.6f}",
            f"{agg['final_exploitability']:.6f}",
            f"{agg['improvement']:.6f}",
            f"{agg['exploitability_auc']:.6f}",
        ])

    pilot_sections_md: List[str] = []
    pilot_sections_html: List[str] = []
    for family in family_names():
        winner = choose_best(overall['pilot'][family])
        rows = []
        for result in sorted(overall['pilot'][family], key=lambda item: item['mean_current_profile_exploitability']):
            rows.append([
                _config_label(result['config']),
                f"{result['mean_current_profile_exploitability']:.6f}",
                f"{result['final_exploitability']:.6f}",
                f"{result['exploitability_auc']:.6f}",
            ])
        pilot_sections_md.extend([
            f"### {family}",
            f"Chosen config: `{_config_label(winner['config'])}`.",
            '',
            *_markdown_table(
                ['Config', 'Mean current-profile exploitability', 'Mean final exploitability', 'Mean exploitability AUC'],
                rows,
            ),
            '',
        ])
        pilot_sections_html.extend([
            f'<h3>{_html_escape(family)}</h3>',
            f'<p>Chosen config: <code>{_html_escape(_config_label(winner["config"]))}</code>.</p>',
            _html_table(
                ['Config', 'Mean current-profile exploitability', 'Mean final exploitability', 'Mean exploitability AUC'],
                rows,
            ),
        ])

    per_game_md: List[str] = []
    per_game_html: List[str] = []
    for game_name in overall['games']:
        rows = []
        for family in family_order:
            result = next(item for item in overall['long_run'][family] if item['game'] == game_name)
            rows.append([
                family,
                _config_label(result['config']),
                f"{result['initial_exploitability']:.6f}",
                f"{result['final_exploitability']:.6f}",
                f"{result['improvement']:.6f}",
                f"{result['exploitability_auc']:.6f}",
            ])
        per_game_md.extend([
            f"### {game_name}",
            '',
            *_markdown_table(
                ['Family', 'Config', 'Initial exploitability', 'Final exploitability', 'Improvement', 'AUC'],
                rows,
            ),
            '',
        ])
        per_game_html.extend([
            f'<h3>{_html_escape(game_name)}</h3>',
            _html_table(
                ['Family', 'Config', 'Initial exploitability', 'Final exploitability', 'Improvement', 'AUC'],
                rows,
            ),
        ])
        for family in family_order:
            per_game_md.extend([
                f"#### {family} plots on {game_name}",
                f"![{family} exploitability linear]({family}/{game_name}/{family}_exploitability_linear.svg)",
                f"![{family} exploitability log]({family}/{game_name}/{family}_exploitability_log.svg)",
                f"![{family} raw gradient norm]({family}/{game_name}/{family}_raw_gradient_norm.svg)",
                f"![{family} expected payoff]({family}/{game_name}/{family}_expected_payoff.svg)",
                '',
            ])
            per_game_html.extend([
                f'<h4>{_html_escape(family)} plots on {_html_escape(game_name)}</h4>',
                f'<img src="{family}/{game_name}/{family}_exploitability_linear.svg" alt="{_html_escape(family)} exploitability linear" />',
                f'<img src="{family}/{game_name}/{family}_exploitability_log.svg" alt="{_html_escape(family)} exploitability log" />',
                f'<img src="{family}/{game_name}/{family}_raw_gradient_norm.svg" alt="{_html_escape(family)} raw gradient norm" />',
                f'<img src="{family}/{game_name}/{family}_expected_payoff.svg" alt="{_html_escape(family)} expected payoff" />',
            ])

    report_md = [
        '# Final comparative report',
        '',
        'This run uses the restored sequence-form/treeplex KOMWU backbone and summarizes both the pilot search and the selected long-run evaluations.',
        '',
        '## Executive summary',
        '',
        f'- Best family by mean exploitability AUC: **{best_family}** with selected config `{_config_label(best["selected_config"])}`.',
        f'- Mean exploitability improved from **{best["initial_exploitability"]:.6f}** to **{best["final_exploitability"]:.6f}** for the best family.',
        (
            f'- Runner-up: **{family_order[1]}** with mean exploitability AUC **{aggregated[family_order[1]]["exploitability_auc"]:.6f}**.'
            if runner_up is not None
            else '- Only one family was evaluated in this run.'
        ),
        f'- Evaluated games: {", ".join(overall["games"])}.',
        '',
        '## Run configuration',
        '',
    ]
    report_md.extend([f'- `{key}`: `{value}`' for key, value in overall['args'].items()])
    report_md.extend([
        '',
        '## Long-run ranking',
        '',
        *_markdown_table(
            ['Rank', 'Family', 'Selected config', 'Initial exploitability', 'Final exploitability', 'Improvement', 'Mean AUC'],
            ranking_rows,
        ),
        '',
        '## Overview plots',
        '',
        '![Mean exploitability log](overview/comparison_exploitability_log.svg)',
        '![Mean exploitability linear](overview/comparison_exploitability_linear.svg)',
        '![Median exploitability log](overview/comparison_exploitability_median_log.svg)',
        '![Median exploitability linear](overview/comparison_exploitability_median_linear.svg)',
        '![Mean raw gradient norm](overview/comparison_raw_gradient_norm.svg)',
        '![Mean expected payoff](overview/comparison_expected_payoff.svg)',
        '![Final exploitability bar chart](overview/comparison_final_exploitability_bar.svg)',
        '![Pilot winners](pilot_winners.svg)',
        '',
        '## Pilot sweep summary',
        '',
    ])
    report_md.extend(pilot_sections_md)
    report_md.extend(['## Per-game long-run summaries', ''])
    report_md.extend(per_game_md)

    report_html = [
        '<html><head><meta charset="utf-8"/>',
        '<style>',
        'body{font-family:Arial,sans-serif;max-width:1100px;margin:0 auto;padding:24px;line-height:1.5;}',
        'table{border-collapse:collapse;margin:16px 0;width:100%;}',
        'th,td{border:1px solid #ccc;padding:8px;text-align:left;}',
        'th{background:#f4f4f4;}',
        'img{max-width:100%;border:1px solid #ddd;margin:12px 0;}',
        'code{background:#f6f8fa;padding:2px 4px;border-radius:4px;}',
        '</style></head><body>',
        '<h1>Final comparative report</h1>',
        '<p>This run uses the restored sequence-form/treeplex KOMWU backbone and summarizes both the pilot search and the selected long-run evaluations.</p>',
        '<h2>Executive summary</h2>',
        '<ul>',
        f'<li>Best family by mean exploitability AUC: <strong>{_html_escape(best_family)}</strong> with selected config <code>{_html_escape(_config_label(best["selected_config"]))}</code>.</li>',
        f'<li>Mean exploitability improved from <strong>{best["initial_exploitability"]:.6f}</strong> to <strong>{best["final_exploitability"]:.6f}</strong> for the best family.</li>',
        (
            f'<li>Runner-up: <strong>{_html_escape(family_order[1])}</strong> with mean exploitability AUC <strong>{aggregated[family_order[1]]["exploitability_auc"]:.6f}</strong>.</li>'
            if runner_up is not None
            else '<li>Only one family was evaluated in this run.</li>'
        ),
        f'<li>Evaluated games: {_html_escape(", ".join(overall["games"]))}.</li>',
        '</ul>',
        '<h2>Run configuration</h2><ul>',
    ]
    report_html.extend(f'<li><code>{_html_escape(key)}</code>: <code>{_html_escape(value)}</code></li>' for key, value in overall['args'].items())
    report_html.extend([
        '</ul>',
        '<h2>Long-run ranking</h2>',
        _html_table(
            ['Rank', 'Family', 'Selected config', 'Initial exploitability', 'Final exploitability', 'Improvement', 'Mean AUC'],
            ranking_rows,
        ),
        '<h2>Overview plots</h2>',
        '<img src="overview/comparison_exploitability_log.svg" alt="Mean exploitability log"/>',
        '<img src="overview/comparison_exploitability_linear.svg" alt="Mean exploitability linear"/>',
        '<img src="overview/comparison_exploitability_median_log.svg" alt="Median exploitability log"/>',
        '<img src="overview/comparison_exploitability_median_linear.svg" alt="Median exploitability linear"/>',
        '<img src="overview/comparison_raw_gradient_norm.svg" alt="Mean raw gradient norm"/>',
        '<img src="overview/comparison_expected_payoff.svg" alt="Mean expected payoff"/>',
        '<img src="overview/comparison_final_exploitability_bar.svg" alt="Final exploitability bar chart"/>',
        '<img src="pilot_winners.svg" alt="Pilot winners"/>',
        '<h2>Pilot sweep summary</h2>',
    ])
    report_html.extend(pilot_sections_html)
    report_html.extend(['<h2>Per-game long-run summaries</h2>'])
    report_html.extend(per_game_html)
    report_html.extend(['</body></html>'])

    report_pdf_text = report_md + [
        '',
        '## Artifact index',
        '',
        '- overview/comparison_exploitability_log.svg',
        '- overview/comparison_exploitability_linear.svg',
        '- overview/comparison_exploitability_median_log.svg',
        '- overview/comparison_exploitability_median_linear.svg',
        '- overview/comparison_raw_gradient_norm.svg',
        '- overview/comparison_expected_payoff.svg',
        '- overview/comparison_final_exploitability_bar.svg',
        '- pilot_winners.svg',
    ]

    (output_dir / 'final_report.md').write_text('\n'.join(report_md) + '\n', encoding='utf-8')
    (output_dir / 'final_report.html').write_text(''.join(report_html) + '\n', encoding='utf-8')
    (output_dir / 'final_report.pdf').write_text('\n'.join(report_pdf_text) + '\n', encoding='utf-8')


def run_experiment(args) -> Path:
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    clear_dir(out_dir)
    ensure_dir(out_dir)
    games = build_games(args)
    overall = {
        'args': vars(args),
        'pilot': {},
        'selected_configs': {},
        'long_run': {},
        'games': [name for name, _ in games],
    }
    for family in family_names():
        pilot_runs = []
        for cfg in grid_for_family(family):
            results = [run_family(game, cfg, args.pilot_iterations, args.log_every) for _, game in games]
            pilot_runs.append({
                'config': asdict(cfg),
                'mean_current_profile_exploitability': mean([r['mean_current_profile_exploitability'] for r in results]),
                'final_exploitability': mean([r['final_exploitability'] for r in results]),
                'exploitability_auc': mean([r['exploitability_auc'] for r in results]),
            })
        overall['pilot'][family] = pilot_runs
    for family in family_names():
        winner = choose_best(overall['pilot'][family])
        cfg = FamilyConfig(**winner['config'])
        overall['selected_configs'][family] = asdict(cfg)
        family_results = []
        for game_name, game in games:
            summary = run_family(game, cfg, args.long_iterations, args.log_every)
            family_results.append({'game': game_name, **summary})
            fam_dir = out_dir / family / game_name
            ensure_dir(fam_dir)
            with open(fam_dir / 'summary.json', 'w', encoding='utf-8') as fh:
                json.dump(summary, fh, indent=2)
        overall['long_run'][family] = family_results
    _write_game_plots(out_dir, overall)
    write_final_report(out_dir, overall)
    with open(out_dir / 'summary.json', 'w', encoding='utf-8') as fh:
        json.dump(overall, fh, indent=2)
    return out_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Sequence-form/treeplex KOMWU experiments for 2p0s EFGs.')
    ap.add_argument('--game', choices=['matching_pennies', 'random'], default='random')
    ap.add_argument('--num-random-games', type=int, default=2)
    ap.add_argument('--max-depth', type=int, default=4)
    ap.add_argument('--chance-branching', type=int, default=2)
    ap.add_argument('--player-branching', type=int, default=2)
    ap.add_argument('--infoset-merge-prob', type=float, default=0.35)
    ap.add_argument('--payoff-scale', type=float, default=1.0)
    ap.add_argument('--pilot-iterations', type=int, default=12)
    ap.add_argument('--long-iterations', type=int, default=40)
    ap.add_argument('--log-every', type=int, default=4)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--output-dir', type=str, default='outputs/rt_komwu_audit')
    return ap.parse_args()


if __name__ == '__main__':
    path = run_experiment(parse_args())
    print(f'Saved outputs to {path}')
