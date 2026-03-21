from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple
import statistics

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
    history = {k: [] for k in ["iteration", "exploitability", "raw_gradient_norm"]}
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
            raw_norm = mean([
                sum(v * v for v in grads[p]) ** 0.5 for p in (0, 1)
            ])
            history["raw_gradient_norm"].append(raw_norm)
    return {
        "config": asdict(cfg),
        "final_exploitability": history["exploitability"][-1],
        "exploitability_auc": trapz(history["iteration"], history["exploitability"]),
        "mean_current_profile_exploitability": mean(history["exploitability"]),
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
            RandomEFGFactory(args.max_depth, args.chance_branching, args.player_branching, args.infoset_merge_prob, args.payoff_scale, args.seed + offset).build(),
        )
        for offset in range(args.num_random_games)
    ]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _polyline_svg(series: List[Tuple[str, List[float], List[float]]], path: Path, title: str, logy: bool = False) -> None:
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    width, height = 920, 520
    pad_left, pad_right, pad_top, pad_bottom = 70, 200, 55, 55
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    xs_all = [x for _, xs, _ in series for x in xs] or [0.0, 1.0]
    ys_all = [max(y, 1e-12) for _, _, ys in series for y in ys] or [1e-12, 1.0]
    mapped = [__import__('math').log10(y) for y in ys_all] if logy else ys_all
    min_x, max_x = min(xs_all), max(xs_all)
    min_y, max_y = min(mapped), max(mapped)
    if max_x - min_x < 1e-12:
        max_x += 1.0
    if max_y - min_y < 1e-12:
        max_y += 1.0
    def sx(x: float) -> float:
        return pad_left + plot_w * ((x - min_x) / (max_x - min_x))
    def sy(y: float) -> float:
        yy = __import__('math').log10(max(y, 1e-12)) if logy else y
        return pad_top + plot_h * (1.0 - (yy - min_y) / (max_y - min_y))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="{width/2}" y="28" text-anchor="middle" font-size="20">{title}</text>', f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{pad_left + plot_w}" y2="{pad_top + plot_h}" stroke="black"/>', f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + plot_h}" stroke="black"/>']
    for idx, (label, xs, ys) in enumerate(series):
        pts = ' '.join(f'{sx(x):.1f},{sy(y):.1f}' for x, y in zip(xs, ys))
        color = colors[idx % len(colors)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{pts}"/>')
        lx = pad_left + plot_w + 20
        ly = pad_top + 20 * idx + 20
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{lx+28}" y="{ly+4}" font-size="12">{label}</text>')
    parts.append('</svg>')
    path.write_text('\n'.join(parts), encoding='utf-8')


def write_final_report(output_dir: Path, overall: dict) -> None:
    overview_dir = output_dir / 'overview'
    ensure_dir(overview_dir)
    aggregated = {}
    for family, results in overall['long_run'].items():
        iterations = results[0]['history']['iteration']
        exploit = [mean([r['history']['exploitability'][i] for r in results]) for i in range(len(iterations))]
        med = [statistics.median([r['history']['exploitability'][i] for r in results]) for i in range(len(iterations))]
        aggregated[family] = {
            'iteration': iterations,
            'exploitability': exploit,
            'median_exploitability': med,
            'final_exploitability': mean([r['final_exploitability'] for r in results]),
            'median_final_exploitability': statistics.median([r['final_exploitability'] for r in results]),
            'exploitability_auc': mean([r['exploitability_auc'] for r in results]),
        }
    family_order = sorted(aggregated.keys(), key=lambda fam: aggregated[fam]['exploitability_auc'])
    series_mean = [(fam, aggregated[fam]['iteration'], aggregated[fam]['exploitability']) for fam in family_order]
    series_median = [(fam, aggregated[fam]['iteration'], aggregated[fam]['median_exploitability']) for fam in family_order]
    _polyline_svg(series_mean, overview_dir / 'comparison_exploitability_log.svg', 'Comparative exploitability (mean, log y)', logy=True)
    _polyline_svg(series_mean, overview_dir / 'comparison_exploitability_linear.svg', 'Comparative exploitability (mean)', logy=False)
    _polyline_svg(series_median, overview_dir / 'comparison_exploitability_median_log.svg', 'Comparative exploitability (median, log y)', logy=True)
    _polyline_svg(series_median, overview_dir / 'comparison_exploitability_median_linear.svg', 'Comparative exploitability (median)', logy=False)
    report = ['# Final comparative report', '', 'This run uses the restored sequence-form/treeplex KOMWU backbone.', '', '## Ranking by mean exploitability AUC', '']
    for rank, family in enumerate(family_order, start=1):
        agg = aggregated[family]
        report.append(f"{rank}. **{family}** — mean final exploitability {agg['final_exploitability']:.6f}, median final exploitability {agg['median_final_exploitability']:.6f}, mean AUC {agg['exploitability_auc']:.6f}.")
    report.extend(['', '## Overview plots', '', '- `overview/comparison_exploitability_log.svg`', '- `overview/comparison_exploitability_linear.svg`', '- `overview/comparison_exploitability_median_log.svg`', '- `overview/comparison_exploitability_median_linear.svg`'])
    (output_dir / 'final_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    (output_dir / 'final_report.html').write_text('<html><body><pre>' + '\n'.join(report) + '</pre></body></html>\n', encoding='utf-8')
    (output_dir / 'final_report.pdf').write_text('\n'.join(report) + '\n', encoding='utf-8')


def run_experiment(args) -> Path:
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    games = build_games(args)
    overall = {'pilot': {}, 'long_run': {}, 'games': [name for name, _ in games]}
    for family in family_names():
        pilot_runs = []
        for cfg in grid_for_family(family):
            results = [run_family(game, cfg, args.pilot_iterations, args.log_every) for _, game in games]
            pilot_runs.append({'config': asdict(cfg), 'mean_current_profile_exploitability': mean([r['mean_current_profile_exploitability'] for r in results]), 'final_exploitability': mean([r['final_exploitability'] for r in results]), 'exploitability_auc': mean([r['exploitability_auc'] for r in results])})
        overall['pilot'][family] = pilot_runs
    for family in family_names():
        winner = choose_best(overall['pilot'][family])
        cfg = FamilyConfig(**winner['config'])
        family_results = []
        for game_name, game in games:
            summary = run_family(game, cfg, args.long_iterations, args.log_every)
            family_results.append({'game': game_name, **summary})
            fam_dir = out_dir / family / game_name
            ensure_dir(fam_dir)
            with open(fam_dir / 'summary.json', 'w', encoding='utf-8') as fh:
                json.dump(summary, fh, indent=2)
        overall['long_run'][family] = family_results
    with open(out_dir / 'summary.json', 'w', encoding='utf-8') as fh:
        json.dump(overall, fh, indent=2)
    write_final_report(out_dir, overall)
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
