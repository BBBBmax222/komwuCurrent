from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

from game import Game, RandomEFGFactory, build_matching_pennies
from komwu import BehavioralKOMWU, PredictiveRMPlus, RTConfig


@dataclass
class FamilyConfig:
    family: str
    eta: float
    lambda0: float = 0.0
    tau: float = 0.0
    tau_schedule: str = "constant"
    rt_refresh: int = 0
    ref_mix: float = 1.0
    depth_alpha: float = 1.0
    reach_beta: float = 1.0
    gate_threshold: float = 0.0
    reset_on_refresh: bool = False
    cyclic_block: int = 1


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
    return [
        "komwu",
        "komwu_global_eo",
        "rt_komwu",
        "rt_komwu_global_eo",
        "rt_komwu_depth_scaled_local_eo",
        "rt_komwu_reach_scaled_local_eo",
        "rt_komwu_predictive_gated_local_eo",
        "rt_komwu_anchor_reset_local_eo",
        "rt_komwu_depth_cyclic_local_eo",
        "predictive_rm_plus",
    ]


def make_agents(game: Game, cfg: FamilyConfig):
    if cfg.family == "predictive_rm_plus":
        return {0: PredictiveRMPlus(game, 0, optimism_strength=cfg.lambda0), 1: PredictiveRMPlus(game, 1, optimism_strength=cfg.lambda0)}
    mode_map = {
        "komwu": "none",
        "komwu_global_eo": "global",
        "rt_komwu": "none",
        "rt_komwu_global_eo": "global",
        "rt_komwu_depth_scaled_local_eo": "depth_scaled",
        "rt_komwu_reach_scaled_local_eo": "reach_scaled",
        "rt_komwu_predictive_gated_local_eo": "predictive_gated",
        "rt_komwu_anchor_reset_local_eo": "anchor_reset",
        "rt_komwu_depth_cyclic_local_eo": "depth_cyclic",
    }
    rt_enabled = cfg.family.startswith("rt_")
    rt = RTConfig(tau=cfg.tau if rt_enabled else 0.0, schedule=cfg.tau_schedule, ref_refresh=cfg.rt_refresh, ref_mix=cfg.ref_mix)
    agents = {}
    for p in (0, 1):
        agents[p] = BehavioralKOMWU(game, p, eta=cfg.eta, optimism_mode=mode_map[cfg.family], lambda0=cfg.lambda0, depth_alpha=cfg.depth_alpha, reach_beta=cfg.reach_beta, gate_threshold=cfg.gate_threshold, cyclic_block=cfg.cyclic_block, reset_on_refresh=cfg.reset_on_refresh, rt_config=rt)
    return agents


def current_profile(agents):
    return {p: agent.current_policy() for p, agent in agents.items()}


def run_family(game: Game, cfg: FamilyConfig, iterations: int, log_every: int) -> dict:
    agents = make_agents(game, cfg)
    history = {k: [] for k in ["iteration", "exploitability", "tau", "raw_gradient_norm", "rt_bonus_norm", "optimism_residual_norm", "bonus_to_raw_ratio", "mean_lambda"]}
    per_depth: Dict[int, Dict[str, List[float]]] = {}
    for t in range(1, iterations + 1):
        profile = current_profile(agents)
        grads = {p: game.local_gradients(p, profile) for p in (0, 1)}
        reaches = {p: game.infoset_reach(p, profile) for p in (0, 1)}
        diag = {}
        for p in (0, 1):
            diag[p] = agents[p].observe(grads[p], reaches[p], t, iterations)
            for info in agents[p].infosets:
                depth_stats = per_depth.setdefault(info.depth, {"raw": [], "bonus": []})
                key = info.infoset_id
                depth_stats["raw"].append(sum(v * v for v in grads[p][key]) ** 0.5)
                bonus = getattr(agents[p], 'last_bonus', {}).get(key, [0.0] * len(grads[p][key]))
                depth_stats["bonus"].append(sum(v * v for v in bonus) ** 0.5)
        if t == 1 or t % log_every == 0 or t == iterations:
            profile = current_profile(agents)
            exploitability = game.exploitability(profile)
            raw_norm = 0.5 * (diag[0]["raw_gradient_norm"] + diag[1]["raw_gradient_norm"])
            bonus_norm = 0.5 * (diag[0]["rt_bonus_norm"] + diag[1]["rt_bonus_norm"])
            residual_norm = 0.5 * (diag[0]["optimism_residual_norm"] + diag[1]["optimism_residual_norm"])
            tau_t = 0.5 * (diag[0]["tau_t"] + diag[1]["tau_t"])
            mean_lambda = 0.5 * (diag[0]["mean_lambda"] + diag[1]["mean_lambda"])
            history["iteration"].append(t)
            history["exploitability"].append(exploitability)
            history["tau"].append(tau_t)
            history["raw_gradient_norm"].append(raw_norm)
            history["rt_bonus_norm"].append(bonus_norm)
            history["optimism_residual_norm"].append(residual_norm)
            history["bonus_to_raw_ratio"].append(0.0 if raw_norm <= 1e-12 else bonus_norm / raw_norm)
            history["mean_lambda"].append(mean_lambda)
    idx = min(5, len(history["exploitability"])) - 1
    return {
        "config": asdict(cfg),
        "first_N_exploitability": history["exploitability"][idx] if idx >= 0 else None,
        "final_exploitability": history["exploitability"][-1],
        "exploitability_auc": trapz(history["iteration"], history["exploitability"]),
        "mean_current_profile_exploitability": mean(history["exploitability"]),
        "history": history,
        "per_depth": {str(depth): {"mean_raw_gradient_norm": mean(stats["raw"]), "mean_rt_bonus_norm": mean(stats["bonus"])} for depth, stats in sorted(per_depth.items())},
    }


def grid_for_family(family: str) -> list[FamilyConfig]:
    if family == "komwu":
        return [FamilyConfig(family, eta=e) for e in (0.1, 0.3)]
    if family == "komwu_global_eo":
        return [FamilyConfig(family, eta=e, lambda0=l) for e, l in product((0.1, 0.3), (0.3, 0.7))]
    if family == "rt_komwu":
        return [FamilyConfig(family, eta=e, tau=t, tau_schedule=s, rt_refresh=r, ref_mix=m) for e, t, s, r, m in product((0.1, 0.3), (0.2, 0.6), ("constant", "inverse_sqrt"), (0, 20), (0.5, 1.0))]
    if family == "rt_komwu_global_eo":
        return [FamilyConfig(family, eta=e, lambda0=l, tau=t, tau_schedule=s, rt_refresh=r, ref_mix=m) for e, l, t, s, r, m in product((0.1, 0.3), (0.3, 0.7), (0.2, 0.6), ("constant", "inverse_sqrt"), (0, 20), (0.5, 1.0))]
    if family == "rt_komwu_depth_scaled_local_eo":
        return [FamilyConfig(family, eta=e, lambda0=l, tau=t, tau_schedule=s, rt_refresh=r, ref_mix=m, depth_alpha=a) for e, l, t, s, r, m, a in product((0.1, 0.3), (0.3, 0.7), (0.2, 0.6), ("constant", "inverse_sqrt"), (0, 20), (0.5, 1.0), (0.5, 1.0))]
    if family == "rt_komwu_reach_scaled_local_eo":
        return [FamilyConfig(family, eta=e, lambda0=l, tau=t, tau_schedule=s, rt_refresh=r, ref_mix=m, reach_beta=b) for e, l, t, s, r, m, b in product((0.1, 0.3), (0.3, 0.7), (0.2, 0.6), ("constant", "inverse_sqrt"), (0, 20), (0.5, 1.0), (0.5, 1.0))]
    if family == "rt_komwu_predictive_gated_local_eo":
        return [FamilyConfig(family, eta=e, lambda0=l, tau=t, tau_schedule=s, rt_refresh=r, ref_mix=m, gate_threshold=g) for e, l, t, s, r, m, g in product((0.1, 0.3), (0.3, 0.7), (0.2, 0.6), ("constant", "inverse_sqrt"), (0, 20), (0.5, 1.0), (0.0, 0.3))]
    if family == "rt_komwu_anchor_reset_local_eo":
        return [FamilyConfig(family, eta=e, lambda0=l, tau=t, tau_schedule=s, rt_refresh=20, ref_mix=m, depth_alpha=1.0, reset_on_refresh=reset) for e, l, t, s, m, reset in product((0.1, 0.3), (0.3, 0.7), (0.2, 0.6), ("constant", "inverse_sqrt"), (0.5, 1.0), (False, True))]
    if family == "rt_komwu_depth_cyclic_local_eo":
        return [FamilyConfig(family, eta=e, lambda0=l, tau=t, tau_schedule=s, rt_refresh=r, ref_mix=m, cyclic_block=block) for e, l, t, s, r, m, block in product((0.1, 0.3), (0.3, 0.7), (0.2, 0.6), ("constant", "inverse_sqrt"), (0, 20), (0.5, 1.0), (2, 3))]
    if family == "predictive_rm_plus":
        return [FamilyConfig(family, eta=0.0, lambda0=l) for l in (0.0, 0.5, 1.0)]
    raise ValueError(family)


def choose_best(results: list[dict]) -> dict:
    return min(results, key=lambda item: item["mean_current_profile_exploitability"])


def build_games(args) -> list[Tuple[str, Game]]:
    if args.game == "matching_pennies":
        return [("matching_pennies", build_matching_pennies())]
    games = []
    for offset in range(args.num_random_games):
        seed = args.seed + offset
        game = RandomEFGFactory(args.max_depth, args.chance_branching, args.player_branching, args.infoset_merge_prob, args.payoff_scale, seed).build()
        games.append((f"random_seed_{seed}", game))
    return games


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _polyline_svg(xs: List[float], ys: List[float], width=720, height=420, logy=False, title="") -> str:
    pad = 50
    max_x = max(xs) if xs else 1.0
    y_values = [max(y, 1e-12) for y in ys]
    if logy:
        mapped = [__import__('math').log10(v) for v in y_values]
    else:
        mapped = y_values
    min_y = min(mapped) if mapped else 0.0
    max_y = max(mapped) if mapped else 1.0
    if max_y - min_y < 1e-12:
        max_y += 1.0
    points = []
    for x, y in zip(xs, mapped):
        sx = pad + (width - 2 * pad) * (x / max_x)
        sy = height - pad - (height - 2 * pad) * ((y - min_y) / (max_y - min_y))
        points.append(f"{sx:.1f},{sy:.1f}")
    polyline = " ".join(points)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width/2}" y="24" text-anchor="middle" font-size="18">{title}</text>
<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="black"/>
<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="black"/>
<polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{polyline}"/>
</svg>'''


def _bar_svg(labels: List[str], values: List[float], width=960, height=480, title="") -> str:
    pad = 60
    max_v = max(values) if values else 1.0
    if max_v <= 0:
        max_v = 1.0
    bar_w = (width - 2 * pad) / max(1, len(labels))
    bars = []
    for idx, (label, value) in enumerate(zip(labels, values)):
        x = pad + idx * bar_w + 10
        h = (height - 2 * pad) * (value / max_v)
        y = height - pad - h
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w-20:.1f}" height="{h:.1f}" fill="#4c78a8"/>')
        bars.append(f'<text x="{x + (bar_w-20)/2:.1f}" y="{height-pad+18}" text-anchor="middle" font-size="10">{label}</text>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width/2}" y="24" text-anchor="middle" font-size="18">{title}</text>
<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="black"/>
<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="black"/>
{''.join(bars)}
</svg>'''




def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def save_text_pdf(path: Path, title: str, lines: List[str]) -> None:
    width = 612
    height = 792
    margin = 54
    line_height = 14
    max_lines = max(1, (height - 2 * margin) // line_height)
    pages = []
    header = [title, '']
    full_lines = header + lines
    for start in range(0, len(full_lines), max_lines):
        pages.append(full_lines[start:start + max_lines])

    objects = []

    def add_object(payload: str) -> int:
        objects.append(payload)
        return len(objects)

    font_id = add_object('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    page_ids = []
    content_ids = []
    pages_placeholder_index = add_object('')

    for page_lines in pages:
        content_parts = ['BT', '/F1 11 Tf', f'1 0 0 1 {margin} {height - margin} Tm']
        for idx, line in enumerate(page_lines):
            if idx == 0:
                content_parts.append('/F1 14 Tf')
                content_parts.append(f'({_pdf_escape(line)}) Tj')
                content_parts.append('/F1 11 Tf')
            else:
                content_parts.append(f'0 -{line_height} Td')
                content_parts.append(f'({_pdf_escape(line)}) Tj')
        content_parts.append('ET')
        content_stream = "\n".join(content_parts)
        stream_len = len(content_stream.encode("latin-1", errors="replace"))
        content_id = add_object(
            f"<< /Length {stream_len} >>\nstream\n{content_stream}\nendstream"
        )
        content_ids.append(content_id)
        page_id = add_object(f'<< /Type /Page /Parent {pages_placeholder_index} 0 R /MediaBox [0 0 {width} {height}] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>')
        page_ids.append(page_id)

    kids = ' '.join(f'{pid} 0 R' for pid in page_ids)
    objects[pages_placeholder_index - 1] = f'<< /Type /Pages /Count {len(page_ids)} /Kids [{kids}] >>'
    catalog_id = add_object(f'<< /Type /Catalog /Pages {pages_placeholder_index} 0 R >>')

    out = ['%PDF-1.4\n']
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(sum(len(part.encode('latin-1')) for part in out))
        out.append(f'{idx} 0 obj\n{obj}\nendobj\n')
    xref_offset = sum(len(part.encode('latin-1')) for part in out)
    out.append(f'xref\n0 {len(objects)+1}\n')
    out.append('0000000000 65535 f \n')
    for idx in range(1, len(objects)+1):
        out.append(f'{offsets[idx]:010d} 00000 n \n')
    out.append(f'trailer\n<< /Size {len(objects)+1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n')
    path.write_bytes(''.join(out).encode('latin-1', errors='replace'))

def save_plot(path: Path, content: str) -> None:
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(content)


def _multi_polyline_svg(series: List[Tuple[str, List[float], List[float]]], width=920, height=520, logy=False, title="", x_label="Iteration", y_label="Value") -> str:
    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    pad_left = 70
    pad_right = 230
    pad_top = 55
    pad_bottom = 55
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    xs_all = [x for _, xs, _ in series for x in xs]
    ys_all = [max(y, 1e-12) for _, _, ys in series for y in ys]
    if not xs_all:
        xs_all = [0.0, 1.0]
        ys_all = [0.0, 1.0]
    mapped_ys = [__import__("math").log10(y) for y in ys_all] if logy else ys_all
    min_x, max_x = min(xs_all), max(xs_all)
    min_y, max_y = min(mapped_ys), max(mapped_ys)
    if max_x - min_x < 1e-12:
        max_x += 1.0
    if max_y - min_y < 1e-12:
        max_y += 1.0

    def sx(x: float) -> float:
        return pad_left + plot_w * ((x - min_x) / (max_x - min_x))

    def sy(y: float) -> float:
        yy = __import__("math").log10(max(y, 1e-12)) if logy else y
        return pad_top + plot_h * (1.0 - (yy - min_y) / (max_y - min_y))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="20">{title}</text>',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{pad_left + plot_w}" y2="{pad_top + plot_h}" stroke="black"/>',
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + plot_h}" stroke="black"/>',
        f'<text x="{pad_left + plot_w/2}" y="{height - 12}" text-anchor="middle" font-size="14">{x_label}</text>',
        f'<text x="20" y="{pad_top + plot_h/2}" transform="rotate(-90 20,{pad_top + plot_h/2})" text-anchor="middle" font-size="14">{y_label}</text>',
    ]
    for tick in range(6):
        x = pad_left + plot_w * tick / 5
        val = min_x + (max_x - min_x) * tick / 5
        parts.append(f'<line x1="{x:.1f}" y1="{pad_top + plot_h}" x2="{x:.1f}" y2="{pad_top + plot_h + 5}" stroke="black"/>')
        parts.append(f'<text x="{x:.1f}" y="{pad_top + plot_h + 20}" text-anchor="middle" font-size="11">{val:.0f}</text>')
    for tick in range(6):
        y = pad_top + plot_h * tick / 5
        val = max_y - (max_y - min_y) * tick / 5
        label = f"1e{val:.1f}" if logy else f"{val:.3f}"
        parts.append(f'<line x1="{pad_left - 5}" y1="{y:.1f}" x2="{pad_left}" y2="{y:.1f}" stroke="black"/>')
        parts.append(f'<text x="{pad_left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11">{label}</text>')

    legend_y = pad_top + 10
    for idx, (label, xs, ys) in enumerate(series):
        color = colors[idx % len(colors)]
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}"/>')
        ly = legend_y + idx * 18
        lx = pad_left + plot_w + 20
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{lx + 28}" y="{ly + 4}" font-size="12">{label}</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def aggregate_family_history(family_results: List[dict]) -> dict:
    iterations = family_results[0]["history"]["iteration"]
    keys = ["exploitability", "tau", "raw_gradient_norm", "rt_bonus_norm", "optimism_residual_norm", "bonus_to_raw_ratio", "mean_lambda"]
    agg = {"iteration": iterations[:]}
    for key in keys:
        cols = [result["history"][key] for result in family_results]
        agg[key] = [mean([col[idx] for col in cols]) for idx in range(len(iterations))]
        agg[f"median_{key}"] = [statistics.median([col[idx] for col in cols]) for idx in range(len(iterations))]
    agg["final_exploitability"] = mean([result["final_exploitability"] for result in family_results])
    agg["median_final_exploitability"] = statistics.median([result["final_exploitability"] for result in family_results])
    agg["exploitability_auc"] = mean([result["exploitability_auc"] for result in family_results])
    return agg


def compute_win_rates(overall: dict) -> Dict[str, float]:
    families = list(overall["long_run"].keys())
    if not families:
        return {}
    num_games = len(overall["long_run"][families[0]])
    wins = {family: 0.0 for family in families}
    for game_idx in range(num_games):
        finals = {
            family: overall["long_run"][family][game_idx]["final_exploitability"]
            for family in families
        }
        best = min(finals.values())
        winners = [family for family, value in finals.items() if abs(value - best) <= 1e-12]
        share = 1.0 / len(winners)
        for family in winners:
            wins[family] += share
    return {family: wins[family] / num_games for family in families}


def write_final_report(output_dir: Path, overall: dict) -> None:
    overview_dir = output_dir / "overview"
    ensure_dir(overview_dir)
    aggregated = {
        family: aggregate_family_history(results)
        for family, results in overall["long_run"].items()
        if results
    }
    family_order = sorted(aggregated.keys(), key=lambda fam: aggregated[fam]["exploitability_auc"])
    win_rates = compute_win_rates(overall)

    exploit_series = [(family, aggregated[family]["iteration"], aggregated[family]["exploitability"]) for family in family_order]
    median_exploit_series = [(family, aggregated[family]["iteration"], aggregated[family]["median_exploitability"]) for family in family_order]
    tau_series = [(family, aggregated[family]["iteration"], aggregated[family]["tau"]) for family in family_order if any(v != 0.0 for v in aggregated[family]["tau"])]
    raw_bonus_series = [(family, aggregated[family]["iteration"], aggregated[family]["bonus_to_raw_ratio"]) for family in family_order]

    save_plot(overview_dir / "comparison_exploitability_log.svg", _multi_polyline_svg(exploit_series, logy=True, title="Comparative exploitability by algorithm", y_label="Exploitability (log scale)"))
    save_plot(overview_dir / "comparison_exploitability_linear.svg", _multi_polyline_svg(exploit_series, logy=False, title="Comparative exploitability by algorithm", y_label="Exploitability"))
    save_plot(overview_dir / "comparison_exploitability_median_log.svg", _multi_polyline_svg(median_exploit_series, logy=True, title="Median exploitability by algorithm", y_label="Median exploitability (log scale)"))
    save_plot(overview_dir / "comparison_exploitability_median_linear.svg", _multi_polyline_svg(median_exploit_series, logy=False, title="Median exploitability by algorithm", y_label="Median exploitability"))
    save_plot(overview_dir / "comparison_tau.svg", _multi_polyline_svg(tau_series or [("no_rt", [0.0, 1.0], [0.0, 0.0])], logy=False, title="Comparative tau schedules", y_label="tau_t"))
    save_plot(overview_dir / "comparison_bonus_ratio.svg", _multi_polyline_svg(raw_bonus_series, logy=False, title="RT bonus / raw gradient ratio", y_label="bonus_norm / raw_norm"))
    save_plot(overview_dir / "comparison_win_rates.svg", _bar_svg(family_order, [win_rates.get(family, 0.0) for family in family_order], title="End-of-run win rates by algorithm"))

    summary_lines = [
        "# Final comparative report",
        "",
        "This report collects the winner-selected long-run comparisons into one easy-to-find bundle.",
        "",
        "## Ranking by mean exploitability AUC",
        "",
        "Win rates are computed from the final exploitability on each game, splitting ties equally among tied algorithms.",
        "",
    ]
    for rank, family in enumerate(family_order, start=1):
        agg = aggregated[family]
        summary_lines.append(
            f"{rank}. **{family}** — mean final exploitability {agg['final_exploitability']:.6f}, median final exploitability {agg['median_final_exploitability']:.6f}, mean AUC {agg['exploitability_auc']:.6f}, win rate {win_rates.get(family, 0.0):.3f}."
        )
    summary_lines.extend([
        "",
        "## Overview plots",
        "",
        "Open the files in `overview/` for the easiest side-by-side comparison:",
        "",
        "- `overview/comparison_exploitability_log.svg`",
        "- `overview/comparison_exploitability_linear.svg`",
        "- `overview/comparison_exploitability_median_log.svg`",
        "- `overview/comparison_exploitability_median_linear.svg`",
        "- `overview/comparison_tau.svg`",
        "- `overview/comparison_bonus_ratio.svg`",
        "- `overview/comparison_win_rates.svg`",
        "",
        "## Embedded plots",
        "",
        "### Exploitability (log scale)",
        "",
        "![Comparative exploitability log](overview/comparison_exploitability_log.svg)",
        "",
        "### Exploitability (linear scale)",
        "",
        "![Comparative exploitability linear](overview/comparison_exploitability_linear.svg)",
        "",
        "### Median exploitability (log scale)",
        "",
        "![Median exploitability log](overview/comparison_exploitability_median_log.svg)",
        "",
        "### Median exploitability (linear scale)",
        "",
        "![Median exploitability linear](overview/comparison_exploitability_median_linear.svg)",
        "",
        "### Tau schedules",
        "",
        "![Comparative tau](overview/comparison_tau.svg)",
        "",
        "### RT bonus ratio",
        "",
        "![Comparative bonus ratio](overview/comparison_bonus_ratio.svg)",
        "",
        "### End-of-run win rates",
        "",
        "![Comparative win rates](overview/comparison_win_rates.svg)",
        "",
        "## Per-family folders",
        "",
        "Detailed per-game outputs remain available in each family subdirectory, but the overview plots above are intended to be the main entry point.",
    ])

    report_md = "\n".join(summary_lines) + "\n"
    with open(output_dir / "final_report.md", "w", encoding="utf-8") as fh:
        fh.write(report_md)
    save_text_pdf(output_dir / "final_report.pdf", "Final comparative report", report_md.splitlines())

    html_lines = [
        "<html><head><meta charset='utf-8'><title>Final comparative report</title>",
        "<style>body{font-family:Arial,sans-serif;max-width:1100px;margin:40px auto;line-height:1.5} img{max-width:100%;border:1px solid #ccc;margin:12px 0} code{background:#f5f5f5;padding:2px 4px}</style>",
        "</head><body>",
        "<h1>Final comparative report</h1>",
        "<p>This page is the easiest place to compare algorithm performance.</p>",
        "<h2>Ranking by mean exploitability AUC</h2><ol>",
    ]
    for family in family_order:
        agg = aggregated[family]
        html_lines.append(f"<li><b>{family}</b> — mean final exploitability {agg['final_exploitability']:.6f}, median final exploitability {agg['median_final_exploitability']:.6f}, mean AUC {agg['exploitability_auc']:.6f}, win rate {win_rates.get(family, 0.0):.3f}.</li>")
    html_lines.extend([
        "</ol>",
        "<h2>Overview plots</h2>",
        "<p><a href='overview/comparison_exploitability_log.svg'>Exploitability (log)</a> | <a href='overview/comparison_exploitability_linear.svg'>Exploitability (linear)</a> | <a href='overview/comparison_exploitability_median_log.svg'>Median exploitability (log)</a> | <a href='overview/comparison_exploitability_median_linear.svg'>Median exploitability (linear)</a> | <a href='overview/comparison_tau.svg'>Tau</a> | <a href='overview/comparison_bonus_ratio.svg'>Bonus ratio</a> | <a href='overview/comparison_win_rates.svg'>Win rates</a></p>",
        "<h3>Exploitability (log scale)</h3><img src='overview/comparison_exploitability_log.svg' alt='Comparative exploitability log'/>",
        "<h3>Exploitability (linear scale)</h3><img src='overview/comparison_exploitability_linear.svg' alt='Comparative exploitability linear'/>",
        "<h3>Median exploitability (log scale)</h3><img src='overview/comparison_exploitability_median_log.svg' alt='Median exploitability log'/>",
        "<h3>Median exploitability (linear scale)</h3><img src='overview/comparison_exploitability_median_linear.svg' alt='Median exploitability linear'/>",
        "<h3>Tau schedules</h3><img src='overview/comparison_tau.svg' alt='Comparative tau'/>",
        "<h3>RT bonus / raw gradient ratio</h3><img src='overview/comparison_bonus_ratio.svg' alt='Comparative bonus ratio'/>",
        "<h3>End-of-run win rates</h3><img src='overview/comparison_win_rates.svg' alt='Comparative win rates'/>",
        "</body></html>",
    ])
    with open(output_dir / "final_report.html", "w", encoding="utf-8") as fh:
        fh.write("\n".join(html_lines) + "\n")


def plot_family(output_dir: Path, family: str, summary: dict) -> None:
    h = summary["history"]
    save_plot(output_dir / f"{family}_exploitability_log.svg", _polyline_svg(h["iteration"], h["exploitability"], logy=True, title=f"{family} exploitability (log y)"))
    save_plot(output_dir / f"{family}_exploitability_linear.svg", _polyline_svg(h["iteration"], h["exploitability"], logy=False, title=f"{family} exploitability (linear y)"))
    save_plot(output_dir / f"{family}_tau.svg", _polyline_svg(h["iteration"], h["tau"], logy=False, title=f"{family} tau schedule"))
    save_plot(output_dir / f"{family}_bonus_vs_raw.svg", _polyline_svg(h["raw_gradient_norm"], h["rt_bonus_norm"], logy=False, title=f"{family} RT bonus norm vs raw gradient norm"))


def plot_pilot_winners(output_dir: Path, winners: Dict[str, dict]) -> None:
    labels = list(winners.keys())
    values = [winners[label]["mean_current_profile_exploitability"] for label in labels]
    save_plot(output_dir / "pilot_winners.svg", _bar_svg(labels, values, title="Pilot winners by family"))


def run_experiment(args) -> Path:
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    games = build_games(args)
    report_lines = [
        "# RT + localized EO audit and experiment report",
        "",
        "## Audit findings",
        "",
        "- The original repo only tracked `komwu.py` and `run_algorithms.py`.",
        "- `game.py`, `cfr.py`, `find_cce.py`, and `tune_komwu_grid.py` were missing even though the task referred to them.",
        "- `run_algorithms.py` imported `game.Game`, so the original repo was broken at import time.",
        "- The old runner hardcoded `game_instances/K23.game` in its config block.",
        "- The original code had no RT shaping, no localized EO variants, no random 2p0s testbed, and no experiment harness for pilot-search-plus-long-run workflows.",
        "",
        "## Implementation summary",
        "",
        "- Added a clean in-memory 2p0s EFG API plus a seeded random-game generator.",
        "- Added behavioral dilated-entropy-style KOMWU with original-game current-profile exploitability evaluation.",
        "- Added RT shaping with local behavioral log-prob bonuses and localized optimism variants.",
        "- Added a predictive RM+/CFR-style sanity baseline.",
        "- Added JSON and SVG output generation plus a markdown experiment report.",
        "",
        "## Pilot winners",
        "",
    ]
    overall = {"pilot": {}, "long_run": {}, "games": [name for name, _ in games]}
    pilot_winners = {}
    for family in family_names():
        pilot_runs = []
        for cfg in grid_for_family(family):
            summaries = [run_family(game, cfg, args.pilot_iterations, args.log_every) for _, game in games]
            pilot_runs.append({
                "config": asdict(cfg),
                "mean_current_profile_exploitability": mean([s["mean_current_profile_exploitability"] for s in summaries]),
                "final_exploitability": mean([s["final_exploitability"] for s in summaries]),
                "exploitability_auc": mean([s["exploitability_auc"] for s in summaries]),
            })
        winner = choose_best(pilot_runs)
        overall["pilot"][family] = pilot_runs
        pilot_winners[family] = winner
        report_lines.append(f"- **{family}** winner: `{winner['config']}` with pilot mean exploitability {winner['mean_current_profile_exploitability']:.6f}.")
    plot_pilot_winners(out_dir, pilot_winners)
    report_lines.extend(["", "## Long-run results", ""])
    for family, winner in pilot_winners.items():
        family_results = []
        cfg = FamilyConfig(**winner["config"])
        for game_name, game in games:
            summary = run_family(game, cfg, args.long_iterations, args.log_every)
            family_results.append({"game": game_name, **summary})
            fam_dir = out_dir / family / game_name
            ensure_dir(fam_dir)
            with open(fam_dir / "summary.json", 'w', encoding='utf-8') as fh:
                json.dump(summary, fh, indent=2)
            plot_family(fam_dir, family, summary)
        overall["long_run"][family] = family_results
        report_lines.append(f"- **{family}**: mean final exploitability = {mean([r['final_exploitability'] for r in family_results]):.6f}; mean AUC = {mean([r['exploitability_auc'] for r in family_results]):.6f}.")
    report_lines.extend([
        "",
        "## Interpretation prompts",
        "",
        "- Compare `komwu_global_eo` to the localized RT+EO variants to test whether global EO fails because it is too coarse over the whole tree.",
        "- Compare `rt_komwu` to the localized RT+EO families to test whether RT makes local optimism more useful than in plain KOMWU.",
        "- Compare the localized EO families against one another on small versus larger random games to identify the most robust localization rule.",
        "- Compare anchor-reset behavior to non-reset variants to test whether refreshing the RT anchor should reset optimism memory.",
    ])
    with open(out_dir / "summary.json", 'w', encoding='utf-8') as fh:
        json.dump(overall, fh, indent=2)
    report_text = "\n".join(report_lines) + "\n"
    with open(out_dir / "report.md", 'w', encoding='utf-8') as fh:
        fh.write(report_text)
    save_text_pdf(out_dir / "report.pdf", "RT + localized EO audit and experiment report", report_text.splitlines())
    write_final_report(out_dir, overall)
    return out_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RT + localized EO experiments for 2p0s EFGs.")
    ap.add_argument("--game", choices=["matching_pennies", "random"], default="random")
    ap.add_argument("--num-random-games", type=int, default=3)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--chance-branching", type=int, default=2)
    ap.add_argument("--player-branching", type=int, default=2)
    ap.add_argument("--infoset-merge-prob", type=float, default=0.35)
    ap.add_argument("--payoff-scale", type=float, default=1.0)
    ap.add_argument("--pilot-iterations", type=int, default=30)
    ap.add_argument("--long-iterations", type=int, default=120)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", type=str, default="outputs/rt_komwu")
    return ap.parse_args()


if __name__ == "__main__":
    path = run_experiment(parse_args())
    print(f"Saved outputs to {path}")
