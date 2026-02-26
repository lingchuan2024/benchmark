from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


THEOREM_POOL = [
    "triangle_sum_180",
    "isosceles_base_angles",
    "exterior_angle",
    "parallel_alternate",
    "parallel_corresponding",
    "similarity_AA",
    "similarity_SAS",
    "congruence_SAS",
    "congruence_ASA",
    "midline_theorem",
    "pythagorean",
    "angle_bisector",
    "median_property",
    "circle_tangent_radius",
    "inscribed_angle",
    "central_angle",
    "power_of_point",
    "coordinate_distance",
    "coordinate_slope",
    "area_formula",
]


@dataclass(frozen=True)
class ModelConfig:
    answer_base: float
    text_only_base: float
    recall_base: float
    false_positive_rate: float
    swap_noise: float
    perturb_decay: float


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "Shortcut-VLM": ModelConfig(
        answer_base=0.84,
        text_only_base=0.78,
        recall_base=0.62,
        false_positive_rate=0.46,
        swap_noise=0.44,
        perturb_decay=0.17,
    ),
    "Reasoning-VLM": ModelConfig(
        answer_base=0.80,
        text_only_base=0.57,
        recall_base=0.84,
        false_positive_rate=0.20,
        swap_noise=0.19,
        perturb_decay=0.08,
    ),
    "Balanced-VLM": ModelConfig(
        answer_base=0.77,
        text_only_base=0.62,
        recall_base=0.73,
        false_positive_rate=0.28,
        swap_noise=0.26,
        perturb_decay=0.11,
    ),
    "Small-VLM": ModelConfig(
        answer_base=0.64,
        text_only_base=0.52,
        recall_base=0.54,
        false_positive_rate=0.36,
        swap_noise=0.35,
        perturb_decay=0.14,
    ),
}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(v, hi))


def build_items(num_items: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    categories = ["angle", "triangle", "circle", "coordinate", "proof"]
    items: list[dict] = []
    for i in range(num_items):
        k = rng.choice([2, 2, 3, 3, 4])
        theorems = rng.sample(THEOREM_POOL, k)
        items.append(
            {
                "item_id": i + 1,
                "category": categories[i % len(categories)],
                "difficulty": round(rng.uniform(0.35, 0.9), 3),
                "gt_theorems": theorems,
                "gt_order": theorems[:],
            }
        )
    return items


def simulate_predicted_theorems(
    rng: random.Random, item: dict, cfg: ModelConfig
) -> list[str]:
    difficulty = item["difficulty"]
    recall = clamp(cfg.recall_base - 0.12 * (difficulty - 0.55), 0.1, 0.98)

    gt_set = set(item["gt_theorems"])
    pred_set = set()

    for theorem in gt_set:
        if rng.random() < recall:
            pred_set.add(theorem)

    non_gt = [x for x in THEOREM_POOL if x not in gt_set]
    for theorem in non_gt:
        if rng.random() < cfg.false_positive_rate * 0.08:
            pred_set.add(theorem)

    # Avoid pathological empty prediction.
    if not pred_set and rng.random() < 0.65:
        pred_set.add(rng.choice(THEOREM_POOL))

    return sorted(pred_set)


def simulate_predicted_order(
    rng: random.Random, gt_order: list[str], pred_theorems: list[str], cfg: ModelConfig
) -> list[str]:
    keep = [t for t in gt_order if t in pred_theorems]
    extras = [t for t in pred_theorems if t not in keep]
    order = keep[:]

    # Adjacent swaps approximate local theorem-order confusion.
    i = 0
    while i < len(order) - 1:
        if rng.random() < cfg.swap_noise:
            order[i], order[i + 1] = order[i + 1], order[i]
            i += 2
        else:
            i += 1

    rng.shuffle(extras)
    for theorem in extras:
        insert_at = rng.randint(0, len(order))
        order.insert(insert_at, theorem)

    return order


def order_score(gt_order: list[str], pred_order: list[str]) -> float:
    if not gt_order:
        return 1.0

    pred_pos = {t: i for i, t in enumerate(pred_order)}
    gt_pos = {t: i for i, t in enumerate(gt_order)}
    common = [t for t in gt_order if t in pred_pos]
    coverage = len(common) / len(gt_order)

    if len(common) < 2:
        pair_acc = 1.0 if len(common) == 1 else 0.0
        return coverage * pair_acc

    total_pairs = 0
    correct_pairs = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a = common[i]
            b = common[j]
            gt_rel = gt_pos[a] < gt_pos[b]
            pred_rel = pred_pos[a] < pred_pos[b]
            total_pairs += 1
            if gt_rel == pred_rel:
                correct_pairs += 1

    pair_acc = correct_pairs / total_pairs if total_pairs else 0.0
    return coverage * pair_acc


def simulate_and_score(items: list[dict], seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    levels = [0, 1, 2, 3]
    per_item_rows: list[dict] = []
    robustness_rows: list[dict] = []
    summary_rows: list[dict] = []

    for model_name, cfg in MODEL_CONFIGS.items():
        tp = fp = fn = 0
        order_scores = []
        clean_answer_hits = []
        text_only_hits = []
        answer_by_level = {lv: [] for lv in levels}

        for item in items:
            difficulty = item["difficulty"]
            answer_clean_p = clamp(
                cfg.answer_base - 0.22 * (difficulty - 0.55), 0.02, 0.99
            )
            text_only_p = clamp(
                cfg.text_only_base - 0.20 * (difficulty - 0.55), 0.01, 0.98
            )

            gt_set = set(item["gt_theorems"])
            pred_theorems = simulate_predicted_theorems(rng, item, cfg)
            pred_set = set(pred_theorems)
            pred_order = simulate_predicted_order(rng, item["gt_order"], pred_theorems, cfg)

            item_tp = len(gt_set & pred_set)
            item_fp = len(pred_set - gt_set)
            item_fn = len(gt_set - pred_set)
            tp += item_tp
            fp += item_fp
            fn += item_fn

            item_order_score = order_score(item["gt_order"], pred_order)
            order_scores.append(item_order_score)

            text_only_correct = 1 if rng.random() < text_only_p else 0
            text_only_hits.append(text_only_correct)

            for lv in levels:
                p_lv = clamp(answer_clean_p - lv * cfg.perturb_decay, 0.01, 0.99)
                hit = 1 if rng.random() < p_lv else 0
                answer_by_level[lv].append(hit)

                per_item_rows.append(
                    {
                        "model": model_name,
                        "item_id": item["item_id"],
                        "category": item["category"],
                        "difficulty": difficulty,
                        "perturb_level": lv,
                        "answer_correct": hit,
                        "text_only_correct": text_only_correct if lv == 0 else "",
                        "gt_theorems": "|".join(item["gt_theorems"]),
                        "pred_theorems": "|".join(pred_theorems),
                        "gt_order": "|".join(item["gt_order"]),
                        "pred_order": "|".join(pred_order),
                        "order_score": item_order_score if lv == 0 else "",
                    }
                )

            clean_answer_hits.append(answer_by_level[0][-1])

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        theorem_f1 = (
            2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        )

        answer_acc = sum(clean_answer_hits) / len(clean_answer_hits)
        text_only_acc = sum(text_only_hits) / len(text_only_hits)
        order_avg = sum(order_scores) / len(order_scores)
        robust_worst = min(sum(answer_by_level[lv]) / len(answer_by_level[lv]) for lv in levels)

        visual_grounding = clamp((answer_acc - text_only_acc) / 0.25, 0.0, 1.0)
        geotrust = (
            0.30 * answer_acc
            + 0.25 * theorem_f1
            + 0.20 * order_avg
            + 0.15 * robust_worst
            + 0.10 * visual_grounding
        )

        for lv in levels:
            robustness_rows.append(
                {
                    "model": model_name,
                    "perturb_level": lv,
                    "answer_acc": sum(answer_by_level[lv]) / len(answer_by_level[lv]),
                }
            )

        summary_rows.append(
            {
                "model": model_name,
                "answer_acc": answer_acc,
                "text_only_acc": text_only_acc,
                "theorem_precision": precision,
                "theorem_recall": recall,
                "theorem_f1": theorem_f1,
                "order_score": order_avg,
                "robust_worst": robust_worst,
                "visual_grounding": visual_grounding,
                "geotrust": geotrust,
            }
        )

    per_item_df = pd.DataFrame(per_item_rows)
    robustness_df = pd.DataFrame(robustness_rows)
    summary_df = pd.DataFrame(summary_rows).sort_values("geotrust", ascending=False)
    return per_item_df, robustness_df, summary_df


def write_csvs(
    data_dir: Path, per_item_df: pd.DataFrame, robustness_df: pd.DataFrame, summary_df: pd.DataFrame
) -> None:
    per_item_df.to_csv(data_dir / "pilot_item_results.csv", index=False)
    robustness_df.to_csv(data_dir / "robustness_curve.csv", index=False)
    summary_df.to_csv(data_dir / "summary_metrics.csv", index=False)

    category_rows = []
    for (model, category), g in per_item_df[per_item_df["perturb_level"] == 0].groupby(
        ["model", "category"]
    ):
        category_rows.append(
            {
                "model": model,
                "category": category,
                "answer_acc": g["answer_correct"].mean(),
                "avg_order_score": g["order_score"].replace("", pd.NA).dropna().astype(float).mean(),
            }
        )
    pd.DataFrame(category_rows).to_csv(data_dir / "category_breakdown.csv", index=False)


def plot_figures(fig_dir: Path, robustness_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    plt.style.use("ggplot")

    # Figure 1: Core dimensions.
    metrics = ["answer_acc", "theorem_f1", "order_score"]
    display = ["AnswerAcc", "TheoremF1", "OrderScore"]
    x = range(len(summary_df))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, metric in enumerate(metrics):
        vals = summary_df[metric].to_list()
        ax.bar(
            [v + (idx - 1) * width for v in x],
            vals,
            width=width,
            label=display[idx],
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary_df["model"].to_list(), rotation=15)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Core Reasoning Dimensions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_core_dimensions.png", dpi=220)
    plt.close(fig)

    # Figure 2: GeoTrust ranking.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(summary_df["model"], summary_df["geotrust"], color="#2b6cb0")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("GeoTrust")
    ax.set_title("Overall Ranking by GeoTrust")
    for i, v in enumerate(summary_df["geotrust"].to_list()):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_geotrust_rank.png", dpi=220)
    plt.close(fig)

    # Figure 3: Robustness under perturbation.
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, g in robustness_df.groupby("model"):
        g_sorted = g.sort_values("perturb_level")
        ax.plot(
            g_sorted["perturb_level"],
            g_sorted["answer_acc"],
            marker="o",
            linewidth=2,
            label=model,
        )
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Perturbation Level")
    ax.set_ylabel("Answer Accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title("Robustness Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_robustness_curve.png", dpi=220)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    fig_dir = root / "figures"
    paper_dir = root / "paper"

    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    items = build_items(num_items=120, seed=20260226)
    per_item_df, robustness_df, summary_df = simulate_and_score(items, seed=20260226)

    write_csvs(data_dir, per_item_df, robustness_df, summary_df)
    plot_figures(fig_dir, robustness_df, summary_df)

    item_catalog = pd.DataFrame(items)
    item_catalog["gt_theorems"] = item_catalog["gt_theorems"].apply(lambda x: "|".join(x))
    item_catalog["gt_order"] = item_catalog["gt_order"].apply(lambda x: "|".join(x))
    item_catalog.to_csv(data_dir / "item_catalog.csv", index=False)

    manifest = {
        "note": "This is a pilot benchmark package with synthetic-yet-reproducible data for protocol validation.",
        "num_items": len(items),
        "models": list(MODEL_CONFIGS.keys()),
        "files": [
            "data/item_catalog.csv",
            "data/pilot_item_results.csv",
            "data/robustness_curve.csv",
            "data/summary_metrics.csv",
            "data/category_breakdown.csv",
            "figures/fig1_core_dimensions.png",
            "figures/fig2_geotrust_rank.png",
            "figures/fig3_robustness_curve.png",
        ],
    }
    (root / "data" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Generated pilot artifacts in data/ and figures/.")


if __name__ == "__main__":
    main()
