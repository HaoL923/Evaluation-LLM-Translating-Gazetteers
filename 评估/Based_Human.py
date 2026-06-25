"""人工评估与模型评估一致性统计。

人工评估从准确性、流畅性、文化适切性三个维度对匿名候选译文打分，
每维采用 0/4/8/10 四档；综合分 = 0.50×准确性 + 0.25×流畅性 + 0.25×文化适切性。
本脚本计算两名评审之间、以及模型评估与人工裁决之间的一致性指标。
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from scipy.stats import spearmanr


def human_composite(acc, flu, cul):
    return 0.50 * acc + 0.25 * flu + 0.25 * cul


def rater_agreement(df, a="rater1_total", b="rater2_total"):
    """两名评审综合分一致性。"""
    x, y = df[a].to_numpy(), df[b].to_numpy()
    return {
        "n": len(df),
        "综合分绝对差均值": round(float(np.mean(np.abs(x - y))), 4),
        "Spearman": round(float(spearmanr(x, y).correlation), 4),
    }


def model_vs_human(df, model_col="model_level", human_col="human_level"):
    """模型评估等级与人工裁决等级一致性（四档：0/1/2/3）。"""
    m, h = df[model_col].to_numpy(), df[human_col].to_numpy()
    return {
        "n": len(df),
        "Cohen_kappa": round(float(cohen_kappa_score(h, m)), 4),
        "exact_match_rate": round(float(np.mean(m == h)), 4),
        "MAE": round(float(np.mean(np.abs(m - h))), 4),
        "Spearman": round(float(spearmanr(h, m).correlation), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="人工评估与模型评估一致性统计")
    parser.add_argument("--human", default="评估/Human/human_scores.csv",
                        help="人工评分明细 CSV（含两名评审三维分）")
    parser.add_argument("--joined", default="评估/Human/model_vs_human.csv",
                        help="模型等级与人工等级对照 CSV")
    args = parser.parse_args()

    try:
        df_h = pd.read_csv(args.human)
        print("=== 评审间一致性 ===")
        print(rater_agreement(df_h))
    except FileNotFoundError:
        print(f"未找到 {args.human}，跳过评审间一致性。")

    try:
        df_j = pd.read_csv(args.joined)
        print("=== 模型评估 vs 人工裁决 ===")
        print(model_vs_human(df_j))
    except FileNotFoundError:
        print(f"未找到 {args.joined}，跳过模型-人工一致性。")


if __name__ == "__main__":
    main()
