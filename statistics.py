"""汇总统计：从各模型的自动评估、模型评估、人工评分结果，
生成按模型、按门类、按时代、按错误类型的汇总表，并绘制对比图。

输出对应论文表 5.1–5.4 与图 4/图 5。
"""
import os
import glob
import json

import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "统计结果"
FIG_DIR = "统计图"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def load_json_dir(path):
    rows = []
    for fp in glob.glob(os.path.join(path, "*.json")):
        with open(fp, "r", encoding="utf-8") as f:
            rows.extend(json.load(f))
    return rows


def summarize_auto():
    """按模型汇总自动指标。"""
    rows = []
    for fp in glob.glob(os.path.join("评估", "Auto", "*.json")):
        data = json.load(open(fp, encoding="utf-8"))
        df = pd.json_normalize(data)
        if "自动评估.auto_composite" not in df:
            continue
        model = data[0].get("候选模型", os.path.basename(fp))
        rows.append({
            "model": model,
            "bleu4_mean": df["自动评估.BLEU-4"].mean(),
            "rougeL_mean": df["自动评估.ROUGE-L"].mean(),
            "bertscore_f1_mean": df["自动评估.BERTScore-F1"].mean(),
            "auto_composite_mean": df["自动评估.auto_composite"].mean(),
        })
    return pd.DataFrame(rows).sort_values("auto_composite_mean", ascending=False)


def plot_model_comparison(df_summary, value_col, title, fname):
    if df_summary.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    d = df_summary.sort_values(value_col, ascending=True)
    ax.barh(d["model"], d[value_col], color="#4C72B0")
    ax.set_xlabel(value_col)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=200)
    plt.close(fig)


def main():
    # 若已有预生成的官方汇总，则直接读取展示；否则从评估输出重新聚合
    pre = os.path.join(OUT_DIR, "summary_by_model.csv")
    if os.path.exists(pre):
        df = pd.read_csv(pre)
        print("已加载预生成汇总 summary_by_model.csv：")
        print(df[["model", "auto_composite_mean", "human_total_mean",
                  "major_error_rate"]].to_string(index=False))
        plot_model_comparison(df, "auto_composite_mean",
                              "各模型自动综合分对比", "model_auto_composite.png")
        plot_model_comparison(df, "human_total_mean",
                              "各模型人工综合评分对比", "model_human_total.png")
    else:
        df = summarize_auto()
        df.to_csv(os.path.join(OUT_DIR, "summary_by_model_auto.csv"),
                  index=False, encoding="utf-8-sig")
        print(df.to_string(index=False))
        plot_model_comparison(df, "auto_composite_mean",
                              "各模型自动综合分对比", "model_auto_composite.png")


if __name__ == "__main__":
    main()
