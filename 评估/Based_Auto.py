import os
import json
import glob
import logging
import unicodedata

import jieba
from rouge_chinese import Rouge
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import BERTScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# BERTScore 模型路径（请按实际环境调整；建议使用 bert-base-chinese）
MODEL_PATH = os.getenv("BERT_MODEL_PATH", "bert-base-chinese")
scorer = BERTScorer(model_type=MODEL_PATH, num_layers=12,
                    device=os.getenv("BERT_DEVICE", "cpu"), lang="zh")

# BERTScore 归一化基准
P_base, R_base, F1_base = 0.56038475, 0.5603337, 0.5599188


def tokenize(text):
    return jieba.lcut(text)


def remove_punctuation(tokens):
    return [t for t in tokens if not all(unicodedata.category(c).startswith("P") for c in t)]


def compute_bleu4(reference, hypothesis):
    """BLEU-4：1-gram 至 4-gram 精确率几何平均，带平滑。"""
    if not reference or not hypothesis:
        return 0.0
    return sentence_bleu([reference], hypothesis,
                         weights=(0.25, 0.25, 0.25, 0.25),
                         smoothing_function=SmoothingFunction().method4)


def compute_rougeL(reference, hypothesis):
    if not reference or not hypothesis:
        return 0.0
    rouge = Rouge()
    scores = rouge.get_scores(" ".join(hypothesis), " ".join(reference))
    return scores[0]["rouge-l"]["f"]


def normalize(value, base):
    return max(0.0, min((value - base) / (1 - base), 1.0))


def evaluate(records):
    """对候选译文逐条计算 BLEU-4、ROUGE-L、BERTScore-F1 及自动综合分。"""
    for rec in records:
        ref = rec.get("参考译文", "")
        cand = rec.get("候选译文", "")
        if not ref or not cand:
            rec["自动评估"] = {}
            continue
        ref_tok = remove_punctuation(tokenize(ref))
        cand_tok = remove_punctuation(tokenize(cand))
        bleu = compute_bleu4(ref_tok, cand_tok)
        rougeL = compute_rougeL(ref_tok, cand_tok)
        P, R, F1 = scorer.score([cand], [ref])
        bert_f1 = normalize(F1[0].item(), F1_base)
        # 自动综合分：与论文一致，强调语义相似度
        auto_composite = 0.25 * bleu + 0.25 * rougeL + 0.5 * bert_f1
        rec["自动评估"] = {
            "BLEU-4": round(bleu, 4),
            "ROUGE-L": round(rougeL, 4),
            "BERTScore-F1": round(bert_f1, 4),
            "auto_composite": round(auto_composite, 4),
        }
    return records


def main():
    in_root = "输出"
    out_dir = os.path.join("评估", "Auto")
    os.makedirs(out_dir, exist_ok=True)
    for model_dir in sorted(glob.glob(os.path.join(in_root, "*"))):
        if not os.path.isdir(model_dir):
            continue
        model = os.path.basename(model_dir)
        all_records = []
        for fp in sorted(glob.glob(os.path.join(model_dir, "*.json"))):
            with open(fp, "r", encoding="utf-8") as f:
                all_records.extend(json.load(f))
        if not all_records:
            continue
        logging.info(f"自动评估：{model}，共 {len(all_records)} 条候选译文")
        evaluated = evaluate(all_records)
        out_path = os.path.join(out_dir, f"自动评估结果_{model}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(evaluated, f, ensure_ascii=False, indent=2)
        logging.info(f"结果已保存：{out_path}")


if __name__ == "__main__":
    main()
