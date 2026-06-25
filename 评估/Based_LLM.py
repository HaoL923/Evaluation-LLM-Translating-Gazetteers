import os
import re
import json
import glob
import logging

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
BASE_URL = os.getenv("BASE_URL", "https://api.agicto.cn/v1")
API_KEY = os.getenv("API_KEYS", "").split(",")[0]
EVALUATOR_LLM = os.getenv("EVALUATOR_LLM", "doubao_seed_2_0_pro")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# 四档一致性等级（与论文表 4 模型评估标准一致）
LEVELS = ["翻译错误", "部分一致", "基本一致", "完全一致"]
LEVEL_SCORE = {"翻译错误": 0, "部分一致": 4, "基本一致": 8, "完全一致": 10}


def build_prompt(book, category, source, reference, candidate):
    """构造匿名化的成对一致性判定提示词。候选译文以代号呈现，不暴露模型名称。"""
    return f"""你是一位精通古代汉语和北京地方历史的地方志今译评估专家。
下面给出一段出自《{book}》{category}的文言文原文、参考译文，以及一条待评判的候选译文（代号 C）。

原文：
{source}

参考译文：
{reference}

候选译文 C：
{candidate}

请按以下步骤评估候选译文 C：
1. 对比候选译文与参考译文，从准确性、完整性、专有名词与典章制度处理等方面判断其质量。
2. 将候选译文归入下列四个等级之一：
   - 翻译错误：存在重大语义偏差、事实性错误、关键实体误识或无据增添；
   - 部分一致：基本语义相关，但存在明显遗漏、错译或解释不足；
   - 基本一致：主要语义准确，表达方式可不同，仅少量细节可调整；
   - 完全一致：与参考译文高度一致，或在准确性与可读性上更优。
3. 若判为“翻译错误”或“部分一致”，请给出具体原因。

仅返回如下 JSON，不要包含任何其他文本：
```json
{{"等级": "", "理由": ""}}
```"""


def call_judge(prompt):
    resp = client.chat.completions.create(
        messages=[
            {"role": "system",
             "content": "You are a translation evaluation expert. Only respond with valid JSON in the specified format."},
            {"role": "user", "content": prompt},
        ],
        model=EVALUATOR_LLM, temperature=0.4, top_p=0.9, max_tokens=800,
    )
    content = resp.choices[0].message.content.strip()
    m = re.search(r"```json\s*(\{.*\})\s*```", content, re.DOTALL)
    payload = m.group(1) if m else content
    return json.loads(payload)


def main():
    in_root = "输出"
    out_dir = os.path.join("评估", "LLM")
    os.makedirs(out_dir, exist_ok=True)
    for model_dir in sorted(glob.glob(os.path.join(in_root, "*"))):
        if not os.path.isdir(model_dir):
            continue
        model = os.path.basename(model_dir)
        records = []
        for fp in sorted(glob.glob(os.path.join(model_dir, "*.json"))):
            with open(fp, "r", encoding="utf-8") as f:
                records.extend(json.load(f))
        out_path = os.path.join(out_dir, f"模型评估结果_{model}.json")
        results = []
        for rec in records:
            prompt = build_prompt(rec.get("志书", ""), rec.get("门类", ""),
                                  rec.get("原文", ""), rec.get("参考译文", ""),
                                  rec.get("候选译文", ""))
            try:
                judged = call_judge(prompt)
                level = judged.get("等级", "")
                rec_out = {
                    "编号": rec.get("编号"), "志书": rec.get("志书"),
                    "门类": rec.get("门类"), "候选模型": rec.get("候选模型"),
                    "模型评估等级": level, "模型评估得分": LEVEL_SCORE.get(level, None),
                    "理由": judged.get("理由", ""),
                }
            except Exception as e:
                logging.error(f"段落 {rec.get('编号')} 评判失败：{e}")
                continue
            results.append(rec_out)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        logging.info(f"模型评估完成：{model} -> {out_path}")


if __name__ == "__main__":
    main()
