import json
import os
import re
import time
import itertools
import logging
from datetime import datetime

from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

# 日志配置
LOG_DIR = "日志"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"translate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# 环境变量
load_dotenv()
API_KEYS = os.getenv("API_KEYS", "").split(",")
BASE_URL = os.getenv("BASE_URL", "https://api.agicto.cn/v1")
RETRY_TIMES = int(os.getenv("RETRY_TIMES", 3))
START_INDEX = int(os.getenv("START_INDEX", 0))
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.4))
TOP_P = float(os.getenv("TOP_P", 0.9))

api_key_cycle = itertools.cycle([k for k in API_KEYS if k])

# 参评模型（与论文一致的 8 个通用大语言模型）
LLMs = [
    "Deepseek-V4-pro",
    "Claude-4.5-Sonnet",
    "doubao_seed_2_0_pro",
    "Qwen3.6-Max-Preview",
    "ERNIE 5.1",
    "GLM-5.1",
    "Tencent Hy3-preview",
    "gpt-5.4",
]

# 标准提示词模板（附录 B：系统角色—任务指令—翻译要求—输出格式）
SYSTEM_ROLE = (
    "你是一位精通古代汉语和北京地方历史的资深翻译专家，"
    "熟悉北京历史地理沿革、明清官制体系、地方民俗风物和方志文献术语。"
)


def build_prompt(book: str, category: str, source_text: str,
                 context: str = "", kb_hint: str = "") -> str:
    """构造地方志今译提示词。context/kb_hint 为可选的上下文与知识库检索结果。"""
    ctx = f"【上下文信息】{context}\n" if context else ""
    kb = f"【知识库检索结果】{kb_hint}\n" if kb_hint else ""
    return (
        f"【翻译任务】请将以下出自《{book}》{category}的文言文段落翻译为现代汉语。\n"
        f"【原文内容】“{source_text}”\n"
        f"{ctx}{kb}"
        "【翻译要求】（1）忠实传达原文含义，不增不减；"
        "（2）人名、地名、官职等专有名词保留原称，必要时以括注说明；"
        "（3）年号、干支纪年必要时换算为“年号X年（公元XXXX年）”；"
        "（4）典章制度术语应体现历史内涵，避免简单现代化；"
        "（5）语言符合现代汉语表达习惯；（6）保留原文文体特征和情感色彩；"
        "（7）里、尺、石等古代单位保留原称，必要时括注现代换算值。\n"
        "【疑难处理】遇到无法确定的专名、制度术语或纪年换算时，可标注“待考”或“存疑”，不得凭空补写。\n"
        "【输出要求】仅输出译文正文，不添加解释、免责声明或与译文无关的内容。"
    )


def call_llm_api(llm: str, prompt: str, api_key: str) -> str:
    """调用大语言模型生成今译，带重试机制。"""
    for attempt in range(RETRY_TIMES):
        try:
            client = OpenAI(api_key=api_key, base_url=BASE_URL)
            resp = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": SYSTEM_ROLE},
                    {"role": "user", "content": prompt},
                ],
                model=llm,
                temperature=TEMPERATURE,
                top_p=TOP_P,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"第 {attempt + 1}/{RETRY_TIMES} 次调用失败：{e}")
            time.sleep(2)
    raise Exception(f"API 调用失败，已达最大重试次数 {RETRY_TIMES} 次。")


def translate_book(llm: str, input_file: str, output_file: str, start: int = 0):
    """对单部志书 JSON 中的全部段落生成候选译文，并实时落盘。"""
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    existing = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    existing[item["编号"]] = item
        except Exception as e:
            logger.error(f"读取已有结果失败：{e}")

    book = data["志书"]
    pbar = tqdm(data["段落"][start:], desc=f"{llm} | {book}", leave=False)
    for para in pbar:
        pid = para["编号"]
        if pid in existing and existing[pid].get("候选译文"):
            continue
        prompt = build_prompt(book, para["门类"], para["原文"])
        try:
            translation = call_llm_api(llm, prompt, next(api_key_cycle))
        except Exception as e:
            logger.error(f"段落 {pid} 翻译失败：{e}")
            continue
        existing[pid] = {
            "编号": pid, "志书": book, "门类": para["门类"],
            "原文": para["原文"], "参考译文": para["参考译文"],
            "候选模型": llm, "候选译文": translation,
        }
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
    logger.info(f"{llm} 已完成 {book}，输出：{output_file}")


def main():
    input_dir = "旧志"
    out_root = "输出"
    for llm in LLMs:
        safe_llm = llm.replace("/", "_").replace(" ", "_")
        for fn in sorted(os.listdir(input_dir)):
            if not fn.endswith(".json"):
                continue
            in_path = os.path.join(input_dir, fn)
            out_path = os.path.join(out_root, safe_llm, fn)
            translate_book(llm, in_path, out_path, start=START_INDEX)


if __name__ == "__main__":
    main()
