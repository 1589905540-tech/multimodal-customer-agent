import json
import re
from collections import Counter
from functools import lru_cache
from math import log
from pathlib import Path
from typing import Any

# 项目根目录是/app/retriever.py
# parent 得到app文件夹
# parent.parent 得到项目根目录
# __file__:表示当前Python文件自己的路径
PROJECT_ROOT=Path(__file__).resolve().parent.parent

# 最终得到：项目根目录/data/normalized
DATA_DIR=PROJECT_ROOT/"data"/"normalized"

# list[dict[str, Any]]：列表【里面很多dict【键str值任意】】
def load_records(data_dir:Path=DATA_DIR)->list[dict[str,Any]]:
    """读取normalized文件夹中的所有 JSONL 知识记录"""
    
    records=[]
    
    for file_path in sorted(data_dir.glob("*.jsonl")):
        with file_path.open("r",encoding="utf-8") as file:
            for line in file:
                line=line.strip()
                
                if not line:
                    continue
                record =json.loads(line)
                records.append(record)
    return records

def query_terms(text: str) -> set[str]:
    """提取中英文短词，计算问题与知识块的轻量文字相关性。"""
    # 建一个空集合
    terms: set[str] = set()
    # 轻量分词器，正则 `[\u4e00-\u9fff]+|[a-z0-9][a-z0-9_-]*` 把文本切成两种段：连续中文 / 英文单词或数字串。
    for segment in re.findall(
        r"[\u4e00-\u9fff]+|[a-z0-9][a-z0-9_-]*",
        text.lower(),
    ):
        if re.fullmatch(r"[\u4e00-\u9fff]+", segment):
            # 遇到连续中文段，生成 **2-gram、3-gram、4-gram**：比如 "更换表带" 会切出 `更换, 换表, 表带, 更换表, 换表带`。
            for size in (2, 3, 4):
                terms.update(
                    segment[index:index + size]
                    for index in range(len(segment) - size + 1)
                )
        else:
            terms.add(segment)

    return terms


MODEL_CODE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]+[-_]?\d+[A-Za-z0-9_-]*")


def mentioned_models(text: str) -> list[str]:
    return [m.group().upper() for m in MODEL_CODE.finditer(text)
            if not re.search(r"(?:不是|并非|不要)\s*$", text[:m.start()])]


@lru_cache(maxsize=1)
def _model_chunks():
    index: dict[str, set[str]] = {}
    for record in KNOWLEDGE_RECORDS:
        for model in MODEL_CODE.findall(record["text"]):
            index.setdefault(model.upper(), set()).add(record["chunk_id"])
    return index


def model_chunks(models: list[str]) -> set[str]:
    return set().union(*(_model_chunks().get(model, set()) for model in models))


def extract_keywords(query: str) -> list[str]:
    """中文短语和完整的字母数字型号都能进入字面召回。"""
    product = detect_product(query)
    if product:
        for name in [product, *(alias for alias, value in PRODUCT_ALIASES.items() if value == product and alias not in PART_ALIASES)]:
            query = re.sub(re.escape(name), " ", query, flags=re.I)
    query = re.sub(r"(?:怎么|咋|如何)(换|拆|装)(?![换卸装])",
                   lambda m: {"换": "更换", "拆": "拆卸", "装": "安装"}[m[1]], query)
    query = re.sub(r"如何|怎么|请问|我想|我的|这个|那个|有没有|是不是|多少|什么|[的了吗]", " ", query)
    return sorted(query_terms(query))


def _index_terms(records):
    docs = [query_terms(r["text"]) for r in records]
    titles = [query_terms(" ".join(re.findall(r"#+\s*([^#\n。]{1,24})", r["text"]))) for r in records]
    frequency = Counter(term for doc in docs for term in doc)
    return docs, titles, frequency


@lru_cache(maxsize=1)
def _manual_terms():
    return _index_terms(KNOWLEDGE_RECORDS)


def search_records(records: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """按命中短语的稀有程度排序，型号完整匹配优先。"""
    wanted = set(extract_keywords(query))
    if not wanted:
        return []
    if records is KNOWLEDGE_RECORDS:
        docs, titles, frequency = _manual_terms()
    else:
        docs, titles, frequency = _index_terms(records)
    models = {code.lower() for code in MODEL_CODE.findall(query)}
    weights = {term: log(1 + len(docs) / (1 + frequency[term])) for term in wanted}
    ranked = []
    for record, terms, title in zip(records, docs, titles, strict=True):
        matched = terms & wanted
        if matched:
            score = sum(weights[term] * (2 if term in title else 1) for term in sorted(matched))
            ranked.append((len(models & terms), score, record))
    ranked.sort(key=lambda item: item[:2], reverse=True)
    return [record for _, _, record in ranked]


def expand_neighbors(records:list[dict[str,Any]],matches:list[dict[str,Any]],window_size:int=2,)->list[dict[str,Any]]:
    """在直接命中的记录前后扩展相邻知识块"""
    
    expanded_records=[]
    added_chunk_ids=set()
    
    for match in matches:
        match_index=records.index(match)
        
        start_index=max(0,match_index-window_size,)
        end_index=min(len(records),match_index+window_size+1,)
        
        for record in records[start_index:end_index]:
            if record["source"]!=match["source"]:
                continue
            
            chunk_id=record["chunk_id"]
            
            if chunk_id in added_chunk_ids:
                continue
            
            expanded_records.append(record)
            added_chunk_ids.add(chunk_id)
    return expanded_records

# 启动程序时读取一次知识库，避免每次请求都重新打开所有文件
# 缺点：如果重新生成了 JSONL 文件，需要重启 FastAPI 服务，程序才能重新加载数据。
KNOWLEDGE_RECORDS=load_records()

# 从知识库中收集所有产品名称。
# 按名称长度从长到短排序，避免短名称优先匹配造成误判。
PRODUCT_NAMES = sorted(
    {
        str(record.get("product", "")).strip()
        for record in KNOWLEDGE_RECORDS
        if str(record.get("product", "")).strip()
    },
    key=len,
    reverse=True,
)

# 产品别名词典：口语简称和产品特有部件词 -> 标准产品名。
# 动机：评测发现"鼠标用几号电池"无法命中产品名"蓝牙激光鼠标"，
# "冷藏室的温度怎么调节"无法命中"冰箱"，导致产品硬过滤失效，
# 跨产品记录混入上下文。命中别名与命中产品名同等生效。
# 注意：别名词是启发式，命中后走硬过滤；若问题同时提到多个产品，
# 仍按"标准产品名优先、别名兜底"的顺序取第一个命中。
PRODUCT_ALIASES = {
    "vr": "VR头显",
    "头显": "VR头显",
    "鼠标": "蓝牙激光鼠标",
    "键盘": "功能键盘",
    "手环": "健身追踪器",
    "表带": "健身追踪器",
    "手表": "健身追踪器",
    "温控器": "可编程温控器",
    "净化器": "空气净化器",
    "工学椅": "人体工学椅",
    "电竞椅": "人体工学椅",
    "电动车": "儿童电动摩托车",
    "冷藏室": "冰箱",
    "冷冻室": "冰箱",
    "水上摩托": "摩托艇",
    "发电机组": "发电机",
    "蒸汽拖把": "蒸汽清洁机",
    "清洁机": "蒸汽清洁机",
    "健身车": "健身单车",
    "单车": "健身单车",
}


# 硬过滤后仍保留部件词，用来区分同一手册的不同章节。
PART_ALIASES = {"表带", "冷藏室", "冷冻室"}


def detect_product(query: str) -> str | None:
    """从用户问题中识别明确提到或通过别名指代的产品。"""
    clean_query = query.strip().lower()

    if not clean_query:
        return None

    # 标准产品名优先匹配（长名在前），避免"蓝牙激光鼠标"被别名"鼠标"抢先。
    for product in PRODUCT_NAMES:
        if product.lower() in clean_query:
            return product
    # 问题里没有标准产品名时，再尝试别名映射。
    for alias, product in PRODUCT_ALIASES.items():
        if alias in clean_query:
            return product
    # 都没有命中，返回None
    return None

def retrieve(query:str,window_size:int=2,)->list[dict[str,Any]]:
    """对外提供的完整检索入口"""
    
    direct_matches=search_records(KNOWLEDGE_RECORDS,query,)
    expand_matches=expand_neighbors(KNOWLEDGE_RECORDS,direct_matches,window_size,)
    
    return expand_matches

if __name__=="__main__":
    test_question="DCB107充电器的指示灯分别代表什么意思？"
    results=retrieve(test_question)
    
    print("知识库总记录数：",len(KNOWLEDGE_RECORDS))
    print("检索结果数：",len(results))
    
    for record in results:
        print("\n--------------------")
        print("chunk_id:",record["chunk_id"])
        print("image_ids:",record["image_ids"])
        print("source:",record["source"])
