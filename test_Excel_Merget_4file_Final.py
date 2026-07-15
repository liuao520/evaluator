import os
import json
import pandas as pd
from typing import Any, Dict, List, Literal, Optional, Tuple

from openai import OpenAI
from rapidfuzz import process, fuzz
from datetime import datetime
TODAY_TAG =  f"{datetime.now().month}_{datetime.now().day}"#"12_10"
LOG_DIR  = f"{TODAY_TAG}_项目报告"
 
MD_DIR_online = os.path.join(LOG_DIR, f"{TODAY_TAG}_online_大纲") 
MD_DIR_deeptest = os.path.join(LOG_DIR, f"{TODAY_TAG}_deeptest_大纲") 
A_input_dir = os.path.join(MD_DIR_deeptest, "output.xlsx")
B_input_dir = os.path.join(MD_DIR_online, "output.xlsx")
citation_excel_test_path = os.path.join(MD_DIR_deeptest, "citations_verification_validity.xlsx")#r"D:\Desktop\liuhao\evaluator\12_2_项目报告\12_2_deeptest_大纲\citations_verification_validity.xlsx" # 假设的路径，请替换为真实路径
citation_excel_prod_path = os.path.join(MD_DIR_online, "citations_verification_validity.xlsx")#r"D:\Desktop\liuhao\evaluator\12_2_项目报告\12_2_online_大纲\citations_verification_validity.xlsx" 
out_excel_path = os.path.join(LOG_DIR, f"{TODAY_TAG}_评测结果汇总.xlsx") #r"D:\Desktop\liuhao\evaluator\12_2_项目报告\12_2_评测结果汇总.xlsx"


def _build_llm_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/")
    )
 
def _to_clean_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()
 
def _make_llm_payload(row: pd.Series, id_col: str) -> Dict[str, str]:
    question = _to_clean_str(row.get(id_col, ""))
    a_score = _to_clean_str(row.get("score_A", ""))
    a_summary = _to_clean_str(row.get("summary_A", ""))
    a_length = _to_clean_str(row.get("length_A", ""))
    b_score = _to_clean_str(row.get("score_B", ""))
    b_summary = _to_clean_str(row.get("summary_B", ""))
    b_length = _to_clean_str(row.get("length_B", ""))
    return {
        "question": question,
        "aspect_A": {
            "label": "测试",
            "score": a_score,
            "summary": a_summary,
            "length": a_length,
        },
        "aspect_B": {
            "label": "线上",
            "score": b_score,
            "summary": b_summary,
            "length": b_length,
        },
    }


_LLM_SECTION_LABELS = {
    "content_depth": {
        "test_highlights": "测试亮点",
        "production_highlights": "线上亮点",
        "comparison": "差异分析",
    },
    "readability": {
        "test_highlights": "测试可读性",
        "production_highlights": "线上可读性",
        "comparison": "对比结论",
    },
    "timeliness": {
        "issue": "问题表现",
        "impact": "影响",
        "judgement": "合理性评估",
    },
}

LLM_STRUCTURED_COLUMN_DEFS = [
    ("llm_总体判断", lambda data: _to_clean_str(data.get("overall_conclusion", ""))),
    (
        "llm_内容深度对比",
        lambda data: _format_section(
            data.get("content_depth") if isinstance(data.get("content_depth"), dict) else {},
            _LLM_SECTION_LABELS["content_depth"],
        ),
    ),
    (
        "llm_可读性对比",
        lambda data: _format_section(
            data.get("readability") if isinstance(data.get("readability"), dict) else {},
            _LLM_SECTION_LABELS["readability"],
        ),
    ),
    (
        "llm_时间有效性分析",
        lambda data: _format_section(
            data.get("timeliness_validity") if isinstance(data.get("timeliness_validity"), dict) else {},
            _LLM_SECTION_LABELS["timeliness"],
        ),
    ),
    (
        "llm_问题原因",
        lambda data: _format_issue_list(data.get("issue_analysis")),
    ),
    (
        "llm_行动建议",
        lambda data: _format_recommendations(data.get("action_recommendations")),
    ),
    ("llm_最终建议概览", lambda data: _to_clean_str(data.get("final_summary", ""))),
]

_CITATION_NUMERIC_COLS = {
    "total_citations",
    "reachable_and_matched",
    "avg_score",
    "pass_ratio",
}


def _strip_code_fence(text: str) -> str:
    candidate = _to_clean_str(text)
    if candidate.startswith("```"):
        candidate = candidate[3:]
        candidate = candidate.lstrip()
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
        fence_idx = candidate.rfind("```")
        if fence_idx != -1:
            candidate = candidate[:fence_idx]
        candidate = candidate.strip()
    return candidate


def _parse_llm_json_text(raw_text: str) -> Dict[str, Any]:
    cleaned = _strip_code_fence(raw_text)
    if not cleaned:
        return {}
    try:
        return json.loads(cleaned)
    except Exception:
        return {}


def _format_section(section: Dict[str, Any], label_map: Dict[str, str]) -> str:
    if not isinstance(section, dict):
        return ""
    parts: List[str] = []
    for key, label in label_map.items():
        val = _to_clean_str(section.get(key, ""))
        if val:
            parts.append(f"{label}: {val}")
    return " | ".join(parts)


def _format_issue_list(items: Any) -> str:
    if not isinstance(items, list):
        return ""
    parts: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = _to_clean_str(item.get("title", ""))
        detail = _to_clean_str(item.get("detail", ""))
        impact = _to_clean_str(item.get("impact", ""))
        chunk = "；".join([piece for piece in [title, detail, impact] if piece])
        if chunk:
            parts.append(chunk)
    return " | ".join(parts)


def _format_recommendations(items: Any) -> str:
    if not isinstance(items, list):
        return ""
    formatted: List[str] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        title = _to_clean_str(item.get("title", ""))
        analysis = _to_clean_str(item.get("analysis", ""))
        action = _to_clean_str(item.get("action", ""))
        priority = _to_clean_str(item.get("priority", ""))
        segments = [seg for seg in [title, analysis, action, priority] if seg]
        if segments:
            formatted.append(f"{idx}. " + "；".join(segments))
    return " | ".join(formatted)


def _extract_structured_summary(raw_text: str) -> Dict[str, str]:
    parsed = _parse_llm_json_text(raw_text)
    if not isinstance(parsed, dict):
        return {}
    values: Dict[str, str] = {}
    for col, extractor in LLM_STRUCTURED_COLUMN_DEFS:
        try:
            value = extractor(parsed)
        except Exception:
            value = ""
        values[col] = _to_clean_str(value)
    return values


def _ensure_unique_column(base_name: str, existing: set) -> str:
    name = base_name
    suffix = 1
    while name in existing:
        suffix += 1
        name = f"{base_name}_{suffix}"
    existing.add(name)
    return name


def _attach_citation_summary(
    df: pd.DataFrame,
    citation_summary: pd.DataFrame,
    id_col: str,
    threshold: int,
    tag: str = "",  # 新增：用于区分是“测试”还是“生产”
) -> Tuple[pd.DataFrame, List[str]]:
    if df.empty or citation_summary is None or citation_summary.empty or id_col not in df.columns:
        return df, []

    summary_df = citation_summary.copy()
    summary_df = summary_df.drop_duplicates(subset=["name_id"], keep="first")
    summary_df["name_id"] = summary_df["name_id"].astype(str).fillna("")
    summary_keys = summary_df["name_id"].tolist()
    summary_lookup = summary_df.set_index("name_id").to_dict("index")

    # 预生成列名映射，统一加前缀（区别测试/生产），冲突则自动重命名
    existing_cols = set(df.columns)
    col_map: Dict[str, str] = {}
    
    # 如果 tag 不为空，加到列名中间，例如 citation_测试_total_citations
    prefix_middle = f"_{tag}" if tag else ""
    
    for col in summary_df.columns:
        if col == "name_id":
            continue
        # 修改命名逻辑：citation_{tag}_{原始列名}
        prefixed = f"citation{prefix_middle}_{col}"
        unique_name = _ensure_unique_column(prefixed, existing_cols)
        col_map[col] = unique_name

    matched_records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        question = _to_clean_str(row.get(id_col, ""))
        record = {alias: "" for alias in col_map.values()}
        if question:
            match = process.extractOne(
                question,
                summary_keys,
                scorer=fuzz.token_sort_ratio
            )
            if match and match[1] >= threshold:
                summary_values = summary_lookup.get(match[0], {})
                for orig, alias in col_map.items():
                    record[alias] = summary_values.get(orig, "")
        matched_records.append(record)

    if not matched_records:
        return df, []

    citation_df = pd.DataFrame(matched_records)
    df_with_citation = pd.concat([df.reset_index(drop=True), citation_df], axis=1)
    return df_with_citation, list(col_map.values())

def _llm_compare_row(client: OpenAI, row: pd.Series, id_col: str) -> str:
    payload = _make_llm_payload(row, id_col)
    if not payload["question"]:
        return ""

    # 如果两侧数据都为空，则无需调用模型
    a_data = payload["aspect_A"]
    b_data = payload["aspect_B"]
    if not (a_data["score"] or a_data["summary"] or b_data["score"] or b_data["summary"]):
        return ""

    system_msg = (
        "你是一名资深写作质量与产品体验评审专家，请严格比较同一问题在“测试(线下)”与“线上(生产)”场景的表现，"
        "重点围绕【报告内容与深度】【可读性】【问题与内容的时间有效性】做对比，给出总体判断与行动建议。"
        "输出要求：先给一句总体结论，然后分条描述测试 vs 线上在内容深度和可读性上的亮点/不足，单独分析时间有效性是否合理，"
        "最后给出面向未来的建议（包含原因+建议动作）。保持中文、条理清晰，可使用小标题，但不需要 JSON。"
    )

    user_msg = json.dumps(payload, ensure_ascii=False)
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return f"LLM生成失败: {e}"
def _llm_dataset_summary(client: OpenAI, llm_texts: pd.Series) -> str:
    """
    将若干行的 llm_summary 作为输入，调用模型返回整个样本的共性总结（优点/缺点/深入分析/建议）。
    为避免传输过大内容，做简单长度限制（保留前 N 个摘要或截断）。
    """
    # 只保留非空条目
    texts = [t for t in llm_texts.astype(str).tolist() if t and not pd.isna(t)]
    if not texts:
        return ""

    # 限制：若文本过多，则只取前 200 条；每条取前 2000 字符，避免超长
    max_items = 200
    truncated_items = [t[:2000] for t in texts[:max_items]]
    combined = "\n\n---\n\n".join(truncated_items)

    schema_hint = {
        "overall_conclusion": "一句话总体判断，凸显优势或风险",
        "content_depth": {
            "test_highlights": "测试侧整体内容深度/逻辑表现",
            "production_highlights": "线上侧整体内容深度/逻辑表现",
            "comparison": "关键差异与原因"
        },
        "readability": {
            "test_highlights": "测试侧可读性整体表现",
            "production_highlights": "线上侧可读性整体表现",
            "comparison": "差异与体验影响"
        },
        "timeliness_validity": {
            "issue": "常见的时间有效性/时效问题",
            "impact": "对用户或业务的影响",
            "judgement": "整体评估（合理/需修正）"
        },
        "issue_analysis": [
            {"title": "问题类型", "detail": "根因分析", "impact": "影响描述"}
        ],
        "action_recommendations": [
            {"title": "建议标题", "analysis": "洞察/原因", "action": "推荐动作", "priority": "高/中/低"}
        ],
        "final_summary": "再次收束三条最优先建议"
    }

    system_msg = (
        "你是一名资深数据洞察与写作评审专家。下面提供若干条逐题评述（以“---”分隔），"
        "请围绕【报告内容与深度】【可读性表现】【问题与内容的时间有效性】三个维度提炼整体共性，"
        "并补充关键问题原因及行动建议。务必按照以下 JSON 结构输出，禁止额外文字或代码块标记："
        f"{json.dumps(schema_hint, ensure_ascii=False)}"
    )
    user_msg = combined

    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=1500,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return f"LLM生成失败: {e}"

def _normalize_summary_cols(df: pd.DataFrame) -> pd.Series:
    if all(col in df.columns for col in ["strengths", "weaknesses", "suggestions"]):
        s = {
            "strengths": df["strengths"].fillna("").astype(str),
            "weaknesses": df["weaknesses"].fillna("").astype(str),
            "suggestions": df["suggestions"].fillna("").astype(str),
        }
        return pd.Series([
            json.dumps({"strengths": a, "weaknesses": b, "suggestions": c}, ensure_ascii=False, separators=(",", ":"))
            for a, b, c in zip(s["strengths"], s["weaknesses"], s["suggestions"])
        ], index=df.index)
    elif "summary" in df.columns:
        def to_json_str(x):
            if pd.isna(x):
                return ""
            if isinstance(x, (dict, list)):
                return json.dumps(x, ensure_ascii=False, separators=(",", ":"))
            xs = str(x).strip()
            if (xs.startswith("{") and xs.endswith("}")) or (xs.startswith("[") and xs.endswith("]")):
                try:
                    return json.dumps(json.loads(xs), ensure_ascii=False, separators=(",", ":"))
                except Exception:
                    return xs
            return xs
        return df["summary"].apply(to_json_str)
    else:
        return pd.Series([""] * len(df), index=df.index)

def _as_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")

def _add_stat_row(df: pd.DataFrame, id_col: str, label: str, score_cols: list, stat: str) -> pd.DataFrame:
    row = {col: "" for col in df.columns}
    row[id_col] = label
    for col in score_cols:
        s = _as_numeric(df[col])
        if s.notna().any():
            if   stat == "mean":   val = s.mean(skipna=True)
            elif stat == "median": val = s.median(skipna=True)
            elif stat == "max":    val = s.max(skipna=True)
            elif stat == "min":    val = s.min(skipna=True)
            else:                  val = None
            row[col] = round(float(val), 2) if val is not None else ""
        else:
            row[col] = ""
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)

def _bin_counts_str(series: pd.Series) -> str:
    s = _as_numeric(series).dropna()
    if s.empty:
        return "<60=0; 60-70=0; 70-80=0; 80-90=0; 90-100=0"
    c1 = (s < 60).sum()
    c2 = ((s >= 60) & (s < 70)).sum()
    c3 = ((s >= 70) & (s < 80)).sum()
    c4 = ((s >= 80) & (s < 90)).sum()
    c5 = ((s >= 90) & (s <= 100)).sum()
    return f"<60={int(c1)}; 60-70={int(c2)}; 70-80={int(c3)}; 80-90={int(c4)}; 90-100={int(c5)}"

def _add_distribution_row(df: pd.DataFrame, id_col: str, label: str, score_cols: list) -> pd.DataFrame:
    row = {col: "" for col in df.columns}
    row[id_col] = label
    for col in score_cols:
        row[col] = _bin_counts_str(df[col])
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)

def merge_scores_excels(
    excel_map: Dict[str, str],
    output_xlsx: str,
    join: Literal["outer", "inner"] = "outer",
    id_col: str = "file",
    keep_order_by: Literal["first", "alpha", "none"] = "first",
    add_mean: bool = True,
    add_median: bool = True,
    add_max: bool = True,
    add_min: bool = True,
    add_distribution: bool = True,
    label_mean: str = "平均值",
    label_median: str = "中位数",
    label_max: str = "最大值",
    label_min: str = "最小值",
    label_distribution: str = "分布(计数)",
    citation_excel_test: Optional[str] = None, # 新增：测试引用文件
    citation_excel_prod: Optional[str] = None, # 重命名（原 citation_excel）：生产引用文件
    citation_match_threshold: int = 80,
) -> str:
    if not excel_map:
        raise ValueError("excel_map 不能为空")

    merged = None
    first_files_order = None

    for i, (label, path) in enumerate(excel_map.items(), start=1):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"找不到Excel: {path}")

        df = pd.read_excel(path)
        if id_col not in df.columns:
            raise ValueError(f"{path} 缺少标识列 '{id_col}'")

        # ====== 新增：在合并前做“未命名报告 + >100” 过滤 ======
        score_series = _as_numeric(df.get("total_score"))
        # 保留条件：file 不是“未命名报告” 且 (score 为 NaN 或 <= 100)
        keep_mask = (df[id_col].astype(str) != "未命名报告") & (score_series.isna() | (score_series <= 100))
        df = df.loc[keep_mask].copy()
        # 若全部被过滤，继续也不会报错，只是该来源没有行

        if i == 1 and keep_order_by == "first":
            first_files_order = df[id_col].astype(str).tolist()

        if "total_score" not in df.columns:
            raise ValueError(f"{path} 缺少列 'total_score'")
        score_col = df["total_score"]
        summary_col = _normalize_summary_cols(df)
        length_col = df.get("length", "")
        session_id_col = df.get("session_id", "").astype(str)
        part = pd.DataFrame({
            id_col: df[id_col].astype(str),
            f"sessionid_{label}": session_id_col,
            f"score_{label}": score_col, 
            f"length_{label}": length_col,
            f"summary_{label}": summary_col,
        })

        if merged is None:
            merged = part
        else:
            how = "outer" if join == "outer" else "inner"
            merged = pd.merge(merged, part, on=id_col, how=how)

    # ====== 兜底：合并后再过滤一次（任一 score_* > 100 的整行丢弃；以及 file 为“未命名报告”的行）======
    if merged is None:
        merged = pd.DataFrame(columns=[id_col])  # 保底

    # 去掉 file == 未命名报告
    merged = merged[merged[id_col].astype(str) != "未命名报告"].copy()

    # 去掉任一 score_* > 100 的行
    score_cols = [c for c in merged.columns if c.startswith("score_")]

    if score_cols:
        gt_100_mask = pd.DataFrame({c: _as_numeric(merged[c]) > 100 for c in score_cols}).any(axis=1)
        merged = merged.loc[~gt_100_mask].copy()

    # ====== 处理引用验证数据 (现在分测试和生产两个) ======
    all_citation_columns: List[str] = []
    
    # 1. 处理测试（Test）的引用文件
    citation_details_test: Optional[pd.DataFrame] = None
    if citation_excel_test:
        if not os.path.isfile(citation_excel_test):
            raise FileNotFoundError(f"找不到测试引用Excel: {citation_excel_test}")
        try:
            summary_test = pd.read_excel(citation_excel_test, sheet_name="summary")
            citation_details_test = pd.read_excel(citation_excel_test, sheet_name="details")
            
            merged, cols_test = _attach_citation_summary(
                merged,
                summary_test,
                id_col=id_col,
                threshold=citation_match_threshold,
                tag="测试" # 加标签，避免列名冲突
            )
            all_citation_columns.extend(cols_test)
        except Exception as e:
            print(f"警告：读取测试引用文件失败 {e}")

    # 2. 处理生产（Prod）的引用文件
    citation_details_prod: Optional[pd.DataFrame] = None
    if citation_excel_prod:
        if not os.path.isfile(citation_excel_prod):
            raise FileNotFoundError(f"找不到生产引用Excel: {citation_excel_prod}")
        try:
            summary_prod = pd.read_excel(citation_excel_prod, sheet_name="summary")
            citation_details_prod = pd.read_excel(citation_excel_prod, sheet_name="details")
            
            merged, cols_prod = _attach_citation_summary(
                merged,
                summary_prod,
                id_col=id_col,
                threshold=citation_match_threshold,
                tag="生产" # 加标签，避免列名冲突
            )
            all_citation_columns.extend(cols_prod)
        except Exception as e:
             print(f"警告：读取生产引用文件失败 {e}")


    # ====== 基于行数据生成大模型对比总结 ======
    if "score_A" in merged.columns and "score_B" in merged.columns:
        llm_client = _build_llm_client()
        merged["llm_summary"] = merged.apply(lambda r: _llm_compare_row(llm_client, r, id_col), axis=1)
    else:
        merged["llm_summary"] = ""

    # ====== 根据 length 筛选出两个 length 都低于 1000 的行，单独保存，不参与统计 ======
    low_mask = pd.Series(False, index=merged.index)
    # 仅在同时存在 length_A 和 length_B 时才做该筛选
    if "length_A" in merged.columns and "length_B" in merged.columns:
        la = _as_numeric(merged["length_A"]).fillna(0)
        lb = _as_numeric(merged["length_B"]).fillna(0)
        low_mask = (la < 1000) & (lb < 1000)

    low_length_df = merged.loc[low_mask].copy()
    main_df = merged.loc[~low_mask].copy()  # 用于后续统计/分布计算

    # 排序（基于 main_df 的顺序）
    if keep_order_by == "first" and first_files_order:
        order_map = {k: i for i, k in enumerate(first_files_order)}
        main_df = main_df.sort_values(by=id_col, key=lambda s: s.map(order_map).fillna(len(order_map)))
        # low_length_df 保持出现顺序，不额外排序
    elif keep_order_by == "alpha":
        main_df = main_df.sort_values(by=id_col, kind="mergesort")
 

    # 统计行
    score_cols = [c for c in main_df.columns if c.startswith("score_")]
    # 筛选出需要统计的引用列（包括测试和生产的，只要后缀匹配即可）
    citation_numeric_cols = [
        col for col in all_citation_columns
        if any(col.lower().endswith(num_col.lower()) for num_col in _CITATION_NUMERIC_COLS)
    ]
    stat_cols = score_cols + citation_numeric_cols

    # ① 先基于“纯数据行”预计算分布行（此时 merged 里还没有统计行）
    dist_row = None
    if add_distribution and score_cols:
        dist_row = {col: "" for col in main_df.columns}
        dist_row[id_col] = label_distribution
        for col in score_cols:
            dist_row[col] = _bin_counts_str(main_df[col])

    # ② 追加统计行（这些行不会被算进分布，因为分布已在上一步预计算）
    stat_target_cols = stat_cols if stat_cols else score_cols
    if add_mean and stat_target_cols:
        main_df = _add_stat_row(main_df, id_col, label_mean, stat_target_cols, "mean")
    if add_median and stat_target_cols:
        main_df = _add_stat_row(main_df, id_col, label_median, stat_target_cols, "median")
    if add_max and stat_target_cols:
        main_df = _add_stat_row(main_df, id_col, label_max, stat_target_cols, "max")
    if add_min and stat_target_cols:
        main_df = _add_stat_row(main_df, id_col, label_min, stat_target_cols, "min")

    # ③ 最后把预计算好的分布行追加到表末尾
    if dist_row is not None:
        merged = pd.concat([merged, pd.DataFrame([dist_row])], ignore_index=True)

    # ====== 调用模型对整个样本（使用每行的 llm_summary）做一次汇总性总结 ======
    dataset_summary_text = ""
    dataset_structured_values: Dict[str, str] = {}
    try:
        if "llm_summary" in merged.columns:
            llm_client = _build_llm_client()
            dataset_summary_text = _llm_dataset_summary(llm_client, merged["llm_summary"])
            dataset_structured_values = _extract_structured_summary(dataset_summary_text)
    except Exception as e:
        dataset_summary_text = f"Dataset LLM 生成失败: {e}"
        
    # ====== 最终输出前：把列名重命名（只改最终导出的列名，不影响前面的计算） ======
    # 映射 A->测试, B->生产
    rename_map = {}
    for suf in ["sessionid", "score", "summary", "length"]:
        if f"{suf}_A" in main_df.columns:
            rename_map[f"{suf}_A"] = f"{suf}_测试"
        if f"{suf}_B" in main_df.columns:
            rename_map[f"{suf}_B"] = f"{suf}_生产"
        if f"{suf}_A" in low_length_df.columns:
            # 低长度表也一并改名，便于查看
            rename_map.setdefault(f"{suf}_A", f"{suf}_测试")
        if f"{suf}_B" in low_length_df.columns:
            rename_map.setdefault(f"{suf}_B", f"{suf}_生产")
            
    main_out = main_df.copy().rename(columns=rename_map)
    low_out = low_length_df.copy().rename(columns=rename_map)         
    # ====== 写出为多 sheet 的 Excel：main sheet、low_length sheet ======
    os.makedirs(os.path.dirname(output_xlsx) or ".", exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        main_out_with_summary = main_out.copy()
        
        # 确保 llm_summary 列存在
        if "llm_summary" not in main_out_with_summary.columns:
            main_out_with_summary["llm_summary"] = ""
        
        # 将 dataset_summary_text 的 JSON 解析结果按行追加
        if dataset_summary_text and dataset_structured_values:
            summary_rows = []
            for col_label, value in dataset_structured_values.items():
                if value and value.strip():
                    # 移除 "llm_" 前缀作为显示标签
                    display_label = col_label.replace("llm_", "")
                    row_data = {col: "" for col in main_out_with_summary.columns}
                    row_data[id_col] = f"整体总结-{display_label}"
                    target_col_name = f"summary_测试"   #请注意：这里是结果放的位置 
                    row_data[target_col_name] = value
                    summary_rows.append(row_data)
            
            if summary_rows:
                summary_df = pd.DataFrame(summary_rows)
                main_out_with_summary = pd.concat([main_out_with_summary, summary_df], ignore_index=True)

        main_out_with_summary.to_excel(writer, sheet_name="merged", index=False)
        low_out.to_excel(writer, sheet_name="low_length", index=False)
        
        # 分别写出测试和生产的引用详情
        if citation_details_test is not None:
            citation_details_test.to_excel(writer, sheet_name="citation_details_测试", index=False)
        
        if citation_details_prod is not None:
            citation_details_prod.to_excel(writer, sheet_name="citation_details_生产", index=False)
            
    return os.path.abspath(output_xlsx)

if __name__ == "__main__":
    excel_map = {#D:\Desktop\liuhao\evaluator\11_18_项目报告\11_18_online_大纲
        "A": A_input_dir,#r"D:\Desktop\liuhao\evaluator\12_2_项目报告\12_2_deeptest_大纲\output.xlsx", #测试
        "B": B_input_dir#r"D:\Desktop\liuhao\evaluator\12_2_项目报告\12_2_online_大纲\output.xlsx", #生产 
    }
    
   
    out_path = merge_scores_excels(
        excel_map=excel_map,
        output_xlsx=out_excel_path,
        join="inner",        # 或 "inner"
        id_col="question",
        keep_order_by="first", # 用第一个Excel的行顺序作为最终顺序
        add_mean=True,
        add_median=True,
        add_max=True,
        add_min=True,
        add_distribution=True,
        citation_excel_test=citation_excel_test_path, # 传入测试引用
        citation_excel_prod=citation_excel_prod_path, # 传入生产引用
        citation_match_threshold=80,
    )
    print("✅ 汇总完成：", out_path)