# evaluate_md_batch.py
# -*- coding: utf-8 -*-
"""
批量评测 Markdown/MDX 结构质量
"""
from collections import Counter
import os, re, json
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional

# ★★★ 引入公共模块 ★★★
import common_utils

# 获取配置 (tag="metrics" 会自动设定 metrics 的输出目录)
TODAY_TAG, LOG_DIR, INPUT_DIR, OUTPUT_DIR = common_utils.get_config("metrics")

# ========================= 结构计量可调参数（基础） =========================
MIN_SENT_LEN = 8               
LIST_MIN_ITEMS = 3             
LIST_ITEM_MIN_LEN = 8          
ORPHAN_SENT_MIN = 2            
ORPHAN_SPECIAL_SENT_MIN = 1    
ORPHAN_SPECIAL_CHAR_MIN = 30   

SPECIAL_TITLES = ("摘要", "结论", "结语", "定义", "术语", "致谢", "前言", "引言", "概述")
PLACEHOLDER_PATTERNS = (
    r"^\s*(见附录|略|如下|待补充|TBD|TODO|—+|--+|\.\.\.)\s*$",
    r"^\s*!\[.*?\]\(.*?\)\s*$",                             
    r"^\s*(?:https?://\S+|\[.*?\]\(https?://\S+\))\s*$",    
)
CHAR_KEEP_REGEX = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")

# ========================= Section 数据结构与辅助函数 =========================
@dataclass
class Section:
    level: int
    title: str
    start_line: int
    end_line: Optional[int] = None
    body_lines: List[str] = field(default_factory=list)
    sentence_count: int = 0
    char_count: int = 0
    list_items: int = 0
    has_info_list: bool = False
    has_body: bool = False
    is_orphan: bool = False
    is_hollow: bool = False
    is_special: bool = False

_BODY_MARKERS_EXACT = {"正文", "正文如下", "报告正文", "报告正文如下"}
_BODY_MARKERS = (r"报告正文如下", r"报告正文", r"正文如下", r"正文")
_OUTLINE_HINTS = (r"大纲目录", r"大纲", r"目录", r"用户的问题为")

def _strip_decor(s: str) -> str:
    return re.sub(r"^[=\-\—\s]+|[=\-\—\s]+$", "", s.strip())

def _in_code_fence(lines: List[str], idx: int) -> bool:
    fence = "```"
    opened = 0
    for i, ln in enumerate(lines[:idx+1]):
        if ln.strip().startswith(fence):
            opened ^= 1
    return bool(opened)

def _yaml_front_span(lines: List[str]) -> Tuple[Optional[int], Optional[int]]:
    if lines and lines[0].strip() == "---":
        for j in range(1, min(len(lines), 500)):
            if lines[j].strip() == "---":
                return 0, j
    return None, None

def _is_field_kv_line(s: str) -> bool:
    if re.search(r"[:：]\s*\S", s): return True
    if re.search(r"[\"']\s*正文\s*[\"']", s): return True
    if re.search(r"<[^>]+>", s): return True
    return False

def _is_body_marker_line(raw: str) -> bool:
    s = _strip_decor(raw)
    if _is_field_kv_line(s): return False
    return s in _BODY_MARKERS_EXACT

def _find_body_marker_idx(lines: List[str], *, search_window: int = 120) -> Optional[int]:
    first_h1 = None
    for i, ln in enumerate(lines):
        if re.match(r"^\s*#\s+.+", ln):
            first_h1 = i
            break
    start_yaml, end_yaml = _yaml_front_span(lines)
    for i, ln in enumerate(lines[:min(len(lines), search_window)]):
        if start_yaml is not None and start_yaml <= i <= end_yaml: continue
        if _in_code_fence(lines, i): continue
        if first_h1 is not None and i > first_h1: break
        if _is_body_marker_line(ln): return i
    return None

def _find_line_idx(patterns: Tuple[str, ...], lines: List[str]) -> Optional[int]:
    pat = re.compile("|".join([rf"{p}" for p in patterns]), re.IGNORECASE)
    for i, ln in enumerate(lines):
        if pat.search(ln): return i
    return None

def preprocess_text(text: str, *, enable: bool = True) -> Tuple[str, Dict[str, Any]]:
    diag = {"enabled": bool(enable), "mode": "none", "removed_lines": 0}
    if not enable or not text: return text, diag
    lines = text.splitlines()
    marker_idx = _find_body_marker_idx(lines, search_window=120)
    if marker_idx is not None:
        kept = lines[marker_idx + 1 :]
        diag.update({"mode": "after_body_marker_strict", "removed_lines": marker_idx + 1})
        return "\n".join(kept), diag
    hint_idx = _find_line_idx(_OUTLINE_HINTS, lines)
    if hint_idx is not None:
        for j in range(hint_idx + 1, len(lines)):
            if re.match(r"^\s*#\s+.+", lines[j]):
                kept = lines[j:]
                diag.update({"mode": "from_first_h1_after_outline", "removed_lines": j})
                return "\n".join(kept), diag
    return text, diag
 
def _strip_non_text_len(s: str) -> int:
    if not s: return 0
    return sum(len(m.group(0)) for m in CHAR_KEEP_REGEX.finditer(s))

def _split_sentences(text: str) -> List[str]:
    chunks = re.split(r"[。！？；;.!?\n]+", text or "")
    return [c.strip() for c in chunks if _strip_non_text_len(c) >= MIN_SENT_LEN]

def _normalize_sentence(s: str) -> str:
    if not s: return ""
    tokens = [m.group(0).lower() for m in CHAR_KEEP_REGEX.finditer(s)]
    return " ".join(tokens)

def _extract_duplicate_groups_from_text(text: str) -> Dict[str, Any]:
    lines = text.splitlines()
    def _is_heading_line_1based(i: int) -> bool:
        return bool(_detect_heading(lines[i - 1]))
    non_heading_lines = [ln for i, ln in enumerate(lines, start=1)
                         if not _is_heading_line_1based(i) and not _is_placeholder_line(ln)]
    all_sentences = _split_sentences("\n".join(non_heading_lines))
    norm_sents = [_normalize_sentence(s) for s in all_sentences]
    norm_sents = [s for s in norm_sents if len(s) >= MIN_SENT_LEN]
    cnt = Counter(norm_sents)
    dup_groups = {s: c for s, c in cnt.items() if c >= 2}
    total_sentence_count = len(norm_sents)
    duplicate_group_count = len(dup_groups)
    duplicate_occurrence_total = sum(dup_groups.values())
    duplicate_redundant_count = sum(c - 1 for c in dup_groups.values())
    duplicate_ratio = round(duplicate_redundant_count / total_sentence_count, 4) if total_sentence_count else 0.0
    groups_sorted = [{"normalized": s, "count": c}
                     for s, c in sorted(dup_groups.items(), key=lambda kv: (-kv[1], kv[0]))]
    return {
        "total_sentences": total_sentence_count,
        "duplicate_group_count": int(duplicate_group_count),
        "duplicate_occurrence_total": int(duplicate_occurrence_total),
        "duplicate_redundant_count": int(duplicate_redundant_count),
        "duplicate_ratio": float(duplicate_ratio),
        "groups": groups_sorted
    }

def _is_placeholder_line(line: str) -> bool:
    for pat in PLACEHOLDER_PATTERNS:
        if re.match(pat, line or ""): return True
    return False

def _clip(v: int, min_clip: Optional[int], max_clip: Optional[int]) -> int:
    if min_clip is not None: v = max(min_clip, v)
    if max_clip is not None: v = min(max_clip, v)
    return v

def _detect_heading(line: str) -> Optional[Tuple[int, str]]:
    m = re.match(r"^\s*(#{1,6})\s+(.+?)\s*$", line or "")
    if m: return (len(m.group(1)), m.group(2).strip())
    if re.match(r"^\s*[一二三四五六七八九十百千]+\s*[、.．]\s*", line or ""):
        title = re.sub(r"^\s*[一二三四五六七八九十百千]+\s*[、.．]\s*", "", line or "").strip()
        return (2, title)
    if re.match(r"^\s*\d+\s*[、.．]\s*", line or ""):
        title = re.sub(r"^\s*\d+\s*[、.．]\s*", "", line or "").strip()
        return (2, title)
    if re.match(r"^\s*[（(][一二三四五六七八九十]+[)）]\s*", line or ""):
        title = re.sub(r"^\s*[（(][一二三四五六七八九十]+[)）]\s*", "", line or "").strip()
        return (3, title)
    if re.match(r"^\s*\d+\s*[)）]\s*", line or ""):
        title = re.sub(r"^\s*\d+\s*[)）]\s*", "", line or "").strip()
        return (3, title)
    if re.match(r"^\s*\d+\.\d+(\.\d+)*\s+", line or ""):
        title = re.sub(r"^\s*\d+\.\d+(\.\d+)*\s+", "", line or "").strip()
        depth = min(2 + line.count("."), 5)
        return (depth, title)
    return None

def _finalize_sections(
    lines: List[str], secs: List[Section], *,
    orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None
) -> None:
    for i, s in enumerate(secs):
        s_end = (secs[i + 1].start_line - 1) if i + 1 < len(secs) else len(lines)
        s.end_line = s_end
        s.body_lines = lines[s.start_line:s_end]
        _compute_section_stats(s, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)

def _compute_section_stats(
    s: Section, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None
) -> None:
    body_text = "\n".join(s.body_lines).strip()
    s.is_special = any(k in s.title for k in SPECIAL_TITLES)
    s.sentence_count = len(_split_sentences(body_text))
    s.char_count = _strip_non_text_len(body_text)
    list_items = []
    for ln in s.body_lines:
        if re.match(r"^\s*([-*+]|[0-9]+[.)]|[（(][一二三四五六七八九十0-9]+[)）])\s+", ln or ""):
            content = re.sub(r"^\s*([-*+]|[0-9]+[.)]|[（(][一二三四五六七八九十0-9]+[)）])\s+", "", ln or "")
            if _strip_non_text_len(content) >= LIST_ITEM_MIN_LEN: list_items.append(ln)
    s.list_items = len(list_items)
    s.has_info_list = s.list_items >= LIST_MIN_ITEMS
    non_empty_info_lines = [ln for ln in s.body_lines if _strip_non_text_len(ln) > 0 and not _is_placeholder_line(ln)]
    has_any_info = len(non_empty_info_lines) > 0
    s.has_body = (s.sentence_count > 0 or s.char_count >= MIN_SENT_LEN) or s.has_info_list
    s.is_hollow = (not has_any_info) or (s.char_count < MIN_SENT_LEN and not s.has_info_list)
    if s.is_special:
        s.is_orphan = not (s.sentence_count >= ORPHAN_SPECIAL_SENT_MIN or s.char_count >= ORPHAN_SPECIAL_CHAR_MIN or s.has_info_list)
    else:
        char_min = orphan_char_min_by_level.get(s.level, orphan_char_min) if orphan_char_min_by_level else orphan_char_min
        s.is_orphan = not ((s.sentence_count >= ORPHAN_SENT_MIN and s.char_count >= char_min) or s.has_info_list)

def parse_sections(
    text: str, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None
) -> List[Section]:
    lines = text.splitlines()
    secs: List[Section] = []
    for idx, line in enumerate(lines, start=1):
        h = _detect_heading(line)
        if h:
            level, title = h
            secs.append(Section(level=level, title=title, start_line=idx))
    _finalize_sections(lines, secs, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)
    return secs

def compute_structure_metrics(
    text: str, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None
) -> Dict[str, Any]:
    lines = text.splitlines()
    secs = parse_sections(text, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)
    if secs and secs[0].level == 1 and not secs[0].has_body:
        if all(_strip_non_text_len(ln) == 0 for ln in secs[0].body_lines): secs = secs[1:]
    total_headings = len(secs)
    def is_heading_line(i: int) -> bool: return bool(_detect_heading(lines[i - 1]))
    non_heading_lines = [ln for i, ln in enumerate(lines, start=1) if not is_heading_line(i) and not _is_placeholder_line(ln)]
    all_sentences = _split_sentences("\n".join(non_heading_lines))
    norm_sents = [_normalize_sentence(s) for s in all_sentences]
    norm_sents = [s for s in norm_sents if len(s) >= MIN_SENT_LEN] 
    cnt = Counter(norm_sents)
    dup_groups = {sent: c for sent, c in cnt.items() if c >= 2}
    duplicate_group_count = len(dup_groups)
    duplicate_occurrence_total = sum(dup_groups.values())
    duplicate_redundant_count = sum(c - 1 for c in dup_groups.values())
    total_sentence_count = len(norm_sents)
    duplicate_ratio = round(duplicate_redundant_count / total_sentence_count, 4) if total_sentence_count else 0.0
    TOP_N = 10
    top_duplicates = [{"normalized": s, "count": c} for s, c in sorted(dup_groups.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]]
    valid_text_len = 0
    for i, ln in enumerate(lines, start=1):
        if not is_heading_line(i) and not _is_placeholder_line(ln): valid_text_len += _strip_non_text_len(ln)
    dup_heading = 0
    seen_by_level: Dict[int, set] = {}
    for s in secs:
        bucket = seen_by_level.setdefault(s.level, set())
        key = s.title.strip()
        if key in bucket: dup_heading += 1
        else: bucket.add(key)
    has_child = [False] * total_headings
    for i in range(total_headings - 1):
        if secs[i + 1].level > secs[i].level: has_child[i] = True
    for i, s in enumerate(secs):
        if has_child[i] and not s.has_body:
            s.is_hollow = False
            s.is_orphan = False
    same_level_adjacent = 0
    multi_level_cascade = 0
    consecutive_headings_no_body = 0
    level_jump = 0
    i = 0
    while i < total_headings - 1:
        curr = secs[i]
        nxt  = secs[i + 1]
        allowed_single_ascend = (not curr.has_body) and (nxt.level == curr.level + 1)
        if (not curr.has_body) and (not allowed_single_ascend):
            consecutive_headings_no_body += 1
            if nxt.level == curr.level: same_level_adjacent += 1
        k = i
        asc_chain = 0
        while k < total_headings - 1:
            a = secs[k]
            b = secs[k + 1]
            if (not a.has_body) and (b.level == a.level + 1):
                asc_chain += 1
                k += 1
            else: break
        if asc_chain >= 2: multi_level_cascade += 1
        if (nxt.level - curr.level) > 1: level_jump += 1
        i += 1
    orphan_heading = sum(1 for s in secs if s.is_orphan)
    hollow_section = sum(1 for s in secs if s.is_hollow)
    affected_mask = [False] * total_headings
    for idx, s in enumerate(secs):
        if s.is_orphan or s.is_hollow: affected_mask[idx] = True
    for i in range(total_headings - 1):
        curr, nxt = secs[i], secs[i + 1]
        allowed_single_ascend = (not curr.has_body) and (nxt.level == curr.level + 1)
        if (not curr.has_body) and (not allowed_single_ascend): affected_mask[i] = True
    affected_sections = sum(1 for x in affected_mask if x)
    sequence_violations = same_level_adjacent + multi_level_cascade
    R = affected_sections / max(1, total_headings)
    sqi = max(0.0, 1.0 - R)
    intro_hit = any(re.search(r"(引言|前言|绪论|概述)", s.title) for s in secs)
    concl_hit = any(re.search(r"(结论|总结|结语|后记)", s.title) for s in secs)
    body_hit  = any((not re.search(r"(引言|前言|绪论|概述|结论|总结|结语|后记)", s.title)) and s.has_body for s in secs)
    missing_core = not (intro_hit and body_hit and concl_hit)
    details = {
        "orphan_sections": [{"idx": i + 1, "level": s.level, "title": s.title, "start_line": s.start_line, "sentences": s.sentence_count, "chars": s.char_count, "list_items": s.list_items} for i, s in enumerate(secs) if s.is_orphan],
        "hollow_sections": [{"idx": i + 1, "level": s.level, "title": s.title, "start_line": s.start_line} for i, s in enumerate(secs) if s.is_hollow],
        "same_level_adjacent_pairs": [{"left_idx": i + 1, "left_title": secs[i].title, "right_idx": i + 2, "right_title": secs[i + 1].title} for i in range(total_headings - 1) if (secs[i].level == secs[i + 1].level and not secs[i].has_body)],
        "level_jumps": [{"from_idx": i + 1, "from_level": secs[i].level, "to_idx": i + 2, "to_level": secs[i + 1].level} for i in range(total_headings - 1) if (secs[i + 1].level - secs[i].level > 1)],
    }
    DUP_BASELINE = 0.00
    DUP_MAX_PENALTY = 0.25
    dr = max(0.0, min(1.0, duplicate_ratio))
    if dr <= DUP_BASELINE: penalty = 0.0
    else: penalty = min(DUP_MAX_PENALTY, (dr - DUP_BASELINE) / (1.0 - DUP_BASELINE) * DUP_MAX_PENALTY)
    sqi = max(0.0, round(sqi * (1.0 - penalty), 4))
    R = round(1.0 - sqi, 4)
    return {
        "total_headings": total_headings, "dup_heading_count": dup_heading, "orphan_heading_count": orphan_heading, "hollow_section_count": hollow_section,
        "same_level_adjacent_count": same_level_adjacent, "multi_level_cascade_count": multi_level_cascade, "consecutive_headings_no_body_count": consecutive_headings_no_body,
        "duplicate_group_count": int(duplicate_group_count), "duplicate_occurrence_total": int(duplicate_occurrence_total), "duplicate_redundant_count": int(duplicate_redundant_count),
        "duplicate_ratio": float(duplicate_ratio), "duplicate_top_examples": top_duplicates, "level_jump_count": level_jump, "affected_sections": affected_sections,
        "sequence_violations": sequence_violations, "R": round(R, 4), "sqi": round(sqi, 4), "missing_core": bool(missing_core), "valid_text_len": int(valid_text_len), "details": details,
    }

# ========================= 稳健统计（估计 ORPHAN_CHAR_MIN） =========================
def _percentile(sorted_vals: List[int], p: float) -> float:
    if not sorted_vals: return 0.0
    p = max(0.0, min(1.0, float(p)))
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return float(sorted_vals[f]) if f == c else float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))

def _trimmed_mean(vals: List[int], trim_ratio: float = 0.10) -> float:
    n = len(vals)
    if n == 0: return 0.0
    vals = sorted(vals)
    k = int(n * trim_ratio)
    if n - 2 * k <= 0: return float(sum(vals)) / n
    core = vals[k: n - k]
    return float(sum(core)) / len(core)

def _quantiles(sorted_vals: List[int], ps=(0.1, 0.25, 0.5, 0.75, 0.9)) -> Dict[str, float]:
    return {f"p{int(p*100)}": round(_percentile(sorted_vals, p), 2) for p in ps}

def _parent_mask(sections: List[Section]) -> List[bool]:
    n = len(sections)
    mask = [False] * n
    for i in range(n - 1):
        if getattr(sections[i + 1], "level", 0) > getattr(sections[i], "level", 0): mask[i] = True
    return mask

def compute_orphan_char_min_from_sections(
    sections: List[Section], *, min_clip: Optional[int] = 120, max_clip: Optional[int] = 650,
    level_adjust: bool = True, exclude_parents: bool = True,
) -> Tuple[int, Optional[Dict[int, int]], Dict]:
    cand: List[int] = []
    per_level: Dict[int, List[int]] = {}
    total_sections = 0
    parents = _parent_mask(sections)
    parent_excluded = 0
    for idx, s in enumerate(sections):
        total_sections += 1
        if exclude_parents and parents[idx]:
            parent_excluded += 1
            continue
        if getattr(s, "is_special", False): continue
        if not getattr(s, "has_body", False): continue
        if getattr(s, "has_info_list", False): continue
        cc = int(getattr(s, "char_count", 0))
        cand.append(cc)
        per_level.setdefault(int(getattr(s, "level", 0)), []).append(cc)
    diagnostics = {"total_sections_scanned": total_sections, "candidate_sections_used": len(cand), "parent_exclusion_enabled": bool(exclude_parents), "parent_sections_excluded": parent_excluded}
    if not cand:
        base = 200
        base = _clip(base, min_clip, max_clip)
        thresholds = None
        if level_adjust:
            thresholds = {2: (base + 40), 3: base, 4: (base if min_clip is None else max(min_clip, base - 30)), 5: (base if min_clip is None else max(min_clip, base - 50)), 6: (base if min_clip is None else max(min_clip, base - 50))}
        diagnostics.update({"note": "候选样本为空，返回默认阈值（仅下限裁剪）。", "base_default": 200})
        return base, thresholds, diagnostics
    cand_sorted = sorted(cand)
    p25  = _percentile(cand_sorted, 0.25)
    tm10 = _trimmed_mean(cand_sorted, 0.10)
    base = int(round(0.5 * p25 + 0.5 * tm10))
    base = _clip(base, min_clip, max_clip)
    diagnostics.update({"pcts": _quantiles(cand_sorted), "p25": round(p25, 2), "trimmed_mean_10_10": round(tm10, 2), "base_threshold": base, "min_clip": min_clip, "max_clip": max_clip, "per_level_counts": {lvl: len(vals) for lvl, vals in per_level.items()}, "min_len": int(cand_sorted[0]), "max_len": int(cand_sorted[-1])})
    if not level_adjust: return base, None, diagnostics
    thresholds = {2: base + 40, 3: base, 4: (base if min_clip is None else max(min_clip, base - 30)), 5: (base if min_clip is None else max(min_clip, base - 50)), 6: (base if min_clip is None else max(min_clip, base - 50))}
    return base, thresholds, diagnostics

# ========================= 便捷入口（文本 / 目录） =========================
def _read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def parse_sections_with_defaults(text: str) -> List[Section]:
    tmp_threshold = 50
    return parse_sections(text, orphan_char_min=tmp_threshold, orphan_char_min_by_level=None)

def compute_orphan_char_min_from_dir(
    input_dir: str, *, recursive: bool = True, min_clip: Optional[int] = 120, max_clip: Optional[int] = 650,
    level_adjust: bool = True, exclude_parents: bool = True,
) -> Dict[str, Any]:
    if not os.path.isdir(input_dir): raise FileNotFoundError(f"目录不存在：{input_dir}")
    
    # ★★★ 使用 common_utils 获取文件列表 ★★★
    source_entries = common_utils.discover_files(input_dir, recursive)
    
    if not source_entries: raise ValueError("该目录下未找到可用的文本文件")
    all_sections: List[Section] = []
    ok, fail = 0, 0
    for entry in source_entries:
        p = entry["path"]
        try:
            text = _read_file(p)
            text, _diag_pp = preprocess_text(text, enable=True)
            secs = parse_sections_with_defaults(text)
            all_sections.extend(secs)
            ok += 1
        except Exception: fail += 1
    base, thresholds, diag = compute_orphan_char_min_from_sections(all_sections, min_clip=min_clip, max_clip=max_clip, level_adjust=level_adjust, exclude_parents=exclude_parents)
    return {"base": base, "by_level": thresholds, "diagnostics": {**diag, "files_ok": ok, "files_failed": fail}}

def evaluate_md_file(
    path: str, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None
) -> Dict[str, Any]:
    text = _read_file(path)
    text, pp_diag = preprocess_text(text, enable=True)
    duplicates = _extract_duplicate_groups_from_text(text)
    metrics = compute_structure_metrics(text, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)
    return {"file": os.path.basename(path), "path": path, "orphan_char_min_used": orphan_char_min, "orphan_char_min_by_level": orphan_char_min_by_level, "metrics": metrics, "duplicates": duplicates}

def evaluate_md_dir(
    input_dir: str, *, recursive: bool = True, min_clip: Optional[int] = 30, max_clip: Optional[int] = 650,
    level_adjust: bool = True, exclude_parents: bool = True, output_dir: Optional[str] = None,
    fixed_orphan_char_min: Optional[int] = None, fixed_orphan_char_min_by_level: Optional[Dict[int, int]] = None,
    skip_estimation: bool = False,
) -> Dict[str, Any]:
    # 1) 阈值获取
    thresholds_estimated = None
    if skip_estimation:
        if fixed_orphan_char_min is None and fixed_orphan_char_min_by_level is None:
            raise ValueError("skip_estimation=True 时必须提供 fixed_orphan_char_min 或 fixed_orphan_char_min_by_level")
        thresholds_estimated = {"base": fixed_orphan_char_min, "by_level": fixed_orphan_char_min_by_level, "diagnostics": {"note": "估计流程已跳过（skip_estimation=True），使用固定阈值。", "min_clip": min_clip, "max_clip": max_clip}}
    else:
        thresholds_estimated = compute_orphan_char_min_from_dir(input_dir, recursive=recursive, min_clip=min_clip, max_clip=max_clip, level_adjust=level_adjust, exclude_parents=exclude_parents)

    # 2) 计算"实际生效"的阈值
    base_used = thresholds_estimated.get("base")
    by_level_used = thresholds_estimated.get("by_level")
    if fixed_orphan_char_min is not None: base_used = fixed_orphan_char_min
    if fixed_orphan_char_min_by_level is not None: by_level_used = fixed_orphan_char_min_by_level
    print(f"by_level_used-------------------------------: {input_dir}")

    # 3) 逐文件评测
    # ★★★ 使用 common_utils 获取文件列表 ★★★
    source_entries = common_utils.discover_files(input_dir, recursive)
    
    if not source_entries: raise ValueError("未找到可评测的文本文件")
    results = []
    dup_summary: Dict[str, Any] = {}
    ok, fail = 0, 0
    if output_dir: os.makedirs(output_dir, exist_ok=True)
    for entry in source_entries:
        p = entry["path"]
        try:
            r = evaluate_md_file(p, orphan_char_min=base_used if base_used is not None else 120, orphan_char_min_by_level=by_level_used)
            name_id = entry.get("name_id") or os.path.splitext(os.path.basename(p))[0]
            session_id = entry.get("session_id", "")
            r["name_id"] = name_id
            r["session_id"] = session_id
            r["file"] = name_id
            results.append(r)
            ok += 1
            dup_summary[common_utils.safe_filename(name_id)] = r.get("duplicates", {})
            if output_dir:
                out = os.path.join(output_dir, common_utils.safe_filename(name_id.strip()[:20]) + ".json")
                with open(out, "w", encoding="utf-8") as fh: fh.write(json.dumps(r, ensure_ascii=False, indent=2))
        except Exception as e:
            results.append({"file": os.path.basename(p), "path": p, "error": str(e)})
            fail += 1
    if output_dir:
        dup_out = os.path.join(output_dir, "duplicates_summary.json")
        with open(dup_out, "w", encoding="utf-8") as fh: fh.write(json.dumps(dup_summary, ensure_ascii=False, indent=2))
    return {"thresholds": thresholds_estimated, "thresholds_used": {"base": base_used, "by_level": by_level_used}, "files_ok": ok, "files_failed": fail, "results": results}

if __name__ == "__main__":
    summary_fixed = evaluate_md_dir(
        INPUT_DIR,
        recursive=True,
        skip_estimation=True,                 
        fixed_orphan_char_min=60,            
        output_dir=OUTPUT_DIR
    )
    print("\n=== ORPHAN_CHAR_MIN（全局） ===")
    print("base:", summary_fixed["thresholds"]["base"])
    print("by_level:", summary_fixed["thresholds"]["by_level"])
    print(json.dumps(summary_fixed["thresholds"]["diagnostics"], ensure_ascii=False, indent=2))
    print("\n=== 每文件评测（节选） ===")
    for r in summary_fixed["results"]:
        if "error" in r:
            print(f"[FAIL] {r['file']} -> {r['error']}")
            continue
        m = r["metrics"]
        print(f"[OK] {r['file']} | headings={m['total_headings']} | orphan={m['orphan_heading_count']} | hollow={m['hollow_section_count']} | R={m['R']} | sqi={m['sqi']}")