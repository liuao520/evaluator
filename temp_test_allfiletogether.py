import os
import re
import json
import time
import glob
import argparse
import threading
import unicodedata
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime

# 第三方库
import pandas as pd
import fitz  # PyMuPDF
import json_repair
from openai import OpenAI
from openai.types.chat import ChatCompletion

# ==============================================================================
# ★★★ 重要提示：请确保当前目录下存在 prompt.py 文件，且包含以下变量/函数 ★★★
# ==============================================================================
try:
    from prompt import race_prompt, race_criteria_prompt_2, race_prompt_dynamic
except ImportError:
    print("❌ 错误: 未找到 prompt.py 模块。请将原始项目中的 prompt.py 复制到当前目录。")
    exit(1)

# ==============================================================================
# 0. 基础工具模块 (模拟 common_utils 及 适配新文件名逻辑)
# ==============================================================================

class CommonUtils:
    @staticmethod
    def safe_filename(filename: str) -> str:
        """去除文件名中的非法字符"""
        return re.sub(r'[\\/*?:"<>|]', "", filename).strip()

    @staticmethod
    def parse_file_name_info(filename: str) -> dict:
        """
        解析文件名格式: NameID_SessionID.mdx.txt
        例如: AIGC行业发展现状_1f8f3866.mdx.txt
        """
        # 去掉后缀
        base = filename
        if base.lower().endswith(".mdx.txt"):
            base = base[:-8]
        elif base.lower().endswith(".txt"):
            base = base[:-4]
        
        # 尝试通过最后一个下划线分割 NameID 和 SessionID
        if "_" in base:
            parts = base.rsplit("_", 1)
            name_id = parts[0]
            session_id = parts[1]
        else:
            name_id = base
            session_id = "unknown"
            
        return {
            "name_id": name_id,
            "session_id": session_id,
            "display_name": base
        }

    @staticmethod
    def discover_files(directory: str, extension: str = ".txt") -> List[Dict]:
        """
        扫描目录，专门处理 nameid_sessionid.mdx.txt 格式
        """
        entries = []
        if not os.path.exists(directory):
            return entries
            
        files = glob.glob(os.path.join(directory, f"*{extension}"))
        for f_path in files:
            fname = os.path.basename(f_path)
            # 过滤：只处理 .mdx.txt 结尾（根据需求描述）
            if not fname.lower().endswith(".mdx.txt"):
                continue
                
            info = CommonUtils.parse_file_name_info(fname)
            entries.append({
                "path": f_path,
                "name_id": info["name_id"],
                "session_id": info["session_id"],
                "file_name_full": fname
            })
        return entries

# ==============================================================================
# 1. 结构计量模块 (Logic from text_metrics_counter_allneed_2.9.py)
# ==============================================================================

# 结构计量可调参数（基础）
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
_BODY_MARKERS_EXACT = {"正文", "正文如下", "报告正文", "报告正文如下"}
_BODY_MARKERS = (r"报告正文如下", r"报告正文", r"正文如下", r"正文")
_OUTLINE_HINTS = (r"大纲目录", r"大纲", r"目录", r"用户的问题为")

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

class MetricsEvaluator:
    def _strip_decor(self, s: str) -> str:
        return re.sub(r"^[=\-\—\s]+|[=\-\—\s]+$", "", s.strip())

    def _in_code_fence(self, lines: List[str], idx: int) -> bool:
        fence = "```"
        opened = 0
        for i, ln in enumerate(lines[:idx+1]):
            if ln.strip().startswith(fence):
                opened ^= 1
        return bool(opened)

    def _yaml_front_span(self, lines: List[str]) -> Tuple[Optional[int], Optional[int]]:
        if lines and lines[0].strip() == "---":
            for j in range(1, min(len(lines), 500)):
                if lines[j].strip() == "---":
                    return 0, j
        return None, None

    def _is_field_kv_line(self, s: str) -> bool:
        if re.search(r"[:：]\s*\S", s): return True
        if re.search(r"[\"']\s*正文\s*[\"']", s): return True
        if re.search(r"<[^>]+>", s): return True
        return False

    def _is_body_marker_line(self, raw: str) -> bool:
        s = self._strip_decor(raw)
        if self._is_field_kv_line(s): return False
        return s in _BODY_MARKERS_EXACT

    def _find_body_marker_idx(self, lines: List[str], *, search_window: int = 120) -> Optional[int]:
        first_h1 = None
        for i, ln in enumerate(lines):
            if re.match(r"^\s*#\s+.+", ln):
                first_h1 = i
                break
        start_yaml, end_yaml = self._yaml_front_span(lines)
        for i, ln in enumerate(lines[:min(len(lines), search_window)]):
            if start_yaml is not None and start_yaml <= i <= end_yaml: continue
            if self._in_code_fence(lines, i): continue
            if first_h1 is not None and i > first_h1: break
            if self._is_body_marker_line(ln): return i
        return None

    def _find_line_idx(self, patterns: Tuple[str, ...], lines: List[str]) -> Optional[int]:
        pat = re.compile("|".join([rf"{p}" for p in patterns]), re.IGNORECASE)
        for i, ln in enumerate(lines):
            if pat.search(ln): return i
        return None

    def preprocess_text(self, text: str, *, enable: bool = True) -> Tuple[str, Dict[str, Any]]:
        diag = {"enabled": bool(enable), "mode": "none", "removed_lines": 0}
        if not enable or not text: return text, diag
        lines = text.splitlines()
        marker_idx = self._find_body_marker_idx(lines, search_window=120)
        if marker_idx is not None:
            kept = lines[marker_idx + 1 :]
            diag.update({"mode": "after_body_marker_strict", "removed_lines": marker_idx + 1})
            return "\n".join(kept), diag
        hint_idx = self._find_line_idx(_OUTLINE_HINTS, lines)
        if hint_idx is not None:
            for j in range(hint_idx + 1, len(lines)):
                if re.match(r"^\s*#\s+.+", lines[j]):
                    kept = lines[j:]
                    diag.update({"mode": "from_first_h1_after_outline", "removed_lines": j})
                    return "\n".join(kept), diag
        return text, diag

    def _strip_non_text_len(self, s: str) -> int:
        if not s: return 0
        return sum(len(m.group(0)) for m in CHAR_KEEP_REGEX.finditer(s))

    def _split_sentences(self, text: str) -> List[str]:
        chunks = re.split(r"[。！？；;.!?\n]+", text or "")
        return [c.strip() for c in chunks if self._strip_non_text_len(c) >= MIN_SENT_LEN]

    def _normalize_sentence(self, s: str) -> str:
        if not s: return ""
        tokens = [m.group(0).lower() for m in CHAR_KEEP_REGEX.finditer(s)]
        return " ".join(tokens)

    def _is_placeholder_line(self, line: str) -> bool:
        for pat in PLACEHOLDER_PATTERNS:
            if re.match(pat, line or ""): return True
        return False

    def _detect_heading(self, line: str) -> Optional[Tuple[int, str]]:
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

    def _finalize_sections(self, lines: List[str], secs: List[Section], *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None) -> None:
        for i, s in enumerate(secs):
            s_end = (secs[i + 1].start_line - 1) if i + 1 < len(secs) else len(lines)
            s.end_line = s_end
            s.body_lines = lines[s.start_line:s_end]
            self._compute_section_stats(s, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)

    def _compute_section_stats(self, s: Section, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None) -> None:
        body_text = "\n".join(s.body_lines).strip()
        s.is_special = any(k in s.title for k in SPECIAL_TITLES)
        s.sentence_count = len(self._split_sentences(body_text))
        s.char_count = self._strip_non_text_len(body_text)
        list_items = []
        for ln in s.body_lines:
            if re.match(r"^\s*([-*+]|[0-9]+[.)]|[（(][一二三四五六七八九十0-9]+[)）])\s+", ln or ""):
                content = re.sub(r"^\s*([-*+]|[0-9]+[.)]|[（(][一二三四五六七八九十0-9]+[)）])\s+", "", ln or "")
                if self._strip_non_text_len(content) >= LIST_ITEM_MIN_LEN: list_items.append(ln)
        s.list_items = len(list_items)
        s.has_info_list = s.list_items >= LIST_MIN_ITEMS
        non_empty_info_lines = [ln for ln in s.body_lines if self._strip_non_text_len(ln) > 0 and not self._is_placeholder_line(ln)]
        has_any_info = len(non_empty_info_lines) > 0
        s.has_body = (s.sentence_count > 0 or s.char_count >= MIN_SENT_LEN) or s.has_info_list
        s.is_hollow = (not has_any_info) or (s.char_count < MIN_SENT_LEN and not s.has_info_list)
        if s.is_special:
            s.is_orphan = not (s.sentence_count >= ORPHAN_SPECIAL_SENT_MIN or s.char_count >= ORPHAN_SPECIAL_CHAR_MIN or s.has_info_list)
        else:
            char_min = orphan_char_min_by_level.get(s.level, orphan_char_min) if orphan_char_min_by_level else orphan_char_min
            s.is_orphan = not ((s.sentence_count >= ORPHAN_SENT_MIN and s.char_count >= char_min) or s.has_info_list)

    def parse_sections(self, text: str, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None) -> List[Section]:
        lines = text.splitlines()
        secs: List[Section] = []
        for idx, line in enumerate(lines, start=1):
            h = self._detect_heading(line)
            if h:
                level, title = h
                secs.append(Section(level=level, title=title, start_line=idx))
        self._finalize_sections(lines, secs, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)
        return secs

    def _extract_duplicate_groups_from_text(self, text: str) -> Dict[str, Any]:
        lines = text.splitlines()
        def _is_heading_line_1based(i: int) -> bool:
            return bool(self._detect_heading(lines[i - 1]))
        non_heading_lines = [ln for i, ln in enumerate(lines, start=1)
                             if not _is_heading_line_1based(i) and not self._is_placeholder_line(ln)]
        all_sentences = self._split_sentences("\n".join(non_heading_lines))
        norm_sents = [self._normalize_sentence(s) for s in all_sentences]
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

    def compute_structure_metrics(self, text: str, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
        lines = text.splitlines()
        secs = self.parse_sections(text, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)
        if secs and secs[0].level == 1 and not secs[0].has_body:
            if all(self._strip_non_text_len(ln) == 0 for ln in secs[0].body_lines): secs = secs[1:]
        total_headings = len(secs)
        def is_heading_line(i: int) -> bool: return bool(self._detect_heading(lines[i - 1]))
        non_heading_lines = [ln for i, ln in enumerate(lines, start=1) if not is_heading_line(i) and not self._is_placeholder_line(ln)]
        all_sentences = self._split_sentences("\n".join(non_heading_lines))
        norm_sents = [self._normalize_sentence(s) for s in all_sentences]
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
            if not is_heading_line(i) and not self._is_placeholder_line(ln): valid_text_len += self._strip_non_text_len(ln)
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

    def evaluate_md_file(self, path: str, *, orphan_char_min: int, orphan_char_min_by_level: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        text, pp_diag = self.preprocess_text(text, enable=True)
        duplicates = self._extract_duplicate_groups_from_text(text)
        metrics = self.compute_structure_metrics(text, orphan_char_min=orphan_char_min, orphan_char_min_by_level=orphan_char_min_by_level)
        return {"file": os.path.basename(path), "path": path, "orphan_char_min_used": orphan_char_min, "orphan_char_min_by_level": orphan_char_min_by_level, "metrics": metrics, "duplicates": duplicates}

    def process_directory(self, input_dir: str, output_dir: str, fixed_orphan_char_min: int = 60):
        """主入口：处理目录下的文件并保存 Metrics"""
        # 使用 CommonUtils.discover_files
        source_entries = CommonUtils.discover_files(input_dir)
        if not source_entries:
            print("[Metrics] ⚠️ 目录中未找到符合 *.mdx.txt 的文件。")
            return

        os.makedirs(output_dir, exist_ok=True)
        print(f"[Metrics] 开始处理结构计量，共 {len(source_entries)} 个文件...")

        for entry in source_entries:
            p = entry["path"]
            try:
                # 使用固定阈值 60，如原代码示例
                r = self.evaluate_md_file(p, orphan_char_min=fixed_orphan_char_min)
                name_id = entry["name_id"]
                session_id = entry["session_id"]
                r["name_id"] = name_id
                r["session_id"] = session_id
                r["file"] = name_id # 保持兼容
                
                safe_name = CommonUtils.safe_filename(name_id[:20])
                out_path = os.path.join(output_dir, safe_name + ".json")
                with open(out_path, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, ensure_ascii=False, indent=2))
                # print(f"  [Metrics] ✅ {name_id}")
            except Exception as e:
                print(f"  [Metrics] ❌ {os.path.basename(p)} 失败: {e}")
        print("[Metrics] 处理完成。\n")

# ==============================================================================
# 2. LLM 评测器 (Logic from test_evaluate_gpt4oRace_allneed_3.py)
# ==============================================================================

class MarkdownEvaluator:
    def __init__(self, metrics_dir: str, criteria_db_path: str):
        # 请根据实际情况修改 API Key 和 URL
        self.llm_chatgpt = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/")
        )
        self.race_prompt = race_prompt_dynamic()
        self.criterion_prompt = race_criteria_prompt_2()
        self._print_lock = threading.Lock()
        self._concurrency_sema = None
        self.METRICS_DIR = metrics_dir
        self.CRITERIA_DB_PATH = criteria_db_path

    # --- 辅助函数 ---
    def _norm_question(self, q: str) -> str:
        q = (q or "").strip()
        q = unicodedata.normalize("NFKC", q)
        q = re.sub(r"\s+", " ", q)
        return q

    def _strip_weights_for_prompt(self, criterions: dict) -> dict:
        def _proj(items):
            out = []
            for it in (items or []):
                out.append({"criterion": it.get("criterion", ""), "explanation": it.get("explanation", "")})
            return out
        return {
            "comprehensiveness": _proj(criterions.get("comprehensiveness")),
            "insight": _proj(criterions.get("insight")),
            "instruction_following": _proj(criterions.get("instruction_following")),
            "readability": _proj(criterions.get("readability")),
        }

    def _load_criteria_db(self) -> dict:
        try:
            with open(self.CRITERIA_DB_PATH, "r", encoding="utf-8") as f: return json.load(f)
        except Exception: return {}

    def _save_criteria_db(self, db: dict) -> None:
        os.makedirs(os.path.dirname(self.CRITERIA_DB_PATH), exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".criteria_db_", suffix=".tmp", dir=os.path.dirname(self.CRITERIA_DB_PATH))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f: json.dump(db, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.CRITERIA_DB_PATH)
        finally:
            try:
                if os.path.exists(tmp): os.remove(tmp)
            except Exception: pass

    def get_cached_criterions(self, question: str) -> dict | None:
        key = self._norm_question(question)
        db = self._load_criteria_db()
        val = db.get(key)
        return val if isinstance(val, dict) else None

    def set_cached_criterions(self, question: str, criterions: dict) -> None:
        key = self._norm_question(question)
        db = self._load_criteria_db()
        db[key] = criterions
        self._save_criteria_db(db)

    def fill_race_prompt_dynamic(self, tmpl: str, criterions: dict, task_prompt: str, article_text: str) -> str:
        crit_no_weight = self._strip_weights_for_prompt(criterions)
        crit_json_min = json.dumps(crit_no_weight, ensure_ascii=False, indent=2)
        return tmpl.format(criteria_list=crit_json_min, task_prompt=task_prompt, article=article_text)

    def weighted_scores_from_result(self, criterions_with_weight: dict, model_result: dict) -> dict:
        dims = ["comprehensiveness", "insight", "instruction_following", "readability"]
        out = {}
        for dim in dims:
            c_items = list(criterions_with_weight.get(dim) or [])
            r_items = list(model_result.get(dim) or [])
            n = min(len(c_items), len(r_items))
            if n == 0: out[dim] = 0.0; continue
            wsum, ssum = 0.0, 0.0
            for i in range(n):
                try: w = float(c_items[i].get("weight", 0)); sc = float(r_items[i].get("score", 0))
                except Exception: w, sc = 0.0, 0.0
                wsum += w; ssum += (w * sc)
            out[dim] = (ssum / wsum) if wsum > 0 else 0.0
        return out

    # --- 核心处理 ---
    def _clean_pure_text(self, text: str) -> str:
        if not text: return text
        text = re.sub(r"\[\^\d+\]", "", text)
        text = re.sub(r"(##?\s*(参考文献|References|引用文献)[\s\S]*)$", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<ChartVue[\s\S]*?/>", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
    
    def _remove_citation_marks(self, text: str) -> str:
        if not text: return text
        return re.sub(r"\[\^\d+\]", "", text)

    def _safe_print(self, *args, **kwargs):
        try:
            if self._print_lock:
                with self._print_lock: print(*args, **kwargs)
            else: print(*args, **kwargs)
        except Exception: pass

    _BODY_MARKERS = (r"====\s*报告正文如下\s*====", r"报告正文如下", r"报告正文", r"正文如下", r"正文", r"^#\s+.+")

    def _find_line_idx(self, patterns: Tuple[str, ...], lines: List[str]) -> Optional[int]:
        for i, ln in enumerate(lines):
            for pattern in patterns:
                if pattern == r"^#\s+.+":
                    if ln.lstrip().startswith("# "): return i
                elif re.search(pattern, ln, re.IGNORECASE): return i
        return None

    def _extract_body_from_markdown_text(self, text: str) -> Tuple[str, Dict[str, Any]]:
        diag: Dict[str, Any] = {"mode": "fallback_full", "marker_idx": None, "h1_idx": None}
        if not text: return "", diag
        lines = text.splitlines()
        marker_idx = self._find_line_idx(self._BODY_MARKERS, lines)
        diag["marker_idx"] = marker_idx
        def _first_h1_after(start_idx: int) -> Optional[int]:
            for i in range(max(0, start_idx + 1), len(lines)):
                ln = lines[i].lstrip()
                if ln.startswith("# "): return i
            return None
        body_start: Optional[int] = None
        if marker_idx is not None:
            h1_idx = _first_h1_after(marker_idx)
            diag["h1_idx"] = h1_idx
            if h1_idx is not None: body_start = h1_idx; diag["mode"] = "marker_then_h1"
            else: body_start = min(marker_idx + 1, len(lines) - 1); diag["mode"] = "marker_then_nextline"
        else:
            for i, ln in enumerate(lines):
                if ln.lstrip().startswith("# "): body_start = i; diag["h1_idx"] = i; diag["mode"] = "first_h1_in_full"; break
        if body_start is None: body_text = text
        else: body_text = "\n".join(lines[body_start:]).strip()
        ref_patterns = [r'^##?\s*参考文献', r'^##?\s*References', r'^#+\s*引用文献']
        for pattern in ref_patterns:
            ref_match = re.search(pattern, body_text, re.IGNORECASE | re.MULTILINE)
            if ref_match: body_text = body_text[:ref_match.start()].strip(); diag["excluded_references"] = True; break
        else: diag["excluded_references"] = False
        if body_start is not None and len(body_text) < len(text) * 0.3: body_text = text; diag["mode"] = "fallback_due_to_short_extraction"
        return body_text, diag

    def build_messages(self, content: Dict) -> List[Dict]:
        raw_text = content.get("text", "") or ""
        body_text, _diag = self._extract_body_from_markdown_text(raw_text)
        llm_text = self._remove_citation_marks(body_text) 
        article_text = llm_text.strip() or raw_text
        first_line = ""
        for ln in raw_text.splitlines():
            s = (ln or "").strip()
            if s: first_line = s; break
        question = ""
        if first_line:
            m = re.match(r'^\s*(?:问题|题目|Question|Q)\s*(?:为|:|：)\s*(.+?)\s*$', first_line, flags=re.IGNORECASE)
            question = (m.group(1).strip() if m else first_line)
        criterions = self._gen_criterions(question or "")
        filled = self.fill_race_prompt_dynamic(self.race_prompt, criterions=criterions, task_prompt=question or "", article_text=article_text)
        messages = [
            {"role": "system", "content": ("你是一名行业报告评估专家。请严格按指令输出一个可解析的 JSON，禁止任何多余文本/引言/代码块标记。评分需严格、抓住任何缺点进行扣分。")},
            {"role": "user", "content": [{"type": "text", "text": filled}]}
        ]
        return messages

    def _gen_criterions(self, task_prompt: str, *, force_refresh: bool = False) -> dict:
        q = self._norm_question(task_prompt)
        if not force_refresh:
            cached = self.get_cached_criterions(q)
            if cached:
                # self._safe_print(f"[CRITERIA] ✅ 缓存命中 | 题目: {q}")
                return cached
        tmpl = self.criterion_prompt
        filled = tmpl.format(task_prompt=q)
        msgs = [{"role": "system", "content": "你只输出合法 JSON（四个键），其他任何内容都不允许。"}, {"role": "user", "content": filled}]
        resp = self.llm_chatgpt.chat.completions.create(model="gpt-4o", messages=msgs, temperature=0)
        content = resp.choices[0].message.content or ""
        repaired = self.repair_json_output(content.replace("```json", "```").replace("```", ""))
        try: obj = json.loads(repaired)
        except Exception:
            s, e = repaired.find("{"), repaired.rfind("}")
            if s == -1 or e == -1 or e <= s: raise ValueError("细则表输出中未找到 JSON 块")
            obj = json.loads(repaired[s:e+1])
        self.set_cached_criterions(q, obj)
        self._safe_print(f"[CRITERIA] 🆕 生成成功 | 题目: {q}")
        return obj

    def _transform_race_to_internal(self, race_json: Dict, *, file_name: str = "", question: str = "", title: str = "") -> Dict:
        def _avg10(items):
            if not isinstance(items, list) or not items: return 0.0
            vals = []
            for it in items:
                try: sc = float(it.get("score", 0)); sc = max(0.0, min(10.0, sc)); vals.append(sc)
                except Exception: pass
            return (sum(vals) / len(vals)) if vals else 0.0
        comp = race_json.get("comprehensiveness", []) or []
        ins  = race_json.get("insight", []) or []
        inst = race_json.get("instruction_following", []) or []
        read = race_json.get("readability", []) or []
        comp_avg = _avg10(comp); ins_avg  = _avg10(ins); inst_avg = _avg10(inst); read_avg = _avg10(read)
        def _to100(x): return int(round(max(0.0, min(10.0, x)) * 10))
        wm = race_json.get("_weighted_meta") if isinstance(race_json, dict) else None
        if isinstance(wm, dict):
            requirement_score = _to100(wm.get("instruction_following_0_10", 0.0))
            structure_score = _to100(wm.get("comprehensiveness_0_10", 0.0))
            logic_score = _to100(wm.get("insight_0_10", 0.0))
            evidence_score = _to100(wm.get("readability_0_10", 0.0))
        else:
            requirement_score = _to100(inst_avg); structure_score = _to100(comp_avg); logic_score = _to100(ins_avg); evidence_score = _to100(read_avg)
        def _mk_reason(items, head):
            segs = []
            for it in items:
                c = (it.get("criterion") or "").strip(); a = (it.get("analysis") or "").strip(); s = it.get("score", 0)
                segs.append(f"【{c}】得分={s}；要点：{a[:160]}")
            return f"{head}；共{len(items)}条。 " + (" | ".join(segs[:6]))
        req_reason = _mk_reason(inst, "指令遵循条目汇总")
        str_reason = _mk_reason(comp, "全面性条目汇总")
        log_reason = _mk_reason(ins , "洞察力条目汇总")
        evi_reason = _mk_reason(read , "可读性与准确性条目汇总")
        summary_text = "\n".join([f"【用户需求指令遵循维度】{req_reason}", f"【内容全面性与结构完整性维度】{str_reason}", f"【问题洞察力、段落逻辑性与深度维度】{log_reason}", f"【信息的可读性与证据准确性维度】{evi_reason}"])
        out = {
            "file": file_name or "", "question": question or "", "title": title or "", "ability_type": "研究评测（RACE）",
            "scores": {
                "requirement": {"label": "需求匹配度（Requirement Fit）", "full_score": 100, "score": requirement_score, "reason": req_reason, "demand_points": {}},
                "structure": {"label": "内容完整性与结构规范（Content Completeness & Structure）", "full_score": 100, "score": structure_score, "reason": str_reason},
                "logic": {"label": "逻辑连接性与论证（Logical Coherence & Reasoning）", "full_score": 100, "score": logic_score, "reason": log_reason},
                "evidence": {"label": "证据与准确性（Evidence & Accuracy）", "full_score": 100, "score": evidence_score, "reason": evi_reason}
            },
            "summary": summary_text
        }
        return out

    def repair_json_output(self, content: str) -> str:
        content = content.strip()
        if content.startswith(("{", "[")) or "```json" in content or "```ts" in content:
            try:
                if content.startswith("```json"): content = content.removeprefix("```json")
                if content.startswith("```ts"): content = content.removeprefix("```ts")
                if content.endswith("```"): content = content.removesuffix("```")
                repaired_content = json_repair.loads(content)
                return json.dumps(repaired_content, ensure_ascii=False)
            except Exception as e: print(f"JSON repair failed: {e}")
        return content

    def evaluate_content(self, messages: List[Dict]) -> Tuple[Optional[ChatCompletion], str]:
        for attempt in range(3):
            try:
                response = self.llm_chatgpt.chat.completions.create(model="gpt-4o", messages=messages, temperature=0)
                content = response.choices[0].message.content
                if not content: raise ValueError("API返回空内容")
                return response, content
            except Exception as e:
                if attempt == 2:
                    print(f"[DEBUG] 请求失败：{str(e)}")
                    return None, f"评估失败: {str(e)}"
                time.sleep(2)
        return None, "评估失败: 未知错误"

    def _find_metrics_file_for_md(self, md_path: str, meta: Optional[Dict[str, Any]] = None) -> Optional[str]:
        # 兼容逻辑：优先匹配 name_id
        base_name = meta.get("name_id") if meta and meta.get("name_id") else os.path.splitext(os.path.basename(md_path))[0]
        safe_name = CommonUtils.safe_filename(base_name.strip()[:20])
        base = safe_name + ".json"
        if os.path.isdir(self.METRICS_DIR):
            p = os.path.join(self.METRICS_DIR, base)
            if os.path.isfile(p): return p
        return None

    def _load_sqi_from_metrics(self, md_path: str, meta: Optional[Dict[str, Any]] = None) -> Optional[float]:
        mpath = self._find_metrics_file_for_md(md_path, meta)
        if not mpath: return None
        try:
            with open(mpath, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                if isinstance(data.get("sqi"), (int, float)): return float(data["sqi"])
                m = data.get("metrics")
                if isinstance(m, dict) and isinstance(m.get("sqi"), (int, float)): return float(m["sqi"])
        except Exception as e: print(f"[SQI] 读取 {mpath} 失败：{e}")
        return None

    def process_markdown(self, md_path: str, meta: Optional[Dict[str, Any]] = None) -> Dict:
        try:
            # print(f"正在处理: {os.path.basename(md_path)}...")
            with open(md_path, 'r', encoding='utf-8') as f:
                text_content = f.read()
            content = {"text": text_content, "has_links": "http" in text_content.lower(), "images": []}
            if not content["text"].strip(): raise ValueError("无法提取有效文本内容")
            messages = self.build_messages(content)
            _, evaluation = self.evaluate_content(messages)
            if evaluation is None: evaluation = "评估结果为空"
            repair_json = self.repair_json_output(evaluation.replace("json", "").replace("```", ""))
            clean = re.sub(r'[\ufeff\u200b\u200e\u200f]', '', repair_json)  
            clean = clean.replace('"', '"').replace('"', '"')  
            evaluation=json.loads(clean)
            model_result = evaluation
            raw_text = content["text"]
            first_line = ""
            for ln in raw_text.splitlines():
                s = (ln or "").strip()
                if s: first_line = s; break
            m = re.match(r'^\s*(?:问题|题目|Question|Q)\s*(?:为|:|：)\s*(.+?)\s*$', first_line, flags=re.IGNORECASE)
            question_for_weight = (m.group(1).strip() if m else first_line)
            criterions_for_weight = self.get_cached_criterions(self._norm_question(question_for_weight)) or {}
            if criterions_for_weight:
                weighted10 = self.weighted_scores_from_result(criterions_for_weight, evaluation)
                evaluation["_weighted_meta"] = {
                    "comprehensiveness_0_10": weighted10.get("comprehensiveness", 0.0),
                    "insight_0_10": weighted10.get("insight", 0.0),
                    "instruction_following_0_10": weighted10.get("instruction_following", 0.0),
                    "readability_0_10": weighted10.get("readability", 0.0),
                    "question_norm": self._norm_question(question_for_weight)
                }
            if isinstance(evaluation, dict):
                file_name_for_question = (meta.get("name_id").strip() if meta and meta.get("name_id") else os.path.basename(md_path).strip())
                race_src = evaluation
                evaluation = self._transform_race_to_internal(race_json=race_src, file_name=file_name_for_question, question="", title="")
                evaluation["question"] = file_name_for_question
                evaluation["session_id"] = (meta.get("session_id") if meta else "")
                evaluation["name_id"] = file_name_for_question
                body_text, _diag = self._extract_body_from_markdown_text(content["text"])
                pure_text = self._clean_pure_text(body_text)
                body_len = len(pure_text); full_len = len(content["text"])
                evaluation["length"] = body_len
                evaluation["weight_result"] = model_result
                # print(f"[DEBUG] 文件: {os.path.basename(md_path)} | 全文长度: {full_len}, 正文长度: {body_len}, 提取模式: {_diag['mode']}")
            try:
                sqi = self._load_sqi_from_metrics(md_path, meta)
                if isinstance(evaluation, dict) and "scores" in evaluation and "structure" in evaluation["scores"]:
                    llm_score = int(evaluation["scores"]["structure"].get("score", 0))
                    if sqi is not None:
                        sqi_score = int(round(max(0.0, min(1.0, sqi)) * 100))
                        final_score = int(round(0.6 * sqi_score + 0.4 * llm_score))
                        final_score = max(0, min(100, final_score))
                        evaluation["scores"]["structure"]["score"] = final_score
                        old_reason = evaluation["scores"]["structure"].get("reason", "") or ""
                        merge_note = f"（结构融合：SQI={sqi:.4f}→{sqi_score}，LLM结构分={llm_score}，按50/50→最终={final_score}）"
                        evaluation["scores"]["structure"]["reason"] = f"{merge_note} {old_reason}".strip()
                    else: print("[SQI] 未找到 report/metrics 同名 JSON 或缺少 sqi，保留 LLM 结构分。")
            except Exception as e: print(f"[SQI] 融合结构分失败：{e}（已回退为 LLM 结构分）")
            try:
                if isinstance(evaluation, dict) and "scores" in evaluation:
                    scores = evaluation["scores"]
                    req = int(scores.get("requirement", {}).get("score", 0)); stru = int(scores.get("structure", {}).get("score", 0))
                    logi = int(scores.get("logic", {}).get("score", 0)); evid = int(scores.get("evidence", {}).get("score", 0))
                    total_score = (0.3 * req + 0.3 * stru + 0.2 * logi + 0.2 * evid)
                    evaluation["total_score"] = int(round(total_score))
            except Exception as e: print(f"[TOTAL] 总分计算失败：{e}")
            display_name = file_name_for_question if 'file_name_for_question' in locals() else os.path.basename(md_path)
            return {"status": "success", "filename": display_name, "evaluation": evaluation, "text": content["text"]}
        except Exception as e:
            # print(f"错误为：{e}")
            return {"status": "error", "filename": (meta.get("name_id") if meta and meta.get("name_id") else os.path.basename(md_path)), "error": str(e)}

    def batch_process_parallel(self, directory: str, output_dir: str, max_workers: int = 6):
        md_entries = CommonUtils.discover_files(directory)
        
        if not md_entries: 
            print("❌ 错误: 源目录中没有可评测的文本文件")
            return
            
        self._concurrency_sema = threading.BoundedSemaphore(max_workers)
        print(f"[Race] 发现 {len(md_entries)} 份大纲，准备并行评测…（max_workers={max_workers}）")
        successes, failures = 0, 0
        
        def _process_one(entry):
            md_path = entry["path"]
            name_id = entry.get("name_id") or os.path.splitext(os.path.basename(md_path))[0]
            safe_name = CommonUtils.safe_filename(name_id.strip()[:20])
            if self._concurrency_sema: self._concurrency_sema.acquire()
            try:
                fname = name_id
                result = self.process_markdown(md_path, meta=entry)
                out_path = os.path.join(output_dir, safe_name + ".json")
                if result["status"] == "success":
                    with open(out_path, "w", encoding="utf-8") as fh: fh.write(json.dumps(result["evaluation"], ensure_ascii=False, indent=2))
                    return (fname, True, out_path)
                else:
                    err_path = os.path.join(output_dir, safe_name + ".err.txt")
                    with open(err_path, "w", encoding="utf-8") as fh: fh.write(f"文件名为：{fname}\n"); fh.write(f"❌ 评测失败：{result['error']}")
                    return (fname, False, err_path)
            except Exception as e: return (os.path.basename(md_path), False, f"线程内部异常: {e}")
            finally:
                if self._concurrency_sema: self._concurrency_sema.release()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {executor.submit(_process_one, entry): entry for entry in md_entries}
            for fut in as_completed(future_to_file):
                meta = future_to_file[fut]
                fname = meta.get("name_id") or os.path.basename(meta["path"])
                try:
                    file_name, ok, info = fut.result()
                    if ok: successes += 1; self._safe_print(f"  ✅ [{successes}] {file_name}")
                    else: failures += 1; self._safe_print(f"  ❌ [{failures}] {file_name} -> {os.path.basename(info)}")
                except Exception as e: failures += 1; self._safe_print(f"  ❌ [{failures}] {fname} 线程任务异常：{e}")
        print(f"[Race] 并行评测完成！成功 {successes}，失败 {failures}。\n")

# ==============================================================================
# 3. Excel 导出模块 (Logic from test_djson_excel_allneed_4.py)
# ==============================================================================

def export_scores_to_excel(input_dir, output_xlsx, failed_log_path, flatten_summary=False):
    if not os.path.isdir(input_dir):
        print(f"目录不存在: {input_dir}")
        return

    rows = []
    failed_files = []
    # 保证顺序：按文件名排序
    json_files = sorted(glob.glob(os.path.join(input_dir, "*.json")))
    print(f"[Excel] 正在将 {len(json_files)} 个结果文件导出到 Excel...")

    for path in json_files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            failed_files.append(os.path.basename(path))
            continue

        file_field = data.get("question", os.path.basename(path))
        # 兼容处理
        sess = data.get("session_id", "unknown")
        if sess is None: sess = "unknown"
        session_id = str(sess).split("_")[0]  
        
        total_score = data.get("total_score", None)
        summary = data.get("summary", {})
        length = data.get("length", None)

        if flatten_summary:
            rows.append({
                "question": file_field,
                "session_id": session_id,
                "total_score": total_score,
                "length": length,
                "strengths": summary.get("strengths", ""),
                "weaknesses": summary.get("weaknesses", ""),
                "suggestions": summary.get("suggestions", "")
            })
        else:
            try:
                summary_str = json.dumps(summary, ensure_ascii=False, separators=(",", ":")) if isinstance(summary, dict) else str(summary)
            except Exception:
                summary_str = str(summary)
            rows.append({
                "question": file_field,
                "session_id": session_id,
                "total_score": total_score,
                "length": length,
                "summary": summary_str
            })

    if not rows:
        print("[Excel] 没有有效数据生成 Excel。")
        return

    df = pd.DataFrame(rows)
    df.to_excel(output_xlsx, index=False)
    print(f"[Excel] ✅ 已保存: {output_xlsx}")

    if failed_files:
        with open(failed_log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(failed_files))
        print(f"[Excel] ⚠️ {len(failed_files)} 个文件读取失败，记录在 {failed_log_path}")



def process_excel_report(file_path, api_key=None, base_url=None, output_path="final_project_summary.xlsx"):
    """
    对最终的Excel进行分数统计和大模型汇总总结。
    
    Args:
        file_path (str): 输入的Excel或CSV文件路径 (包含 total_score 和 summary 列)
        api_key (str): OpenAI API Key
        base_url (str): OpenAI Base URL
        output_path (str): 输出结果的保存路径
    """
    print(f"👉 开始处理文件: {file_path}")
    
    # 1. 读取文件
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return

    # 检查必要列
    required_cols = ['total_score', 'summary']
    for col in required_cols:
        if col not in df.columns:
            print(f"⚠️ 警告: 文件缺少 '{col}' 列，尝试模糊匹配...")
            # 简单的模糊匹配逻辑，防止列名大小写或空格问题
            match = next((c for c in df.columns if col in c.lower()), None)
            if match:
                df.rename(columns={match: col}, inplace=True)
            else:
                print(f"❌ 错误: 无法找到 '{col}' 列，无法进行计算。")
                return

    # 2. 分数计算 (Score Calculation)
    # 过滤掉非数值的分数
    df['total_score'] = pd.to_numeric(df['total_score'], errors='coerce')
    valid_scores = df['total_score'].dropna()
    
    stats = {
        'total_reports': len(df),
        'valid_scores_count': len(valid_scores),
        'average_score': valid_scores.mean(),
        'max_score': valid_scores.max(),
        'min_score': valid_scores.min(),
        'score_std': valid_scores.std() # 标准差，反映分数波动
    }
    
    print(f"📊 分数统计: 平均分={stats['average_score']:.2f}, 最高分={stats['max_score']}, 数量={stats['total_reports']}")

    # 3. 大模型总结 (LLM Summary)
    final_summary = "未执行总结"
    
    # 拼接所有单篇报告的总结
    # 截取每篇summary的前200字防止token溢出，仅作为示例
    combined_text = "\n".join([f"【报告{i+1}】{str(s)[:300]}..." for i, s in enumerate(df['summary'].dropna())])
    
    if api_key and combined_text:
        print("🤖 正在调用大模型生成总项目总结...")
        try:
            client = OpenAI(api_key=api_key, base_url=base_url)
            
            prompt = f"""
            你是一个项目评估专家。以下是{len(df)}份行业报告的单独评测摘要集合。
            请根据这些摘要，写一份“项目整体质量评估报告”。
            
            要求：
            1. 概括所有报告的整体表现（强项与弱项）。
            2. 指出这些报告中存在的共性问题。
            3. 给出一份针对整个项目组的改进建议。
            4. 保持客观、专业，字数控制在500字左右。
            
            摘要集合如下：
            {combined_text[:10000]} 
            """
            # 注意：限制了字符数防止超出上下文窗口
            
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            final_summary = response.choices[0].message.content
            print("✅ 总结生成成功！")
            
        except Exception as e:
            print(f"❌ 大模型调用失败: {e}")
            final_summary = f"总结生成失败: {e}"
    else:
        print("⚠️ 未提供API Key或没有摘要内容，跳过大模型总结。")

    # 4. 导出结果
    # 创建一个包含统计信息和总结的新DataFrame
    summary_data = {
        'Metric': ['Total Reports', 'Average Score', 'Max Score', 'Min Score', 'Project Summary'],
        'Value': [stats['total_reports'], f"{stats['average_score']:.2f}", stats['max_score'], stats['min_score'], final_summary]
    }
    summary_df = pd.DataFrame(summary_data)
    
    # 也可以选择把统计结果追加到原数据的一个新Sheet里
    try:
        with pd.ExcelWriter(output_path) as writer:
            df.to_excel(writer, sheet_name='Original_Data', index=False)
            summary_df.to_excel(writer, sheet_name='Project_Analysis', index=False)
        print(f"💾 结果已保存至: {output_path}")
    except Exception as e:
        print(f"❌ 保存Excel失败: {e}")
# ==============================================================================
# 4. 主程序入口
# ==============================================================================

def main(): 
    # workers = 5
    # INPUT_DIR = r"D:\Desktop\12_11_data"#args.input_dir
    
    # if not os.path.exists(INPUT_DIR):
    #     print(f"❌ 错误: 输入目录不存在 -> {INPUT_DIR}")
    #     return

    # # 定义子目录
    # METRICS_DIR = os.path.join(INPUT_DIR, "md_metrics_json") # 结构化中间结果
    # RACE_OUTPUT_DIR = os.path.join(INPUT_DIR, "race_eval_json") # LLM 最终结果
    # CRITERIA_DB_PATH = os.path.join(INPUT_DIR, "_criteria_db.json") # 缓存
    # EXCEL_OUTPUT = os.path.join(INPUT_DIR, "final_report.xlsx")
    # FAILED_LOG = os.path.join(INPUT_DIR, "failed_exports.txt")

    # print(f"👉 开始全流程评测")
    # print(f"📂 输入目录: {INPUT_DIR}")
    
    # # 1. 运行结构计量
    # metrics_evaluator = MetricsEvaluator()
    # metrics_evaluator.process_directory(INPUT_DIR, METRICS_DIR)

    # # 2. 运行 LLM 评测 (依赖结构计量结果)
    # race_evaluator = MarkdownEvaluator(metrics_dir=METRICS_DIR, criteria_db_path=CRITERIA_DB_PATH)
    # os.makedirs(RACE_OUTPUT_DIR, exist_ok=True)
    # race_evaluator.batch_process_parallel(INPUT_DIR, RACE_OUTPUT_DIR, max_workers=workers)

    # # 3. 导出 Excel
    # export_scores_to_excel(RACE_OUTPUT_DIR, EXCEL_OUTPUT, FAILED_LOG)

    # print("\n🎉 全流程结束！")
    
    input_file = r"D:\Desktop\12_11_data\final_report.xlsx"  # 或者 "output.xlsx"
    
    # 请替换为您的 API 配置 (与之前脚本一致)
    my_api_key = os.environ.get("OPENAI_API_KEY", "")
    my_base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/") 
    
    if os.path.exists(input_file):
        process_excel_report(input_file, api_key=my_api_key, base_url=my_base_url)
    else:
        print("未找到输入文件，请检查路径。")
    

if __name__ == "__main__":
    main()