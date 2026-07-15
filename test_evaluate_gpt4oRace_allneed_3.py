# test_evaluate_gpt4oRace_allneed_3.py
import os, time, json
from openai import OpenAI           
from openai.types.chat import ChatCompletion
from typing import List, Dict, Optional, Tuple, Any
import fitz
import re, unicodedata, tempfile
import json_repair
from datetime import datetime
from prompt import race_prompt, race_criteria_prompt_2, race_prompt_dynamic
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# ★★★ 引入公共模块 ★★★
import common_utils

# 获取配置 (tag="race" 会自动设定 race 的输出目录)
TODAY_TAG, LOG_DIR, INPUT_DIR, OUTPUT_DIR = common_utils.get_config("race")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CRITERIA_DB_PATH = os.path.join(INPUT_DIR, "_criteria_db.json")
METRICS_DIR = os.path.join(INPUT_DIR, "md_metrics_json")

# ========= 2️⃣ 评测器 =========
def _norm_question(q: str) -> str:
    q = (q or "").strip()
    q = unicodedata.normalize("NFKC", q)
    q = re.sub(r"\s+", " ", q)
    return q

def _strip_weights_for_prompt(criterions: dict) -> dict:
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

def _load_criteria_db() -> dict:
    try:
        with open(CRITERIA_DB_PATH, "r", encoding="utf-8") as f: return json.load(f)
    except Exception: return {}

def _save_criteria_db(db: dict) -> None:
    os.makedirs(os.path.dirname(CRITERIA_DB_PATH), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".criteria_db_", suffix=".tmp", dir=os.path.dirname(CRITERIA_DB_PATH))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f: json.dump(db, f, ensure_ascii=False, indent=2)
        os.replace(tmp, CRITERIA_DB_PATH)
    finally:
        try:
            if os.path.exists(tmp): os.remove(tmp)
        except Exception: pass

def get_cached_criterions(question: str) -> dict | None:
    key = _norm_question(question)
    db = _load_criteria_db()
    val = db.get(key)
    return val if isinstance(val, dict) else None

def set_cached_criterions(question: str, criterions: dict) -> None:
    key = _norm_question(question)
    db = _load_criteria_db()
    db[key] = criterions
    _save_criteria_db(db)

def fill_race_prompt_dynamic(tmpl: str, criterions: dict, task_prompt: str, article_text: str) -> str:
    crit_no_weight = _strip_weights_for_prompt(criterions)
    crit_json_min = json.dumps(crit_no_weight, ensure_ascii=False, indent=2)
    return tmpl.format(criteria_list=crit_json_min, task_prompt=task_prompt, article=article_text)

def weighted_scores_from_result(criterions_with_weight: dict, model_result: dict) -> dict:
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

class MarkdownEvaluator:
    def __init__(self):
        self.llm_chatgpt = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/")
        )
        self.race_prompt=race_prompt_dynamic()
        self.criterion_prompt=race_criteria_prompt_2()
        self._print_lock = threading.Lock()
        self._concurrency_sema = None
        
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

    def build_messages(self, content: Dict) -> List[Dict]:
        raw_text = content.get("text", "") or ""
        # print(f"raw_text: {raw_text}")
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
        filled = fill_race_prompt_dynamic(self.race_prompt, criterions=criterions, task_prompt=question or "", article_text=article_text)
        messages = [
            {"role": "system", "content": ("你是一名行业报告评估专家。请严格按指令输出一个可解析的 JSON，禁止任何多余文本/引言/代码块标记。评分需严格、抓住任何缺点进行扣分。")},
            {"role": "user", "content": [{"type": "text", "text": filled}]}
        ]
        return messages
 
    _BODY_MARKERS = (r"====\s*报告正文如下\s*====", r"报告正文如下", r"报告正文", r"正文如下", r"正文", r"^#\s+.+")

    def _find_line_idx(self, patterns: Tuple[str, ...], lines: List[str]) -> Optional[int]:
        for i, ln in enumerate(lines):
            for pattern in patterns:
                if pattern == r"^#\s+.+":
                    if ln.lstrip().startswith("# "): return i
                elif re.search(pattern, ln, re.IGNORECASE): return i
        return None

    def _gen_criterions(self, task_prompt: str, *, force_refresh: bool = False) -> dict:
        q = _norm_question(task_prompt)
        if not force_refresh:
            cached = get_cached_criterions(q)
            if cached:
                self._safe_print(f"[CRITERIA] ✅ 缓存命中 | 题目: {q}")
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
        set_cached_criterions(q, obj)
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

    def _process_one_and_write(self, entry: Dict[str, Any]) -> Tuple[str, bool, str]:
        md_path = entry["path"]
        name_id = entry.get("name_id") or os.path.splitext(os.path.basename(md_path))[0]
        safe_name = common_utils.safe_filename(name_id.strip()[:20])
        if self._concurrency_sema: self._concurrency_sema.acquire()
        try:
            fname = name_id
            result = self.process_markdown(md_path, meta=entry)
            out_path = os.path.join(OUTPUT_DIR, safe_name + ".json")
            if result["status"] == "success":
                with open(out_path, "w", encoding="utf-8") as fh: fh.write(json.dumps(result["evaluation"], ensure_ascii=False, indent=2))
                return (fname, True, out_path)
            else:
                err_path = os.path.join(OUTPUT_DIR, safe_name + ".err.txt")
                with open(err_path, "w", encoding="utf-8") as fh: fh.write(f"文件名为：{fname}\n"); fh.write(f"❌ 评测失败：{result['error']}")
                return (fname, False, err_path)
        except Exception as e: return (os.path.basename(md_path), False, f"线程内部异常: {e}")
        finally:
            if self._concurrency_sema: self._concurrency_sema.release()

    def batch_process_parallel(self, directory: str, max_workers: int = 6, limit: Optional[int] = None, use_semaphore: bool = True):
        # ★★★ 使用 common_utils 获取文件列表 ★★★
        md_entries = common_utils.discover_files(directory)
        
        if not md_entries: raise ValueError("源目录中没有可评测的文本文件")
        if limit and limit > 0: md_entries = md_entries[:limit]
        self._concurrency_sema = threading.BoundedSemaphore(max_workers) if use_semaphore else None
        self._safe_print(f"发现 {len(md_entries)} 份大纲，准备并行评测…（max_workers={max_workers}）\n")
        successes, failures = 0, 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {executor.submit(self._process_one_and_write, entry): entry for entry in md_entries}
            for fut in as_completed(future_to_file):
                meta = future_to_file[fut]
                fname = meta.get("name_id") or os.path.basename(meta["path"])
                try:
                    file_name, ok, info = fut.result()
                    if ok: successes += 1; self._safe_print(f"  ✅ [{successes}] {file_name} 保存至 {os.path.relpath(info)}")
                    else: failures += 1; self._safe_print(f"  ❌ [{failures}] {file_name} 失败，写入 {os.path.relpath(info)}")
                except Exception as e: failures += 1; self._safe_print(f"  ❌ [{failures}] {fname} 线程任务异常：{e}")
        self._safe_print(f"\n并行评测完成！成功 {successes}，失败 {failures}。")
 
    def repair_json_output(self,content: str) -> str:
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

    def evaluate_text(self, text: str) -> str:
        try:
            if not text.strip(): raise ValueError("输入文本为空")
            content = {"text": text, "has_links": "http" in text.lower(), "images": []}
            messages = self.build_messages(content)
            _, evaluation = self.evaluate_content(messages)
            if evaluation is None: return "⚠️ 评估结果为空"
            return evaluation
        except Exception as e: return f"❌ 评测失败: {str(e)}"

    def _find_metrics_file_for_md(self, md_path: str, meta: Optional[Dict[str, Any]] = None) -> Optional[str]:
        base_name = meta.get("name_id") if meta and meta.get("name_id") else os.path.splitext(os.path.basename(md_path))[0]
        safe_name = common_utils.safe_filename(base_name.strip()[:20])
        base = safe_name + ".json"
        if os.path.isdir(METRICS_DIR):
            p = os.path.join(METRICS_DIR, base)
            if os.path.isfile(p): print(f"文件{p}存在"); return p
            print(f"文件{p}不存在")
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

    def extract_text_from_pdf(self,pdf_path: str) -> str:
        try:
            doc = fitz.open(pdf_path)
            full_text = ""
            for page in doc: full_text += page.get_text()
            doc.close()
            return full_text.strip()
        except Exception as e: raise Exception(f"PDF提取失败: {str(e)}")

    def evaluate_pdf(self, pdf_path: str) -> str:
        try:
            text = self.extract_text_from_pdf(pdf_path)
            if not text: raise ValueError("PDF中未提取到有效内容")
            return self.evaluate_text(text)
        except Exception as e: return f"❌ PDF评估失败: {str(e)}"
 
    def extract_md_content(self, md_path: str) -> Dict:
        try:
            with open(md_path, 'r', encoding='utf-8') as f:
                content = {"text": f.read(), "has_links": False, "images": []}
                if "http" in content["text"].lower(): content["has_links"] = True
                return content
        except Exception as e: raise Exception(f"Markdown/MDX提取失败: {str(e)}")

    def process_markdown(self, md_path: str, meta: Optional[Dict[str, Any]] = None) -> Dict:
        try:
            print(f"正在处理: {os.path.basename(md_path)}...")
            content = self.extract_md_content(md_path)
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
            criterions_for_weight = get_cached_criterions(_norm_question(question_for_weight)) or {}
            if criterions_for_weight:
                weighted10 = weighted_scores_from_result(criterions_for_weight, evaluation)
                evaluation["_weighted_meta"] = {
                    "comprehensiveness_0_10": weighted10.get("comprehensiveness", 0.0),
                    "insight_0_10": weighted10.get("insight", 0.0),
                    "instruction_following_0_10": weighted10.get("instruction_following", 0.0),
                    "readability_0_10": weighted10.get("readability", 0.0),
                    "question_norm": _norm_question(question_for_weight)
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
                print(f"[DEBUG] 文件: {os.path.basename(md_path)}")
                print(f"[DEBUG] 全文长度: {full_len}, 正文长度: {body_len}, 提取模式: {_diag['mode']}")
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
            print(f"错误为：{e}")
            return {"status": "error", "filename": (meta.get("name_id") if meta and meta.get("name_id") else os.path.basename(md_path)), "error": str(e)}

    def batch_process(self, directory: str):
        md_entries = common_utils.discover_files(directory)
        if not md_entries: raise ValueError("源目录中没有可评测的文本文件")
        print(f"发现 {len(md_entries)} 份大纲，开始批量评测…\n")
        for idx, entry in enumerate(md_entries, 1):
            md_path = entry["path"]
            fname = entry.get("name_id") or os.path.basename(md_path)
            print(f"[{idx}/{len(md_entries)}] 处理 {fname} …")
            result = self.process_markdown(md_path, meta=entry)
            safe_name = common_utils.safe_filename(fname.strip()[:20])
            out_path = os.path.join(OUTPUT_DIR, safe_name + ".json")
            if result["status"] == "success":
                with open(out_path, "w", encoding="utf-8") as fh: fh.write(json.dumps(result["evaluation"], ensure_ascii=False, indent=2))
                print(f"  ✅ 已保存 {os.path.relpath(out_path)}")
            else:
                err_path = os.path.join(OUTPUT_DIR, safe_name + ".err.txt")
                with open(err_path, "w", encoding="utf-8") as fh: fh.write(f"文件名为：{fname}"); fh.write(f"❌ 评测失败：{result['error']}")
                print(f"  ❌ 失败，错误写入 {os.path.relpath(err_path)}")
        print("\n全部评测流程结束！")
 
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
                    if hasattr(e, 'response') and e.response is not None: print("[DEBUG] API 响应内容:", e.response.text)
                    return None, f"评估失败: {str(e)}"
                time.sleep(2)
        return None, "评估失败: 未知错误"

if __name__ == "__main__":
    evaluator = MarkdownEvaluator()
    try: 
        evaluator.batch_process_parallel(INPUT_DIR, max_workers=10)
    except Exception as e:
        print(f"程序运行出错: {str(e)}")