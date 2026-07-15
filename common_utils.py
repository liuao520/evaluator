# common_utils.py
# -*- coding: utf-8 -*-
import os
import json
import argparse
import re
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Set

# === 静态配置 ===
# 即使有这个列表，我们也将在 _is_ignored_file 中增加前缀判断，双重保险
SESSION_FIXED_FILENAMES = {
    "data_summary_1.txt",          # 修复：添加单后缀版本
    "data_summary_1.txt.txt",      # 双后缀版本
    "query_data_1.txt",
    "query_data_1.txt.txt", 
    "structs.md.txt",
    "structs.md",
}

def get_config(script_tag: str) -> Tuple[str, str, str, str]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, help="日期格式 M_D，如 12_2", default=None)
    parser.add_argument("--mode", type=str, choices=["online", "test"], help="运行模式", default="test")
    
    args, unknown = parser.parse_known_args()
    
    if not args.date:
        args.date = f"{datetime.now().month}_{datetime.now().day}"
        
    today_tag = args.date
    log_dir = f"{today_tag}_项目报告"
    
    if args.mode == "online":
        target_input_dir = os.path.join(log_dir, f"{today_tag}_online_大纲")
    else:
        target_input_dir = os.path.join(log_dir, f"{today_tag}_deeptest_大纲")

    if script_tag == "metrics":
        output_dir = os.path.join(target_input_dir, "md_metrics_json")
    elif script_tag == "race":
        output_dir = os.path.join(target_input_dir, "report_ol_han_1md")
    else:
        output_dir = target_input_dir

    print(f"👉 [{script_tag}] 当前执行: 日期={today_tag}, 输入目录={target_input_dir}")
    return today_tag, log_dir, target_input_dir, output_dir

def safe_filename(name: str, max_len: int = 20) -> str:
    if not name:
        return "empty"
    name = name[:max_len]
    name = re.sub(r'[\\/:*?"<>|]', '', name)
    name = name.strip().strip("_")
    return name or "empty"

def _resolve_relative_path(base_dir: str, candidate: str) -> Optional[str]:
    if not candidate:
        return None
    candidate = candidate.replace("\\", os.sep)
    if os.path.isabs(candidate):
        return candidate
    abs_input = os.path.abspath(base_dir)
    roots = [
        os.path.abspath(os.path.join(abs_input, os.pardir, os.pardir)),
        os.path.abspath(os.path.join(abs_input, os.pardir)),
        abs_input,
    ]
    for root in roots:
        probe = os.path.normpath(os.path.join(root, candidate))
        if os.path.exists(probe):
            return probe
    return os.path.normpath(os.path.join(roots[0], candidate))

def _is_ignored_file(filename: str) -> bool:
    """
    增强的过滤逻辑：
    1. 检查是否在黑名单集合中
    2. 检查是否以特定前缀开头（如 data_summary, query_data）
    """
    name = filename.lower().strip()
    
    # 1. 精确匹配
    if name in SESSION_FIXED_FILENAMES:
        return True
        
    # 2. 前缀模糊匹配 (强力过滤)
    if name.startswith("data_summary"):
        return True
    if name.startswith("query_data"):
        return True
    if name.startswith("structs"):
        return True
        
    # 3. 扩展名过滤 (只允许 .md, .mdx, .txt，但排除 .txt.txt 这种怪异组合)
    # 如果你只想处理 markdown，可以把 .txt 也禁用了
    # if not name.endswith(('.md', '.mdx')): 
    #     return True
        
    return False

def _load_session_entries(input_dir: str) -> Optional[List[Dict[str, str]]]:
    ctx_filename = "session_context_results.json"
    ctx_path = os.path.join(input_dir, ctx_filename)
    
    if not os.path.isfile(ctx_path):
        print(f"[Info] 未找到上下文文件: {ctx_path}，将切换至递归扫描模式。")
        return None
        
    print(f"[Info] 正在从上下文加载文件: {ctx_path}")
    try:
        with open(ctx_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[Error] 读取上下文文件失败: {e}")
        return None

    entries: List[Dict[str, str]] = []
    for item in data: 
        saved_files = item.get("saved_files") or []
        text_path = None
        
        # 1. 遍历 saved_files 寻找有效且非垃圾的文件
        for rel in saved_files:
            fname = os.path.basename(rel)
            # ★★★ 关键：调用增强的过滤函数 ★★★
            if _is_ignored_file(fname):
                # print(f"[Debug] 忽略垃圾文件: {fname}") 
                continue
            
            candidate = _resolve_relative_path(input_dir, rel)
            if candidate and os.path.isfile(candidate):
                text_path = candidate
                break 
        
        # 2. 如果 saved_files 里全是垃圾文件，尝试从 texts_dir 找
        if not text_path:
            texts_dir = item.get("texts_dir")
            if texts_dir:
                abs_text_dir = _resolve_relative_path(input_dir, texts_dir)
                if abs_text_dir and os.path.isdir(abs_text_dir):
                    for fname in sorted(os.listdir(abs_text_dir)):
                        # ★★★ 关键：调用增强的过滤函数 ★★★
                        if _is_ignored_file(fname):
                            continue
                            
                        candidate = os.path.join(abs_text_dir, fname)
                        if os.path.isfile(candidate):
                            text_path = candidate
                            break
                            
        if not text_path or not os.path.isfile(text_path):
            continue
            
        entries.append({
            "path": text_path,
            "name_id": item.get("name_id") or os.path.splitext(os.path.basename(text_path))[0],
            "session_id": item.get("sessQuesId") or item.get("session_id") or "",
        }) 
    return entries

def discover_files(input_dir: str, recursive: bool = True) -> List[Dict[str, str]]:
    # 1. 尝试 JSON 方式
    session_entries = _load_session_entries(input_dir)
    if session_entries:
        return session_entries
        
    # 2. 降级：扫描方式
    print(f"[Info] 扫描目录: {input_dir} (Recursive={recursive})")
    entries: List[Dict[str, str]] = []
    if recursive:
        for root, _, files in os.walk(input_dir):
            for f in files:
                # ★★★ 关键：扫描模式也要过滤 ★★★
                if _is_ignored_file(f):
                    continue
                    
                if f.lower().endswith((".md", ".mdx")):
                    path = os.path.join(root, f)
                    entries.append({
                        "path": path,
                        "name_id": os.path.splitext(f)[0],
                        "session_id": "",
                    })
    else:
        for f in os.listdir(input_dir):
            if _is_ignored_file(f):
                continue
                
            if f.lower().endswith((".md", ".mdx")):
                path = os.path.join(input_dir, f)
                entries.append({
                    "path": path,
                    "name_id": os.path.splitext(f)[0],
                    "session_id": "",
                })
    return entries