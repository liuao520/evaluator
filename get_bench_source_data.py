import os
import json
import pandas as pd
from typing import List, Dict, Optional
import re


def normalize_for_filename(text: str, max_len: int = 25) -> str:
    """
    规范化文本用于文件名匹配：
    - 去除首尾空白
    - 压缩多空格为单空格
    - 截取前 max_len 个字符
    """
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', str(text).strip())
    return text[:max_len]


def find_matching_md_file(question: str, md_dir: str, key_len: int = 25) -> Optional[str]:
    """
    根据问题文本，在目录中查找匹配的 .md 文件
    
    Args:
        question: 问题文本
        md_dir: .md 文件所在目录
        key_len: 用于匹配的文件名前缀长度
    
    Returns:
        匹配的文件路径，如果未找到返回 None
    """
    if not os.path.isdir(md_dir):
        return None
    
    # 规范化问题文本用于匹配
    question_key = normalize_for_filename(question, key_len)
    
    # 遍历目录中的所有 .md 文件
    for filename in os.listdir(md_dir):
        if not filename.lower().endswith('.md'):
            continue
        
        # 去掉 .md 后缀，获取文件名主体
        file_base = os.path.splitext(filename)[0]
        file_key = normalize_for_filename(file_base, key_len)
        
        # 精确匹配或包含匹配
        if question_key == file_key or question_key in file_base or file_base.startswith(question_key):
            return os.path.join(md_dir, filename)
    
    # 如果精确匹配失败，尝试模糊匹配（问题文本包含在文件名中）
    question_key_lower = question_key.lower()
    for filename in os.listdir(md_dir):
        if not filename.lower().endswith('.md'):
            continue
        file_base = os.path.splitext(filename)[0].lower()
        if question_key_lower in file_base or file_base in question_key_lower:
            return os.path.join(md_dir, filename)
    
    return None


def read_md_content(md_path: str) -> str:
    """读取 .md 文件内容"""
    try:
        with open(md_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"⚠️ 读取文件失败 {md_path}: {e}")
        return ""


def extract_questions_from_excel(excel_path: str) -> List[str]:
    """
    从 Excel 文件提取第二列（问题）
    
    Args:
        excel_path: Excel 文件路径
    
    Returns:
        问题列表
    """
    try:
        df = pd.read_excel(excel_path, engine="openpyxl")
        if df.shape[1] < 2:
            raise ValueError("Excel 至少应包含两列，第二列为问题内容")
        # 提取第二列（索引为1），去除空值，转为字符串列表
        questions = df.iloc[:, 1].dropna().astype(str).tolist()
        return questions
    except Exception as e:
        print(f"❌ 读取 Excel 失败: {e}")
        return []


def generate_jsonl(
    excel_path: str,
    md_dir: str,
    output_path: str,
    key_len: int = 25
) -> None:
    """
    从 Excel 提取问题，匹配 .md 文件，生成 JSONL 格式
    
    Args:
        excel_path: Excel 文件路径
        md_dir: .md 文件所在目录
        output_path: 输出的 JSONL 文件路径
        key_len: 用于匹配的文件名前缀长度
    """
    # 1. 从 Excel 提取问题
    questions = extract_questions_from_excel(excel_path)
    if not questions:
        print("❌ 未提取到任何问题")
        return
    
    print(f"📋 从 Excel 提取到 {len(questions)} 个问题")
    
    # 2. 生成 JSONL 数据
    jsonl_data: List[Dict[str, str]] = []
    matched_count = 0
    unmatched_questions: List[str] = []
    
    for idx, question in enumerate(questions, start=1):
        # 生成 ID（3位数字，如 001, 002）
        item_id = f"{idx:03d}"
        
        # 查找匹配的 .md 文件
        md_path = find_matching_md_file(question, md_dir, key_len)
        
        if md_path:
            # 读取 .md 文件内容
            article_content = read_md_content(md_path)
            matched_count += 1
            print(f"✅ [{item_id}] 匹配成功: {os.path.basename(md_path)}")
        else:
            # 未找到匹配文件
            article_content = ""
            unmatched_questions.append(question)
            print(f"⚠️ [{item_id}] 未找到匹配的 .md 文件")
        
        # 构建 JSON 对象
        json_obj = {
            "id": item_id,
            "prompt": question,
            "article": article_content,
            "language":"zh"
            
        }
        jsonl_data.append(json_obj)
    
    # 3. 写入 JSONL 文件（每行一个 JSON 对象）
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for obj in jsonl_data:
                json_line = json.dumps(obj, ensure_ascii=False)
                f.write(json_line + '\n')
        
        print(f"\n✅ JSONL 文件生成成功: {output_path}")
        print(f"📊 统计信息:")
        print(f"  - 总问题数: {len(questions)}")
        print(f"  - 成功匹配: {matched_count}")
        print(f"  - 未匹配: {len(unmatched_questions)}")
        
        if unmatched_questions:
            print(f"\n⚠️ 未匹配的问题（前5个）:")
            for q in unmatched_questions[:5]:
                print(f"  - {q[:50]}...")
    
    except Exception as e:
        print(f"❌ 写入 JSONL 文件失败: {e}")


if __name__ == "__main__":
    # 配置路径
    excel_path = r"D:\Desktop\11.05数据测试.xlsx"
    md_dir = r"D:\Desktop\liuhao\evaluator\11_11_项目报告\11_11_xueshu_大纲"
    output_path = os.path.join(os.path.dirname(excel_path), "bench_source_data.jsonl")
    
    # 检查路径是否存在
    if not os.path.exists(excel_path):
        print(f"❌ Excel 文件不存在: {excel_path}")
        exit(1)
    
    if not os.path.isdir(md_dir):
        print(f"❌ .md 文件目录不存在: {md_dir}")
        exit(1)
    
    # 执行生成
    generate_jsonl(
        excel_path=excel_path,
        md_dir=md_dir,
        output_path=output_path,
        key_len=25  # 使用前25个字符匹配文件名
    )

