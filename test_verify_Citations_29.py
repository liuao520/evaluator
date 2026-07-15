import os
import json
import time
import asyncio
import re
import argparse  # 新增
from typing import Any, Dict, List, Tuple, Optional
from urllib.parse import urlparse, parse_qs
from datetime import datetime
import requests
import pandas as pd
 
from test_smilier_text import ContentVerifier, VerificationResult
from openai import OpenAI

# ========== 动态配置  ==========
def get_config():
    parser = argparse.ArgumentParser()
    # 接收外部传入的日期和模式
    parser.add_argument("--date", type=str, default=None, help="日期格式 M_D")
    parser.add_argument("--mode", type=str, choices=["online", "test"], default="test", help="运行模式")
    
    args, unknown = parser.parse_known_args()
    
    # 如果没有传入日期，默认使用当天
    if not args.date:
        from datetime import datetime
        args.date = f"{datetime.now().month}_{datetime.now().day}"
        
    today_tag = args.date
    log_dir = f"{today_tag}_项目报告"
    
    if args.mode == "online":
        # 线上路径
        md_dir = os.path.join(log_dir, f"{today_tag}_online_大纲")
    else:
        # 测试路径 (deeptest)
        md_dir = os.path.join(log_dir, f"{today_tag}_deeptest_大纲")
        
    return today_tag, log_dir, md_dir

# 获取配置
TODAY_TAG, LOG_DIR, MD_DIR = get_config()
print(f"👉 [2.9 引用验证] 当前执行: 日期={TODAY_TAG}, 目录={MD_DIR}")
 
# ========== 基础配置 ==========
# TODAY_TAG = f"{datetime.now().month}_{datetime.now().day}" 
# #today_tag = "10_29"
# LOG_DIR  = f"{TODAY_TAG}_项目报告"
# # MD_DIR = os.path.join(LOG_DIR, f"{TODAY_TAG}_online_大纲") 
# MD_DIR = os.path.join(LOG_DIR, f"{TODAY_TAG}_deeptest_大纲") 


def read_attach_results(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_urls(source_url: str) -> List[str]:
    """
    智能URL分割器（鲁棒版）
    
    处理场景：
    1. 单个URL：直接返回
    2. 多个URL用逗号/空格/分号分隔：正确拆分
    3. URL内部包含逗号（如路径参数）：不拆分
    4. 混合分隔符：统一处理
    
    示例：
    - "https://a.com/news,cjpl,123.html" → ["https://a.com/news,cjpl,123.html"]
    - "https://a.com, https://b.com" → ["https://a.com", "https://b.com"]
    - "url1;url2" → ["url1", "url2"]
    """
    if not source_url:
        return []
    
    source_url = str(source_url).strip()
    
    # ========== 第1步：标准化分隔符 ==========
    # 将常见分隔符（换行、分号、制表符）统一替换为逗号
    normalized = source_url
    normalized = re.sub(r'[\n\r\t]+', ',', normalized)  # 换行/制表符 → 逗号
    normalized = re.sub(r'[;；]', ',', normalized)       # 分号（中英文）→ 逗号
    
    # ========== 第2步：智能URL提取 ==========
    # 使用正则表达式匹配完整的URL（包括可能含逗号的路径）
    url_pattern = re.compile(
        r'(?:'
        # HTTP/HTTPS协议
        r'(?:https?://)'
        r'(?:'
        # 域名部分（支持IP和域名）
        r'(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)*'
        r'[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?'
        r'|'
        # IP地址
        r'(?:\d{1,3}\.){3}\d{1,3}'
        r')'
        # 可选的端口
        r'(?::\d+)?'
        # 路径部分（关键：允许逗号、参数等）
        r'(?:/[^\s,]*)?'  # 修改：遇到逗号+空格才停止（而非单纯逗号）
        r'|'
        # 或者：非HTTP开头，但看起来像URL的字符串（宽松模式）
        r'(?:[a-zA-Z0-9\-]+\.)+[a-zA-Z]{2,}(?:/[^\s,]*)?'
        r')',
        re.IGNORECASE
    )
    
    # 提取所有匹配的URL
    urls = url_pattern.findall(normalized)
    
    # ========== 第3步：后处理和去重 ==========
    cleaned_urls = []
    for url in urls:
        url = url.strip()
        
        # 跳过空字符串和明显的非URL
        if not url or len(url) < 5:
            continue
        
        # 补全协议（如果缺失）
        if not url.startswith(('http://', 'https://')):
            # 检查是否像域名
            if '.' in url and not url.startswith('.'):
                url = 'https://' + url
            else:
                # 可能是相对路径或无效URL，跳过
                continue
        
        # 验证URL基本格式
        if is_valid_url_format(url):
            cleaned_urls.append(url)
    
    # 去重并保持顺序
    unique_urls = list(dict.fromkeys(cleaned_urls))
    
    # ========== 第4步：降级处理（如果正则没匹配到） ==========
    if not unique_urls:
        # 回退到简单分割（但先检查是否是单个URL）
        if source_url.startswith(('http://', 'https://')):
            # 单个URL，直接返回
            return [source_url]
        else:
            # 尝试按逗号+空格分割
            tokens = [t.strip() for t in normalized.split(',') if t.strip()]
            # 过滤掉明显不是URL的片段
            tokens = [t for t in tokens if len(t) > 5 and ('.' in t or t.startswith('http'))]
            unique_urls = list(dict.fromkeys(tokens))
    
    return unique_urls


def is_valid_url_format(url: str) -> bool:
    """
    验证URL基本格式是否合法
    
    检查项：
    1. 包含协议（http/https）
    2. 包含域名
    3. 不包含明显的无效字符
    """
    try:
        result = urlparse(url)
        
        # 必须有scheme和netloc
        if not result.scheme or not result.netloc:
            return False
        
        # scheme必须是http或https
        if result.scheme not in ('http', 'https'):
            return False
        
        # netloc不能为空且必须包含点（除非是localhost或IP）
        netloc = result.netloc.lower()
        if not netloc:
            return False
        
        # 检查是否包含明显的无效字符（中文、空格等）
        # 注意：URL编码后的中文（如%E4%B8%AD）是合法的
        if re.search(r'[\s\u4e00-\u9fff]', url):  # 未编码的中文或空格
            return False
        
        return True
        
    except Exception:
        return False


def normalize_url(url: str) -> str:
    """
    URL标准化：修复常见问题
    
    1. 去除多余空格
    2. 修复缺失的协议
    3. 去除fragment（#锚点）
    4. 统一域名大小写
    """
    url = url.strip()
    
    # 修复缺失的协议
    if not url.startswith(('http://', 'https://')):
        if url.startswith('//'):
            url = 'https:' + url
        elif '.' in url:
            url = 'https://' + url
    
    try:
        parsed = urlparse(url)
        # 重建URL，去除fragment
        normalized = f"{parsed.scheme}://{parsed.netloc.lower()}{parsed.path}"
        if parsed.query:
            normalized += f"?{parsed.query}"
        return normalized
    except:
        return url


def fetch_url_text(url: str, timeout: int = 15) -> Tuple[int, str]:
    """
    增强版URL抓取（添加重试和错误处理）
    """
    # 先标准化URL
    url = normalize_url(url)
    
    if not is_valid_url_format(url):
        print(f"❌ 无效URL格式: {url}")
        return 0, ""
    
    try:
        # 添加User-Agent避免被反爬
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        # 先 HEAD 获取状态
        try:
            h = requests.head(url, timeout=timeout, headers=headers, allow_redirects=True)
            status = h.status_code
        except Exception:
            status = 0

        # 再 GET 获取正文
        print(f'📡 正在抓取: {url}')
        r = requests.get(url, timeout=timeout, headers=headers, allow_redirects=True)
        status = r.status_code or status
        print(f'✅ HTTP状态: {status}')
        
        if status == 200:
            # 尝试使用正确的编码
            r.encoding = r.apparent_encoding or 'utf-8'
            text = r.text or ""
        else:
            text = ""
        
        return status, text
        
    except requests.exceptions.Timeout:
        print(f"⏱️ 请求超时: {url}")
        return 0, ""
    except requests.exceptions.ConnectionError:
        print(f"🔌 连接失败: {url}")
        return 0, ""
    except Exception as e:
        print(f"❌ 抓取失败: {url}, 错误: {e}")
        return 0, ""


async def verify_one_claim(verifier: ContentVerifier, claim: str, page_text: str) -> VerificationResult:
    return await verifier.verify(claim=claim, webpage=page_text, use_vector_api=True)


def build_llm_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/")
    )


def llm_authenticity_summary(client: OpenAI, report_id: str, items: List[Dict[str, Any]]) -> str:
    """
    调用模型，基于每条引用的打分、可达性等字段，生成真实性总结（返回纯文本）。
    """
    system = {
        "role": "system",
        "content": (
            "你是一个严格的学术引用核验助手。请基于给定数据，输出整体真实性总结，"
            "结论要简洁、数据驱动，不要重复原文。中文说清楚，要有数据分析和逻辑推理"
        )
    }
    user_content = {
        "report_id": report_id,
        "citations": items
    }
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[system, {"role": "user", "content": json.dumps(user_content, ensure_ascii=False)}],
            temperature=0
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        return f"模型总结失败: {e}"

    
async def main( 
    attach_path: str = os.path.join(MD_DIR, "attach_results_url_validity.json"),
    output_excel: str = os.path.join(MD_DIR, "citations_verification_validity.xlsx"),
    similarity_threshold: float = 60.0,
):
    data = read_attach_results(attach_path) 

    verifier = ContentVerifier()
    llm = build_llm_client()

    detail_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    
    # 定义 Excel 'details' 表的列顺序
    detail_cols = [
        "report_id", "citation_index", "evidence", 
        "source_url", "target_url", "http_status", 
        "overall_score", "confidence", "is_authentic",
        "matched_segments", "explanation"
    ]

    for block in data:
        report_id = str(block.get("thread_id", "")).strip()
        name_id  = str(block.get("name_id", "")).strip() 
        def _sanitize_filename(name: str) -> str:
            """清洗成安全文件名（避免 / : ? * 等非法字符）"""
            name = name.replace("/", "_")
            return re.sub(r'[\\:*?"<>|]+', "_", name) or "unnamed.txt"
        name_id = _sanitize_filename(name_id)
        
        mapped_items: List[Dict[str, Any]] = block.get("mapped_items") or []

        # --- 针对每个 report 进行统计 ---
        report_scores: List[float] = []
        report_valid_cnt = 0
        report_total_cnt = 0 # 现在统计的是 URL 总数
        report_citation_for_llm: List[Dict[str, Any]] = []
        # ---

        for idx, it in enumerate(mapped_items, start=1):
            evidence = str(it.get("evidence", "")).strip()
            src = str(it.get("source_url", "")).strip()
            urls = split_urls(src)

            # --- !!! 这里是主要修改点 !!! ---
            # 如果没有 URL，也为这个 evidence 创建一条失败记录
            if not urls:
                report_total_cnt += 1 # 计为1次尝试
                row = {
                    "report_id": report_id,
                    "citation_index": idx,
                    "evidence": evidence,
                    "source_url": src,
                    "target_url": None, # 新增列：本次处理的具体 URL
                    "http_status": 0,
                    "overall_score": None,
                    "confidence": "NONE",
                    "is_authentic": False,
                    "matched_segments": None,
                    "explanation": "No URL provided in source_url field.",
                }
                detail_rows.append(row)
                report_citation_for_llm.append({
                    "evidence": evidence,
                    "best_url": None, # 沿用旧键名
                    "status": 0,
                    "score": None,
                    "confidence": "NONE",
                    "is_authentic": False,
                })
                continue # 处理下一个 mapped_item

            # 遍历这个 evidence 对应的 *所有* URL
            for url in urls:
                report_total_cnt += 1 # 每个 URL 都是一次单独的验证
                status, text = fetch_url_text(url)

                # 初始化该 URL 的行数据
                row = {
                    "report_id": report_id,
                    "citation_index": idx,
                    "evidence": evidence,
                    "source_url": src,    # 原始的、可能包含多个URL的字符串
                    "target_url": url,    # 新增列：本次处理的具体 URL
                    "http_status": status,
                    "overall_score": None,
                    "confidence": "NONE",
                    "is_authentic": False,
                    "matched_segments": None,
                    "explanation": None,
                }
                
                # 为 LLM 总结准备的数据
                llm_item = {
                    "evidence": evidence,
                    "best_url": url, # 沿用旧键名
                    "status": status,
                    "score": None,
                    "confidence": "NONE",
                    "is_authentic": False,
                }

                if status == 200 and text:
                    # 网页抓取成功，进行验证
                    try:
                        res = await verify_one_claim(verifier, evidence, text)
                        
                        row.update({
                            "overall_score": res.overall_score,
                            "confidence": res.confidence_level,
                            "is_authentic": bool(res.is_authentic),
                            "matched_segments": " | ".join(res.matched_segments or [])[:2000],
                            "explanation": res.explanation,
                        })
                        print(f'overall_score: {res.overall_score}')
                        print(f'confidence: {res.confidence_level}')
                        llm_item.update({
                            "score": res.overall_score,
                            "confidence": res.confidence_level,
                            "is_authentic": res.is_authentic,
                        })

                        # if res.overall_score is not None:
                        #     report_scores.append(res.overall_score)
                        #     if float(res.overall_score) >= similarity_threshold:
                        #         report_valid_cnt += 1
                        if res.overall_score is not None: 
                            # 这部分逻辑不变，0分自然不会 >= 60.0，所以不受影响
                            if float(res.overall_score) >= similarity_threshold:
                                report_valid_cnt += 1 
                            # 只有在分数不等于 0 时，才将其加入 report_scores 列表
                            if float(res.overall_score) != 0.0:
                                report_scores.append(res.overall_score) 
                    except Exception as e:
                        # 验证(verify)步骤失败
                        row["explanation"] = f"Verification failed: {e}"
                        llm_item["explanation"] = f"Verification failed: {e}"
                
                elif status != 200:
                    # 网页抓取失败 (e.g., 404, 500, 0)
                    # 遵循您的示例，使用 -404 作为失败标记
                    row["overall_score"] = 0 
                    row["explanation"] = f"Failed to fetch URL. HTTP Status: {status}"
                    llm_item["score"] = 0 
                    llm_item["explanation"] = f"Failed to fetch URL. HTTP Status: {status}"
                
                else: 
                    # status == 200 但 text 为空
                    row["explanation"] = "Fetched URL successfully but content was empty."
                    llm_item["explanation"] = "Fetched URL successfully but content was empty."

                detail_rows.append(row)
                report_citation_for_llm.append(llm_item)
            # --- URL 循环结束 ---
        # --- mapped_items 循环结束 ---

        # 计算该 report 的汇总统计数据
        avg_score = (sum(report_scores) / len(report_scores)) if report_scores else 0.0
        pass_ratio = (report_valid_cnt / report_total_cnt) if report_total_cnt else 0.0
        llm_summary = llm_authenticity_summary(llm, report_id, report_citation_for_llm)
        summary_rows.append({
            "report_id": report_id,
            "name_id": name_id,  # ✅ 新增列
            "total_citations": report_total_cnt,
            "reachable_and_matched": report_valid_cnt,
            "avg_score": round(avg_score, 2),
            "pass_ratio": round(pass_ratio, 4),
            "fact_summary": llm_summary,
        })

    # ========== ✅ 防止 IllegalCharacterError ==========
    def clean_excel_str(x):
        if isinstance(x, str):
            x = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', x)
        return x

    df_detail = pd.DataFrame(detail_rows, columns=detail_cols).applymap(clean_excel_str)
    df_summary = pd.DataFrame(summary_rows).applymap(clean_excel_str)

    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        df_detail.to_excel(writer, index=False, sheet_name="details")
        df_summary.to_excel(writer, index=False, sheet_name="summary")

    print(f"✅ 导出完成：{output_excel}")


if __name__ == "__main__": 
    try:
        # 适用于 Windows 环境的 asyncio 策略
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass
    asyncio.run(main())
 