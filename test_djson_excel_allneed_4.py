import os, json, glob
import pandas as pd
from datetime import datetime 
import argparse 

# === 动态配置开始 ===
def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["online", "test"], default="test")
    args, unknown = parser.parse_known_args()
    
    if not args.date: 
        args.date = f"{datetime.now().month}_{datetime.now().day}"

    today_tag = args.date
    log_dir = f"{today_tag}_项目报告"
    
    if args.mode == "online":
        md_dir = os.path.join(log_dir, f"{today_tag}_online_大纲")
    else:
        md_dir = os.path.join(log_dir, f"{today_tag}_deeptest_大纲")
        
    return today_tag, log_dir, md_dir

TODAY_TAG, LOG_DIR, MD_DIR = get_config() 
input_dir = os.path.join(MD_DIR, "report_ol_han_1md")
print(f"👉 [4.0 Excel导出] 当前执行: 日期={TODAY_TAG}, 目录={MD_DIR}")

# TODAY_TAG = f"{datetime.now().month}_{datetime.now().day}" 
# LOG_DIR  = f"{TODAY_TAG}_项目报告"
# #线上   
# # MD_DIR = os.path.join(LOG_DIR, f"{TODAY_TAG}_online_大纲") 
# # input_dir = os.path.join(MD_DIR, "report_ol_han_1md")
# #测试报告  
# MD_DIR = os.path.join(LOG_DIR, f"{TODAY_TAG}_deeptest_大纲") 
# input_dir = os.path.join(MD_DIR, "report_ol_han_1md") 

def export_scores_to_excel(input_dir, output_xlsx=None, failed_log_path=None, flatten_summary=False):
    """
    遍历 input_dir 下所有 JSON 文件，提取 file、total_score、summary 三列写入 Excel。
    :param input_dir: JSON 文件所在目录
    :param output_xlsx: Excel 文件保存路径（默认放 input_dir 下的 output.xlsx）
    :param failed_log_path: 失败文件记录路径（默认放 input_dir 下的 failed_files.txt）
    :param flatten_summary: 是否将 summary 拆为 strengths/weaknesses/suggestions 三列
    :return: (成功数, 失败数, Excel 路径, 失败文件路径)
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"目录不存在: {input_dir}")

    # 默认输出路径
    if output_xlsx is None:
        output_xlsx = os.path.join(MD_DIR, "output.xlsx")
    if failed_log_path is None:
        failed_log_path = os.path.join(input_dir, "failed_files.txt")

    rows = []
    failed_files = []

    # 保证顺序：按文件名排序
    json_files = sorted(glob.glob(os.path.join(input_dir, "*.json")))

    for path in json_files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            failed_files.append(os.path.basename(path))
            continue

        file_field = data.get("question", os.path.basename(path))
        session_id = data.get("session_id", None).split("_")[0]  
        total_score = data.get("total_score", None)
        summary = data.get("summary", {})
        length = data.get("length", None)  # 提取 length 字段

        if flatten_summary:
            rows.append({
                "question": file_field,
                "session_id": session_id,
                "total_score": total_score,
                "length": length,  # 添加 length 字段
                "strengths": summary.get("strengths", ""),
                "weaknesses": summary.get("weaknesses", ""),
                "suggestions": summary.get("suggestions", "")
            })
        else:
            try:
                summary_str = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                summary_str = str(summary)
            rows.append({
                "question": file_field,
                "session_id": session_id,
                "total_score": total_score,
                "length": length,  # 添加 length 字段
                "summary": summary_str
            })

    # 写 Excel
    df = pd.DataFrame(rows)
    df.to_excel(output_xlsx, index=False)

    # 写失败文件
    fail_path = None
    if failed_files:
        with open(failed_log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(failed_files))
        fail_path = failed_log_path

    return len(rows), len(failed_files), output_xlsx, fail_path



# === 示例调用 ===
if __name__ == "__main__":

    ok, fail, xlsx_path, fail_path = export_scores_to_excel(
        input_dir=input_dir,
        flatten_summary=False  # True = 拆成3列；False = summary存成一列字符串
    )

    print(f"✅ 成功：{ok} 条，❌ 失败：{fail} 条")
    print(f"Excel：{xlsx_path}")
    if fail_path:
        print(f"失败清单：{fail_path}")
