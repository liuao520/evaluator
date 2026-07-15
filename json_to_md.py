import json
import os
from pathlib import Path

###############################################################
# 修改这里的路径就可以了
#INPUT_DIR = os.path.join("reports","本周报告","07_08_json")  # 包含Markdown文件的目录
INPUT_DIR= os.path.join("7_9报告","7_9_正式","07_09_正式_json")

OUTPUT_FILE = os.path.join("7_9报告","7_9_正式","07_09_正式_md")  # 输出文件路径
###############################################################

def process_json_to_md(input_dir=INPUT_DIR, output_dir=OUTPUT_FILE):
    os.makedirs(output_dir, exist_ok=True)
    
    for json_file in Path(input_dir).glob("*.json"):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 提取所有文本内容
        text_content = []
        ref = []    
        
        # 解析content字段（可能是字符串或列表）
        content = data.get("content", "")
        if isinstance(content, str):
            # 如果content是字符串，尝试按行分割解析
            for line in content.split("\n"):
                try:
                    item = json.loads(line)
                    if isinstance(item, list):
                        for sub_item in item:
                            process_content_item(sub_item, text_content, ref)
                except json.JSONDecodeError:
                    pass
        elif isinstance(content, list):
            for item in content:
                process_content_item(item, text_content, ref)
        
        # 生成Markdown
        md_filename = f"{Path(json_file).stem}.md"
        with open(os.path.join(output_dir, md_filename), "w", encoding="utf-8") as f:
            # 写入标题
            f.write(f"问题：{data.get('question', 'Untitled')}\n\n")
            
            # 写入文本内容
            f.write("".join(text_content))
            
            if ref:
                f.write("\n\n## 参考文献\n\n")
                for ref in ref:
                    f.write(f"[{ref['id']}][{ref['title']}]({ref['url']})")
                    f.write("\n")

def process_content_item(item, text_content, ref):
    """处理单个内容项"""
    if isinstance(item, dict):
        if item.get("type") == "text":
            text_content.append(item.get("text", ""))
        elif item.get("type") == "link":
            # 直接处理link列表
            for link_item in item.get("link", []):
                ref.append({
                    "id": link_item.get("id", ""),
                    "title": link_item.get("title", "无标题"),
                    "url": link_item.get("url", ""),
                })
        
        

    
if __name__ == "__main__":
    process_json_to_md()
    print("Markdown文件生成完成！")