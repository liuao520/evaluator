import json
import pandas as pd

# 读取你的json文件（假设文件名为 attach_results_url_validity.json）
with open(r'D:\Desktop\liuhao\evaluator\12_10_项目报告\12_10_online_大纲\attach_results_url_validity.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取 thread_id 和 name_id
results = []
for item in data:
    thread_id = item.get("thread_id", "")
    name_id = item.get("name_id", "")
    results.append({"thread_id": thread_id, "name_id": name_id})
 
df = pd.DataFrame(results) 

# 方法3：保存为Excel文件（需要 pip install openpyxl）
df.to_excel(r'D:\Desktop\thread_name_list.xlsx', index=False)
print("已保存为 thread_name_list.xlsx")