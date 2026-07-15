import os
import requests

url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions"
headers = {
    "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}",
    "Content-Type": "application/json"
}
data = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "你好"}],
    "temperature": 0.3
}

response = requests.post(url, headers=headers, json=data)
print("状态码:", response.status_code)
print("返回内容:", response.text)
