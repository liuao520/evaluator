import requests
import time
import os
import re
import json
import pandas as pd
import threading
import redis
from datetime import datetime
from typing import List, Tuple, Optional, Dict
from concurrent.futures import ThreadPoolExecutor

# ========== 基础配置 ==========
EXCEL_PATH = r"D:\Desktop\thread_name_list.xlsx"

TODAY_TAG = f"{datetime.now().month}_{datetime.now().day}"
LOG_DIR = f"{TODAY_TAG}_项目报告" 
# 确保主目录存在
os.makedirs(LOG_DIR, exist_ok=True)

# 映射文件路径  
MD_DIR = os.path.join(LOG_DIR, f"{TODAY_TAG}_deepopen_大纲") 
# 【重要修复】确保子目录存在，否则写入会报错
os.makedirs(MD_DIR, exist_ok=True)

SESSION_MAPPING_FILE = os.path.join(MD_DIR, "session_mapping.json")

# 测试报告配置
LOG_FILE = os.path.join(LOG_DIR, f"{TODAY_TAG}_deepopen.txt")
failed_txt_path = os.path.join(LOG_DIR, "failed_deepopen.txt")

API_HOST = "https://destest.zeelin.cn/" 
API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhcGlrZXlfaWQiOjE0LCJ1c2VyX2lkIjoxMCwiaWF0IjoxNzYyMTMzNDk2LCJpc3MiOiJ0ZXN0In0.zkCPqK_CmbQp4vm4lgMRU8yJnm83PuowlxIib7VYI-0"
TARGET_API_KEY_ID = 14  # 测试环境ID=14

# THINKING_MODE = "deep"
# WorkFlow_TAG = ""
THINKING_MODE = "industry"
# # WorkFlow_TAG = "major_new"
WorkFlow_TAG = "deep_op"
# Redis 配置
REDIS_URL = os.environ.get('REDIS_URL', 'redis://localhost:6379')
REDIS_QUEUE_KEY = 'TestConversationEvaluationQueue'

HEADERS = {
    "x-api-key": API_KEY,
    "Content-Type": "application/json",
}
PROXIES = {"http": None, "https": None}

MAX_SUBMIT_CONCURRENT = 5
LOG_LOCK = threading.Lock()
MAPPING_LOCK = threading.Lock() 

PENDING_TASKS = {}
PENDING_LOCK = threading.Lock()


# ========== 工具函数 ==========
def sanitize_field(s: str) -> str:
    if s is None: return ""
    return re.sub(r'[\r\n\t]+', ' ', str(s)).strip()

def read_questions_from_excel(excel_path: str) -> List[str]:
    df = pd.read_excel(excel_path, engine="openpyxl")
    return df.iloc[:, 1].dropna().astype(str).tolist()

def get_processed_questions(log_file: str) -> set:
    if not os.path.exists(log_file): return set()
    processed = set()
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                try:
                    q_str = json.loads(parts[1])
                    if isinstance(q_str, str):
                        processed.add(q_str.strip())
                    else:
                        processed.add(parts[1].strip())
                except:
                    processed.add(parts[1].strip())
    return processed

def save_session_mapping(data: dict):
    """
    【安全增强版】保存映射关系到 JSON 文件
    每接收到一个数据，立即读取旧文件，追加新数据，然后安全写入。
    采用“写临时文件 + 替换”的方式，防止中断导致文件损坏。
    """
    mapping_item = {
        "info_ids": [data.get("sessQuesId")], 
        "session_id": data.get("sessionId"),  
        "conversationInfoId": data.get("conversationInfoId"),
        "userId": data.get("userId"),
        "apikeyId": data.get("apikeyId"),
        "thinking": data.get("thinking"),
        "workflow": data.get("workflow"),
        "name_id": data.get("content"),       
        "finish_time": data.get("finish_time")
    }

    # 再次确保目录存在 (双重保险)
    if not os.path.exists(MD_DIR):
        try:
            os.makedirs(MD_DIR, exist_ok=True)
        except Exception:
            pass

    with MAPPING_LOCK:
        current_data = []
        # 1. 读取现有数据
        if os.path.exists(SESSION_MAPPING_FILE):
            try:
                with open(SESSION_MAPPING_FILE, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        current_data = json.loads(content)
            except Exception as e:
                print(f"⚠️ 读取 Mapping 文件出错: {e}，将创建新文件。")
        
        # 2. 追加新数据
        current_data.append(mapping_item)
        
        # 3. 【原子写入】先写到 .tmp 文件，再重命名。防止写入中断导致文件损坏。
        temp_file = SESSION_MAPPING_FILE + ".tmp"
        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(current_data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno()) # 强制刷入磁盘
            
            # 原子替换 (如果文件已存在，会覆盖，且过程不可打断)
            os.replace(temp_file, SESSION_MAPPING_FILE)
            # print(f"💾 Mapping 更新成功，当前条数: {len(current_data)}") # 可选：调试用
        except Exception as e:
            print(f"❌ 写入 Mapping 文件严重失败: {e}")

def append_log(session_id, question, content, is_success=True, conversation_info_id=None):
    os.makedirs(LOG_DIR, exist_ok=True)
    q_json = json.dumps(question, ensure_ascii=False, separators=(",", ":"))
    
    with LOG_LOCK:
        if is_success:
            info_id_str = str(conversation_info_id) if conversation_info_id is not None else ""
            with open(LOG_FILE, "a", encoding="utf-8", newline="\n") as f:
                f.write(f"{session_id}\t{q_json}\t{info_id_str}\n") 
        else:
            with open(failed_txt_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(f"{session_id}\t{q_json}\tstatus={content}\n")

# ========== API 交互 ==========

def create_task(question: str) -> Tuple[Optional[str], Optional[str]]:
    url = f"{API_HOST}api/conversation/anew"
    payload = {
        "sessionId": "",
        "content": question,
        "thinking": THINKING_MODE,
        "workflow": WorkFlow_TAG,
        "moreSettings": {"searchRange": "web"}
    }
    
    for i in range(3):
        try:
            response = requests.post(url, headers=HEADERS, json=payload, proxies=PROXIES, timeout=30)
            if response.status_code == 502:
                time.sleep(2)
                continue
            response.raise_for_status()
            data = response.json()["data"]
            return data["sessionId"], data["questionId"]
        except Exception as e:
            time.sleep(2)
    return None, None

def fetch_final_text(session_id: str) -> str:
    # 依然保留此函数用于验证结果是否可取，或者未来需要
    url = f"{API_HOST}api/conversation/history"
    params = {"sessionId": session_id, "pageSize": 60, "pageNo": 1}
    try:
        res = requests.get(url, headers=HEADERS, params=params, proxies=PROXIES, timeout=60)
        res.raise_for_status()
        data = res.json().get("data", [])
        for rec in data:
            if rec.get("roleType") == "system" and rec.get("contentType") == "text":
                return rec.get("content", "")
            for ans in rec.get("answers") or []:
                if ans.get("roleType") == "system" and ans.get("contentType") == "text":
                    return ans.get("content", "")
        return "❌ 结果为空"
    except Exception as e:
        return f"❌ 异常: {e}"

# ========== 核心流程 ==========

def submitter_thread(question: str):
    try:
        session_id, q_id = create_task(question)
        if session_id:
            with PENDING_LOCK:
                PENDING_TASKS[session_id] = question
            print(f"✅ [已提交] {question[:15]}... -> SID: {session_id}")
        else:
            append_log("-", question, "submit_failed", is_success=False)
            print(f"❌ [提交失败] {question[:15]}...")
    except Exception as e:
        append_log("-", question, f"submit_error_{str(e)}", is_success=False)

def redis_consumer_loop():
    print(f"🎧 开始监听 Redis 队列: {REDIS_QUEUE_KEY} (Target ID: {TARGET_API_KEY_ID})")
    
    try:
        r = redis.from_url(REDIS_URL, decode_responses=True)
        current_len = r.llen(REDIS_QUEUE_KEY)
        if current_len > 0:
             print(f"📊 警告：队列中积压 {current_len} 条消息，脚本将自动处理。")
    except Exception as e:
        print(f"❌ Redis 连接失败: {e}")
        return

    while True:
        try:
            item = r.blpop(REDIS_QUEUE_KEY, timeout=5)
            if not item: continue 
            
            _, raw_json = item
            data = json.loads(raw_json)

            # 1. 基础身份过滤
            msg_api_id = data.get("apikeyId")
            if msg_api_id != TARGET_API_KEY_ID:
                continue
            
            session_id = data.get("sessionId")
            status = data.get("status")
            incoming_question = data.get("content", "").strip()
            
            # 2. 核心匹配逻辑 (处理 SID 漂移)
            question_text = ""
            is_new_task = True 
            
            with PENDING_LOCK:
                if session_id in PENDING_TASKS:
                    question_text = PENDING_TASKS.pop(session_id)
                else:
                    matched_sid = None
                    for sid_in_pending, q_in_pending in list(PENDING_TASKS.items()):
                        if q_in_pending.strip() == incoming_question:
                            question_text = PENDING_TASKS.pop(sid_in_pending)
                            matched_sid = sid_in_pending
                            is_new_task = True
                            print(f"   📢 [SID修复] 任务已匹配到内容！SID从 {matched_sid} 修复为 {session_id}")
                            break
                    if not question_text:
                         question_text = incoming_question 
                         is_new_task = False 

            if not is_new_task and str(status) != "2":
                 print(f"   👻 忽略历史失败数据: SID={session_id}")
                 continue
                 
            print(f"📨 [已接收] SID={session_id} | Status={status} | Question={question_text[:10]}...")

            # 3. 结果处理
            if status == 2:
                # 获取 conversationInfoId
                conv_info_id = data.get("conversationInfoId", "")
                
                # A. 保存到 session_mapping.json (必须，已增强安全性)
                save_session_mapping(data)
                
                # B. 写入 TXT 日志
                append_log(session_id, question_text, "", is_success=True, conversation_info_id=conv_info_id)
                
                print(f"🎉 [完成✅] SID={session_id} InfoID={conv_info_id} 已记录。")
            else:
                reason = f"status_{status}"
                append_log(session_id, question_text, reason, is_success=False)
                print(f"💔 [失败❌] SID={session_id} 状态非 2，正在重试...")
                submitter_thread(question_text)
                
        except redis.RedisError as re_err:
            print(f"⚠️ Redis 错误: {re_err}")
            time.sleep(5)
        except Exception as e:
            print(f"⚠️ 消费异常: {e}")

# ========== 主程序入口 ==========
if __name__ == "__main__":
    os.environ["HTTP_PROXY"] = ""
    os.environ["HTTPS_PROXY"] = ""
    
    all_questions = read_questions_from_excel(EXCEL_PATH)
    processed = get_processed_questions(LOG_FILE)
    pending_questions = [q for q in all_questions if q not in processed]
    
    print(f"📊 总问题: {len(all_questions)} | 已成功: {len(processed)} | 待处理: {len(pending_questions)}")

    if not pending_questions:
        print("✅ 所有任务已完成。")
        exit()

    consumer_thread = threading.Thread(target=redis_consumer_loop, daemon=True)
    consumer_thread.start()

    print("🚀 开始批量提交任务...")
    with ThreadPoolExecutor(max_workers=MAX_SUBMIT_CONCURRENT) as executor:
        for q in pending_questions:
            executor.submit(submitter_thread, q)
            time.sleep(0.2)
            
    print("🏁 所有提交请求已发送完毕，等待 Redis 队列回收结果...")
    
    # 打印输出路径提示
    print(f"📁 日志目录: {os.path.abspath(LOG_DIR)}")
    print(f"📄 Mapping文件: {os.path.abspath(SESSION_MAPPING_FILE)}")

    try:
        while True:
            with PENDING_LOCK:
                remaining = len(PENDING_TASKS)
            
            if remaining == 0 and consumer_thread.is_alive():
                print("✨ 监测到本地 Pending 任务列表已空。等待 10秒 确认...")
                time.sleep(10)
                with PENDING_LOCK:
                    if len(PENDING_TASKS) == 0:
                        print("✅ 所有任务处理完毕，退出。")
                        break
            
            print(f"⏳ 剩余等待结果数量: {remaining}")
            time.sleep(5)
            
    except KeyboardInterrupt:
        print("\n🛑 用户手动停止脚本")