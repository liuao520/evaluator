import oss2
import pymysql
import json
import os
from urllib.parse import urlparse
from datetime import datetime

###############################################################
TARGET_DATE = "2025-07-08" #可以修改，这个是决定扒取哪一天的报告
output_dir = os.path.join("reports","本周报告","07_08_json")
#使用顺序是extract_mysql.py --> json_to_md.py --> eval_md_with_GPTo4.py --> fetch_extrema.py
#最后可以得出每天得分最高和最低的十个报告
###############################################################

# 阿里云OSS配置
OSS_ACCESS_KEY_ID = os.environ.get('OSS_ACCESS_KEY_ID', '')
OSS_ACCESS_KEY_SECRET = os.environ.get('OSS_ACCESS_KEY_SECRET', '')
OSS_ENDPOINT = os.environ.get('OSS_ENDPOINT', 'https://oss-cn-hangzhou.aliyuncs.com')
OSS_BUCKET_NAME = os.environ.get('OSS_BUCKET_NAME', '')

# 初始化OSS客户端
auth = oss2.Auth(OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET)
bucket = oss2.Bucket(auth, OSS_ENDPOINT, OSS_BUCKET_NAME)

#MySQL数据库配置
MYSQL_HOST = 'rm-bp1161ggc4tti0y9l.mysql.rds.aliyuncs.com'
MYSQL_PORT = 3306
MYSQL_USER = 'deepresearch_pro'  
MYSQL_PASSWORD = 'XD7oeCfCnarEd%xIp^'  
MYSQL_DB = 'deepresearch_pro'

# -------------------- 主程序 --------------------
def download_from_oss(object_name):
    """从OSS下载文件内容"""
    try:
        object_stream = bucket.get_object(object_name)
        content = object_stream.read().decode('utf-8')
        return content
    except oss2.exceptions.NoSuchKey:
        print(f"文件不存在: {object_name}")
        return None
    except Exception as e:
        print(f"OSS下载失败: {e}")
        return None

def fetch_data_from_mysql(target_date=None):
    """从MySQL查询数据并下载OSS文件
    :param target_date: 要查询的日期，格式为'YYYY-MM-DD'或datetime.date对象
    """
    connection = pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        db=MYSQL_DB,
        charset='utf8mb4'
    )
    
    try:
        with connection.cursor() as cursor:
            # 构建基础SQL
            sql = """
            SELECT
                a.session_id,
                b.id AS info_id,
                a.thinking,
                a.workflow,
                b.content,
                b.create_time,
                b.is_delete,
                b.answer_url,
                b.STATUS 
            FROM
                la_conversation_info AS b
                LEFT JOIN la_conversation AS a ON a.session_id = b.session_id 
            WHERE
                (a.thinking = "deep" OR a.thinking = "major") 
                AND b.question_id = 0 
            """
            
            # 添加日期条件
            if target_date:
                if isinstance(target_date, str):
                    try:
                        target_date = datetime.strptime(target_date, '%Y-%m-%d').date()
                    except ValueError:
                        print("日期格式错误，请使用'YYYY-MM-DD'格式")
                        return
                
                # 转换为Unix时间戳范围
                start_timestamp = int(datetime.combine(target_date, datetime.min.time()).timestamp())
                end_timestamp = start_timestamp + 86400  # 24小时后
                
                sql += f" AND b.create_time >= {start_timestamp} AND b.create_time < {end_timestamp}"
            
            sql += " ORDER BY b.id DESC"
            
            cursor.execute(sql)
            results = cursor.fetchall()
            
            # 创建输出目录
            
            os.makedirs(output_dir, exist_ok=True)
            
            for row in results:
                session_id, _, _, _, short_content, create_time, _, answer_url, _ = row
                # 转换时间戳为可读格式
                create_time_str = datetime.fromtimestamp(create_time).strftime('%Y-%m-%d %H:%M:%S')
                print(f"\n处理会话: {session_id}")
                print(f"用户提问: {short_content}")
                print(f"生成时间: {create_time_str}")
                

                
                # 解析OSS文件路径（从answer_url）
                if answer_url:
                    parsed_url = urlparse(answer_url)
                    object_name = parsed_url.path.lstrip('/')  # 去掉开头的/
                    print(f"OSS文件路径: {object_name}")
                    
                    # 下载OSS文件
                    article_content = download_from_oss(object_name)
                    if article_content:
                        print(f"文章长度: {len(article_content)}")
                        
                        # 存储为JSON
                        output_path = os.path.join(output_dir, f"{session_id}.json")
                        with open(output_path, "w", encoding="utf-8") as f:
                            json.dump({
                                "session_id": session_id,
                                "question": short_content,
                                "content": article_content,
                                "oss_path": object_name
                            }, f, ensure_ascii=False, indent=2)
                        print(f"已保存到: {output_path}")
                else:
                    print("无answer_url，跳过")
    
    finally:
        connection.close()

if __name__ == "__main__":
    # 执行查询

    fetch_data_from_mysql(TARGET_DATE)
    print("处理完成！")