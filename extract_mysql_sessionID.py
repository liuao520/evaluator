import oss2
import pymysql
import json
import os
from urllib.parse import urlparse
from datetime import datetime



output_dir = os.path.join("7_9报告","7_9_正式","07_09_正式_json")
#使用顺序是extract_mysql.py --> json_to_md.py --> eval_md_with_GPTo4.py --> fetch_extrema.py
#最后可以得出每天得分最高和最低的十个报告
###############################################################

# -------------------- 阿里云OSS配置 --------------------
OSS_ACCESS_KEY_ID = os.environ.get('OSS_ACCESS_KEY_ID', '')
OSS_ACCESS_KEY_SECRET = os.environ.get('OSS_ACCESS_KEY_SECRET', '')
OSS_ENDPOINT = os.environ.get('OSS_ENDPOINT', 'https://oss-cn-hangzhou.aliyuncs.com')
OSS_BUCKET_NAME = os.environ.get('OSS_BUCKET_NAME', '')

# 初始化OSS客户端
auth = oss2.Auth(OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET)
bucket = oss2.Bucket(auth, OSS_ENDPOINT, OSS_BUCKET_NAME)

# -------------------- MySQL数据库配置 --------------------
MYSQL_HOST = 'rm-bp1161ggc4tti0y9l.mysql.rds.aliyuncs.com'
MYSQL_PORT = 3306
MYSQL_USER = 'deepresearch_pro'
MYSQL_PASSWORD = 'XD7oeCfCnarEd%xIp^'
MYSQL_DB = 'deepresearch_pro'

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



def fetch_data_from_mysql_by_session_ids(session_id_list):
    """根据session_id列表从MySQL查询数据并下载OSS文件"""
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
            base_sql = """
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

            # 添加 session_id 条件
            format_strings = ','.join(['%s'] * len(session_id_list))
            sql = f"{base_sql} AND b.session_id IN ({format_strings}) ORDER BY b.id DESC"

            cursor.execute(sql, session_id_list)
            results = cursor.fetchall()

            os.makedirs(output_dir, exist_ok=True)

            for row in results:
                session_id, _, _, _, short_content, create_time, _, answer_url, _ = row
                create_time_str = datetime.fromtimestamp(create_time).strftime('%Y-%m-%d %H:%M:%S')
                print(f"\n处理会话: {session_id}")
                print(f"用户提问: {short_content}")
                print(f"生成时间: {create_time_str}")

                if answer_url:
                    parsed_url = urlparse(answer_url)
                    object_name = parsed_url.path.lstrip('/')
                    print(f"OSS文件路径: {object_name}")

                    article_content = download_from_oss(object_name)
                    if article_content:
                        print(f"文章长度: {len(article_content)}")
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
    session_id_list = [
        "03594718121e40ebb7ade12be13ab3ae", "6568759d1df04733b71590e7c82a9744",
        "f0fe613c55514d6d8c376f963c48dbd7", "6df6dcbad8184d3aa3bcdd2771c8d095",
        "f291841e7d2b4503bd76ebfe46240faa", "b871010e327444eb936431ffe3addacc",
        "95309d00a9fb46cb8365fdb8b1248b8d", "741d1e5ecfcd40f191067d065b040503",
        "5fa62a447ef14fde993d0945ad27c8e5", "79f98a0969ea4856ac942bae164411fa",
        "84231e56cfcb4ee6a5a3e9297e7d6b7c", "2fd4fc8d0368436eb1f4622025246397",
        "5b553218c0de4801b96fcb8ad4be2999", "5905aa3d22014dca9eb25db5c52c062d",
        "32e53716bb124003a89b0c3e744f0158", "8afed71cde544744a302380c45efb44e",
        "3db2044304c6409bbee7581e3dd9dbc4", "f582ec1f0d894a08b9cc07a3118be2bb",
        "ba047ecf31ff49d7ac7e08d03ff1a505"
    ]

    fetch_data_from_mysql_by_session_ids(session_id_list)
    print("处理完成！")