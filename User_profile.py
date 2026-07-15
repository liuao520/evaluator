import pandas as pd
from openai import OpenAI
import time

# 读取Excel文件
df = pd.read_excel('D:\Desktop\重点客户画像分析.xlsx')

# 打印文件结构信息
print("=" * 60)
print("文件结构分析")
print("=" * 60)
print(f"总行数: {len(df)}")
print(f"总列数: {len(df.columns)}")
print(f"\n列名: {list(df.columns)}")
print(f"\n前5行数据预览:")
print(df.head())
print(f"\n数据类型:")
print(df.dtypes)
print(f"\n各列缺失值统计:")
print(df.isnull().sum())
print(f"\n唯一手机号数量: {df['手机号'].nunique()}")
print("=" * 60)

# 初始化OpenAI客户端
llm_chatgpt = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY", ""),
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/")
)

# 分析提示词模板
def create_analysis_prompt(questions_list):
    """根据问题列表创建分析提示词"""
    questions_text = "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions_list) if pd.notna(q)])
    
    prompt = f"""请基于以下用户在深度搜索报告平台上提出的问题,进行客户画像分析:

【用户问题列表】
{questions_text}

【分析维度】
请从以下角度进行综合分析:

1. 专业领域识别
- 问题涉及的主要学科/行业领域
- 专业术语使用情况
- 领域细分程度

2. 知识水平评估
- 初学者/中级/专家级
- 问题的复杂度和深度

3. 需求类型判断
- 学术研究/工作应用/学习提升/决策支持

4. 内容期望特征
- 结构化要求程度
- 详细程度期望
- 专业性要求

5. 使用场景推断
- 企业/高校/科研机构/个人
- 时效性要求

6. 价值评估
- 付费意愿
- 复购潜力

【输出要求】
请用简洁的段落格式(200-300字)总结该用户的核心画像特征,包括:
- 用户类型标签
- 主要需求特点
- 知识层次
- 价值潜力
- 服务建议
"""
    return prompt

def get_customer_profile(questions_list):
    """调用LLM获取客户画像分析"""
    try:
        # 过滤掉空值
        valid_questions = [q for q in questions_list if pd.notna(q) and str(q).strip()]
        
        if not valid_questions:
            return "无有效问题数据"
        
        prompt = create_analysis_prompt(valid_questions)
        
        response = llm_chatgpt.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "你是一位专业的用户画像分析专家,擅长从用户问题中提取关键特征并形成精准的客户画像。请用简洁专业的语言进行分析。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        print(f"  ❌ API调用出错: {str(e)}")
        return f"分析失败: {str(e)}"

# 按手机号分组
grouped = df.groupby('手机号')

# 创建一个字典存储每个手机号的分析结果
analysis_results = {}

print("\n" + "=" * 60)
print("开始分析客户画像")
print("=" * 60)
print(f"共有 {len(grouped)} 个不同的手机号需要分析\n")

# 遍历每个手机号
for idx, (phone, group) in enumerate(grouped, 1):
    print(f"[{idx}/{len(grouped)}] 正在分析手机号: {phone}")
    
    # 获取该手机号的所有问题
    questions = group['问题'].tolist()
    valid_questions = [q for q in questions if pd.notna(q) and str(q).strip()]
    
    if not valid_questions:
        print(f"  ⚠️  该手机号没有有效问题记录，跳过")
        analysis_results[phone] = "无有效问题数据"
        continue
    
    print(f"  📊 共有 {len(valid_questions)} 个有效问题")
    
    # 调用LLM进行分析
    profile = get_customer_profile(questions)
    analysis_results[phone] = profile
    
    print(f"  ✅ 分析完成")
    print(f"  预览: {profile[:80]}..." if len(profile) > 80 else f"  预览: {profile}")
    print()
    
    # 添加延迟避免API限流
    time.sleep(1)

# 将分析结果填充到DataFrame中
df['问题分析汇总/客户画像'] = df['手机号'].map(analysis_results)

# 保存结果到新的Excel文件
output_filename = 'D:\Desktop\重点客户画像分析_结果.xlsx'
df.to_excel(output_filename, index=False, engine='openpyxl')

print("=" * 60)
print(f"✨ 分析完成！结果已保存到: {output_filename}")
print("=" * 60)

# 显示分析结果统计
print("\n【分析结果统计】")
print(f"总共分析了 {len(analysis_results)} 个客户")
success_count = sum(1 for v in analysis_results.values() if not v.startswith("分析失败") and v != "无有效问题数据")
print(f"成功分析: {success_count} 个")
print(f"失败/无数据: {len(analysis_results) - success_count} 个")

# 显示部分分析结果预览
print("\n【分析结果预览（前3个）】")
for idx, (phone, profile) in enumerate(list(analysis_results.items())[:3], 1):
    print(f"\n{idx}. 手机号: {phone}")
    print(f"   画像: {profile[:150]}..." if len(profile) > 150 else f"   画像: {profile}")
    print("-" * 60)

print("\n✅ 程序执行完毕！")