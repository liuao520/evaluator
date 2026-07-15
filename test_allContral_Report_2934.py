import subprocess
import sys
import os
import time
from datetime import datetime

# ================= 配置区域 =================
# 脚本执行列表 (按顺序执行)
SCRIPTS = [
    "text_metrics_counter_allneed_2.9.py",    # 步骤 1: 结构指标计算
    "test_verify_Citations_29.py",            # 步骤 2: 引用真实性验证 (新增)
    "test_evaluate_gpt4oRace_allneed_3.py",   # 步骤 3: GPT-4o 深度评测
    "test_djson_excel_allneed_4.py"           # 步骤 4: 结果汇总导出
]
# ===========================================

def run_pipeline(date_tag, mode):
    """
    运行一套流程 (2.9 -> 2.9引用 -> 3 -> 4)
    """
    print(f"\n{'#'*60}")
    print(f"🚀 启动批处理任务 | 日期: {date_tag} | 模式: {mode.upper()}")
    print(f"{'#'*60}")

    for script in SCRIPTS:
        if not os.path.exists(script):
            print(f"❌ 找不到文件: {script}")
            return False
            
        print(f"\n▶️ [执行脚本] {script} ...")
        
        # 构造命令： python script.py --date 12_2 --mode test
        cmd = [sys.executable, script, "--date", date_tag, "--mode", mode]
        
        try:
            start_t = time.time()
            # check=True 遇到错误会抛出异常停止后续步骤
            subprocess.run(cmd, check=True)
            cost = time.time() - start_t
            print(f"✅ {script} 完成 (耗时 {cost:.1f}s)")
            
        except subprocess.CalledProcessError:
            print(f"❌ 脚本 {script} 执行失败，流程终止！")
            return False
            
    print(f"\n🎉 [{mode.upper()}] 模式下的所有步骤全部完成！")
    return True

if __name__ == "__main__":
    # === 设置默认日期 ===
    # 默认跑当天的
    target_date = f"{datetime.now().month}_{datetime.now().day}"
    # target_date = "12_10"
     
    # === 选择模式 ===
    
    mode = "online"  # 跑线上集 
    run_pipeline(target_date, mode)
    mode = "test"    # 跑测试集
    run_pipeline(target_date, mode)