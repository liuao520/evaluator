# Evaluator — LLM 评估框架

多维度 LLM 输出评估工具，支持自动评估、对比测试、引用验证等功能。

## 功能

- **多维评估**：准确性、完整性、引用质量等维度
- **批量处理**：支持 Excel 批量评估 + 结果汇总
- **多种 LLM 后端**：OpenAI 兼容 API
- **Redis 任务队列**：分布式评估任务调度

## 目录结构

```
├── evaluator/
│   ├── common_utils.py           # 通用工具函数
│   ├── prompt.py                 # 评估 Prompt 模板
│   ├── text_metrics_counter_*.py # 文本指标计算
│   ├── test_evaluate_*.py        # 评估主流程
│   ├── test_verify_*.py          # 引用验证
│   └── test_Excel_*.py           # Excel 批量处理
├── requirements.txt
└── README.md
```

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 配置

复制 `.env.example` 并填入你的 API 密钥：

```bash
cp .env.example .env
```

环境变量说明：

| 变量 | 说明 |
|------|------|
| `OPENAI_API_KEY` | LLM API 密钥 |
| `OPENAI_BASE_URL` | LLM API 地址 |
| `REDIS_URL` | Redis 连接地址（可选，用于任务队列） |
| `MYSQL_HOST/PORT/USER/PASSWORD/DB` | MySQL 连接信息（可选） |

### 运行

```python
from evaluator.test_evaluate_gpt4oRace_allneed_3 import run_evaluation

run_evaluation(api_key="your-key", base_url="your-url")
```

## License

MIT
