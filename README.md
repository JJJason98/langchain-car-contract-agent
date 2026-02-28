# 🚗 汽车合同助手 - LangChain 版本

基于 LangChain 构建的汽车合同智能检索系统，支持 standard/deviation 两类合同的语义检索和对比分析。

## ✨ 功能特性

- **智能意图识别**：自动判断用户是供应商还是采购方，优先检索对应合同类型
- **父子分段策略**：子块精确检索，父块完整上下文，保证条款完整性
- **混合检索 + 重排序**：先用 bge-m3 召回，再用 bge-reranker 精排
- **强制引用**：每条回答标注来源文档，杜绝幻觉
- **多策略检索**：找不到指定类型时自动放宽条件，保证有结果

## 🛠️ 技术栈

- **框架**：LangChain 1.2.10
- **Embedding**：BAAI/bge-m3（硅基流动）
- **Rerank**：BAAI/bge-reranker-v2-m3（硅基流动）
- **LLM**：Qwen/Qwen2.5-14B-Instruct（硅基流动）
- **向量库**：Chroma（本地持久化）
- **部署**：本地运行，数据完全私有

## 📁 项目结构

langchain-car-contract-agent/
├── .env.example                 # 环境变量模板（复制为 .env 使用）
├── .gitignore                   # Git 忽略文件
├── README.md                    # 项目说明
├── requirements.txt             # Python 依赖
├── car_contract_agent.py        # 主程序（问答助手）
├── build_vector_store.py         # 向量库构建脚本
├── docs/                        # 合同文档目录（需自行创建）
│   ├── standard/                # 标准合同文件（.docx/.xlsx）
│   └── deviation/               # 偏离合同文件（.docx/.xlsx）
└── chroma_db/                   # 向量数据库（自动生成）

## 🚀 快速开始

### 1. 克隆项目

git clone https://github.com/你的用户名/langchain-car-contract-agent.git
cd langchain-car-contract-agent

### 2. 安装依赖

pip install -r requirements.txt

### 3. 配置环境变量

cp .env.example .env
notepad .env

.env 文件内容示例：

SILICONFLOW_API_KEY="你的硅基流动API密钥"
SILICONFLOW_BASE_URL="https://api.siliconflow.cn/v1"
SILICONFLOW_EMBEDDING_MODEL="BAAI/bge-m3"
SILICONFLOW_LLM_MODEL="Qwen/Qwen2.5-14B-Instruct"
STANDARD_DOCS_PATH="./docs/standard"
DEVIATION_DOCS_PATH="./docs/deviation"
CHROMA_PERSIST_DIR="./chroma_db"

### 4. 准备合同文档

创建文件夹结构：

docs/
├── standard/     # 放标准合同文件（.docx/.xlsx）
└── deviation/    # 放偏离合同文件（.docx/.xlsx）

### 5. 构建向量库

首次运行（会自动创建向量库）：
python build_vector_store.py

如果需要强制重建：
python build_vector_store.py --force

构建后测试检索效果：
python build_vector_store.py --test

### 6. 启动问答助手

python car_contract_agent.py

## 💬 使用示例

启动后可以尝试以下问题：

👤 请输入问题 > 我是供应商，违约责任条款是怎么规定的？
👤 请输入问题 > 我是买方，交付条款是什么？
👤 请输入问题 > 对比两类合同的赔偿条款
👤 请输入问题 > 对供应商有没有特别有利的条款？

## 📊 检索策略说明

| 策略 | 说明 |
|------|------|
| 意图识别 | 根据用户问题中的关键词判断角色（供应商/采购方） |
| 首次检索 | 按角色过滤，只查对应类型（standard/deviation） |
| 放宽条件 | 如果没找到，自动检索全部类型并统计分布 |
| 结果返回 | 无论找到什么类型，都基于检索结果回答，并明确标注来源 |

## 📝 依赖清单（requirements.txt）

langchain==1.2.10
langchain-core==1.2.11
langchain-community==0.4.1
langchain-chroma==1.1.0
langchain-openai==1.1.7
langchain-text-splitters==1.1.0
chromadb>=0.4.0
python-dotenv>=1.0.0
docx2txt>=0.8
openpyxl>=3.1.0
pandas>=1.3.0
sentence-transformers>=2.2.0

## ⚠️ 注意事项

- **密钥安全**：`.env` 文件已加入 `.gitignore`，永远不会被提交到 GitHub
- **合同文档**：`docs/` 目录中的合同文件需要自行管理，不包含在仓库中
- **首次运行**：需要先运行 `build_vector_store.py` 构建向量库，再启动问答助手
- **内存占用**：首次构建向量库可能需要一定时间，取决于文档数量

## 🤝 协作开发

1. Fork 本仓库
2. 创建功能分支：git checkout -b feature/xxx
3. 提交修改：git commit -m "feat: 新增xxx功能"
4. 推送：git push origin feature/xxx
5. 提交 Pull Request

## 📄 许可证

MIT