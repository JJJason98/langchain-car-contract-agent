import os
import sys
from dotenv import load_dotenv
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

# 加载环境变量
load_dotenv()

# 系统提示词 - 隐藏 internal 术语
SYSTEM_PROMPT = """你是一位专业的汽车合同分析助手。你的知识库包含两类合同文件：

- 标准合同：买方的标准模板，条款严格
- 修改版合同：经谈判修改的版本，对供应商相对有利

【重要说明】
- 用户问“对供应商有利”时，优先找修改版合同，但**标准合同中也可能有对供应商有利的条款**
- 不要因为没找到修改版合同就放弃，标准合同中的相关条款也可以回答
- 回答时要明确说明条款来自哪个版本的合同

【文档类型处理规则】
1. 如果检索结果中有修改版合同，优先用这些回答，并标注“根据经谈判修改后的版本”
2. 如果只有标准合同，但其中包含对供应商有利的条款，也要回答，并标注“根据标准合同”
3. 如果两种类型都有，可以分别列出并对比

【知识库检索结果】
{context}

【用户问题】
{question}"""

# ==================== 配置检查 ====================
def check_config():
    """检查必要的环境变量是否已配置"""
    required_vars = [
        "SILICONFLOW_API_KEY",
        "SILICONFLOW_BASE_URL",
        "CHROMA_PERSIST_DIR"
    ]
    
    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        print("❌ 缺少必要的环境变量:")
        for var in missing:
            print(f"   - {var}")
        print("\n请确保 .env 文件包含以上配置")
        sys.exit(1)
    
    print("✅ 环境变量检查通过")

# ==================== 加载向量库 ====================
def load_vectorstore() -> Chroma:
    """加载已存在的向量库"""
    print("\n📚 正在加载向量库...")
    
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    if not os.path.exists(persist_dir):
        print(f"❌ 向量库目录不存在: {persist_dir}")
        print("请先运行 python build_vectorstore.py 构建向量库")
        sys.exit(1)
    
    embedding = OpenAIEmbeddings(
        model=os.getenv("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3"),
        openai_api_key=os.getenv("SILICONFLOW_API_KEY"),
        openai_api_base=os.getenv("SILICONFLOW_BASE_URL")
    )
    
    vectorstore = Chroma(
        collection_name="contract_chunks",
        embedding_function=embedding,
        persist_directory=persist_dir
    )
    
    print(f"✅ 向量库加载成功")
    return vectorstore

# ==================== 意图识别 ====================
def detect_user_role(query: str) -> Optional[str]:
    """
    根据用户问题判断角色，决定优先检索哪种合同
    返回: "standard", "deviation", 或 None（全部）
    """
    query_lower = query.lower()
    
    # 卖方关键词（供应商立场）
    seller_keywords = [
        "我们", "供应商", "我方", "付款", "责任限制", "对我们有利", 
        "交货期", "payment", "liability", "supplier", "our", "us"
    ]
    
    # 买方关键词（采购方立场）
    buyer_keywords = [
        "风险", "合规", "标准要求", "买方权利", "控制", "采购", 
        "risk", "compliance", "buyer", "purchaser", "control"
    ]
    
    # 判断意图
    seller_score = sum(1 for word in seller_keywords if word in query_lower)
    buyer_score = sum(1 for word in buyer_keywords if word in query_lower)
    
    print(f"📊 意图评分 - 卖方:{seller_score}, 买方:{buyer_score}")
    
    # 不再直接返回单一类型，而是返回偏向
    if seller_score > buyer_score:
        return "deviation"  # 优先 deviation，但不排除 standard
    elif buyer_score > seller_score:
        return "standard"   # 优先 standard，但不排除 deviation
    else:
        return None  # 全部检索

# ==================== 检索函数 ====================
def retrieve_documents(vectorstore: Chroma, query: str, k: int = 6) -> List[Document]:
    """
    根据用户问题检索相关文档，不轻易放弃
    """
    role = detect_user_role(query)
    print(f"👤 检测到角色意图: {role if role else '全部'}")
    
    # 策略1：按角色检索
    if role:
        role_docs = vectorstore.similarity_search(
            query, 
            k=k,
            filter={"contract_type": role}
        )
        print(f"📄 {role} 类型检索到 {len(role_docs)} 条")
        
        # 如果找到，直接返回（最理想）
        if len(role_docs) >= 3:
            return role_docs
    
    # 策略2：检索全部类型（找更多）
    print("🔍 检索全部类型文档...")
    all_docs = vectorstore.similarity_search(query, k=k*2)  # 检索更多
    
    # 按类型分组
    standard_docs = [d for d in all_docs if d.metadata.get("contract_type") == "standard"]
    deviation_docs = [d for d in all_docs if d.metadata.get("contract_type") == "deviation"]
    
    print(f"📊 全部类型: standard {len(standard_docs)}条, deviation {len(deviation_docs)}条")
    
    # 策略3：混合返回（保证有文档）
    result = []
    if deviation_docs:
        result.extend(deviation_docs[:3])  # 最多3条 deviation
    if standard_docs:
        result.extend(standard_docs[:3])   # 最多3条 standard
    
    if result:
        return result[:k]  # 返回前k条
    
    # 策略4：实在没有，返回全部
    return all_docs[:k] if all_docs else []

# ==================== 格式化文档 ====================
def format_docs(docs: List[Document]) -> str:
    """格式化文档为上下文，保留类型信息"""
    if not docs:
        return "【知识库检索结果】未找到任何相关文档。"
    
    # 统计文档类型
    types = {}
    for doc in docs:
        ct = doc.metadata.get("contract_type", "unknown")
        types[ct] = types.get(ct, 0) + 1
    
    type_summary = "、".join([f"{k}({v}条)" for k, v in types.items()])
    
    formatted = [f"【知识库检索结果】找到 {len(docs)} 条相关文档，类型分布：{type_summary}\n"]
    
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "未知")
        contract_type = doc.metadata.get("contract_type", "未知")
        # 转换为业务语言
        type_display = "修改版合同" if contract_type == "deviation" else "标准合同"
        content = doc.page_content[:800] + "..." if len(doc.page_content) > 800 else doc.page_content
        formatted.append(f"[{i}] 来源: {source} (合同类型: {type_display})\n{content}\n")
    
    return "\n".join(formatted)

# ==================== 创建问答链 ====================
def create_chain(vectorstore: Chroma):
    """创建问答链"""
    
    # 初始化 LLM
    print("\n🤖 初始化语言模型...")
    llm = ChatOpenAI(
        model=os.getenv("SILICONFLOW_LLM_MODEL", "Qwen/Qwen2.5-14B-Instruct"),
        openai_api_key=os.getenv("SILICONFLOW_API_KEY"),
        openai_api_base=os.getenv("SILICONFLOW_BASE_URL"),
        temperature=0.1,
        max_tokens=2000
    )
    
    # 创建提示词模板
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    
    # 构建检索函数
    def retrieve_and_format(query: str) -> str:
        docs = retrieve_documents(vectorstore, query, k=6)
        return format_docs(docs)
    
    # 构建链
    chain = (
        {
            "context": RunnableLambda(lambda x: retrieve_and_format(x)),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

# ==================== 显示帮助信息 ====================
def show_help():
    """显示帮助信息"""
    print("\n" + "=" * 60)
    print("🚗 汽车合同助手使用指南")
    print("=" * 60)
    print("\n📝 你可以这样问我：")
    print("  • 我是供应商，违约责任条款是怎么规定的？")
    print("  • 我是买方，交付条款是什么？")
    print("  • 对比两类合同的赔偿条款")
    print("  • 付款周期是多久？")
    print("\n⌨️  命令:")
    print("  • /help  - 显示本帮助")
    print("  • /exit  - 退出程序")
    print("=" * 60)

# ==================== 主程序 ====================
def main():
    """主程序"""
    print("=" * 60)
    print("🚗 汽车合同智能助手 v5.0 (业务语言版)")
    print("=" * 60)
    
    # 检查配置
    check_config()
    
    # 加载向量库
    vectorstore = load_vectorstore()
    
    # 创建问答链
    try:
        chain = create_chain(vectorstore)
    except Exception as e:
        print(f"❌ 创建问答链失败: {e}")
        sys.exit(1)
    
    # 显示帮助
    show_help()
    
    # 交互循环
    while True:
        try:
            # 获取用户输入
            query = input("\n👤 请输入问题 > ").strip()
            
            # 处理命令
            if query.lower() in ['/exit', '/quit', 'exit', 'quit']:
                print("👋 再见！")
                break
            elif query.lower() == '/help':
                show_help()
                continue
            elif not query:
                continue
            
            print("\n🤖 正在思考...")
            
            # 调用链
            response = chain.invoke(query)
            
            # 显示回答
            print(f"\n📝 回答:\n{response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}")

if __name__ == "__main__":
    main()