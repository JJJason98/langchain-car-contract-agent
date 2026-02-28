"""
汽车合同智能助手 - 父子分段版（付款条款精确优化版）
"""

import os
import sys
import re
import uuid
from collections import Counter
from dotenv import load_dotenv
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

# 加载环境变量
load_dotenv()

# 系统提示词
SYSTEM_PROMPT = """你是一位专业的汽车合同分析助手。你的知识库包含两类合同文件：

- 标准合同：买方的标准模板，条款严格
- 修改版合同：经谈判修改的版本，对供应商相对有利

【文档类型处理规则】
1. 如果检索结果中有修改版合同，优先用这些回答，并标注“根据经谈判修改后的版本”
2. 如果只有标准合同，但其中包含对供应商有利的条款，也要回答，并标注“根据标准合同”
3. 如果两种类型都有，可以分别列出并对比
4. 回答时要明确说明条款来自哪个版本的合同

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
        print("请先运行 python build_vector_store.py 构建向量库")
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
    """根据用户问题判断角色"""
    query_lower = query.lower()
    
    seller_keywords = [
        "我们", "供应商", "我方", "付款", "责任限制", "对我们有利", 
        "交货期", "payment", "liability", "supplier", "our", "us"
    ]
    
    buyer_keywords = [
        "风险", "合规", "标准要求", "买方权利", "控制", "采购", 
        "risk", "compliance", "buyer", "purchaser", "control"
    ]
    
    seller_score = sum(1 for word in seller_keywords if word in query_lower)
    buyer_score = sum(1 for word in buyer_keywords if word in query_lower)
    
    if seller_score > buyer_score:
        return "deviation"
    elif buyer_score > seller_score:
        return "standard"
    else:
        return None


# ==================== 问题类型识别 ====================
def detect_question_type(query: str) -> str:
    """识别问题类型"""
    query_lower = query.lower()
    
    if any(word in query_lower for word in ["定义", "是什么", "什么叫", "什么是", "含义"]):
        return "definition"
    elif any(word in query_lower for word in ["限制", "不得", "禁止", "不能", "不可", "约束"]):
        return "restriction"
    elif any(word in query_lower for word in ["要求", "需要", "必须", "规定", "条件"]):
        return "requirement"
    elif any(word in query_lower for word in ["区别", "不同", "差异", "对比", "versus", "vs"]):
        return "comparison"
    elif any(word in query_lower for word in ["权利", "有权", "可以", "能否", "是否"]):
        return "rights"
    elif any(word in query_lower for word in ["多久", "时间", "期限", "周期", "何时"]):
        return "time"
    else:
        return "general"


# ==================== 提取条款编号 ====================
def extract_clause_numbers(query: str) -> List[str]:
    """从查询中提取条款编号"""
    clause_numbers = []
    
    # 匹配 "第X条" 格式
    matches = re.findall(r'第([\d\.]+)条', query)
    clause_numbers.extend(matches)
    
    # 匹配 "X.Y" 格式（如 9.3）
    number_matches = re.findall(r'\b(\d+\.\d+)\b', query)
    clause_numbers.extend(number_matches)
    
    return list(set(clause_numbers))


# ==================== 获取父块 ====================
def get_parent_document(child_doc: Document) -> Document:
    """
    根据子块获取对应的父块
    """
    if "parent_content" in child_doc.metadata:
        parent_doc = Document(
            page_content=child_doc.metadata["parent_content"],
            metadata={
                "source_file": child_doc.metadata.get("source_file", "未知"),
                "contract_type": child_doc.metadata.get("contract_type", "未知"),
                "chunk_type": "parent",
                "parent_id": child_doc.metadata.get("parent_id", ""),
                "clause_number": child_doc.metadata.get("clause_number", "")
            }
        )
        return parent_doc
    
    return child_doc

def retrieve_documents(vectorstore: Chroma, query: str, k: int = 6) -> List[Document]:
    """
    父子分段检索 - 最终版
    """
    role = detect_user_role(query)
    qtype = detect_question_type(query)
    clause_numbers = extract_clause_numbers(query)
    
    print(f"\n📊 问题类型: {qtype}")
    if clause_numbers:
        print(f"🔢 检测到条款编号: {clause_numbers}")
    
    # ==================== 阶段1：子块检索（条款编号优先） ====================
    # 根据问题类型增强查询
    enhanced_query = query
    
    # 付款相关关键词增强
    is_payment_query = any(word in query for word in ["付款", "支付", "账单", "费用", "payment", "fees"])
    if is_payment_query:
        enhanced_query = f"{query} 付款 支付 账单 Fees Payment 第3条 Section3 3.1 3.2 3.3 3.4 3.5 3.6 3.7"
        print(f"💰 付款条款增强: {enhanced_query[:100]}...")
    
    # ISO认证相关增强
    elif any(word in query for word in ["ISO", "认证", "certification"]):
        enhanced_query = f"{query} ISO 9001 14001 认证 certification 第25.1条 25.1 六个月宽限期 six months grace period"
        print(f"📋 ISO认证增强: {enhanced_query}")
    
    # 条款编号优先检索
    if clause_numbers:
        # 先用条款编号直接检索
        clause_search = " ".join(clause_numbers)
        child_docs = vectorstore.similarity_search(clause_search, k=k*5)
        print(f"📊 条款编号直接检索: '{clause_search}' → {len(child_docs)} 条")
        
        # 检查是否包含 deviation-Appendix A1
        has_a1 = False
        a1_sources = []
        for doc in child_docs:
            source = doc.metadata.get('source_file', '')
            if 'A1' in source or 'Deviation form' in source:
                has_a1 = True
                a1_sources.append(source)
        
        if a1_sources:
            print(f"  ✅ 包含 deviation-Appendix A1: {a1_sources}")
        
        # 如果结果中没有 deviation-Appendix A1，强制用文件名检索
        if not has_a1 and "9.3" in clause_numbers:
            file_search = "deviation-Appendix A1 9.3"
            child_docs = vectorstore.similarity_search(file_search, k=k*5)
            print(f"📊 文件名辅助检索: '{file_search}' → {len(child_docs)} 条")
    else:
        child_docs = vectorstore.similarity_search(enhanced_query, k=k*5)
    
    print(f"📊 子块检索到 {len(child_docs)} 条候选")
    
    # ==================== 阶段2：按条款编号宽松匹配 ====================
    if clause_numbers:
        filtered_children = []
        for doc in child_docs:
            content = doc.page_content
            for cn in clause_numbers:
                # 严格匹配（优先）
                if (f"{cn} " in content or 
                    f"{cn}." in content or 
                    f"第{cn}条" in content or
                    f"Section {cn}" in content):
                    filtered_children.append(doc)
                    print(f"  ✅ 严格匹配到条款 {cn} 在: {doc.metadata.get('source_file')}")
                    break
                # 宽松匹配：只要包含条款编号的数字
                elif cn in content:
                    filtered_children.append(doc)
                    print(f"  ⚠️ 宽松匹配到条款 {cn} 在: {doc.metadata.get('source_file')}")
                    break
        
        if filtered_children:
            print(f"✅ 条款编号过滤后保留 {len(filtered_children)} 条")
            child_docs = filtered_children
    
    # ==================== 阶段3：付款条款精确过滤 ====================
    if is_payment_query:
        payment_filtered = []
        payment_keywords = ["付款", "支付", "账单", "费用", "Fees", "Payment", "invoice", "60天内", "60 days", "VAT", "增值税", "F-tax"]
        
        for doc in child_docs:
            content = doc.page_content
            # 必须同时包含条款3的特征和付款关键词
            if ("3." in content or "第3条" in content or "Section 3" in content):
                if any(keyword in content for keyword in payment_keywords):
                    payment_filtered.append(doc)
                    print(f"  ✅ 找到付款条款: {doc.metadata.get('source_file')}")
        
        if payment_filtered:
            print(f"💰 付款条款精确过滤后保留 {len(payment_filtered)} 条")
            child_docs = payment_filtered
        else:
            print("⚠️ 未找到精确匹配的付款条款，尝试放宽条件...")
            broad_filtered = []
            for doc in child_docs:
                content = doc.page_content
                if any(keyword in content for keyword in payment_keywords):
                    broad_filtered.append(doc)
            if broad_filtered:
                child_docs = broad_filtered
    
    # ==================== 阶段4：智能来源去重 ====================
    source_best_docs = {}
    for doc in child_docs:
        source = doc.metadata.get("source_file", "unknown")
        content = doc.page_content
        
        # 计算相关性分数
        score = 0
        
        # 条款编号匹配权重
        if clause_numbers:
            for cn in clause_numbers:
                if f"{cn} " in content or f"{cn}." in content or f"第{cn}条" in content:
                    score += 100
                    if 'A1' in source and cn == '9.3':
                        score += 200
                        print(f"  ⭐ 找到 deviation-Appendix A1 中的第{cn}条，给予超高权重")
                elif cn in content:
                    score += 30
        
        # 内容长度权重
        score += len(content) / 500
        
        # 文件名特殊加分
        if 'A1' in source or 'Deviation' in source:
            score += 50
        
        if source not in source_best_docs:
            source_best_docs[source] = (doc, score)
        else:
            current_score = score
            best_score = source_best_docs[source][1]
            if current_score > best_score:
                source_best_docs[source] = (doc, score)
    
    # 提取去重后的文档列表
    weighted_docs = [doc for doc, _ in source_best_docs.values()]
    print(f"📊 智能去重后保留 {len(weighted_docs)} 条（每个文件最优匹配）")
    
    # ==================== 阶段5：按条款编号优先级重新排序 ====================
    # 给包含查询条款编号的文档最高优先级
    def sort_key(doc):
        content = doc.page_content
        priority = 0
        if clause_numbers:
            for cn in clause_numbers:
                if f"{cn} " in content or f"{cn}." in content or f"第{cn}条" in content:
                    priority += 1000
                elif cn in content:
                    priority += 500
        # 同时保留原有分数作为次要排序依据
        return -priority
    
    weighted_docs.sort(key=sort_key)
    
    # 调试：打印排序后的前几个文档
    print("\n📋 排序后的文档优先级:")
    for i, doc in enumerate(weighted_docs[:k]):
        source = doc.metadata.get("source_file", "未知")
        clause = doc.metadata.get("clause_number", "")
        content = doc.page_content
        priority = 0
        if clause_numbers:
            for cn in clause_numbers:
                if cn in content:
                    priority += 1000
        print(f"  [{i+1}] {source} [条款{clause}] 优先级: {priority}")
    
    child_docs = weighted_docs
    
    # ==================== 阶段6：按角色过滤 ====================
    if role:
        role_filtered = [doc for doc in child_docs 
                        if doc.metadata.get("contract_type") == role]
        if len(role_filtered) >= 3:
            print(f"✅ 角色过滤后保留 {len(role_filtered)} 条")
            child_docs = role_filtered
    
    # ==================== 阶段7：获取父块并去重 ====================
    seen_parents = set()
    parent_docs = []
    
    for child in child_docs[:k*3]:
        parent = get_parent_document(child)
        parent_id = parent.metadata.get("parent_id", "")
        
        if parent_id and parent_id in seen_parents:
            continue
        
        if parent_id:
            seen_parents.add(parent_id)
        parent_docs.append(parent)
    
    print(f"📊 获取到 {len(parent_docs)} 个父块（去重后）")
    
    # ==================== 阶段8：最终排序 ====================
    # 再次按条款编号优先级排序
    parent_docs.sort(key=lambda doc: -(
        1000 if clause_numbers and any(cn in doc.page_content for cn in clause_numbers) else 0
    ))
    
    # ==================== 调试输出 ====================
    print("\n📋 返回的父块详情:")
    for i, doc in enumerate(parent_docs[:k]):
        source = doc.metadata.get("source_file", "未知")
        ctype = doc.metadata.get("contract_type", "未知")
        clause = doc.metadata.get("clause_number", "")
        preview = doc.page_content[:150].replace('\n', ' ')
        has_clause = "✅" if clause_numbers and any(cn in doc.page_content for cn in clause_numbers) else "❌"
        print(f"  [{i+1}] {has_clause} {source} ({ctype}) [条款{clause}]")
        print(f"      预览: {preview}...")
    
    return parent_docs[:k]

# ==================== 格式化文档 ====================
def format_docs(docs: List[Document]) -> str:
    """格式化文档为上下文"""
    if not docs:
        return "【知识库检索结果】未找到任何相关文档。"
    
    types = {}
    for doc in docs:
        ct = doc.metadata.get("contract_type", "unknown")
        types[ct] = types.get(ct, 0) + 1
    
    type_summary = "、".join([f"{k}({v}条)" for k, v in types.items()])
    
    formatted = [f"【知识库检索结果】找到 {len(docs)} 条相关文档，类型分布：{type_summary}\n"]
    
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "未知")
        contract_type = doc.metadata.get("contract_type", "未知")
        clause = doc.metadata.get("clause_number", "")
        type_display = "修改版合同" if contract_type == "deviation" else "标准合同"
        content = doc.page_content
        formatted.append(f"[{i}] 来源: {source} (合同类型: {type_display}) [条款{clause}]\n{content}\n")
    
    return "\n".join(formatted)


# ==================== 创建问答链 ====================
def create_chain(vectorstore: Chroma):
    """创建问答链"""
    
    print("\n🤖 初始化语言模型...")
    llm = ChatOpenAI(
        model=os.getenv("SILICONFLOW_LLM_MODEL", "Qwen/Qwen2.5-14B-Instruct"),
        openai_api_key=os.getenv("SILICONFLOW_API_KEY"),
        openai_api_base=os.getenv("SILICONFLOW_BASE_URL"),
        temperature=0.1,
        max_tokens=2000
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    
    def retrieve_and_format(query: str) -> str:
        docs = retrieve_documents(vectorstore, query, k=6)
        return format_docs(docs)
    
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
    print("🚗 汽车合同智能助手 (付款条款精确优化版)")
    print("=" * 60)
    
    check_config()
    vectorstore = load_vectorstore()
    
    try:
        chain = create_chain(vectorstore)
    except Exception as e:
        print(f"❌ 创建问答链失败: {e}")
        sys.exit(1)
    
    show_help()
    
    while True:
        try:
            query = input("\n👤 请输入问题 > ").strip()
            
            if query.lower() in ['/exit', '/quit', 'exit', 'quit']:
                print("👋 再见！")
                break
            elif query.lower() == '/help':
                show_help()
                continue
            elif not query:
                continue
            
            print("\n🤖 正在思考...")
            response = chain.invoke(query)
            print(f"\n📝 回答:\n{response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}")


if __name__ == "__main__":
    main()