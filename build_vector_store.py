"""
汽车合同向量库构建工具 - 修复偏离表条款编号版
"""

import os
import shutil
import re
import uuid
import chromadb
from dotenv import load_dotenv
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# 加载环境变量
load_dotenv()


def vectorstore_exists() -> bool:
    """检查向量库是否已存在"""
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    
    if not os.path.exists(persist_dir):
        return False
    
    try:
        client = chromadb.PersistentClient(path=persist_dir)
        collections = client.list_collections()
        return len(collections) > 0 and collections[0].count() > 0
    except:
        return False


def extract_clause_number(text: str, source_file: str) -> str:
    """
    从文本中智能提取条款编号
    支持多种格式：
    - 标准英文: "1. ", "1.1 ", "1.1.1 "
    - 标准中文: "第1条", "第1.1条"
    - 偏离表表格: 表格中的条款编号
    - 章节标题: "3. FEES AND PAYMENT"
    - 数字开头: "3.1 With the exception..."
    """
    
    # ==================== 针对偏离表的特殊处理 ====================
    if 'Deviation form' in source_file or 'A1' in source_file:
        # 表格中的条款编号通常出现在左侧列
        # 查找类似 "9.3 " 或 "9.3." 的模式，后面不跟特定词
        table_matches = re.findall(r'\b(\d+\.\d+)\b', text[:1000])
        
        # 统计每个条款编号出现的次数
        clause_counts = {}
        for match in table_matches:
            clause_counts[match] = clause_counts.get(match, 0) + 1
        
        # 找出出现次数最多的条款编号（通常是主条款）
        if clause_counts:
            main_clause = max(clause_counts.items(), key=lambda x: x[1])[0]
            return main_clause
    
    # ==================== 方法1：匹配英文标准格式 ====================
    first_line = text.strip().split('\n')[0]
    en_match = re.match(r'^(\d+(?:\.\d+)*)\.\s+', first_line)
    if en_match:
        return en_match.group(1)
    
    # ==================== 方法2：匹配中文格式 ====================
    cn_match = re.search(r'第([\d\.]+)条', first_line)
    if cn_match:
        return cn_match.group(1)
    
    # ==================== 方法3：匹配章节标题 ====================
    title_match = re.match(r'^(\d+)\.\s+[A-Z]', first_line)
    if title_match:
        return title_match.group(1)
    
    # ==================== 方法4：在全文搜索条款编号 ====================
    # 查找类似 "9.3 Deliverables" 或 "9.3." 的模式
    content_match = re.search(r'\b(\d+\.\d+)\b\s+[A-Za-z]', text[:300])
    if content_match:
        return content_match.group(1)
    
    # ==================== 方法5：查找中文条款编号 ====================
    cn_content_match = re.search(r'第([\d\.]+)条', text[:300])
    if cn_content_match:
        return cn_content_match.group(1)
    
    # ==================== 方法6：匹配行首的数字 ====================
    line_start_match = re.search(r'^(\d+\.\d+)\s', text[:200], re.MULTILINE)
    if line_start_match:
        return line_start_match.group(1)
    
    # ==================== 方法7：匹配任何数字格式 ====================
    any_number_match = re.search(r'\b(\d+\.\d+)\b', text[:200])
    if any_number_match:
        return any_number_match.group(1)
    
    # ==================== 方法8：针对表格的二次尝试 ====================
    # 有时候表格中的条款编号出现在中间位置
    if 'Deviation form' in source_file or 'A1' in source_file:
        # 查找所有数字模式
        all_numbers = re.findall(r'\b(\d+\.\d+)\b', text)
        if all_numbers:
            # 返回第一个出现的（通常是主条款）
            return all_numbers[0]
    
    # ==================== 如果都没找到，返回默认 ====================
    return "section_unknown"


def split_into_clauses(text: str, source_file: str) -> List[Dict[str, Any]]:
    """
    按条款编号强制分割文本，返回每个条款的完整内容
    支持：标准条款、中文条款、偏离表表格格式
    """
    clauses = []
    
    # 打印前500字符看看格式（调试用）
    print(f"\n📄 文档 {source_file} 前500字符:")
    print(text[:500])
    print("-" * 60)
    
    # ==================== 针对偏离表的特殊处理 ====================
    if 'Deviation form' in source_file or 'A1' in source_file:
        print(f"📋 检测到偏离表，按表格行分割...")
        
        # 按表格分隔符分割
        parts = re.split(r'-{20,}', text)
        
        for i, part in enumerate(parts):
            if not part.strip():
                continue
            
            # 在这个部分中查找可能的条款编号
            # 常见条款编号列表
            possible_clauses = ['9.3', '11', '15.4', '16.2', '9.4', '10.1', '12.1', '13.1', '14.1']
            
            clause_num = None
            for clause in possible_clauses:
                # 查找完整单词匹配，避免匹配到部分数字
                pattern = r'\b' + re.escape(clause) + r'\b'
                if re.search(pattern, part[:500]):
                    clause_num = clause
                    print(f"  ✅ 在部分 {i} 中找到条款 {clause_num}")
                    break
            
            # 如果没找到预定义条款，尝试通用数字模式
            if not clause_num:
                # 查找类似 "9.3" 或 "15.4" 的数字模式
                matches = re.findall(r'\b(\d+\.\d+)\b', part[:500])
                if matches:
                    # 去重并取第一个
                    clause_num = list(set(matches))[0]
                    print(f"  ⚠️ 在部分 {i} 中找到数字模式 {clause_num}")
            
            # 如果还没找到，用索引
            if not clause_num:
                clause_num = f"section_{i}"
                print(f"  📌 部分 {i} 未找到条款编号，使用 {clause_num}")
            
            first_line = part.strip().split('\n')[0][:50]
            
            clauses.append({
                "clause_num": clause_num,
                "content": part.strip(),
                "start_line": first_line
            })
        
        print(f"📊 偏离表分割完成，共 {len(clauses)} 个条款")
        
        # 打印每个条款的编号用于调试
        for j, clause in enumerate(clauses):
            print(f"  条款 {j}: {clause['clause_num']}")
        
        return clauses
    
    # ==================== 普通文档的分割 ====================
    # 匹配各种条款编号模式
    pattern = r'(?=\n\d+\.\s+|\n\d+\.\d+\s+|\n第\d+条|\n第\d+\.\d+条|\n\d+\.\d+\s+[A-Za-z]|\n\d+\.\s+[A-Z])'
    
    parts = re.split(pattern, text)
    
    for i, part in enumerate(parts):
        if not part.strip():
            continue
        
        # 提取条款编号
        clause_num = extract_clause_number(part, source_file)
        
        # 如果没找到，用索引作为后备
        if clause_num == "section_unknown":
            clause_num = f"section_{i}"
        
        first_line = part.strip().split('\n')[0][:50]
        
        clauses.append({
            "clause_num": clause_num,
            "content": part.strip(),
            "start_line": first_line
        })
    
    return clauses


def load_documents_with_metadata() -> List[Document]:
    """加载所有文档，先按条款分割成父块"""
    all_parents = []  # 存储父块（完整条款）
    
    folders = [
        (os.getenv("STANDARD_DOCS_PATH", "./docs/standard"), "standard"),
        (os.getenv("DEVIATION_DOCS_PATH", "./docs/deviation"), "deviation")
    ]
    
    for folder_path, contract_type in folders:
        print(f"\n📁 处理文件夹: {folder_path} ({contract_type})")
        
        if not os.path.exists(folder_path):
            print(f"⚠️ 警告: 文件夹不存在 {folder_path}")
            continue
        
        for filename in sorted(os.listdir(folder_path)):
            if filename.startswith('~$'):
                continue
                
            file_path = os.path.join(folder_path, filename)
            
            if not filename.endswith('.docx'):
                continue
            
            print(f"\n  📄 正在处理: {filename}")
            
            try:
                loader = Docx2txtLoader(file_path)
                docs = loader.load()
                
                for doc in docs:
                    # 按条款分割成父块
                    clauses = split_into_clauses(doc.page_content, filename)
                    
                    for clause in clauses:
                        # 创建父块文档（完整条款）
                        parent_id = f"parent_{contract_type}_{filename}_{clause['clause_num']}_{uuid.uuid4().hex[:4]}"
                        
                        parent_doc = Document(
                            page_content=clause["content"],
                            metadata={
                                "source_file": filename,
                                "contract_type": contract_type,
                                "clause_number": clause["clause_num"],
                                "chunk_type": "parent",
                                "chunk_id": parent_id,
                                "parent_id": parent_id,
                                "clause_preview": clause["start_line"]
                            }
                        )
                        all_parents.append(parent_doc)
                    
                    print(f"    ✅ 分割成 {len(clauses)} 个条款")
                    
            except Exception as e:
                print(f"    ❌ 加载失败: {e}")
    
    print(f"\n📊 总共加载了 {len(all_parents)} 个父块（完整条款）")
    return all_parents


def build_vectorstore(force_rebuild: bool = False) -> Optional[Chroma]:
    """
    构建向量库 - 父子分段版
    子块存入向量库用于检索，父块通过元数据关联
    """
    
    if not force_rebuild and vectorstore_exists():
        print("\n✅ 向量库已存在，跳过构建")
        
        embedding = OpenAIEmbeddings(
            model=os.getenv("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3"),
            openai_api_key=os.getenv("SILICONFLOW_API_KEY"),
            openai_api_base=os.getenv("SILICONFLOW_BASE_URL")
        )
        
        vectorstore = Chroma(
            collection_name="contract_chunks",
            embedding_function=embedding,
            persist_directory=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        )
        
        print(f"✅ 向量库加载成功")
        return vectorstore
    
    print("\n🔄 开始构建向量库...")
    
    # 1. 加载文档并分割成父块（完整条款）
    parent_docs = load_documents_with_metadata()
    
    if not parent_docs:
        print("❌ 没有文档可处理")
        return None
    
    # 2. 配置子块分割器（用于切分长条款）
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=[
            "\n",
            "。",
            "；",
            "，",
            " ",
            ""
        ],
        keep_separator=True,
    )
    
    # 3. 生成子块，并保留父块引用
    all_child_chunks = []
    
    for parent in parent_docs:
        parent_content = parent.page_content
        parent_id = parent.metadata["parent_id"]
        clause_num = parent.metadata["clause_number"]
        
        # 如果父块内容很短，直接作为子块
        if len(parent_content) < 400:
            child = Document(
                page_content=parent_content,
                metadata={
                    "source_file": parent.metadata["source_file"],
                    "contract_type": parent.metadata["contract_type"],
                    "clause_number": clause_num,
                    "chunk_type": "child",
                    "chunk_id": f"child_{parent_id}_0",
                    "parent_id": parent_id,
                    "parent_content": parent_content
                }
            )
            all_child_chunks.append(child)
        else:
            # 长父块需要切分
            children = child_splitter.split_documents([parent])
            for i, child in enumerate(children):
                child.metadata["chunk_type"] = "child"
                child.metadata["chunk_id"] = f"child_{parent_id}_{i}"
                child.metadata["parent_id"] = parent_id
                child.metadata["clause_number"] = clause_num
                child.metadata["parent_content"] = parent_content
                all_child_chunks.append(child)
    
    print(f"📚 生成 {len(all_child_chunks)} 个子块用于检索")
    
    # 4. 初始化Embedding
    print("\n🔧 初始化 Embedding 模型...")
    embedding = OpenAIEmbeddings(
        model=os.getenv("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3"),
        openai_api_key=os.getenv("SILICONFLOW_API_KEY"),
        openai_api_base=os.getenv("SILICONFLOW_BASE_URL")
    )
    
    # 5. 创建向量库（只存子块）
    print("\n🔧 创建向量库...")
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    
    if force_rebuild and os.path.exists(persist_dir):
        print(f"🗑️ 删除旧向量库目录: {persist_dir}")
        shutil.rmtree(persist_dir)
    
    vectorstore = Chroma(
        collection_name="contract_chunks",
        embedding_function=embedding,
        persist_directory=persist_dir
    )
    
    # 6. 分批添加子块
    print("\n📤 开始分批添加子块到向量库...")
    batch_size = 50
    
    total_batches = (len(all_child_chunks) + batch_size - 1) // batch_size
    
    for i in range(0, len(all_child_chunks), batch_size):
        batch = all_child_chunks[i:i + batch_size]
        batch_num = i // batch_size + 1
        print(f"  正在处理第 {batch_num}/{total_batches} 批 ({len(batch)} 个子块)...")
        vectorstore.add_documents(batch)
        print(f"  ✅ 第 {batch_num} 批处理完成")
    
    print(f"\n✅ 所有批次处理完成！")
    print(f"📁 保存位置: {persist_dir}")
    print(f"📊 子块总数: {len(all_child_chunks)}（用于检索）")
    print(f"📊 父块总数: {len(parent_docs)}（通过元数据关联）")
    
    return vectorstore


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='汽车合同向量库构建工具（修复偏离表条款编号版）')
    parser.add_argument('--force', action='store_true', help='强制重建向量库')
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚗 汽车合同向量库构建工具 (修复偏离表条款编号版)")
    print("=" * 60)
    
    vectorstore = build_vectorstore(force_rebuild=args.force)
    
    if vectorstore is None:
        print("❌ 向量库构建失败")
        return
    
    print("\n" + "=" * 60)
    print("✅ 所有操作完成！")
    print("=" + "=" * 60)


if __name__ == "__main__":
    main()