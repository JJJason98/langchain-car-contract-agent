import os
import chromadb
from dotenv import load_dotenv
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# 加载环境变量
load_dotenv()

# ==================== 检查向量库是否存在 ====================
def vectorstore_exists() -> bool:
    """检查向量库是否已存在且非空"""
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    
    print(f"🔍 检查向量库目录: {persist_dir}")
    
    if not os.path.exists(persist_dir):
        print("📁 目录不存在")
        return False
    
    sqlite_path = os.path.join(persist_dir, "chroma.sqlite3")
    if not os.path.exists(sqlite_path):
        print("📁 SQLite 文件不存在")
        return False
    
    try:
        client = chromadb.PersistentClient(path=persist_dir)
        collections = client.list_collections()
        if len(collections) > 0:
            count = collections[0].count()
            print(f"📊 向量库中存在 {count} 条记录")
            return count > 0
        else:
            print("📊 没有找到集合")
            return False
    except Exception as e:
        print(f"❌ 检查向量库时出错: {e}")
        return False

# ==================== 加载文档并添加元数据 ====================
def load_documents_with_metadata() -> List[Document]:
    """加载所有文档并添加元数据标签"""
    all_docs = []
    
    folders = [
        (os.getenv("STANDARD_DOCS_PATH", "./docs/standard"), "standard"),
        (os.getenv("DEVIATION_DOCS_PATH", "./docs/deviation"), "deviation")
    ]
    
    for folder_path, contract_type in folders:
        if not os.path.exists(folder_path):
            print(f"⚠️ 警告: 文件夹不存在 {folder_path}")
            continue
        
        files_loaded = 0
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            
            if not os.path.isfile(file_path):
                continue
                
            try:
                if filename.endswith('.docx'):
                    loader = Docx2txtLoader(file_path)
                    docs = loader.load()
                elif filename.endswith('.xlsx'):
                    import pandas as pd
                    df = pd.read_excel(file_path)
                    text_content = df.to_string()
                    docs = [Document(page_content=text_content, metadata={"source": filename})]
                else:
                    print(f"⚠️ 跳过不支持的文件: {filename}")
                    continue
                
                for doc in docs:
                    doc.metadata["contract_type"] = contract_type
                    doc.metadata["source_file"] = filename
                    doc.metadata["folder"] = contract_type
                
                all_docs.extend(docs)
                files_loaded += 1
                print(f"✅ 已加载: {filename} ({len(docs)}个文档块) - 类型: {contract_type}")
                
            except Exception as e:
                print(f"❌ 加载失败 {filename}: {e}")
        
        print(f"📁 文件夹 {folder_path} 共加载 {files_loaded} 个文件")
    
    print(f"\n📊 总共加载了 {len(all_docs)} 个文档块")
    return all_docs

# ==================== 构建向量库（分批处理版）====================
def build_vectorstore(force_rebuild: bool = False) -> Optional[Chroma]:
    """
    构建向量库 - 使用分批处理避免 API 限制
    """
    
    # 检查向量库是否已存在
    if not force_rebuild and vectorstore_exists():
        print("\n✅ 向量库已存在，跳过构建")
        print("直接加载现有向量库...")
        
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
    
    # 需要构建向量库
    print("\n🔄 开始构建向量库...")
    
    # 1. 加载文档
    docs = load_documents_with_metadata()
    
    if not docs:
        print("❌ 没有文档可处理")
        return None
    
    # 2. 配置文本分割器
    print("\n🔧 配置文本分割器...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "；", " ", ""],
        length_function=len,
    )
    print("✅ 分割器配置完成")
    
    # 3. 分割文档
    split_docs = text_splitter.split_documents(docs)
    print(f"📚 文档分割完成：{len(docs)} 个原始文档 → {len(split_docs)} 个文档块")
    
    # 4. 初始化Embedding
    print("\n🔧 初始化 Embedding 模型...")
    embedding = OpenAIEmbeddings(
        model=os.getenv("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3"),
        openai_api_key=os.getenv("SILICONFLOW_API_KEY"),
        openai_api_base=os.getenv("SILICONFLOW_BASE_URL")
    )
    
    # 5. 创建空的向量库
    print("\n🔧 创建向量库...")
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    
    if force_rebuild and os.path.exists(persist_dir):
        import shutil
        print(f"🗑️ 删除旧向量库目录: {persist_dir}")
        shutil.rmtree(persist_dir)
    
    vectorstore = Chroma(
        collection_name="contract_chunks",
        embedding_function=embedding,
        persist_directory=persist_dir
    )
    
    # 6. 分批添加文档
    print("\n📤 开始分批添加文档到向量库...")
    batch_size = 50  # 安全值，低于64的限制
    
    total_batches = (len(split_docs) + batch_size - 1) // batch_size
    
    for i in range(0, len(split_docs), batch_size):
        batch = split_docs[i:i + batch_size]
        batch_num = i // batch_size + 1
        
        print(f"  正在处理第 {batch_num}/{total_batches} 批 ({len(batch)} 个文档块)...")
        
        # 添加当前批次 - Chroma 会自动持久化
        vectorstore.add_documents(batch)
        print(f"  ✅ 第 {batch_num} 批处理完成")
    
    print(f"\n✅ 所有批次处理完成！")
    print(f"📁 保存位置: {persist_dir}")
    print(f"📊 文档块数: {len(split_docs)}")
    
    return vectorstore

# ==================== 测试元数据过滤 ====================
def test_metadata_filter(vectorstore: Chroma):
    """测试元数据过滤功能"""
    print("\n🧪 测试元数据过滤功能...")
    
    # 测试无过滤检索
    results = vectorstore.similarity_search("违约责任", k=3)
    print("\n=== 无过滤检索 ===")
    for i, doc in enumerate(results):
        contract_type = doc.metadata.get('contract_type', '未知')
        source = doc.metadata.get('source_file', '未知')
        print(f"{i+1}. 类型: {contract_type}")
        print(f"   来源: {source}")
        print(f"   内容预览: {doc.page_content[:100]}...")
        print()
    
    # 测试元数据过滤
    filter_dict = {"contract_type": "standard"}
    filtered_results = vectorstore.similarity_search(
        "违约责任", 
        k=3,
        filter=filter_dict
    )
    
    print("\n=== 元数据过滤检索 (standard) ===")
    for i, doc in enumerate(filtered_results):
        contract_type = doc.metadata.get('contract_type', '未知')
        source = doc.metadata.get('source_file', '未知')
        print(f"{i+1}. 类型: {contract_type}")
        print(f"   来源: {source}")
        print(f"   内容预览: {doc.page_content[:100]}...")

# ==================== 主函数 ====================
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='构建汽车合同向量库')
    parser.add_argument('--force', action='store_true', help='强制重建向量库')
    parser.add_argument('--test', action='store_true', help='构建后运行测试')
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚗 汽车合同向量库构建工具 (分批处理版)")
    print("=" * 60)
    
    vectorstore = build_vectorstore(force_rebuild=args.force)
    
    if vectorstore is None:
        print("❌ 向量库构建失败")
        return
    
    if args.test:
        test_metadata_filter(vectorstore)
    
    print("\n" + "=" * 60)
    print("✅ 所有操作完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()