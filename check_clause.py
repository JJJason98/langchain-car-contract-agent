"""
调试脚本：查找向量库中所有包含 "9.3" 的文档
并检查 deviation-Appendix A1 的索引情况
"""

from car_contract_agent import load_vectorstore

print("=" * 60)
print("🔍 调试：查找包含 '9.3' 的文档")
print("=" * 60)

# 加载向量库
v = load_vectorstore()

# 方法1：直接搜索 "9.3"
print("\n📊 方法1：直接搜索 '9.3'")
docs1 = v.similarity_search("9.3", k=50)

found = False
for i, doc in enumerate(docs1):
    content = doc.page_content
    if "9.3" in content:
        found = True
        print(f"\n[{i}] ✅ 找到包含 9.3 的文档")
        print(f"来源: {doc.metadata.get('source_file', '未知')}")
        print(f"条款编号: {doc.metadata.get('clause_number', '无')}")
        print(f"父块ID: {doc.metadata.get('parent_id', '无')}")
        print(f"文档类型: {doc.metadata.get('chunk_type', '未知')}")
        
        # 显示包含 "9.3" 的上下文
        lines = content.split('\n')
        for line in lines:
            if "9.3" in line:
                print(f"包含行: {line.strip()}")
        
        preview = content[:300].replace('\n', ' ')
        print(f"预览: {preview}...")

if not found:
    print("❌ 没有找到包含 9.3 的文档")

# 方法2：搜索 "知识产权" 相关
print("\n" + "=" * 60)
print("📊 方法2：搜索 '知识产权'")
docs2 = v.similarity_search("知识产权", k=20)

for i, doc in enumerate(docs2[:5]):
    print(f"\n[{i}] 来源: {doc.metadata.get('source_file', '未知')}")
    print(f"条款编号: {doc.metadata.get('clause_number', '无')}")
    preview = doc.page_content[:200].replace('\n', ' ')
    print(f"预览: {preview}...")

# 方法3：列出所有文档的条款编号（前20个）
print("\n" + "=" * 60)
print("📊 方法3：查看前20个文档的条款编号")
docs3 = v.similarity_search("the", k=20)

clause_nums = {}
for doc in docs3:
    clause = doc.metadata.get('clause_number', '无')
    source = doc.metadata.get('source_file', '未知')
    if clause not in clause_nums:
        clause_nums[clause] = []
    clause_nums[clause].append(source)

for clause, sources in list(clause_nums.items())[:10]:
    print(f"条款 {clause}: {len(sources)} 个文档")
    for source in sources[:2]:
        print(f"  - {source}")

# 方法4：专门搜索 deviation-Appendix A1
print("\n" + "=" * 60)
print("📊 方法4：专门搜索 deviation-Appendix A1")
docs4 = v.similarity_search("deviation-Appendix A1", k=20)

for i, doc in enumerate(docs4):
    source = doc.metadata.get('source_file', '未知')
    clause = doc.metadata.get('clause_number', '无')
    preview = doc.page_content[:200].replace('\n', ' ')
    print(f"\n[{i}] 来源: {source}")
    print(f"条款编号: {clause}")
    print(f"预览: {preview}...")
    
    if "9.3" in doc.page_content:
        print(f"  ✅ 包含 9.3！")

print("=" * 60)