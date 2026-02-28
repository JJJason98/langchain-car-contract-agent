from car_contract_agent import load_vectorstore

vectorstore = load_vectorstore()

# 1. 查看集合信息
print("=" * 60)
print("📊 向量库基本信息")
print("=" * 60)

# 尝试获取所有文档（通过多次搜索）
sample_queries = ["the", "合同", "知识产权", "ABC", "1.", "第"]
all_contents = []

for query in sample_queries:
    results = vectorstore.similarity_search(query, k=10)
    for doc in results:
        content = doc.page_content[:200]
        if content not in all_contents:  # 简单去重
            all_contents.append(content)

print(f"找到 {len(all_contents)} 个不同的文档块样本：\n")
for i, content in enumerate(all_contents[:20]):  # 只显示前20个
    print(f"[{i+1}] {content}...\n")

# 2. 直接查看文档元数据（如果可能）
try:
    print("\n" + "=" * 60)
    print("📁 文档元数据")
    print("=" * 60)
    
    # 通过一个宽泛的查询获取文档
    docs = vectorstore.similarity_search("a", k=50)
    sources = {}
    for doc in docs:
        source = doc.metadata.get("source_file", "unknown")
        sources[source] = sources.get(source, 0) + 1
    
    print("文档来源统计：")
    for source, count in sources.items():
        print(f"  {source}: {count} 个块")
except Exception as e:
    print(f"获取元数据失败: {e}")

# 3. 尝试精确搜索
print("\n" + "=" * 60)
print("🔍 精确搜索测试")
print("=" * 60)

test_phrases = [
    "9.3",
    "Intellectual Property",
    "知识产权",
    "created under this Agreement",
    "exclusive property"
]

for phrase in test_phrases:
    print(f"\n搜索: '{phrase}'")
    results = vectorstore.similarity_search(phrase, k=5)
    if results:
        print(f"找到 {len(results)} 条结果")
        for i, doc in enumerate(results[:2]):  # 只显示前2条
            print(f"  [{i+1}] {doc.metadata.get('source_file')}")
            print(f"      预览: {doc.page_content[:150]}...")
    else:
        print("  没有找到结果")