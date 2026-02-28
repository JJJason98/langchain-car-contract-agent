from car_contract_agent import load_vectorstore

vectorstore = load_vectorstore()

# 获取所有文档
all_docs = vectorstore.similarity_search("the", k=200)

print(f"总文档块数: {len(all_docs)}")
print("\n" + "=" * 60)

# 搜索包含 "9.3" 的块
found = False
for i, doc in enumerate(all_docs):
    if "9.3" in doc.page_content:
        found = True
        print(f"\n{'='*60}")
        print(f"✅ 块 {i} 包含 9.3")
        print(f"来源: {doc.metadata.get('source_file')}")
        print(f"类型: {doc.metadata.get('contract_type')}")
        print(f"{'='*60}")
        print(doc.page_content)  # 显示完整内容
        print(f"{'='*60}")

if not found:
    print("\n❌ 没有找到任何包含 9.3 的文档块")