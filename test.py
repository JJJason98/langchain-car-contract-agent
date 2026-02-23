# explore_retrievers.py
import sys
import pkgutil

print("=== 探索 LangChain 1.2.10 中的可用模块 ===\n")

# 检查 langchain 模块
try:
    import langchain
    print(f"langchain 版本: {langchain.__version__}")
    print(f"langchain 路径: {langchain.__file__}")
except ImportError as e:
    print(f"langchain 导入失败: {e}")

# 列出 langchain 的所有子模块
print("\n=== langchain 的子模块 ===")
import langchain
for importer, modname, ispkg in pkgutil.iter_modules(langchain.__path__):
    print(f"  - {modname}")

# 尝试导入 retrievers 相关模块
print("\n=== 尝试导入 retrievers 相关模块 ===")
try:
    from langchain.retrievers import ParentDocumentRetriever
    print("✅ from langchain.retrievers import ParentDocumentRetriever 成功")
except ImportError as e:
    print(f"❌ langchain.retrievers 失败: {e}")

try:
    from langchain_community.retrievers import ParentDocumentRetriever
    print("✅ from langchain_community.retrievers import ParentDocumentRetriever 成功")
except ImportError as e:
    print(f"❌ langchain_community.retrievers 失败: {e}")

try:
    from langchain.retrievers.parent_document_retriever import ParentDocumentRetriever
    print("✅ 从完整路径导入成功")
except ImportError as e:
    print(f"❌ 完整路径导入失败: {e}")

# 检查已安装的所有 langchain 相关包
print("\n=== 已安装的 langchain 相关包 ===")
import subprocess
result = subprocess.run(['pip', 'list', '|', 'findstr', 'langchain'], shell=True, capture_output=True, text=True)
print(result.stdout)