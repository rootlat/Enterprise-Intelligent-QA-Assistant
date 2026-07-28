#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Milvus 向量库清理脚本

功能：
    - 清空指定的 Milvus 集合
    - 重置向量数据库状态

使用方式（在 backend/ 目录下执行）：
    python app/clear_milvus.py                    # 清空默认集合
    python app/clear_milvus.py --collection name  # 清空指定集合
    python app/clear_milvus.py --force            # 强制清空（无确认提示）
"""

import os
import sys
import argparse
from pathlib import Path

# 确保项目根目录（backend/）在 sys.path 中
BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND_ROOT, '.env'))


def main():
    parser = argparse.ArgumentParser(description="清空 Milvus 向量数据库")
    parser.add_argument('--collection', type=str, default=None, help='要清空的集合名称')
    parser.add_argument('--force', action='store_true', help='强制清空（跳过确认提示）')

    args = parser.parse_args()

    print("\n" + "="*60)
    print("企业智能问答助手 - 完全清理工具")
    print("="*60)

    try:
        from app.core.database import SessionLocal
        from app.utils.file_utils import delete_file
        from app.crud.document_crud import delete_all_documents

        # 获取配置
        target_collection = args.collection or os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks')

        # 解析上传目录（相对路径基于 backend/ 根目录，避免依赖 cwd）
        upload_dir = Path(os.getenv('UPLOAD_DIR', './app/uploads'))
        if not upload_dir.is_absolute():
            upload_dir = Path(BACKEND_ROOT) / upload_dir

        print(f"\n目标集合: {target_collection}")
        print(f"向量数据库地址: {os.getenv('MILVUS_HOST', '127.0.0.1')}:{os.getenv('MILVUS_PORT', '19530')}")
        print(f"MySQL 地址: {os.getenv('MYSQL_HOST', '127.0.0.1')}:{os.getenv('MYSQL_PORT', '3306')}/{os.getenv('MYSQL_DATABASE', 'enterprise_rag_db')}")
        print(f"上传文件目录: {upload_dir.absolute()}")

        if not args.force:
            confirm = input("\n⚠️  警告：此操作将永久删除所有向量数据、索引记录和上传文件，是否继续？(y/n): ")
            if confirm.lower() != 'y':
                print("❌ 操作已取消")
                return

        # 1. 清理 MySQL 元数据
        db = SessionLocal()
        try:
            # 删除所有文档记录
            deleted_count = delete_all_documents(db)
            print(f"\n✅ 已从数据库删除 {deleted_count} 条文档记录")
        finally:
            db.close()

        # 2. 清理本地上传文件
        files_deleted = 0
        files_failed = 0
        if upload_dir.exists():
            for file_path in upload_dir.rglob("*"):
                if file_path.is_file():
                    if delete_file(str(file_path)):
                        files_deleted += 1
                    else:
                        files_failed += 1
            msg = f"✅ 已删除 {files_deleted} 个上传文件"
            if files_failed:
                msg += f"，{files_failed} 个删除失败"
            print(msg)
        else:
            print(f"ℹ️  上传目录不存在: {upload_dir}")

        # 3. 清理 Milvus 向量数据库
        from pymilvus import MilvusClient
        client = MilvusClient(
            uri=f"http://{os.getenv('MILVUS_HOST', '127.0.0.1')}:{os.getenv('MILVUS_PORT', '19530')}",
            user=os.getenv('MILVUS_USER', '') or None,
            password=os.getenv('MILVUS_PASSWORD', '') or None
        )

        if client.has_collection(target_collection):
            client.drop_collection(target_collection)
            print(f"✅ 已成功删除 Milvus 集合: {target_collection}")
        else:
            print(f"ℹ️  Milvus 集合不存在: {target_collection}")

        print("\n🎉 所有数据已成功清理干净！")

    except ImportError as e:
        print(f"\n❌ 导入依赖失败: {e}")
        print("请确保已安装: pip install pymilvus sqlalchemy pymysql")
    except Exception as e:
        print(f"\n❌ 清理失败: {str(e)[:200]}")
        import traceback
        traceback.print_exc()

    finally:
        print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
