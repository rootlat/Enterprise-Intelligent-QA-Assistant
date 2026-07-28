import asyncio
import json
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.utils.logger import logger

from app.core.database import engine, Base, SessionLocal
from app.models.user import UserRole, User
# 显式导入所有模型，确保 Base.metadata.create_all 能创建全部表（含外键依赖）
from app.models.category import Category  # noqa: F401
from app.models.document import Document  # noqa: F401
from app.routers.auth import router as auth_router
from app.routers.qa import router as qa_router
from app.routers.conversation import router as conversation_router
from app.services.auth_service import get_password_hash
from app.services.qa_service import qa_service
from app.utils.exception_handlers import register_exception_handlers

os.environ["PYTHONIOENCODING"] = "utf-8"

if os.getenv('LANGSMITH_TRACING_ENABLED', 'false').lower() == 'true' and os.getenv('LANGSMITH_API_KEY', ''):
    import langsmith
    langsmith.debug = True

app = FastAPI(
    title=os.getenv('APP_TITLE', 'Enterprise Intelligent Q&A Assistant'),
    description=os.getenv('APP_DESCRIPTION', 'API for enterprise document question answering system'),
    version=os.getenv('APP_VERSION', '0.1.0'),
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=json.loads(os.getenv('CORS_ORIGINS', '["*"]')),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(qa_router)
app.include_router(conversation_router)

register_exception_handlers(app)

mcp_manager = None

async def import_default_documents_background():
    """后台异步导入预设文档"""
    logger.info("[TASK] Importing default documents...")
    try:
        with SessionLocal() as db:
            import_result = qa_service.import_default_documents(db=db)
            if import_result.get("status") == "success":
                logger.info("[OK] Preset documents imported")
                logger.info(f"   total_files: {import_result.get('total_files_found', 0)}")
                logger.info(f"   imported: {import_result.get('total_files_imported', 0)}")
                logger.info(f"   nodes: {import_result.get('total_nodes', 0)}")
            elif import_result.get("status") == "info":
                logger.info(f"ℹ️ {import_result.get('message', '无预设文档需要导入')}")
            else:
                logger.warning(f"⚠️ 预设文档导入失败: {import_result.get('message', '未知错误')}")
    except Exception as e:
        logger.warning(f"⚠️ 预设文档导入跳过（向量库未启动）: {str(e)}")


@app.on_event("startup")
async def startup_event():
    global mcp_manager

    Base.metadata.create_all(bind=engine)

    # 数据库迁移：为 documents 表新增 is_enabled 列（已有列时跳过）
    try:
        from sqlalchemy import text
        with engine.connect() as conn:
            conn.execute(text("ALTER TABLE documents ADD COLUMN is_enabled BOOLEAN NOT NULL DEFAULT TRUE"))
            conn.commit()
            logger.info("✅ 数据库迁移：documents 表新增 is_enabled 列")
    except Exception as e:
        if "Duplicate column" in str(e) or "already exists" in str(e):
            pass  # 列已存在，正常
        else:
            logger.warning(f"⚠️ 数据库迁移检查失败: {e}")

    # 数据库迁移：为 documents 表新增 category_id 列，并将旧 category 字符串迁移到 categories 表
    try:
        from sqlalchemy import text
        from app.models.category import Category
        from app.models.document import Document

        with engine.connect() as conn:
            # 检查 category_id 列是否存在，不存在则新增
            try:
                conn.execute(text("ALTER TABLE documents ADD COLUMN category_id INT NULL"))
                conn.execute(text("CREATE INDEX ix_documents_category_id ON documents(category_id)"))
                conn.commit()
                logger.info("✅ 数据库迁移：documents 表新增 category_id 列")
            except Exception as e:
                if "Duplicate column" in str(e) or "already exists" in str(e) or "Duplicate key" in str(e):
                    pass  # 列已存在，正常
                else:
                    raise

        # 将旧的 category 字符串数据迁移到新的 categories 表（若旧列仍存在）
        with SessionLocal() as db:
            # 检查 documents 表是否还有旧的 category 字符串列
            try:
                rows = db.execute(text("SELECT DISTINCT category FROM documents WHERE category IS NOT NULL AND category != ''")).fetchall()
            except Exception:
                rows = []  # 旧列已删除

            if rows:
                from app.crud.category_crud import get_or_create_category
                for (cat_name,) in rows:
                    try:
                        category = get_or_create_category(db, name=cat_name, owner_id=None, is_global=True)
                        # 更新该分类下所有文档的 category_id
                        db.execute(
                            text("UPDATE documents SET category_id = :cid WHERE category = :cname"),
                            {"cid": category.id, "cname": cat_name}
                        )
                        db.commit()
                        logger.info(f"✅ 迁移分类「{cat_name}」 -> category_id={category.id}")
                    except Exception as e:
                        logger.warning(f"⚠️ 迁移分类「{cat_name}」失败: {e}")

                # 迁移完成后删除旧的 category 列（可选，保留也无害）
                # 为安全起见，这里不删除旧列，仅停止使用
                logger.info("✅ 旧 category 字符串数据迁移完成（旧列保留但不再使用）")
    except Exception as e:
        logger.warning(f"⚠️ category_id 迁移失败: {e}")

    with SessionLocal() as db:
        admin_exists = db.query(User).filter(User.username == "admin").first()
        if not admin_exists:
            admin_user = os.getenv('ADMIN_USERNAME', 'admin')
            admin_email = os.getenv('ADMIN_EMAIL', 'admin@admin.com')
            admin_password = os.getenv('ADMIN_PASSWORD', 'admin123')
            admin = User(
                username=admin_user,
                email=admin_email,
                hashed_password=get_password_hash(admin_password),
                role=UserRole.ADMIN,
                is_active=True
            )
            db.add(admin)
            db.commit()
            logger.info(f"✅ 默认管理员已创建 (用户名: {admin_user}) — 请尽快修改密码！")
        else:
            logger.info("ℹ️管理员已存在，跳过创建")

    # 初始化 MCP 客户端（由 MultiServerMCPClient 自动启动 MCP 服务子进程）
    if os.getenv('ENABLE_MCP_AUTO_START', 'true').lower() == 'true':
        try:
            from app.mcp.client import MCPManager
            logger.info("Starting MCP client initialization...")
            try:
                mcp_manager = MCPManager()
                await mcp_manager.initialize()
            except Exception as e:
                import traceback
                logger.error(f"MCP 初始化失败: {e}\n{traceback.format_exc()}")
                # 不要 raise，避免阻止服务启动
            tools = mcp_manager.get_tools()
            logger.info(f"MCP client initialized successfully, loaded {len(tools)} tools")
            for tool in tools:
                logger.info(f"   - {tool.name}: {tool.description}")
            # Inject MCPManager into qa_service
            qa_service.set_mcp_manager(mcp_manager)
        except Exception as e:
            logger.error(f"Failed to initialize MCP client: {e}")

    # 启动后台任务导入预设文档
    asyncio.create_task(import_default_documents_background())
    logger.info("✅ 服务启动完成")


@app.on_event("shutdown")
async def shutdown_event():
    # 清理 QAService 中的 MCP 客户端连接
    try:
        qa_service.shutdown()
    except Exception as e:
        logger.warning(f"QAService 关闭时出错: {e}")