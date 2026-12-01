import asyncio
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.utils.logger import logger

from app.core.database import engine, Base, SessionLocal
from app.core.migrations import run_migrations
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

def _check_tcp(host: str, port: int, timeout: float = 2.0) -> bool:
    """轻量 TCP 连通性检查，避免为探活加载 pymilvus 等重型依赖。"""
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _check_external_services():
    """启动时检查外部依赖。

    默认只告警不阻断启动；设置 STRICT_STARTUP_CHECK=true 后，
    Milvus 不可用会直接抛异常让应用启动失败（fail-fast）。
    """
    strict = os.getenv('STRICT_STARTUP_CHECK', 'false').lower() == 'true'

    milvus_host = os.getenv('MILVUS_HOST', '127.0.0.1')
    milvus_port = int(os.getenv('MILVUS_PORT', '19530'))
    if _check_tcp(milvus_host, milvus_port):
        logger.info(f"✅ Milvus 可用（{milvus_host}:{milvus_port}）")
    else:
        message = (
            f"Milvus 未启动（{milvus_host}:{milvus_port}）：知识库检索与文档导入将不可用。"
            "请先启动 Docker 中的 milvus-standalone 容器，再重启后端。"
        )
        if strict:
            raise RuntimeError(f"启动检查失败：{message}")
        logger.warning(f"⚠️ {message}")

    redis_host = os.getenv('REDIS_HOST', '127.0.0.1')
    redis_port = int(os.getenv('REDIS_PORT', '6379'))
    if _check_tcp(redis_host, redis_port, timeout=1.0):
        logger.info(f"✅ Redis 可用（{redis_host}:{redis_port}）")
    else:
        # Redis 有降级逻辑，strict 模式下也不阻断启动
        logger.warning(f"⚠️ Redis 未启动（{redis_host}:{redis_port}）：会话缓存将自动降级。")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await startup_event()
    try:
        yield
    finally:
        await shutdown_event()


app = FastAPI(
    title=os.getenv('APP_TITLE', 'Enterprise Intelligent Q&A Assistant'),
    description=os.getenv('APP_DESCRIPTION', 'API for enterprise document question answering system'),
    version=os.getenv('APP_VERSION', '0.1.0'),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# 允许配置具体来源；仅在非通配来源时启用 credentials（浏览器规范不允许 "*" + credentials）
cors_origins = json.loads(os.getenv('CORS_ORIGINS', '["http://localhost:5173"]'))
allow_all_origins = "*" in cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=not allow_all_origins,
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

    def _import_documents():
        with SessionLocal() as db:
            return qa_service.import_default_documents(db=db)

    try:
        import_result = await asyncio.to_thread(_import_documents)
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


async def prewarm_index_on_startup():
    """在应用开始接收请求前完成 Embedding、Milvus 和 BM25 初始化。"""
    try:
        result = await asyncio.to_thread(qa_service.prewarm_index)
        if result.get("docstore_nodes", 0) == 0:
            logger.warning("⚠️ BM25 docstore 为空，请检查知识库文档是否已成功索引")
    except Exception as e:
        message = f"知识库索引启动预热失败: {e}"
        if os.getenv("STRICT_STARTUP_CHECK", "false").lower() == "true":
            raise RuntimeError(message) from e
        logger.warning(f"⚠️ {message}；服务将继续启动，首次检索时重试")


async def _init_mcp_in_background():
    """后台初始化 MCP 客户端，避免 npx/子进程启动阻塞服务启动。"""
    global mcp_manager
    try:
        from app.mcp.client import MCPManager

        manager = MCPManager()
        await manager.initialize()
        mcp_manager = manager
        # 注入后 qa_service 会重建工作流，使工具在下一次请求生效
        qa_service.set_mcp_manager(manager)
    except Exception as e:
        logger.error(f"MCP 初始化失败（不影响主服务）: {e}")


def _log_model_config():
    """启动时输出所用模型及其职责，便于确认当前配置。"""
    logger.info("模型配置：")
    logger.info(
        f"  - 普通回答模型：{os.getenv('LLM_MODEL_NAME', 'qwen-plus')}"
        f"（temperature={os.getenv('LLM_TEMPERATURE', '0.1')}, max_tokens={os.getenv('LLM_MAX_TOKENS', '1024')}）"
    )
    logger.info(
        f"  - 复杂问题模型：{os.getenv('COMPLEX_LLM_MODEL_NAME', 'qwen3.8-max')}"
        f"（max_tokens={os.getenv('COMPLEX_LLM_MAX_TOKENS', '2048')}）"
    )
    logger.info(
        f"  - 快模型（意图分类 / 答案校验 / 纠错 / 工具结果合成）：{os.getenv('FAST_LLM_MODEL_NAME', 'qwen-flash')}"
    )
    logger.info(f"  - Embedding（文档与查询向量化）：{os.getenv('EMBEDDING_MODEL_NAME', 'text-embedding-v4')}")
    reranker_enabled = os.getenv('ENABLE_RERANKER', 'false').lower() == 'true'
    logger.info(
        f"  - Reranker（检索结果重排，{'已启用' if reranker_enabled else '已关闭'}）："
        f"{os.getenv('RERANKER_MODEL_NAME', 'BAAI/bge-reranker-base')}"
    )


async def _run_startup_background_tasks(enable_mcp: bool):
    """并发执行后台初始化（MCP 与预设文档），全部结束后再输出启动完成提示。"""
    tasks = [asyncio.create_task(import_default_documents_background())]
    if enable_mcp:
        tasks.append(asyncio.create_task(_init_mcp_in_background()))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, Exception):
            logger.warning(f"后台初始化任务异常: {result}")

    _log_model_config()
    logger.info("系统启动完成！")


async def startup_event():
    Base.metadata.create_all(bind=engine)

    # 外部依赖探活：Milvus / Redis 未启动时在启动日志里明确告警，而不是等第一次提问才报错
    _check_external_services()

    # 版本化迁移适用于 MySQL（以及测试用 SQLite）。
    run_migrations(engine)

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
            logger.debug("管理员已存在，跳过创建")

    # MCP 客户端改为后台初始化：npx 拉取/启动子进程较慢，不应阻塞服务启动
    enable_mcp = os.getenv('ENABLE_MCP_AUTO_START', 'true').lower() == 'true'
    if enable_mcp and not qa_service.begin_mcp_initialization():
        enable_mcp = False

    # 预热放在 lifespan startup 内：预热完成后应用才开始接收请求，避免首个检索
    # 请求同时触发第二次 IndexManager 初始化。
    if os.getenv("PREWARM_INDEX_ON_STARTUP", "true").lower() == "true":
        await prewarm_index_on_startup()

    # 后台任务（MCP + 预设文档）全部完成后才提示“系统启动完成”
    asyncio.create_task(_run_startup_background_tasks(enable_mcp))


async def shutdown_event():
    # 清理 QAService 中的 MCP 客户端连接
    try:
        qa_service.shutdown()
    except Exception as e:
        logger.warning(f"QAService 关闭时出错: {e}")
