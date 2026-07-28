import os
from typing import Optional, Dict, Any, List

from sqlalchemy.orm import Session

from app.models.conversation import MessageRole
from app.retrieval.index_manager import IndexManager
from app.mcp.client import MCPManager
from app.services.conversation_service import conversation_service
from app.utils.logger import logger


class QAService:
    def __init__(self):
        self._index_manager = None
        self._llm = None
        self._mcp_client = None
        self._workflow_app = None
        self._mcp_init_attempted = False  # 防止重复初始化

    def set_mcp_manager(self, mcp_manager):
        """注入外部初始化的 MCPManager（由 main.py 启动时调用）"""
        self._mcp_client = mcp_manager
        self._mcp_init_attempted = True  # 标记已尝试初始化
        self._workflow_app = None  # 重置工作流，下次会重新创建

    def _init_index_manager(self):
        if self._index_manager is None:
            self._index_manager = IndexManager()
        return self._index_manager

    def _init_llm(self):
        if self._llm is None:
            from langchain_openai import ChatOpenAI
            self._llm = ChatOpenAI(
                model=os.getenv('LLM_MODEL_NAME', 'qwen-max'),
                api_key=os.getenv('LLM_API_KEY', ''),
                base_url=os.getenv('LLM_API_BASE_URL', '') or None,
                temperature=float(os.getenv('LLM_TEMPERATURE', '0.1')),
                max_tokens=int(os.getenv('LLM_MAX_TOKENS', '4096')),
                timeout=int(os.getenv('LLM_TIMEOUT', '120')),
                streaming=True
            )
        return self._llm

    def _init_mcp_client(self):
        """初始化 MCP 客户端（懒加载，如果 main.py 已注入则跳过）"""
        # 如果已经尝试过初始化或已注入，直接返回
        if self._mcp_init_attempted or self._mcp_client is not None:
            return self._mcp_client
        
        self._mcp_init_attempted = True  # 标记已尝试
        try:
            from app.mcp.client import MCPManager
            import asyncio
            
            self._mcp_client = MCPManager()
            
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._mcp_client.initialize())
            
            logger.info("MCP 客户端初始化成功（懒加载）")
        except ImportError:
            logger.warning("未找到 MCP 客户端模块，跳过初始化")
            self._mcp_client = None
        except Exception as e:
            logger.error(f"MCP 客户端初始化失败：{e}")
            self._mcp_client = None
        return self._mcp_client

    def _get_workflow_app(self):
        if self._workflow_app is None:
            from app.agent.workflow import create_workflow
            self._workflow_app = create_workflow(
                self._init_llm(),
                self._init_index_manager(),
                self._init_mcp_client()
            )
        return self._workflow_app

    def ask_question(self, query: str, session_uuid: Optional[str] = None,
                     user_id: Optional[int] = None, is_admin: bool = False,
                     db: Optional[Session] = None) -> Dict[str, Any]:
        try:
            logger.info(f"处理问题：{query[:50]}... (用户 ID: {user_id})")
            
            if db and user_id:
                if not session_uuid:
                    session = conversation_service.create_session(db, user_id)
                    session_uuid = session.session_uuid
                    logger.debug(f"创建新会话：{session_uuid}")

                conversation_service.add_message(db, session_uuid, user_id, MessageRole.USER, query)

                context_messages = conversation_service.get_context_window(db, session_uuid, user_id)
                logger.debug(f"上下文消息数：{len(context_messages)}")
            else:
                context_messages = []

            app = self._get_workflow_app()
            from app.agent.workflow import execute_workflow
            result = execute_workflow(app, query, session_uuid, user_id=user_id, is_admin=is_admin,
                                     context_messages=context_messages)
            logger.debug(f"工作流执行结果类型：{type(result)}")

            # 检查结果是否为 None
            if result is None:
                return {
                    "final_response": None,
                    "user_query": query,
                    "task_type": "simple",
                    "retrieval_result": None,
                    "qa_answer": None,
                    "validation_result": None,
                    "requires_human_review": False,
                    "execution_history": [],
                    "session_uuid": session_uuid
                }

            if db and user_id and session_uuid and result.get("final_response"):
                conversation_service.add_message(db, session_uuid, user_id, MessageRole.ASSISTANT,
                                                 result["final_response"])

            result["session_uuid"] = session_uuid
            return result
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            logger.error(f"问答处理失败：{str(e)}\n{tb_str}")
            logger.debug(f"完整参数：query={query}, session_uuid={session_uuid}, user_id={user_id}, is_admin={is_admin}")
            return {
                "final_response": f"抱歉，处理请求时遇到问题：{str(e)}",
                "error_traceback": tb_str
            }

    def build_index(self, document_path: Optional[str] = None,
                    owner_id: Optional[int] = None, is_global: bool = False) -> Dict[str, Any]:
        try:
            index_manager = self._init_index_manager()
            result = index_manager.build_index(
                document_path=document_path,
                owner_id=owner_id,
                is_global=is_global
            )
            return result
        except Exception as e:
            raise Exception(f"索引构建失败: {str(e)}")

    def add_documents(self, file_paths: List[str], owner_id: int, is_global: bool = False, 
                      db=None) -> Dict[str, Any]:
        try:
            index_manager = self._init_index_manager()
            result = index_manager.add_documents(
                file_paths=file_paths,
                owner_id=owner_id,
                is_global=is_global,
                db=db
            )
            return result
        except Exception as e:
            raise Exception(f"添加文档失败: {str(e)}")

    def get_index_stats(self) -> Dict[str, Any]:
        try:
            index_manager = self._init_index_manager()
            stats = index_manager.get_collection_stats()
            return stats
        except Exception as e:
            raise Exception(f"获取索引统计失败: {str(e)}")

    def delete_index(self) -> None:
        try:
            index_manager = self._init_index_manager()
            index_manager.delete_collection()
        except Exception as e:
            raise Exception(f"索引删除失败: {str(e)}")

    def rebuild_index(self, db=None) -> Dict[str, Any]:
        """重建索引：清空 Milvus → 重新索引所有文件"""
        try:
            index_manager = self._init_index_manager()
            return index_manager.rebuild_index(db=db)
        except Exception as e:
            raise Exception(f"索引重建失败: {str(e)}")

    def delete_user_documents(self, user_id: int) -> Dict[str, Any]:
        try:
            index_manager = self._init_index_manager()
            result = index_manager.delete_user_documents(user_id)
            return result
        except Exception as e:
            raise Exception(f"删除用户文档失败: {str(e)}")

    def delete_document_by_path(self, file_path: str) -> Dict[str, Any]:
        """
        根据文件路径删除单个文档
        
        Args:
            file_path: 文件路径
        
        Returns:
            删除结果
        """
        try:
            index_manager = self._init_index_manager()
            result = index_manager.delete_document_by_path(file_path)
            return result
        except Exception as e:
            raise Exception(f"删除文档失败: {str(e)}")

    def import_default_documents(self, data_path: Optional[str] = None, force: bool = False, 
                                  db=None) -> Dict[str, Any]:
        """
        导入 data/ 目录下的预设文档作为全局知识库
        
        Args:
            data_path: 数据目录路径，默认为 settings.DOCUMENT_INDEX_PATH
            force: 是否强制重新导入（忽略已存在的预设文档）
            db: 数据库会话（可选，用于记录文档信息）
        
        Returns:
            导入结果统计信息
        """
        try:
            index_manager = self._init_index_manager()
            result = index_manager.import_default_documents(data_path=data_path, force=force, db=db)
            return result
        except Exception as e:
            raise Exception(f"导入预设文档失败: {str(e)}")

    def list_tools(self) -> Dict[str, Any]:
        """列出所有可用的 MCP 工具"""
        try:
            client = self._init_mcp_client()
            if client is None or not hasattr(client, 'get_tools'):
                return {"tools": []}
            
            # 获取工具列表
            tools = client.get_tools()
            return {
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": getattr(tool, 'parameters', None)
                    }
                    for tool in tools
                ]
            }
        except Exception as e:
            logger.error(f"获取工具列表失败: {e}")
            return {"tools": [], "error": str(e)}

    def shutdown(self):
        """关闭服务，清理资源"""
        # MCP 客户端不需要特殊关闭处理
        pass


qa_service = QAService()
