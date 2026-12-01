import os
import json
import asyncio
from fastapi import APIRouter, Query, BackgroundTasks, Depends, UploadFile, File, HTTPException, Body
from fastapi.responses import StreamingResponse
from typing import Optional, List, AsyncGenerator, Any
from sqlalchemy.orm import Session

from app.models.response import ResponseModel
from app.services.qa_service import qa_service
from app.dependencies.auth import get_current_user, get_current_admin_user
from app.models.user import User
from app.core.database import get_db

router = APIRouter(prefix="/api/qa", tags=["QA"])


def _extract_response_text(result: Any) -> str:
    """从工作流最终状态中提取可返回的纯文本回答。"""
    if not isinstance(result, dict):
        return str(result) if result is not None else ""

    final_response = result.get("final_response")
    if isinstance(final_response, dict):
        final_response = final_response.get("content") or final_response.get("answer")
    if final_response:
        return str(final_response)

    qa_answer = result.get("qa_answer")
    if isinstance(qa_answer, dict):
        qa_answer = qa_answer.get("content") or qa_answer.get("answer")
    return str(qa_answer) if qa_answer else ""


@router.post("/ask", response_model=ResponseModel[Optional[dict]])
async def ask_question(
    query: str = Body(..., embed=True, description="用户查询问题"),
    session_uuid: Optional[str] = Body(None, embed=True, description="会话UUID"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        result = await qa_service.ask_question(
            query, session_uuid,
            user_id=current_user.id,
            is_admin=current_user.role == "admin",
            db=db
        )
        if result is None:
            return ResponseModel.error(code=500, message="问答处理返回空结果")
        return ResponseModel.success(data=result)
    except Exception as e:
        import traceback
        tb_str = traceback.format_exc()
        from app.utils.logger import logger
        logger.error(f"问答路由错误: {e}\n{tb_str}")
        return ResponseModel.error(code=500, message=str(e))


@router.get("/ask/stream")
async def ask_question_stream(
    query: str = Query(..., description="用户查询问题"),
    session_uuid: Optional[str] = Query(None, description="会话UUID"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """流式问答接口，使用 SSE (Server-Sent Events) 输出 token 级别的文本"""
    return StreamingResponse(
        _stream_ask(query, session_uuid, current_user, db),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


async def _stream_ask(query: str, session_uuid: Optional[str], current_user: User, db: Session) -> AsyncGenerator[str, None]:
    """SSE 流式输出核心逻辑 — 使用 LangGraph astream_events 实现 true token-level streaming"""
    import json
    import asyncio
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    from app.services.conversation_service import conversation_service
    from app.utils.logger import logger
    from app.services.qa_service import qa_service

    # ---- 阶段0: 开始 + 创建会话 ----
    final_response_text = ""
    has_error = False

    try:
        yield f"data: {json.dumps({'type': 'start', 'session_uuid': session_uuid or 'new'}, ensure_ascii=False)}\n\n"

        if db and current_user.id:
            if not session_uuid:
                session_obj = conversation_service.create_session(db, current_user.id)
                session_uuid = session_obj.session_uuid
                yield f"data: {json.dumps({'type': 'session_created', 'session_uuid': session_uuid}, ensure_ascii=False)}\n\n"

            conversation_service.add_message(db, session_uuid, current_user.id, 'user', query)

        # ---- 阶段0.5: 检查可用工具（诊断信息） ----
        try:
            tools_resp = qa_service.list_tools()
            available_tools = tools_resp.get("tools", [])
            tool_count = len(available_tools)
            
            if tool_count > 0:
                logger.debug(f"[Stream] 检测到 {tool_count} 个可用 MCP 工具")
            else:
                diagnostic_data = json.dumps({
                    'type': 'diagnostic',
                    'message': '当前未加载任何 MCP 工具，工具调用功能不可用。',
                    'tool_count': 0,
                    'suggestion': 'use_post_ask'
                }, ensure_ascii=False)
                yield f"data: {diagnostic_data}\n\n"
        except Exception as e:
            logger.warning(f"[Stream] 检查MCP工具可用性失败: {e}")

        # ---- 核心：使用 astream_events 实现真正的 token 级流式输出 ----
        logger.info(f"[Stream] 开始流式执行工作流，查询: {query}")

        try:
            app = qa_service._get_workflow_app()

            # 加载对话历史（从 Redis 缓存 / 数据库），实现记忆持久化
            # 注意：历史必须在当前查询之前，否则 qa_agent 会把上一条历史消息当成当前问题
            langchain_messages = []
            if session_uuid:
                try:
                    context_window = conversation_service.get_context_window(db, session_uuid, current_user.id)
                    # 将历史消息转换为 LangChain 消息对象（排除当前用户消息，因为已在上面添加）
                    for msg in context_window[:-1]:  # 最后一条是刚保存的当前用户消息，跳过
                        role = msg.get("role", "")
                        content = msg.get("content", "")
                        if role == "user":
                            langchain_messages.append(HumanMessage(content=content))
                        elif role == "assistant":
                            langchain_messages.append(AIMessage(content=content))
                        elif role == "system":
                            langchain_messages.append(SystemMessage(content=content))
                    logger.info(f"[Stream] 加载对话历史 {len(context_window) - 1} 条消息")
                except Exception as hist_err:
                    logger.warning(f"[Stream] 加载对话历史失败: {hist_err}")

            # 当前查询放在历史之后
            langchain_messages.append(HumanMessage(content=query))

            initial_state = {
                "messages": langchain_messages,
                "user_query": query,
                "task_type": "",
                "task_subtasks": [],
                "current_step": 0,
                "retrieval_result": None,
                "qa_answer": None,
                "validation_result": None,
                "tool_results": [],
                "execution_history": [],
                "final_response": None,
                "requires_human_review": False,
                "user_id": current_user.id,
                "is_admin": current_user.role == "admin",
                "correction_attempts": 0,
                "tool_name": None,
                "tool_args": {},
                "tool_synthesized_answer": None
            }
            config = {"configurable": {"thread_id": session_uuid or "default_thread"}}

            # 跟踪状态
            supervisor_done = False
            token_sent = False
            final_result = None

            # 发送 phase: thinking
            yield f"data: {json.dumps({'type': 'phase', 'phase': 'thinking'}, ensure_ascii=False)}\n\n"

            # 使用 astream_events 捕获 token 级别事件
            async for event in app.astream_events(initial_state, config, version="v2"):
                kind = event["event"]
                name = event.get("name", "")
                metadata = event.get("metadata", {})
                node_name = metadata.get("langgraph_node", "")

                # --- 节点开始：发送阶段信息 ---
                if kind == "on_chain_start":
                    if node_name == "supervisor":
                        pass  # 已发送 thinking
                    elif node_name == "retriever":
                        yield f"data: {json.dumps({'type': 'info', 'message': '正在检索文档...'}, ensure_ascii=False)}\n\n"
                    elif node_name == "tool_agent":
                        yield f"data: {json.dumps({'type': 'info', 'message': '正在调用工具...'}, ensure_ascii=False)}\n\n"
                    elif node_name == "corrector" and final_response_text:
                        # 纠错会重新生成整段回答：清空已输出的初版回答并通知前端重置，
                        # 避免出现“前半段说不知道、后半段又回答”的拼接内容
                        final_response_text = ""
                        yield f"data: {json.dumps({'type': 'reset', 'reason': 'correction'}, ensure_ascii=False)}\n\n"

                # --- 节点结束：收集结果 ---
                elif kind == "on_chain_end":
                    # 同一节点会触发多次 on_chain_end（外层 Runnable 与节点本身），只处理一次
                    if node_name == "supervisor" and not supervisor_done:
                        output = event["data"].get("output", {})
                        # output 可能是 dict、AIMessage 或其他类型，统一转为 dict
                        if not isinstance(output, dict):
                            output = output.dict() if hasattr(output, 'dict') else {}
                        task_type = output.get("task_type", "simple")
                        tool_name = output.get("tool_name")
                        logger.info(f"[Stream] Supervisor 分类: task_type={task_type}, tool_name={tool_name}")
                        if tool_name:
                            yield f"data: {json.dumps({'type': 'info', 'message': f'调用工具: {tool_name}'}, ensure_ascii=False)}\n\n"
                        supervisor_done = True

                    # 捕获最终状态
                    if node_name == "synthesizer":
                        final_result = event["data"].get("output", {})
                        if not isinstance(final_result, dict):
                            final_result = final_result.dict() if hasattr(final_result, 'dict') else {}

                # --- LLM token 流：只发送最终合成节点的 token ---
                elif kind == "on_chat_model_stream":
                    # 过滤：只发送生成最终回答的节点 token
                    # 排除 supervisor（分类决策）、validator（验证）等内部 LLM 调用
                    if node_name in ("qa_agent", "tool_synthesizer", "corrector"):
                        chunk = event["data"].get("chunk")
                        if chunk and hasattr(chunk, 'content') and chunk.content:
                            token_content = chunk.content
                            final_response_text += token_content
                            token_sent = True
                            yield f"data: {json.dumps({'type': 'token', 'content': token_content}, ensure_ascii=False)}\n\n"

            # 工作流只执行一次。若模型未产生 token 事件，或最终状态与已输出内容不同，
            # 直接复用已经得到的最终状态，禁止再次调用 ainvoke 重跑工作流。
            final_response = _extract_response_text(final_result)
            if final_response and final_response != final_response_text:
                if final_response_text:
                    final_response_text = ""
                    yield f"data: {json.dumps({'type': 'reset', 'reason': 'final_state'}, ensure_ascii=False)}\n\n"

                # 无 token 事件时按小块发送，避免一次巨大的单事件阻塞前端。
                chunk_size = 32
                for start in range(0, len(final_response), chunk_size):
                    piece = final_response[start:start + chunk_size]
                    final_response_text += piece
                    yield f"data: {json.dumps({'type': 'token', 'content': piece}, ensure_ascii=False)}\n\n"
                token_sent = True

            if not final_response_text:
                raise RuntimeError("工作流已完成，但未生成任何回答内容")

            # 验证、纠错和最终合成都已完成，此时才允许同一会话继续提问。
            yield f"data: {json.dumps({'type': 'answer_complete'}, ensure_ascii=False)}\n\n"

            logger.info(f"[Stream] 流式输出完成，总长度: {len(final_response_text)} 字符")

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            logger.error(f"[Stream] 流式工作流执行失败: {e}\n{tb}")
            yield f"data: {json.dumps({'type': 'error', 'message': f'工作流执行失败: {str(e)}'}, ensure_ascii=False)}\n\n"
            has_error = True
            final_response_text = f"抱歉，处理请求时遇到问题：{str(e)}"

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"[Stream] SSE 流式问答错误: {e}\n{tb}")
        has_error = True
        yield f"data: {json.dumps({'type': 'error', 'message': f'服务异常: {str(e)}'}, ensure_ascii=False)}\n\n"
        final_response_text = f"抱歉，处理请求时遇到问题：{str(e)}"

    # ---- 阶段2: 保存回答到数据库 ----
    if db and current_user.id and session_uuid and final_response_text and not has_error:
        try:
            conversation_service.add_message(db, session_uuid, current_user.id, 'assistant', final_response_text)
            logger.info(f"[Stream] 回答已保存到数据库")
        except Exception as save_err:
            logger.warning(f"[Stream] 保存回答失败: {save_err}")

    # ---- 结束事件 ----
    done_data = json.dumps({
        'type': 'done',
        'session_uuid': session_uuid,
        'has_error': has_error,
        'response_length': len(final_response_text)
    }, ensure_ascii=False)
    yield f"data: {done_data}\n\n"
    yield "data: [DONE]\n\n"


@router.post("/upload", response_model=ResponseModel[dict])
async def upload_document(
    files: List[UploadFile] = File(..., description="上传的文档文件"),
    is_global: bool = Query(False, description="是否设为全局文档"),
    category_id: Optional[int] = Query(None, description="分类ID（外键关联categories表）"),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    from app.utils.file_utils import (
        save_uploaded_file, calculate_content_hash,
        validate_file_type, format_file_size
    )
    from app.crud.document_crud import (
        create_document, check_duplicate_upload,
        update_document_status, get_document_by_path
    )
    from app.crud.category_crud import get_category_by_id
    from app.models.document import DocumentStatus

    upload_dir = os.getenv('UPLOAD_DIR', './app/uploads')

    # 校验分类ID是否存在
    if category_id is not None:
        category = get_category_by_id(db, category_id)
        if not category:
            return ResponseModel.error(code=400, message=f"分类ID {category_id} 不存在")

    results = []
    skipped_count = 0
    uploaded_count = 0
    failed_count = 0

    for file in files:
        if not file.filename:
            results.append({"file_name": "unknown", "status": "error", "message": "文件名不能为空"})
            failed_count += 1
            continue

        file_ext = os.path.splitext(file.filename)[1].lower()
        if not validate_file_type(file.filename):
            results.append({"file_name": file.filename, "status": "error", "message": f"不支持的文件类型: {file_ext}"})
            failed_count += 1
            continue

        try:
            content = await file.read()

            # 计算文件哈希，用于去重检测
            file_hash = calculate_content_hash(content)
            file_size = len(content)

            # 检查是否重复上传
            duplicate_doc = check_duplicate_upload(
                db=db,
                file_hash=file_hash,
                user_id=current_user.id,
                is_admin=current_user.role == "admin"
            )

            if duplicate_doc:
                results.append({
                    "file_name": file.filename,
                    "status": "skipped",
                    "message": f"文件已存在，无需重复上传",
                    "duplicate_id": duplicate_doc.id,
                    "duplicate_file": duplicate_doc.file_name
                })
                skipped_count += 1
                continue

            # 保存文件
            file_path, safe_name = save_uploaded_file(content, file.filename, upload_dir)

            # 创建文档记录
            document = create_document(
                db=db,
                file_name=file.filename,
                file_path=file_path,
                file_hash=file_hash,
                file_size=file_size,
                file_ext=file_ext,
                owner_id=current_user.id,
                is_global=is_global,
                source_type="upload",
                category_id=category_id
            )

            # 索引文档
            try:
                update_document_status(db, document.id, DocumentStatus.INDEXING)

                # 索引为同步 CPU/IO 密集操作，放入线程池避免阻塞事件循环
                index_result = await asyncio.to_thread(
                    qa_service.add_documents,
                    file_paths=[file_path],
                    owner_id=current_user.id,
                    is_global=is_global,
                    db=db
                )

                if index_result.get("status") == "success":
                    update_document_status(
                        db=db,
                        document_id=document.id,
                        status=DocumentStatus.INDEXED,
                        index_count=index_result.get("total_nodes", 0)
                    )
                    results.append({
                        "file_name": file.filename,
                        "status": "success",
                        "document_id": document.id,
                        "file_size": format_file_size(file_size),
                        "index_count": index_result.get("total_nodes", 0)
                    })
                    uploaded_count += 1
                else:
                    update_document_status(
                        db=db,
                        document_id=document.id,
                        status=DocumentStatus.FAILED,
                        error_message=index_result.get("message", "索引失败")
                    )
                    results.append({
                        "file_name": file.filename,
                        "status": "failed",
                        "document_id": document.id,
                        "message": index_result.get("message", "索引失败")
                    })
                    failed_count += 1
            except Exception as index_error:
                update_document_status(
                    db=db,
                    document_id=document.id,
                    status=DocumentStatus.FAILED,
                    error_message=str(index_error)
                )
                results.append({
                    "file_name": file.filename,
                    "status": "failed",
                    "document_id": document.id,
                    "message": str(index_error)
                })
                failed_count += 1

        except Exception as e:
            results.append({"file_name": file.filename, "status": "error", "message": str(e)})
            failed_count += 1

    return ResponseModel.success(data={
        "results": results,
        "summary": {
            "total": len(files),
            "uploaded": uploaded_count,
            "skipped": skipped_count,
            "failed": failed_count
        }
    })


@router.post("/index/build", response_model=ResponseModel[dict])
def build_index(
    document_path: Optional[str] = Query(None, description="文档路径"),
    is_global: bool = Query(False, description="是否设为全局索引"),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db),
):
    try:
        result = qa_service.build_index(
            document_path=document_path,
            owner_id=current_user.id,
            is_global=is_global,
            db=db,
        )
        if result.get("status") == "error":
            return ResponseModel.error(code=400, message=result.get("message", "索引构建失败"))
        return ResponseModel.success(data=result)
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.get("/index/stats", response_model=ResponseModel[dict])
def get_index_stats(_current_user: User = Depends(get_current_user)):
    try:
        stats = qa_service.get_index_stats()
        return ResponseModel.success(data=stats)
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.post("/index/delete", response_model=ResponseModel[dict])
def delete_index(
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="只有管理员可以删除索引")

    try:
        qa_service.delete_index()
        return ResponseModel.success(data={"deleted": True}, message="索引删除成功")
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.post("/index/rebuild", response_model=ResponseModel[dict])
def rebuild_index(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    重建索引：清空 Milvus 集合 → 重新索引 data/ 目录下所有文件。

    用于清理 Milvus 中的陈旧/孤立条目，确保向量库与磁盘文件一致。
    仅管理员可调用。
    """
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="只有管理员可以重建索引")

    try:
        result = qa_service.rebuild_index(db=db)
        return ResponseModel.success(data=result, message=f"索引重建成功: {result.get('indexed_files', 0)} 文件, {result.get('total_nodes', 0)} 节点")
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.post("/index/import-defaults", response_model=ResponseModel[dict])
def import_default_documents(
    force: bool = Query(False, description="是否强制重新导入（忽略已存在的预设文档）"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    导入 data/ 目录下的预设文档作为全局知识库（管理员专属）
    
    预设文档导入后对所有用户可见（is_global=True），用于提供通用知识。
    """
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="只有管理员可以导入预设文档")
    
    try:
        result = qa_service.import_default_documents(force=force, db=db)
        if result.get("status") == "success":
            return ResponseModel.success(data=result)
        elif result.get("status") == "info":
            return ResponseModel.success(data=result)
        else:
            return ResponseModel.error(code=500, message=result.get("message", "导入失败"))
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.get("/documents/categories", response_model=ResponseModel[dict])
async def list_document_categories(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """获取用户可见的所有分类列表"""
    from app.crud.category_crud import list_categories
    is_admin = current_user.role == "admin"
    categories = list_categories(
        db,
        user_id=current_user.id,
        is_admin=is_admin,
        include_document_count=True
    )
    return ResponseModel.success(data={
        "categories": [c.to_dict(include_document_count=True) for c in categories]
    })


@router.post("/documents/categories", response_model=ResponseModel[dict])
async def create_category(
    name: str = Body(..., embed=True, description="分类名称"),
    description: Optional[str] = Body(None, embed=True, description="分类描述"),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """创建分类（管理员专属）"""
    from app.crud.category_crud import create_category as crud_create_category
    try:
        category = crud_create_category(
            db=db,
            name=name,
            description=description,
            owner_id=current_user.id,
            is_global=True
        )
        return ResponseModel.success(
            data=category.to_dict(),
            message=f"分类「{name}」创建成功"
        )
    except ValueError as e:
        return ResponseModel.error(code=400, message=str(e))


@router.put("/documents/categories/{category_id}", response_model=ResponseModel[dict])
async def update_category(
    category_id: int,
    name: Optional[str] = Body(None, embed=True, description="新分类名称"),
    description: Optional[str] = Body(None, embed=True, description="新分类描述"),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """更新分类（管理员专属）"""
    from app.crud.category_crud import update_category as crud_update_category
    try:
        category = crud_update_category(db, category_id, name=name, description=description)
        if not category:
            return ResponseModel.error(code=404, message="分类不存在")
        return ResponseModel.success(
            data=category.to_dict(),
            message="分类更新成功"
        )
    except ValueError as e:
        return ResponseModel.error(code=400, message=str(e))


@router.delete("/documents/categories/{category_id}", response_model=ResponseModel[dict])
async def delete_category(
    category_id: int,
    reassign_to: Optional[int] = Query(None, description="删除分类后文档迁移到此分类ID（不传则设为未分类）"),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """删除分类（管理员专属）。文档将迁移到 reassign_to 指定的分类，或设为未分类"""
    from app.crud.category_crud import delete_category as crud_delete_category, get_category_by_id

    if reassign_to is not None:
        target = get_category_by_id(db, reassign_to)
        if not target:
            return ResponseModel.error(code=400, message=f"迁移目标分类ID {reassign_to} 不存在")

    success = crud_delete_category(db, category_id, reassign_to=reassign_to)
    if not success:
        return ResponseModel.error(code=404, message="分类不存在")

    return ResponseModel.success(data={"id": category_id, "deleted": True}, message="分类删除成功")


@router.get("/documents", response_model=ResponseModel[dict])
async def list_documents(
    status: Optional[str] = Query(None, description="状态过滤（uploaded/indexing/indexed/failed）"),
    source_type: Optional[str] = Query(None, description="来源类型过滤（upload/default）"),
    category_id: Optional[int] = Query(None, description="分类ID过滤（传0表示未分类）"),
    is_enabled: Optional[bool] = Query(None, description="启用状态过滤"),
    search: Optional[str] = Query(None, description="文件名模糊搜索"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    获取用户可见的文档列表

    权限规则：
    - 普通用户：全局文档 + 自己上传的文档
    - 管理员：所有文档
    """
    from app.crud.document_crud import get_user_documents, get_documents_stats
    from app.utils.file_utils import format_file_size

    documents = get_user_documents(
        db=db,
        user_id=current_user.id,
        is_admin=current_user.role == "admin",
        status=status,
        source_type=source_type,
        category_id=category_id,
        is_enabled=is_enabled,
        search=search
    )

    stats = get_documents_stats(
        db=db,
        user_id=current_user.id,
        is_admin=current_user.role == "admin"
    )

    return ResponseModel.success(data={
        "documents": [
            {**doc.to_dict(), "file_size_formatted": format_file_size(doc.file_size)}
            for doc in documents
        ],
        "stats": stats
    })


@router.put("/documents/{document_id}/category", response_model=ResponseModel[dict])
async def update_document_category(
    document_id: int,
    category_id: Optional[int] = Body(None, embed=True, description="新分类ID（null表示未分类）"),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """更新文档的分类（管理员专属）"""
    from app.crud.document_crud import update_document_category as crud_update_doc_category, get_document_by_id
    from app.crud.category_crud import get_category_by_id

    document = get_document_by_id(db, document_id)
    if not document:
        return ResponseModel.error(code=404, message="文档不存在")

    if category_id is not None:
        category = get_category_by_id(db, category_id)
        if not category:
            return ResponseModel.error(code=400, message=f"分类ID {category_id} 不存在")

    updated = crud_update_doc_category(db, document_id, category_id)
    return ResponseModel.success(
        data=updated.to_dict(),
        message="文档分类更新成功"
    )


@router.post("/documents/{document_id}/toggle-enabled", response_model=ResponseModel[dict])
async def toggle_document_enabled(
    document_id: int,
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """切换文档启用/禁用状态（管理员专属）"""
    from app.crud.document_crud import get_document_by_id, set_document_enabled
    
    document = get_document_by_id(db, document_id)
    if not document:
        return ResponseModel.error(code=404, message="文档不存在")
    
    new_status = not document.is_enabled
    set_document_enabled(db, document_id, new_status)
    
    action = "启用" if new_status else "禁用"
    return ResponseModel.success(
        data={"id": document_id, "is_enabled": new_status},
        message=f"已{action}文档「{document.file_name}」"
    )


@router.get("/documents/{document_id}", response_model=ResponseModel[dict])
async def get_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    获取单个文档详情
    """
    from app.crud.document_crud import get_document_by_id
    from app.utils.file_utils import format_file_size
    
    document = get_document_by_id(db, document_id)
    if not document:
        return ResponseModel.error(code=404, message="文档不存在")
    
    # 权限检查
    if not document.is_global and document.owner_id != current_user.id and current_user.role != "admin":
        return ResponseModel.error(code=403, message="无权访问此文档")
    
    return ResponseModel.success(data={
        **document.to_dict(),
        "file_size_formatted": format_file_size(document.file_size)
    })


@router.delete("/documents/{document_id}", response_model=ResponseModel[dict])
async def delete_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    删除单个文档（同时从向量库和数据库中删除）
    """
    from app.crud.document_crud import get_document_by_id, delete_document as crud_delete_document
    from app.utils.file_utils import delete_file
    from app.utils.logger import logger
    
    document = get_document_by_id(db, document_id)
    if not document:
        return ResponseModel.error(code=404, message="文档不存在")
    
    # 权限检查：只能删除自己的文档或管理员可以删除所有文档
    if document.owner_id != current_user.id and current_user.role != "admin":
        return ResponseModel.error(code=403, message="无权删除此文档")
    
    try:
        index_result = await asyncio.to_thread(
            qa_service.delete_document_by_path,
            document.file_path,
        )
        if index_result.get("status") != "success":
            return ResponseModel.error(
                code=500,
                message=f"索引删除失败，数据库和文件未变更: {index_result.get('message')}",
            )
    except Exception as e:
        logger.error(f"从向量库删除文档失败 (file_path={document.file_path}): {e}")
        return ResponseModel.error(
            code=500,
            message=f"索引删除失败，数据库和文件未变更: {e}",
        )

    file_path = document.file_path
    if os.path.exists(file_path) and not delete_file(file_path):
        return ResponseModel.error(
            code=500,
            message="索引已删除，但本地文件删除失败；数据库记录已保留，可稍后重试",
        )

    crud_delete_document(db, document_id)

    return ResponseModel.success(
        data={"id": document_id, "deleted": True},
        message=f"文档 {document.file_name} 删除成功"
    )


@router.post("/documents/delete", response_model=ResponseModel[dict])
def delete_user_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        result = qa_service.delete_user_documents(current_user.id, db)
        if result.get("status") != "success":
            return ResponseModel.error(code=500, message=result.get("message", "删除失败"))
        return ResponseModel.success(data=result)
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.get("/tools/list", response_model=ResponseModel[dict])
def list_tools(_current_user: User = Depends(get_current_user)):
    try:
        tools = qa_service.list_tools()
        return ResponseModel.success(data=tools)
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))
