from fastapi import APIRouter, Query, Depends, HTTPException
from typing import Optional, List

from sqlalchemy.orm import Session

from app.models.response import ResponseModel
from app.models.conversation import SessionResponse, MessageResponse, MessageRole
from app.services.conversation_service import conversation_service
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.core.database import get_db

router = APIRouter(prefix="/api/conversations", tags=["Conversations"])


@router.get("", response_model=ResponseModel[List[SessionResponse]])
async def get_conversation_list(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        sessions = conversation_service.get_session_list(db, current_user.id, limit, offset)
        return ResponseModel.success(data=[SessionResponse.model_validate(s) for s in sessions])
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.post("", response_model=ResponseModel[SessionResponse])
async def create_conversation(
    title: Optional[str] = Query(None, description="会话标题"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        session = conversation_service.create_session(db, current_user.id, title)
        return ResponseModel.success(data=SessionResponse.model_validate(session))
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.get("/{session_uuid}", response_model=ResponseModel[dict])
async def get_conversation_detail(
    session_uuid: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        session = conversation_service.get_session(db, session_uuid, current_user.id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        messages = conversation_service.get_messages(db, session_uuid, current_user.id, limit, offset)

        return ResponseModel.success(data={
            "session": SessionResponse.model_validate(session),
            "messages": [MessageResponse.model_validate(m) for m in messages]
        })
    except HTTPException as e:
        raise e
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.delete("/{session_uuid}", response_model=ResponseModel[dict])
async def delete_conversation(
    session_uuid: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        success = conversation_service.delete_session(db, session_uuid, current_user.id)
        if not success:
            raise HTTPException(status_code=404, detail="会话不存在")

        return ResponseModel.success(data={"deleted": True}, message="会话删除成功")
    except HTTPException as e:
        raise e
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))


@router.get("/{session_uuid}/messages", response_model=ResponseModel[List[MessageResponse]])
async def get_conversation_messages(
    session_uuid: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        session = conversation_service.get_session(db, session_uuid, current_user.id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        messages = conversation_service.get_messages(db, session_uuid, current_user.id, limit, offset)
        return ResponseModel.success(data=[MessageResponse.model_validate(m) for m in messages])
    except HTTPException as e:
        raise e
    except Exception as e:
        return ResponseModel.error(code=500, message=str(e))
