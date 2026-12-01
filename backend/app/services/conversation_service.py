import json
import os
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any

from sqlalchemy.orm import Session as DbSession
from redis import Redis

from app.models.conversation import Session, Message, MessageRole, SessionResponse, MessageResponse
from app.core.redis import redis_client


class ConversationService:
    def __init__(self):
        self.SESSION_CACHE_TTL = 2592000
        self.MAX_WINDOW_SIZE = 10
        self.SUMMARY_THRESHOLD = 5

    def _generate_session_uuid(self) -> str:
        return str(uuid.uuid4())

    def _extract_title(self, content: str) -> str:
        return content[:50].strip() + "..." if len(content) > 50 else content.strip()

    def _summary_cache_key(self, session_uuid: str) -> str:
        return f"conversation_summary:{session_uuid}"

    def _get_summary_state(self, session_uuid: str) -> Dict[str, Any]:
        try:
            data = redis_client.get(self._summary_cache_key(session_uuid))
            if data:
                state = json.loads(data)
                if state.get("summary"):
                    return state
        except Exception:
            pass
        return {}

    def _cache_summary_state(self, session_uuid: str, summary: str, up_to_id: int) -> None:
        try:
            redis_client.setex(
                self._summary_cache_key(session_uuid),
                self.SESSION_CACHE_TTL,
                json.dumps(
                    {"summary": summary, "up_to_id": int(up_to_id)},
                    ensure_ascii=False,
                ),
            )
        except Exception:
            pass

    def _generate_summary(
        self,
        messages: List[Dict[str, str]],
        previous_summary: Optional[str] = None,
    ) -> Optional[str]:
        if len(messages) < 1 and previous_summary:
            return previous_summary
        if len(messages) < 3 and not previous_summary:
            return None

        from langchain_core.prompts import ChatPromptTemplate

        try:
            from app.services.qa_service import qa_service
            llm = qa_service._init_fast_llm()
        except Exception:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model=os.getenv('FAST_LLM_MODEL_NAME', 'qwen-flash'),
                api_key=os.getenv('LLM_API_KEY', ''),
                base_url=os.getenv('LLM_API_BASE_URL', '') or None,
                temperature=0.3,
                max_tokens=int(os.getenv('FAST_LLM_MAX_TOKENS', '512')),
                timeout=30
            )

        messages_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages])

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "你是对话摘要助手。将已有摘要和新增对话合并为一段简洁摘要，"
                "保留用户身份、目标、关键结论和仍未解决的问题，不要虚构信息。",
            ),
            (
                "human",
                "已有摘要:\n{previous_summary}\n\n新增对话:\n{messages_text}",
            ),
        ])

        chain = prompt | llm
        try:
            response = chain.invoke({
                "previous_summary": previous_summary or "（无）",
                "messages_text": messages_text or "（无）",
            })
            return response.content
        except Exception:
            return None

    def create_session(self, db: DbSession, user_id: int, title: Optional[str] = None) -> Session:
        session_uuid = self._generate_session_uuid()

        session = Session(
            session_uuid=session_uuid,
            user_id=user_id,
            title=title or "新对话"
        )

        db.add(session)
        db.commit()
        db.refresh(session)

        self._cache_session(session)
        return session

    def get_session(self, db: DbSession, session_uuid: str, user_id: int) -> Optional[Session]:
        # 先尝试从缓存获取，用于快速验证会话存在
        cached = self._get_cached_session(session_uuid)
        
        # 始终从数据库查询，确保对象绑定到当前会话
        session = db.query(Session).filter(
            Session.session_uuid == session_uuid,
            Session.user_id == user_id
        ).first()

        if session:
            self._cache_session(session)
        return session

    def get_session_list(self, db: DbSession, user_id: int, limit: int = 20, offset: int = 0) -> List[Session]:
        sessions = db.query(Session).filter(
            Session.user_id == user_id
        ).order_by(Session.updated_at.desc()).offset(offset).limit(limit).all()

        for session in sessions:
            self._cache_session(session)

        return sessions

    def delete_session(self, db: DbSession, session_uuid: str, user_id: int) -> bool:
        session = db.query(Session).filter(
            Session.session_uuid == session_uuid,
            Session.user_id == user_id
        ).first()

        if not session:
            return False

        db.delete(session)
        db.commit()

        self._delete_cached_session(session_uuid)
        return True

    def add_message(self, db: DbSession, session_uuid: str, user_id: int,
                    role: MessageRole, content: str) -> Message:
        session = self.get_session(db, session_uuid, user_id)
        if not session:
            raise ValueError("会话不存在或无权访问")

        message = Message(
            session_id=session.id,
            role=role,
            content=content
        )

        db.add(message)
        session.message_count = session.message_count + 1
        # 使用带时区的 UTC 时间
        from datetime import timezone
        session.updated_at = datetime.now(timezone.utc)

        if role == MessageRole.USER:
            if not session.title or session.title == "新对话":
                session.title = self._extract_title(content)

        db.commit()
        db.refresh(session)
        db.refresh(message)

        self._cache_session(session)
        self._cache_message(session_uuid, message)

        return message

    def get_messages(self, db: DbSession, session_uuid: str, user_id: int,
                     limit: int = 100, offset: int = 0) -> List[Message]:
        session = self.get_session(db, session_uuid, user_id)
        if not session:
            return []

        # 先尝试 Redis 缓存（读写分离：写走 add_message 时已缓存）
        cached = self._get_cached_messages(session_uuid)
        if cached and len(cached) > offset:
            # 切片返回，保持 DB 顺序语义
            result = cached[offset: offset + limit]
            return result

        # 缓存未命中 → 查 DB
        messages = db.query(Message).filter(
            Message.session_id == session.id
        ).order_by(Message.created_at.asc()).all()

        # 写回 Redis（全量缓存，下次 get_messages 直接命中）
        self._cache_messages(session_uuid, messages)

        if offset or limit < len(messages):
            messages = messages[offset: offset + limit]
        return messages

    def get_context_window(self, db: DbSession, session_uuid: str, user_id: int) -> List[Dict[str, str]]:
        messages = self.get_messages(db, session_uuid, user_id)

        if len(messages) <= self.MAX_WINDOW_SIZE:
            return [{"role": m.role.value, "content": m.content} for m in messages]

        recent_messages = messages[-self.MAX_WINDOW_SIZE:]
        old_messages_count = len(messages) - self.MAX_WINDOW_SIZE
        old_messages = messages[:old_messages_count]

        context = []
        if len(old_messages) >= self.SUMMARY_THRESHOLD:
            state = self._get_summary_state(session_uuid)
            previous_summary = state.get("summary")
            previous_up_to_id = int(state.get("up_to_id", 0))
            new_old_messages = [
                message for message in old_messages
                if int(message.id or 0) > previous_up_to_id
            ]

            if previous_summary and not new_old_messages:
                summary = previous_summary
            else:
                summary = self._generate_summary(
                    [
                        {"role": message.role.value, "content": message.content}
                        for message in new_old_messages
                    ],
                    previous_summary=previous_summary,
                )
            if summary:
                self._cache_summary_state(
                    session_uuid,
                    summary,
                    int(old_messages[-1].id or 0),
                )
                context = [{"role": "system", "content": f"以下是对话摘要：{summary}"}]
            else:
                fallback_messages = new_old_messages or old_messages[:3]
                fallback_summary = (previous_summary + "\n" if previous_summary else "") + "\n".join([
                    f"{message.role.value}: {message.content[:150]}"
                    f"{'...' if len(message.content) > 150 else ''}"
                    for message in fallback_messages[:3]
                ])
                context = [{"role": "system", "content": f"以下是对话摘要：{fallback_summary}"}]

        context.extend([{"role": m.role.value, "content": m.content} for m in recent_messages])
        return context

    def _cache_session(self, session: Session) -> None:
        try:
            # 安全地处理时间戳，避免 Windows 时区问题
            created_at_str = None
            updated_at_str = None
            if session.created_at:
                try:
                    created_at_str = session.created_at.strftime("%Y-%m-%dT%H:%M:%SZ")
                except Exception:
                    created_at_str = None
            if session.updated_at:
                try:
                    updated_at_str = session.updated_at.strftime("%Y-%m-%dT%H:%M:%SZ")
                except Exception:
                    updated_at_str = None
            session_data = {
                "id": session.id,
                "session_uuid": session.session_uuid,
                "user_id": session.user_id,
                "title": session.title,
                "message_count": session.message_count,
                "created_at": created_at_str,
                "updated_at": updated_at_str
            }
            redis_client.setex(f"session:{session.session_uuid}", self.SESSION_CACHE_TTL, json.dumps(session_data))
        except Exception:
            pass

    def _get_cached_session(self, session_uuid: str) -> Optional[Session]:
        try:
            data = redis_client.get(f"session:{session_uuid}")
            if data:
                session_data = json.loads(data)
                session = Session(
                    id=session_data["id"],
                    session_uuid=session_data["session_uuid"],
                    user_id=session_data["user_id"],
                    title=session_data["title"],
                    message_count=session_data["message_count"],
                    created_at=datetime.fromisoformat(session_data["created_at"]),
                    updated_at=datetime.fromisoformat(session_data["updated_at"])
                )
                return session
        except Exception:
            pass
        return None

    def _delete_cached_session(self, session_uuid: str) -> None:
        try:
            redis_client.delete(f"session:{session_uuid}")
            redis_client.delete(f"messages:{session_uuid}")
            redis_client.delete(self._summary_cache_key(session_uuid))
        except Exception:
            pass

    def _cache_message(self, session_uuid: str, message: Message) -> None:
        try:
            key = f"messages:{session_uuid}"
            data = redis_client.get(key)
            messages_data = json.loads(data) if data else []
            messages_data.append({
                "id": message.id,
                "role": message.role.value,
                "content": message.content,
                "created_at": message.created_at.isoformat()
            })
            redis_client.setex(key, self.SESSION_CACHE_TTL, json.dumps(messages_data))
        except Exception:
            pass

    def _cache_messages(self, session_uuid: str, messages: List[Message]) -> None:
        try:
            key = f"messages:{session_uuid}"
            messages_data = [{
                "id": m.id,
                "role": m.role.value,
                "content": m.content,
                "created_at": m.created_at.isoformat()
            } for m in messages]
            redis_client.setex(key, self.SESSION_CACHE_TTL, json.dumps(messages_data))
        except Exception:
            pass

    def _get_cached_messages(self, session_uuid: str) -> Optional[List[Message]]:
        try:
            data = redis_client.get(f"messages:{session_uuid}")
            if data:
                messages_data = json.loads(data)
                messages = []
                for m in messages_data:
                    try:
                        message = Message(
                            id=m["id"],
                            role=MessageRole(m["role"]),
                            content=m["content"],
                            created_at=datetime.fromisoformat(m["created_at"])
                        )
                        messages.append(message)
                    except Exception:
                        continue
                return messages
        except Exception:
            pass
        return None


conversation_service = ConversationService()
