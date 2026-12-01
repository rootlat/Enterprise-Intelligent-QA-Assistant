from datetime import datetime, timedelta, timezone
from typing import Optional
import json
import os

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.redis import redis_client
from app.models.user import User, UserRole
from app.utils.logger import logger

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def get_jwt_secret_key() -> str:
    """获取 JWT 密钥，未配置时直接报错，避免用空密钥签发/校验 token。"""
    secret = os.getenv('JWT_SECRET_KEY', '')
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="服务端未配置 JWT_SECRET_KEY，无法签发或校验令牌",
        )
    return secret


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if "sub" in to_encode:
        to_encode["sub"] = str(to_encode["sub"])
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=int(os.getenv('JWT_ACCESS_TOKEN_EXPIRE_MINUTES', '60')))
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, get_jwt_secret_key(), algorithm=os.getenv('JWT_ALGORITHM', 'HS256'))
    return encoded_jwt


def create_refresh_token(data: dict):
    expire = datetime.now(timezone.utc) + timedelta(days=int(os.getenv('JWT_REFRESH_TOKEN_EXPIRE_DAYS', '7')))
    to_encode = data.copy()
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, get_jwt_secret_key(), algorithm=os.getenv('JWT_ALGORITHM', 'HS256'))
    return encoded_jwt


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db)
) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, get_jwt_secret_key(), algorithms=[os.getenv('JWT_ALGORITHM', 'HS256')])
        user_id: int = payload.get("sub")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    # Redis 仅作为缓存，不可用时降级到数据库查询，避免整个鉴权流程 500
    user = None
    try:
        cached_user = redis_client.get(f"user:{user_id}")
        if cached_user:
            user = User(**json.loads(cached_user))
    except Exception as cache_err:
        logger.warning(f"读取用户缓存失败，降级到数据库: {cache_err}")
        user = None

    if user is None:
        user = db.query(User).filter(User.id == user_id).first()
        if user is None:
            raise credentials_exception
        # 缓存中不写入密码哈希
        user_data = {
            k: v for k, v in user.__dict__.items()
            if not k.startswith('_sa_') and k != 'hashed_password'
        }
        try:
            redis_client.setex(
                f"user:{user_id}",
                int(os.getenv('REDIS_EXPIRE_TIME', '3600')),
                json.dumps(user_data, default=str)
            )
        except Exception as cache_err:
            logger.warning(f"写入用户缓存失败: {cache_err}")

    if not user.is_active:
        raise HTTPException(status_code=400, detail="Inactive user")
    return user


async def get_current_active_user(current_user: User = Depends(get_current_user)) -> User:
    return current_user


async def get_current_admin_user(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required"
        )
    return current_user