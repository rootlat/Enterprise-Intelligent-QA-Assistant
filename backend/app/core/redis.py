import os

import redis

redis_client = redis.Redis(
    host=os.getenv('REDIS_HOST', '127.0.0.1'),
    port=int(os.getenv('REDIS_PORT', '6379')),
    password=os.getenv('REDIS_PASSWORD', '') or None,
    db=int(os.getenv('REDIS_DB', '1')),
    decode_responses=True,
    protocol=2,
    socket_connect_timeout=float(os.getenv('REDIS_CONNECT_TIMEOUT', '2')),
    socket_timeout=float(os.getenv('REDIS_SOCKET_TIMEOUT', '2')),
)