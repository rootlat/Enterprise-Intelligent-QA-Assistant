from typing import Dict, Any, Callable, Union

import os

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.retrieval.index_manager import IndexManager
from app.utils.logger import logger


class RetrieverNode(BaseAgentNode):
    """检索器节点。

    index_manager 可以是 IndexManager 实例，也可以是工厂函数。
    只有 retrieve() 被实际调用时才会触发 IndexManager 初始化（→ Milvus 连接）。
    chat/simple/tool 路径永远不会碰这里。
    """

    def __init__(self, index_manager_or_factory: Union[IndexManager, Callable[[], IndexManager]]):
        super().__init__()
        self._im_or_factory = index_manager_or_factory
        self._index_manager: IndexManager | None = None

    @property
    def index_manager(self) -> IndexManager:
        if self._index_manager is None:
            if callable(self._im_or_factory):
                self._index_manager = self._im_or_factory()
            else:
                self._index_manager = self._im_or_factory
        return self._index_manager

    def retrieve(self, state: AgentState) -> Dict[str, Any]:
        input_data = {"query": state["user_query"]}
        step_id = len(state["execution_history"]) + 1

        try:
            user_id = state.get("user_id")
            is_admin = state.get("is_admin", False)

            logger.info(f"[Retriever] 开始检索查询: {state['user_query'][:80]}...")
            
            # 不做向量相似度硬过滤：DashScope 的相似度普遍偏低，
            # 硬阈值会把相关内容全部滤掉（表现为“参考文档未包含相关信息”）。
            # 召回质量交给 RRF 融合排序保证。
            use_reranker = os.getenv('ENABLE_RERANKER', 'false').lower() == 'true'
            result = self.index_manager.hybrid_search(
                query=state["user_query"],
                top_k=int(os.getenv('MAX_RETRIEVED_DOCUMENTS', '10')),
                use_reranker=use_reranker,
                user_id=user_id,
                is_admin=is_admin
            )

            if "status" in result and result["status"] == "error":
                raise Exception(result["message"])

            # 将 DocumentChunk 对象转换为可序列化的字典
            chunks = []
            for chunk in result["chunks"]:
                if hasattr(chunk, '__dict__'):
                    # DocumentChunk 类实例 → 字典
                    chunks.append({
                        "content": chunk.content,
                        "source": chunk.source,
                        "score": chunk.score,
                        "metadata": chunk.metadata
                    })
                elif isinstance(chunk, dict):
                    # 已经是字典，直接使用
                    chunks.append(chunk)
                else:
                    # 其他类型，转为字符串
                    chunks.append({"content": str(chunk), "source": "unknown", "score": 0, "metadata": {}})

            retrieval_result = {
                "chunks": chunks,
                "total_count": len(chunks),
                "query": state["user_query"]
            }

            logger.info(f"[Retriever] 检索完成，找到 {len(chunks)} 条相关文档")
            if chunks:
                logger.info(f"[Retriever] 最高分文档: {chunks[0].get('source', 'unknown')} (得分: {chunks[0].get('score', 0):.3f})")

            new_step = self._create_step("Retriever", "completed", input_data,
                                         {"total_count": result["total_count"],
                                          "reranker_used": result.get("reranker_used", False),
                                          "user_id": user_id,
                                          "is_admin": is_admin}, step_id)

            return {
                "retrieval_result": retrieval_result,
                "current_step": state["current_step"] + 1,
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            logger.error(f"[Retriever] 检索异常: {e}", exc_info=True)
            new_step = self._create_step("Retriever", "failed", input_data, {"error": str(e)}, step_id)
            return {
                "execution_history": state["execution_history"] + [new_step]
            }