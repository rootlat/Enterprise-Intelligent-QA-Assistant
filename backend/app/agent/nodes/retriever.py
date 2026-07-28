from typing import Dict, Any

import os

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.retrieval.index_manager import IndexManager
from app.utils.logger import logger


class RetrieverNode(BaseAgentNode):
    def __init__(self, index_manager: IndexManager):
        super().__init__()
        self.index_manager = index_manager

    def retrieve(self, state: AgentState) -> Dict[str, Any]:
        input_data = {"query": state["user_query"]}
        step_id = len(state["execution_history"]) + 1

        try:
            user_id = state.get("user_id")
            is_admin = state.get("is_admin", False)

            logger.info(f"[Retriever] 开始检索查询: {state['user_query'][:80]}...")
            
            result = self.index_manager.hybrid_search(
                query=state["user_query"],
                top_k=int(os.getenv('MAX_RETRIEVED_DOCUMENTS', '10')),
                similarity_threshold=float(os.getenv('RETRIEVAL_SIMILARITY_THRESHOLD', '0.3')),
                use_reranker=False,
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