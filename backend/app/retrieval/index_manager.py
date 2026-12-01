import os
import glob
import hashlib
import re
from typing import Dict, Any, List, Optional
from llama_index.readers.file import PDFReader
from pypdf import PdfReader
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import BaseRetriever
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.core.schema import (
    NodeWithScore,
    Document as LlamaDocument,
    NodeRelationship,
    RelatedNodeInfo,
)

from app.agent.state import DocumentChunk
from app.utils.file_utils import calculate_file_hash
from app.utils.logger import logger


class _CachedEmbedding:
    """Query 级 Embedding 缓存包装。

    只缓存 embed_query（单条查询向量化）——每次检索都会走的热点。
    embed（批量文档向量化）只在索引构建时调用，不做缓存。
    用简单 dict + FIFO 半淘汰，避免引入额外依赖。

    LlamaIndex Settings.embed_model 会断言 isinstance(..., BaseEmbedding)，
    所以在 Settings 赋值**前**把 inner 传给它，缓存层通过 monkey-patch inner.embed_query 实现，
    保持类型契约不变。
    """

    def __init__(self, inner, max_size: int = 512):
        self._inner = inner
        self._cache: dict = {}
        self._max_size = max_size
        self.model_name = getattr(inner, "model_name", "")
        self.embed_batch_size = getattr(inner, "embed_batch_size", 10)

        # DashScopeEmbedding 是 pydantic v2 BaseModel，__getattr__ 会抛 AttributeError，
        # 它的 query embedding 真实入口是 _get_query_embedding（BaseEmbedding 抽象方法）
        # 和 get_query_embedding（公开名）。
        _orig = inner._get_query_embedding
        _cache = self._cache
        _max = self._max_size

        def cached_query_embedding(query: str) -> list:
            if query in _cache:
                return _cache[query]
            result = _orig(query)
            if len(_cache) >= _max:
                keys = list(_cache.keys())[: _max // 2]
                for k in keys:
                    del _cache[k]
            _cache[query] = result
            return result

        # patch 两个入口：内部抽象方法 + 可能的公开调用路径
        inner._get_query_embedding = cached_query_embedding
        inner._cache_wrapper = self


def content_fingerprint(file_name: str, content: str) -> str:
    """基于「文件名 + 规范化内容哈希」生成稳定指纹。

    Milvus 中的节点 id 与 BM25 docstore 重新加载后的节点 id 不一致，
    因此融合/去重时不能依赖 node.id_，必须使用内容指纹。
    """
    normalized = re.sub(r"\s+", " ", content or "").strip()
    digest = hashlib.md5(normalized.encode("utf-8")).hexdigest()
    return f"{file_name}::{digest}"


def node_fingerprint(node) -> str:
    metadata = getattr(node, "metadata", None) or {}
    return content_fingerprint(metadata.get("file_name", ""), node.get_content())


class SmartParagraphSplitter:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.sentence_end_pattern = re.compile(r'([。！？.!?]+)')

    def split_text(self, text: str) -> List[str]:
        paragraphs = self._split_by_paragraphs(text)
        chunks = []
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            if len(paragraph) <= self.chunk_size:
                chunks.append(paragraph)
            else:
                sentence_chunks = self._split_by_sentences(paragraph)
                chunks.extend(sentence_chunks)
        
        chunks = self._add_overlap(chunks)
        return chunks

    def split_documents(self, documents: List[LlamaDocument]) -> List:
        from llama_index.core.schema import TextNode
        
        nodes = []
        for doc in documents:
            text_chunks = self.split_text(doc.text)
            for i, chunk in enumerate(text_chunks):
                node = TextNode(
                    text=chunk,
                    metadata=doc.metadata.copy() if doc.metadata else {}
                )
                nodes.append(node)
        return nodes

    def _split_by_paragraphs(self, text: str) -> List[str]:
        return re.split(r'\n\n+', text)

    def _split_by_sentences(self, text: str) -> List[str]:
        parts = self.sentence_end_pattern.split(text)
        sentences = []
        current_sentence = ""
        
        for i in range(0, len(parts), 2):
            sentence_part = parts[i]
            if i + 1 < len(parts):
                sentence_part += parts[i + 1]
            
            if len(current_sentence) + len(sentence_part) <= self.chunk_size:
                current_sentence += sentence_part
            else:
                if current_sentence:
                    sentences.append(current_sentence.strip())
                current_sentence = sentence_part
        
        if current_sentence:
            sentences.append(current_sentence.strip())
        
        return sentences

    def _add_overlap(self, chunks: List[str]) -> List[str]:
        if len(chunks) <= 1:
            return chunks
        
        result = []
        for i in range(len(chunks)):
            chunk = chunks[i]
            if i > 0:
                prev_chunk = chunks[i - 1]
                overlap = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) >= self.chunk_overlap else prev_chunk
                chunk = overlap + chunk
            result.append(chunk)
        
        return result


class HybridRetriever(BaseRetriever):
    def __init__(self, vector_retriever: BaseRetriever, bm25_retriever: BaseRetriever,
                 similarity_threshold: Optional[float] = None):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.similarity_threshold = similarity_threshold
        super().__init__()

    def _retrieve(self, query: str, **kwargs) -> List[NodeWithScore]:
        vector_results = self.vector_retriever.retrieve(query, **kwargs)

        # 先按相似度阈值过滤向量召回，避免低质量结果进入 RRF 融合
        if self.similarity_threshold is not None:
            vector_results = [
                item for item in vector_results
                if (item.score or 0.0) >= self.similarity_threshold
            ]

        bm25_results = self.bm25_retriever.retrieve(query, **kwargs)
        
        # 关键修复：BM25 对中文短查询经常返回全 0 分的无关噪声
        # （如"关于人员培训"可能全是离退休、医保等只命中"人员"的碎片）
        # 检测 BM25 是否有真正匹配到关键词的结果：
        #  如果 BM25 最高分 < 0.05，说明完全没匹配，跳过 BM25，只用向量召回
        bm25_max_score = max((r.score or 0.0) for r in bm25_results) if bm25_results else 0.0
        if bm25_max_score < 0.05:
            logger.info(f"[HybridRetriever] BM25 最高得分 {bm25_max_score:.3f} < 0.05，跳过 BM25 融合，直接用向量召回")
            merged_results = vector_results
        else:
            merged_results = self._fuse_results_with_rrf(vector_results, bm25_results)

        return merged_results

    def _fuse_results_with_rrf(self, vector_results: List[NodeWithScore], 
                                bm25_results: List[NodeWithScore], k: int = 60,
                                vector_weight: float = 4.0,
                                bm25_weight: float = 1.0) -> List[NodeWithScore]:
        """加权 RRF 融合。

        BM25 对中文的分词经常把“培训/培养”视为不同词，短查询下会引入大量
        仅命中“人员”等通用词的噪声；因此向量召回权重更高，BM25 只作补充。
        """
        node_scores = {}
        
        for rank, item in enumerate(vector_results, start=1):
            key = node_fingerprint(item.node)
            if key not in node_scores:
                node_scores[key] = {"node": item.node, "score": 0.0}
            node_scores[key]["score"] += vector_weight / (k + rank)
        
        for rank, item in enumerate(bm25_results, start=1):
            key = node_fingerprint(item.node)
            if key not in node_scores:
                node_scores[key] = {"node": item.node, "score": 0.0}
            node_scores[key]["score"] += bm25_weight / (k + rank)
        
        sorted_results = sorted(
            node_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )
        
        return [NodeWithScore(node=item["node"], score=item["score"]) for item in sorted_results]


class Reranker:
    def __init__(self, model_name: str = os.getenv('RERANKER_MODEL_NAME', 'BAAI/bge-reranker-base')):
        self.model_name = model_name
        self.available = False
        self.model = None
        # 兼容新旧 HF 模型格式：有的仓库只提供 safetensors
        weight_files = ("model.safetensors", "pytorch_model.bin")

        # 设置环境变量，优先使用镜像
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

        def find_cached_snapshot(cache_dir: str) -> Optional[str]:
            """在 HF 缓存中查找可用的快照目录（含 config.json 和权重文件）。"""
            snapshots_dir = os.path.join(cache_dir, "snapshots")
            if not os.path.isdir(snapshots_dir):
                return None
            for name in os.listdir(snapshots_dir):
                snapshot = os.path.join(snapshots_dir, name)
                if not os.path.isdir(snapshot):
                    continue
                if not os.path.exists(os.path.join(snapshot, "config.json")):
                    continue
                if any(os.path.exists(os.path.join(snapshot, f)) for f in weight_files):
                    return snapshot
            return None

        try:
            from sentence_transformers import CrossEncoder

            cache_dir = os.path.expanduser(
                f"~/.cache/huggingface/hub/models--{model_name.replace('/', '--')}"
            )
            model_path = find_cached_snapshot(cache_dir) if os.path.isdir(cache_dir) else None

            if model_path:
                logger.info(f"📦 使用本地 reranker 模型: {model_path}")
            else:
                logger.info(f"🌐 首次加载 reranker 模型（将从 HF 镜像下载并缓存）: {model_name}")
                model_path = model_name

            try:
                self.model = CrossEncoder(model_path, device="cpu")
            except Exception:
                # 本地快照不可用时退回按模型名加载（走缓存或重新下载）
                if model_path != model_name:
                    logger.warning("本地缓存加载失败，尝试按模型名加载")
                    self.model = CrossEncoder(model_name, device="cpu")
                else:
                    raise

            self.available = True
            logger.info("[INFO] Reranker model loaded successfully")
        except Exception as e:
            logger.warning(f"[WARN] Reranker model loading failed: {str(e)}")
            logger.info("   Will skip rerank step and use original retrieval results")
            self.model = None
            self.available = False

    def rerank(self, query: str, nodes: List[NodeWithScore], top_n: int = 10) -> List[NodeWithScore]:
        if not self.available or not nodes:
            return nodes[:top_n]
        
        try:
            pairs = [(query, node.node.get_content()) for node in nodes]
            scores = self.model.predict(pairs)
            
            scored_nodes = list(zip(nodes, scores))
            scored_nodes.sort(key=lambda x: x[1], reverse=True)
            
            return [NodeWithScore(node=item[0].node, score=item[1]) for item in scored_nodes[:top_n]]
        except Exception as e:
            logger.error(f"Rerank失败: {str(e)}")
            return nodes[:top_n]


class IndexManager:
    def __init__(self):
        self._init_embedding_model()
        self._init_text_splitter()
        self.smart_splitter = SmartParagraphSplitter(chunk_size=int(os.getenv('CHUNK_SIZE', '500')), chunk_overlap=int(os.getenv('CHUNK_OVERLAP', '50')))
        # BM25 检索器缓存（按相似度 top_k 分桶），避免每次查询都重建索引
        self._bm25_cache: Dict[int, BaseRetriever] = {}
        self.vector_store = self._init_milvus_vector_store()
        self.index = self._load_or_create_index()
        # 精排默认关闭：英文 cross-encoder 对中文排序不稳定，且加载耗时长。
        # 需要时设置 ENABLE_RERANKER=true，并配合中文模型（如 BAAI/bge-reranker-base）。
        self.reranker = Reranker() if os.getenv('ENABLE_RERANKER', 'false').lower() == 'true' else None

    def _init_embedding_model(self):
        """
        初始化嵌入模型（直接使用 DashScope text-embedding-v4）
        """
        from llama_index.embeddings.dashscope import DashScopeEmbedding

        # 直接使用 text-embedding-v4
        model_name = os.getenv('EMBEDDING_MODEL_NAME', 'text-embedding-v4')

        try:
            # 检查 API Key
            if not os.getenv('LLM_API_KEY', ''):
                raise ValueError("LLM_API_KEY 未配置，无法使用 DashScope Embedding API")

            logger.info(f"🌐 初始化 DashScope Embedding 模型: {model_name}")
            logger.info(f"   API Base URL: {os.getenv('LLM_API_BASE_URL', '') or '默认端点'}")

            embed_model = DashScopeEmbedding(
                model_name=model_name,
                api_key=os.getenv('LLM_API_KEY', ''),
                api_base=os.getenv('LLM_API_BASE_URL', '') or None,
                embed_batch_size=int(os.getenv('EMBED_BATCH_SIZE', '10')),
            )
            # 用 Query 级缓存包装：monkey-patch 原实例的 embed_query，
            # 保持 isinstance(embed_model, BaseEmbedding) 不变
            cache_capacity = int(os.getenv('EMBEDDING_CACHE_SIZE', '512'))
            _CachedEmbedding(embed_model, max_size=cache_capacity)
            Settings.embed_model = embed_model
            logger.info(f"[INFO] DashScope Embedding loaded successfully, batch size: {embed_model.embed_batch_size}, query cache: {cache_capacity}")
        except ImportError as e:
            logger.error(f"[ERROR] Cannot import DashScopeEmbedding module: {str(e)}")
            logger.error("   Please install: pip install llama-index-embeddings-dashscope")
            raise
        except Exception as e:
            logger.error(f"[ERROR] DashScope Embedding initialization failed: {str(e)}")
            logger.error("   Please check LLM_API_KEY and LLM_API_BASE_URL configuration")
            # 根据您的要求，失败时打印错误信息，不再继续
            raise RuntimeError(f"DashScope Embedding 初始化失败: {str(e)}")

    def _init_text_splitter(self):
        Settings.text_splitter = SentenceSplitter(
            chunk_size=int(os.getenv('CHUNK_SIZE', '500')),
            chunk_overlap=int(os.getenv('CHUNK_OVERLAP', '50'))
        )

    def _init_milvus_vector_store(self) -> MilvusVectorStore:
        return MilvusVectorStore(
            uri=f"http://{os.getenv('MILVUS_HOST', '127.0.0.1')}:{os.getenv('MILVUS_PORT', '19530')}",
            collection_name=os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks'),
            user=os.getenv('MILVUS_USER', '') or None,
            password=os.getenv('MILVUS_PASSWORD', '') or None,
            dim=int(os.getenv('MILVUS_VECTOR_DIM', '1024')),
            overwrite=False,
            embedding_field="vector"
        )

    def _load_or_create_index(self) -> VectorStoreIndex:
        try:
            index = VectorStoreIndex.from_vector_store(self.vector_store)
            # 加载已有文档到 docstore，确保 BM25 检索在服务器重启后仍可用
            self._load_docstore_for_bm25(index)
            return index
        except Exception:
            return VectorStoreIndex([])

    def _load_docstore_for_bm25(self, index: VectorStoreIndex):
        """
        从预设目录和上传目录加载所有文档到 index 的 docstore，供 BM25Retriever 使用。

        VectorStoreIndex.from_vector_store() 创建的索引 docstore 为空（仅 Milvus 有数据），
        导致服务器重启后 BM25Retriever 无法检索旧文档。
        此方法在启动时将所有文件读入 docstore，恢复 BM25 检索能力。

        扫描目录：
        - DOCUMENT_INDEX_PATH（预设/默认知识库目录）
        - UPLOAD_DIR（用户上传文件目录，可为任意本地路径）
        """
        import glob
        from llama_index.core.schema import TextNode

        # 收集所有需要扫描的目录（预设目录 + 上传目录）
        scan_dirs = []
        data_path = os.getenv('DOCUMENT_INDEX_PATH', './app/data')
        if os.path.exists(data_path):
            scan_dirs.append(data_path)
        upload_dir = os.getenv('UPLOAD_DIR', './app/uploads')
        if os.path.exists(upload_dir) and os.path.abspath(upload_dir) not in [os.path.abspath(d) for d in scan_dirs]:
            scan_dirs.append(upload_dir)

        if not scan_dirs:
            return

        # 递归扫描所有目录下的文档文件
        files = []
        for scan_dir in scan_dirs:
            for ext in ["*.pdf", "*.docx", "*.doc", "*.txt", "*.md"]:
                found = glob.glob(os.path.join(scan_dir, "**", ext), recursive=True)
                files.extend(found)

        # 去重（上传目录可能在预设目录下，导致重复扫描）
        seen = set()
        unique_files = []
        for f in files:
            abs_f = os.path.abspath(f)
            if abs_f not in seen:
                seen.add(abs_f)
                unique_files.append(f)
        files = unique_files

        if not files:
            return

        # 从数据库加载文档元数据（owner_id, is_global 等）
        doc_meta_map = {}
        try:
            from app.core.database import SessionLocal
            from app.models.document import Document, DocumentStatus
            from app.models.user import User  # 确保关系映射器能找到 User
            from app.models.category import Category  # 确保关系映射器能找到 Category

            db = SessionLocal()
            try:
                docs = db.query(Document).filter(
                    Document.status == DocumentStatus.INDEXED
                ).all()
                for doc in docs:
                    meta = {
                        "owner_id": doc.owner_id,
                        "is_global": doc.is_global,
                        "file_name": doc.file_name,
                        "file_path": os.path.abspath(doc.file_path),
                        "source_type": str(getattr(doc.source_type, "value", doc.source_type)),
                    }
                    # 以多种 key 存储，提高匹配率
                    doc_meta_map[doc.file_path] = meta
                    doc_meta_map[os.path.abspath(doc.file_path)] = meta
                    doc_meta_map[doc.file_name] = meta
            finally:
                db.close()
        except Exception as e:
            logger.warning(f"加载文档元数据失败，BM25 将使用默认元数据: {e}")

        # 仅加载数据库中已登记并标记为已索引的文件，避免孤立文件进入 BM25。
        registered_paths = {
            os.path.abspath(path)
            for path in doc_meta_map
            if os.path.isabs(path)
        }
        files = [
            file_path
            for file_path in files
            if os.path.abspath(file_path) in registered_paths
        ]
        if not files:
            return

        try:
            reader = SimpleDirectoryReader(input_files=files)
            documents = reader.load_data()

            # 为每个文档补充元数据
            for doc in documents:
                file_path = doc.metadata.get("file_path", "")
                file_name = os.path.basename(file_path)
                meta = doc_meta_map.get(file_path) or \
                       doc_meta_map.get(os.path.abspath(file_path)) or \
                       doc_meta_map.get(file_name, {})
                if not meta:
                    continue
                doc.metadata["owner_id"] = meta.get("owner_id")
                doc.metadata["is_global"] = meta.get("is_global", False)
                doc.metadata["file_path"] = os.path.abspath(file_path)
                doc.metadata["file_name"] = file_name
                doc.metadata["source_type"] = meta.get("source_type", "upload")

            nodes = self.smart_splitter.split_documents(documents)
            self._assign_document_identity(nodes)

            # 添加到 docstore（使用 add_documents 持久化，不写入向量库）
            for node in nodes:
                node.metadata["owner_id"] = node.metadata.get("owner_id")
                node.metadata["is_global"] = node.metadata.get("is_global", False)

            try:
                index.docstore.add_documents(nodes, allow_update=True)
            except Exception:
                # 兜底：直接操作 kvstore
                for node in nodes:
                    index.docstore._kvstore.put(node.id_, node.to_dict())

            logger.info(f"[BM25] docstore 已加载 {len(nodes)} 个节点（来自 {len(files)} 个文件）")
        except Exception as e:
            logger.warning(f"加载 BM25 docstore 失败: {e}")

        # docstore 变更后，旧的 BM25 检索器缓存失效
        self._invalidate_bm25_cache()

    def _get_bm25_retriever(self, similarity_top_k: int) -> BaseRetriever:
        """获取（并缓存）BM25 检索器，避免每次查询都从 docstore 重建索引。"""
        from llama_index.retrievers.bm25 import BM25Retriever

        retriever = self._bm25_cache.get(similarity_top_k)
        if retriever is None:
            retriever = BM25Retriever.from_defaults(
                index=self.index,
                similarity_top_k=similarity_top_k
            )
            self._bm25_cache[similarity_top_k] = retriever
        return retriever

    def _invalidate_bm25_cache(self):
        self._bm25_cache = {}

    @staticmethod
    def _project_root() -> str:
        return os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

    def _resolve_path(self, path: str) -> str:
        """将项目相对路径解析为真实绝对路径。"""
        expanded = os.path.expanduser(path)
        if not os.path.isabs(expanded):
            expanded = os.path.join(self._project_root(), expanded)
        return os.path.realpath(expanded)

    def allowed_index_roots(self) -> List[str]:
        """返回允许被索引接口访问的目录。"""
        configured = os.getenv("INDEX_ALLOWED_ROOTS", "").strip()
        raw_roots = (
            [item.strip() for item in configured.split(os.pathsep) if item.strip()]
            if configured
            else [
                os.getenv("DOCUMENT_INDEX_PATH", "./app/data"),
                os.getenv("UPLOAD_DIR", "./app/uploads"),
            ]
        )
        roots = []
        seen = set()
        for root in raw_roots:
            resolved = self._resolve_path(root)
            key = os.path.normcase(resolved)
            if key not in seen:
                seen.add(key)
                roots.append(resolved)
        return roots

    def resolve_allowed_index_path(self, path: str) -> str:
        """校验路径位于白名单目录内，防止任意本地文件被索引。"""
        resolved = self._resolve_path(path)
        allowed = False
        for root in self.allowed_index_roots():
            try:
                if os.path.commonpath([resolved, root]) == root:
                    allowed = True
                    break
            except ValueError:
                continue
        if not allowed:
            raise ValueError(
                f"路径不在允许索引的目录内: {resolved}；允许目录: {self.allowed_index_roots()}"
            )
        return resolved

    def _document_key(self, file_path: str) -> tuple[str, str]:
        """返回（ref_doc_id, 内容哈希）；ref_doc_id 用于跨重启稳定删除。"""
        digest = calculate_file_hash(file_path)
        return f"doc:{digest}", digest

    def _assign_document_identity(self, nodes: List) -> None:
        """为节点补齐稳定文档 ID 和规范化元数据。"""
        hashes: Dict[str, str] = {}
        for node in nodes:
            file_path = (getattr(node, "metadata", None) or {}).get("file_path")
            if not file_path:
                continue

            normalized_path = self._resolve_path(file_path)
            document_key, digest = hashes.get(normalized_path, ("", ""))
            if not document_key:
                document_key, digest = self._document_key(normalized_path)
                hashes[normalized_path] = (document_key, digest)

            node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=document_key
            )
            node.metadata["file_path"] = normalized_path
            node.metadata["file_name"] = os.path.basename(normalized_path)
            node.metadata["document_hash"] = digest
            node.metadata["document_key"] = document_key

    def _open_milvus_client(self):
        from pymilvus import MilvusClient

        return MilvusClient(
            uri=f"http://{os.getenv('MILVUS_HOST', '127.0.0.1')}:{os.getenv('MILVUS_PORT', '19530')}",
            user=os.getenv("MILVUS_USER", "") or None,
            password=os.getenv("MILVUS_PASSWORD", "") or None,
        )

    @staticmethod
    def _milvus_literal(value: str) -> str:
        return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'

    def _delete_vector_entries(
        self,
        *,
        file_paths: Optional[List[str]] = None,
        document_keys: Optional[List[str]] = None,
        owner_id: Optional[int] = None,
    ) -> int:
        """通过 Milvus 标量元数据删除节点，兼容历史 doc_id=None 数据。"""
        conditions = []
        normalized_paths = []
        for path in file_paths or []:
            for candidate in (path, self._resolve_path(path)):
                if candidate and candidate not in normalized_paths:
                    normalized_paths.append(candidate)
        if normalized_paths:
            values = ",".join(self._milvus_literal(path) for path in normalized_paths)
            conditions.append(f"file_path in [{values}]")
        if document_keys:
            values = ",".join(self._milvus_literal(key) for key in set(document_keys))
            conditions.append(f"doc_id in [{values}]")
        if owner_id is not None:
            conditions.append(f"owner_id == {int(owner_id)}")
            conditions.append("is_global == false")

        if not conditions:
            return 0

        collection_name = os.getenv("MILVUS_COLLECTION_NAME", "enterprise_file_chunks")
        client = self._open_milvus_client()
        deleted = 0
        try:
            if not client.has_collection(collection_name):
                return 0

            filter_expr = " and ".join(f"({condition})" for condition in conditions)
            for _ in range(100):
                rows = client.query(
                    collection_name=collection_name,
                    filter=filter_expr,
                    output_fields=["id"],
                    limit=16384,
                )
                ids = [row["id"] for row in rows if row.get("id")]
                if not ids:
                    break
                client.delete(collection_name=collection_name, ids=ids)
                deleted += len(ids)
            client.flush(collection_name)
            return deleted
        finally:
            client.close()

    def _delete_docstore_entries(
        self,
        *,
        file_paths: Optional[List[str]] = None,
        document_keys: Optional[List[str]] = None,
        owner_id: Optional[int] = None,
    ) -> int:
        """从 BM25 docstore 删除与目标文档匹配的节点。"""
        if not self.index:
            return 0

        normalized_paths = {
            self._resolve_path(path) for path in (file_paths or []) if path
        }
        keys = set(document_keys or [])
        deleted = 0
        docs = getattr(self.index.docstore, "docs", {}) or {}
        for node_id, node in list(docs.items()):
            metadata = getattr(node, "metadata", {}) or {}
            node_path = metadata.get("file_path")
            ref_doc_id = getattr(node, "ref_doc_id", None)
            should_delete = False
            if normalized_paths and node_path:
                should_delete = self._resolve_path(node_path) in normalized_paths
            if not should_delete and keys and ref_doc_id in keys:
                should_delete = True
            if (
                not should_delete
                and owner_id is not None
                and str(metadata.get("owner_id")) == str(owner_id)
                and metadata.get("is_global") is False
            ):
                should_delete = True
            if should_delete:
                self.index.docstore.delete_document(node_id, raise_error=False)
                deleted += 1
        return deleted

    def _remove_index_entries(
        self,
        *,
        file_paths: Optional[List[str]] = None,
        document_keys: Optional[List[str]] = None,
        owner_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """同步清理 Milvus 与 BM25 中的目标节点。"""
        vector_deleted = self._delete_vector_entries(
            file_paths=file_paths,
            document_keys=document_keys,
            owner_id=owner_id,
        )
        docstore_deleted = self._delete_docstore_entries(
            file_paths=file_paths,
            document_keys=document_keys,
            owner_id=owner_id,
        )
        self._invalidate_bm25_cache()
        return {
            "vector_deleted": vector_deleted,
            "docstore_deleted": docstore_deleted,
        }

    def build_index(self, document_path: Optional[str] = None,
                    owner_id: Optional[int] = None, is_global: bool = False,
                    db=None) -> Dict[str, Any]:
        if document_path is None:
            document_path = os.getenv('DOCUMENT_INDEX_PATH', './app/data')

        try:
            document_path = self.resolve_allowed_index_path(document_path)
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        if not os.path.exists(document_path):
            return {"status": "error", "message": f"路径不存在: {document_path}"}

        if os.path.isfile(document_path):
            files = [document_path]
        else:
            files = []
            for ext in ["*.pdf", "*.docx", "*.doc", "*.txt", "*.md"]:
                files.extend(glob.glob(os.path.join(document_path, "**", ext), recursive=True))
                files.extend(glob.glob(os.path.join(document_path, "**", ext.upper()), recursive=True))
            files = list(dict.fromkeys(os.path.abspath(path) for path in files))

        if not files:
            return {"status": "error", "message": "未找到文档文件"}

        reader = SimpleDirectoryReader(
            input_files=files,
            file_extractor={".pdf": PDFReader()}
        )

        documents = reader.load_data()

        for doc in documents:
            doc.metadata["owner_id"] = owner_id
            doc.metadata["is_global"] = is_global
            doc.metadata["source_type"] = "default" if is_global else "upload"

        nodes = self.smart_splitter.split_documents(documents)
        if not nodes:
            return {"status": "error", "message": "文档未提取到可用文本，未生成索引节点"}
        self._assign_document_identity(nodes)

        # 重索引前先清理同一文件的旧节点，保证重复调用不会产生重复数据。
        for file_path in files:
            self._remove_index_entries(file_paths=[file_path])
        self.index.insert_nodes(nodes)
        self._flush_vector_store()
        self._invalidate_bm25_cache()

        if db:
            from app.crud.category_crud import get_or_create_category
            from app.crud.document_crud import update_document_status, upsert_document
            from app.models.document import DocumentStatus, DocumentSource
            from app.models.user import User  # noqa: F401
            from app.models.category import Category  # noqa: F401
            from app.utils.file_utils import get_file_size

            nodes_by_path: Dict[str, int] = {}
            for node in nodes:
                node_path = node.metadata.get("file_path")
                if node_path:
                    nodes_by_path[node_path] = nodes_by_path.get(node_path, 0) + 1

            for file_path in files:
                category_id = None
                if is_global:
                    category_name = os.path.basename(os.path.dirname(file_path))
                    data_root = self.resolve_allowed_index_path(
                        os.getenv("DOCUMENT_INDEX_PATH", "./app/data")
                    )
                    if category_name == os.path.basename(data_root.rstrip(os.sep)):
                        category_name = ""
                    if category_name:
                        category = get_or_create_category(
                            db, name=category_name, owner_id=None, is_global=True
                        )
                        category_id = category.id

                document = upsert_document(
                    db=db,
                    file_name=os.path.basename(file_path),
                    file_path=file_path,
                    file_hash=calculate_file_hash(file_path),
                    file_size=get_file_size(file_path),
                    file_ext=os.path.splitext(file_path)[1].lower(),
                    owner_id=owner_id,
                    is_global=is_global,
                    source_type=(
                        DocumentSource.DEFAULT if is_global else DocumentSource.UPLOAD
                    ),
                    category_id=category_id,
                )
                update_document_status(
                    db,
                    document.id,
                    DocumentStatus.INDEXED,
                    index_count=nodes_by_path.get(os.path.abspath(file_path), 0),
                    error_message="",
                )

        return {
            "status": "success",
            "total_files": len(files),
            "total_documents": len(documents),
            "total_nodes": len(nodes),
            "collection_name": os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks'),
            "owner_id": owner_id,
            "is_global": is_global
        }

    def _read_documents_fallback(self, file_paths: List[str], owner_id: int, is_global: bool = False) -> List[LlamaDocument]:
        """
        回退的文档读取方式，使用原生Python库读取文件。
        当 LlamaIndex 的 SimpleDirectoryReader 失败时使用此方法。
        
        Args:
            file_paths: 文件路径列表
            owner_id: 上传用户ID
            is_global: 是否全局文档
        
        Returns:
            LlamaDocument 列表
        """
        documents = []
        for file_path in file_paths:
            if not os.path.exists(file_path):
                continue
            
            file_ext = os.path.splitext(file_path)[1].lower()
            content = ""
            
            try:
                if file_ext in [".txt", ".md"]:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                elif file_ext == ".pdf":
                    reader = PdfReader(file_path)
                    content = "\n".join([page.extract_text() for page in reader.pages])
                elif file_ext in [".docx", ".doc"]:
                    import docx
                    doc_obj = docx.Document(file_path)
                    content = "\n".join([para.text for para in doc_obj.paragraphs])
                else:
                    continue
                
                if not content.strip():
                    continue
                
                doc = LlamaDocument(
                    text=content,
                    metadata={
                        "file_name": os.path.basename(file_path),
                        "file_path": file_path,
                        "owner_id": owner_id,
                        "is_global": is_global,
                        "created_at": str(os.path.getctime(file_path))
                    }
                )
                documents.append(doc)
            except Exception as e:
                logger.warning(f"读取文件失败 {file_path}: {str(e)}")
                continue
        
        return documents

    def add_documents(self, file_paths: List[str], owner_id: int, is_global: bool = False, 
                      db=None) -> Dict[str, Any]:
        """
        添加文档到向量库
        
        使用 LlamaIndex 的 SimpleDirectoryReader 读取文件，支持多种格式。
        如果提供 db 参数，会在数据库中记录文档信息。
        
        Args:
            file_paths: 文件路径列表
            owner_id: 上传用户ID
            is_global: 是否全局文档
            db: 数据库会话（可选，用于记录文档信息）
        
        Returns:
            添加结果统计信息
        """
        from llama_index.core import SimpleDirectoryReader
        
        valid_files = [self._resolve_path(fp) for fp in file_paths if os.path.exists(fp)]
        if not valid_files:
            return {"status": "error", "message": "未找到有效文件"}
        
        try:
            reader = SimpleDirectoryReader(
                input_files=valid_files,
                file_metadata=lambda x: {
                    "file_name": os.path.basename(x),
                    "file_path": x,
                    "owner_id": owner_id,
                    "is_global": is_global,
                    "source_type": "upload",
                    "created_at": str(os.path.getctime(x))
                }
            )
            
            documents = reader.load_data()
        except Exception as e:
            logger.warning(f"使用 LlamaIndex 读取文件失败，降级为原生方式: {str(e)}")
            documents = self._read_documents_fallback(valid_files, owner_id, is_global)
        
        if not documents:
            return {"status": "error", "message": "未能读取任何文档"}
        
        nodes = self.smart_splitter.split_documents(documents)
        if not nodes:
            return {"status": "error", "message": "文档未提取到可用文本，未生成索引节点"}
        self._assign_document_identity(nodes)
        
        for node in nodes:
            node.metadata["owner_id"] = owner_id
            node.metadata["is_global"] = is_global
            node.metadata["source_type"] = "upload"

        nodes_by_path: Dict[str, int] = {}
        for node in nodes:
            node_path = node.metadata.get("file_path")
            if node_path:
                nodes_by_path[node_path] = nodes_by_path.get(node_path, 0) + 1
        
        # 在数据库中记录文档信息
        if db:
            try:
                from app.crud.document_crud import update_document_status, upsert_document
                from app.models.document import DocumentStatus, DocumentSource
                from app.utils.file_utils import get_file_size
                
                for file_path in valid_files:
                    try:
                        file_hash = calculate_file_hash(file_path)
                        file_size = get_file_size(file_path)
                        file_ext = os.path.splitext(file_path)[1].lower()

                        document = upsert_document(
                            db=db,
                            file_name=os.path.basename(file_path),
                            file_path=file_path,
                            file_hash=file_hash,
                            file_size=file_size,
                            file_ext=file_ext,
                            owner_id=owner_id,
                            is_global=is_global,
                            source_type=DocumentSource.UPLOAD,
                        )
                        update_document_status(
                            db,
                            document.id,
                            DocumentStatus.INDEXED,
                            index_count=nodes_by_path.get(file_path, 0),
                            error_message="",
                        )
                    except Exception as e:
                        logger.warning(f"记录文档到数据库失败 {file_path}: {str(e)}")
            except Exception as e:
                logger.warning(f"数据库记录失败: {str(e)}")

        # 同一文件重复索引时先清旧节点，保证 Milvus 和 BM25 都是替换而不是追加。
        for file_path in valid_files:
            self._remove_index_entries(file_paths=[file_path])

        if self.index:
            self.index.insert_nodes(nodes)
        else:
            self.index = VectorStoreIndex(nodes, vector_store=self.vector_store)
        
        # 强制 flush 数据到 Milvus
        self._flush_vector_store()
        # docstore 新增节点后，BM25 检索器需重建
        self._invalidate_bm25_cache()
        
        return {
            "status": "success",
            "total_files": len(file_paths),
            "total_documents": len(documents),
            "total_nodes": len(nodes),
            "owner_id": owner_id,
            "is_global": is_global
        }

    def _get_allowed_documents(self, user_id: int, is_admin: bool = False) -> List[str]:
        """
        从数据库查询用户有权访问的文档路径列表

        Args:
            user_id: 用户ID
            is_admin: 是否管理员

        Returns:
            用户有权访问的文档路径列表
        """
        try:
            from app.crud.document_crud import get_documents_by_user_access
            from app.core.database import SessionLocal
            from app.models.user import User  # 确保 User 模型被加载，避免 SQLAlchemy relationship 初始化失败
            from app.models.document import Document  # 确保 Document 模型被加载

            db = SessionLocal()
            try:
                docs = get_documents_by_user_access(db, user_id=user_id, is_admin=is_admin)
                paths = [doc.file_path for doc in docs]
                logger.debug(
                    f"[AllowedDocs] user_id={user_id}, is_admin={is_admin}, 允许 {len(paths)} 个文档"
                )
                return paths
            finally:
                db.close()
        except Exception as e:
            logger.error(f"从数据库查询文档权限失败: {str(e)}")
            return []

    def _filter_nodes_by_user(self, nodes: List[NodeWithScore], user_id: int, is_admin: bool = False) -> List[NodeWithScore]:
        """
        根据数据库中的文档权限表过滤检索结果

        Args:
            nodes: 检索到的节点列表
            user_id: 用户ID
            is_admin: 是否管理员

        Returns:
            过滤后的节点列表
        """
        # 从数据库获取用户有权访问的文档列表
        allowed_doc_paths = self._get_allowed_documents(user_id, is_admin)

        # 如果数据库查询失败或没有权限信息，使用节点元数据作为回退
        if not allowed_doc_paths:
            logger.warning("数据库文档权限列表为空，使用节点元数据回退过滤")
            filtered = []
            for node in nodes:
                metadata = node.node.metadata
                is_global = metadata.get("is_global", False)
                owner_id = metadata.get("owner_id")

                if is_global:
                    filtered.append(node)
                elif is_admin:
                    filtered.append(node)
                elif owner_id is not None and str(owner_id) == str(user_id):
                    filtered.append(node)
            return filtered

        # 规范化路径集合（统一为绝对路径），避免相对/绝对路径不一致导致过滤失败
        allowed_normalized = set()
        allowed_filenames = set()
        for p in allowed_doc_paths:
            allowed_normalized.add(os.path.abspath(p))
            allowed_filenames.add(os.path.basename(p))

        # 使用数据库文档路径进行过滤
        filtered = []
        for node in nodes:
            file_path = node.node.metadata.get("file_path", "")
            file_name = node.node.metadata.get("file_name", "")
            # 优先比较绝对路径，回退到文件名比较
            if file_path and os.path.abspath(file_path) in allowed_normalized:
                filtered.append(node)
            elif file_name and file_name in allowed_filenames:
                filtered.append(node)
            elif is_admin and not file_path and not file_name:
                # 管理员兜底：仅当节点缺少文件路径元数据时才放行
                # 有明确 file_path/file_name 但不在允许列表中的节点属于已删除文档，不应对任何人可见
                filtered.append(node)

        logger.debug(
            f"[Filter] 权限过滤: 检索到 {len(nodes)} 个节点, "
            f"允许文档 {len(allowed_doc_paths)} 个, 过滤后保留 {len(filtered)} 个 "
            f"(user_id={user_id}, is_admin={is_admin})"
        )

        return filtered

    def search(self, query: str, top_k: int = 10,
               similarity_threshold: float = 0.7,
               user_id: Optional[int] = None,
               is_admin: bool = False) -> Dict[str, Any]:
        query_engine = self.index.as_query_engine(
            similarity_top_k=top_k * 2
        )

        response = query_engine.query(query)

        nodes = []
        for source_node in response.source_nodes:
            if source_node.score >= similarity_threshold:
                nodes.append(source_node)
        
        nodes = self._filter_nodes_by_user(nodes, user_id, is_admin)

        chunks = []
        for source_node in nodes[:top_k]:
            chunks.append(DocumentChunk(
                content=source_node.node.get_content(),
                source=source_node.node.metadata.get("file_name", "unknown"),
                score=source_node.score,
                metadata=source_node.node.metadata
            ))

        return {
            "chunks": chunks,
            "total_count": len(chunks),
            "query": query
        }

    def hybrid_search(self, query: str, top_k: int = 10,
                      similarity_threshold: Optional[float] = None,
                      use_reranker: bool = True,
                      user_id: Optional[int] = None,
                      is_admin: bool = False) -> Dict[str, Any]:
        try:
            # 扩大召回范围（RETRIEVAL_RECALL_MULTIPLIER 可调），确保短文档不被遗漏
            multiplier = float(os.getenv('RETRIEVAL_RECALL_MULTIPLIER', '5'))
            retrieval_top_k = min(max(top_k, int(top_k * multiplier)), 100)
            vector_retriever = self.index.as_retriever(similarity_top_k=retrieval_top_k)

            try:
                bm25_retriever = self._get_bm25_retriever(retrieval_top_k)
                hybrid_retriever = HybridRetriever(
                    vector_retriever, bm25_retriever,
                    similarity_threshold=similarity_threshold
                )
                results = hybrid_retriever.retrieve(query)
            except ImportError:
                results = vector_retriever.retrieve(query)

            logger.debug(f"[HybridSearch] 原始检索 {len(results)} 个节点")

            results = self._filter_nodes_by_user(results, user_id, is_admin)

            logger.debug(f"[HybridSearch] 权限过滤后 {len(results)} 个节点")

            if use_reranker and self.reranker and self.reranker.available and results:
                results = self.reranker.rerank(query, results, top_n=top_k)

            chunks = []
            seen_keys = set()

            for source_node in results:
                # 用内容指纹去重：Milvus 节点 id 与 docstore 节点 id 不一致
                key = node_fingerprint(source_node.node)
                if key not in seen_keys:
                    seen_keys.add(key)
                    chunks.append(DocumentChunk(
                        content=source_node.node.get_content(),
                        source=source_node.node.metadata.get("file_name", "unknown"),
                        score=source_node.score,
                        metadata=source_node.node.metadata
                    ))

            return {
                "chunks": chunks[:top_k],
                "total_count": len(chunks[:top_k]),
                "query": query,
                "reranker_used": bool(use_reranker and self.reranker and self.reranker.available)
            }
        except Exception as e:
            return {"status": "error", "message": f"混合检索失败: {str(e)}"}

    def get_collection_stats(self) -> Dict[str, Any]:
        return {
            "collection_name": os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks'),
            "vector_store_type": "Milvus",
            "milvus_host": os.getenv('MILVUS_HOST', '127.0.0.1'),
            "milvus_port": os.getenv('MILVUS_PORT', '19530')
        }

    def _flush_vector_store(self):
        """强制刷新数据到 Milvus（使用 MilvusClient 新版 API）"""
        try:
            logger.info("正在 flush 向量库数据...")
            from pymilvus import MilvusClient
            collection_name = os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks')
            client = MilvusClient(
                uri=f"http://{os.getenv('MILVUS_HOST', '127.0.0.1')}:{os.getenv('MILVUS_PORT', '19530')}",
                user=os.getenv('MILVUS_USER', '') or None,
                password=os.getenv('MILVUS_PASSWORD', '') or None,
            )
            try:
                if client.has_collection(collection_name):
                    client.flush(collection_name)
                    logger.info(f"Milvus collection '{collection_name}' 已 flush")
                else:
                    logger.warning(f"Milvus collection '{collection_name}' 不存在，跳过 flush")
            finally:
                client.close()
        except Exception as e:
            logger.warning(f"Flush Milvus 数据失败: {str(e)}")

    def delete_collection(self):
        collection_name = os.getenv("MILVUS_COLLECTION_NAME", "enterprise_file_chunks")
        client = self._open_milvus_client()
        try:
            if client.has_collection(collection_name):
                client.drop_collection(collection_name)
        finally:
            client.close()
        self.vector_store = self._init_milvus_vector_store()
        self.index = VectorStoreIndex.from_vector_store(self.vector_store)
        self._invalidate_bm25_cache()

    def rebuild_index(self, db=None) -> Dict[str, Any]:
        """以 MySQL 和允许目录为事实来源，重建 Milvus 与 BM25。"""
        from app.core.database import SessionLocal
        from app.crud.category_crud import get_or_create_category
        from app.crud.document_crud import update_document_status, upsert_document
        from app.models.document import Document, DocumentStatus, DocumentSource
        from app.models.user import User  # noqa: F401
        from app.models.category import Category  # noqa: F401
        from app.utils.file_utils import get_file_size

        logger.info("[RebuildIndex] 开始重建索引...")
        owns_db = db is None
        if owns_db:
            db = SessionLocal()

        data_path = self.resolve_allowed_index_path(
            os.getenv("DOCUMENT_INDEX_PATH", "./app/data")
        )
        upload_dir = self.resolve_allowed_index_path(
            os.getenv("UPLOAD_DIR", "./app/uploads")
        )

        documents = db.query(Document).all()
        docs_by_path = {}
        pruned_docs = 0
        for document in documents:
            normalized_path = os.path.abspath(document.file_path)
            if not os.path.exists(normalized_path):
                db.delete(document)
                pruned_docs += 1
                continue
            document.file_path = normalized_path
            docs_by_path[normalized_path] = document
        if pruned_docs:
            db.commit()

        files = []
        for scan_dir in (data_path, upload_dir):
            if not os.path.isdir(scan_dir):
                continue
            for ext in ["*.pdf", "*.docx", "*.doc", "*.txt", "*.md"]:
                files.extend(glob.glob(os.path.join(scan_dir, "**", ext), recursive=True))
                files.extend(glob.glob(os.path.join(scan_dir, "**", ext.upper()), recursive=True))
        files = list(dict.fromkeys(os.path.abspath(path) for path in files))

        valid_files = []
        skipped_orphans = 0
        for file_path in files:
            document = docs_by_path.get(file_path)
            if document is None:
                try:
                    in_data_root = os.path.commonpath([file_path, data_path]) == data_path
                except ValueError:
                    in_data_root = False
                if not in_data_root:
                    # 没有数据库记录的上传文件不自动转为全局文档。
                    skipped_orphans += 1
                    continue

                category_name = os.path.basename(os.path.dirname(file_path))
                if category_name == os.path.basename(data_path.rstrip(os.sep)):
                    category_name = ""
                category_id = None
                if category_name:
                    category = get_or_create_category(
                        db, name=category_name, owner_id=None, is_global=True
                    )
                    category_id = category.id
                document = upsert_document(
                    db=db,
                    file_name=os.path.basename(file_path),
                    file_path=file_path,
                    file_hash=calculate_file_hash(file_path),
                    file_size=get_file_size(file_path),
                    file_ext=os.path.splitext(file_path)[1].lower(),
                    owner_id=None,
                    is_global=True,
                    source_type=DocumentSource.DEFAULT,
                    category_id=category_id,
                )
                docs_by_path[file_path] = document
            valid_files.append(file_path)

        # 清空集合后重建，避免旧节点和旧 ID 残留。
        collection_name = os.getenv("MILVUS_COLLECTION_NAME", "enterprise_file_chunks")
        client = self._open_milvus_client()
        try:
            if client.has_collection(collection_name):
                client.drop_collection(collection_name)
            self.vector_store = self._init_milvus_vector_store()
            self.index = VectorStoreIndex.from_vector_store(self.vector_store)
        finally:
            client.close()

        total_nodes = 0
        indexed_files = 0
        failed_count = 0
        indexed_nodes = []
        for file_path in valid_files:
            document = docs_by_path[file_path]
            try:
                reader = SimpleDirectoryReader(input_files=[file_path])
                source_documents = reader.load_data()
                for source_document in source_documents:
                    source_document.metadata.update(
                        {
                            "owner_id": document.owner_id,
                            "is_global": document.is_global,
                            "file_path": file_path,
                            "file_name": document.file_name,
                            "source_type": str(
                                getattr(document.source_type, "value", document.source_type)
                            ),
                            "category_id": document.category_id,
                        }
                    )

                nodes = self.smart_splitter.split_documents(source_documents)
                if not nodes:
                    raise ValueError("文档未提取到可用文本，未生成索引节点")
                self._assign_document_identity(nodes)
                self.index.insert_nodes(nodes)
                indexed_nodes.extend(nodes)
                total_nodes += len(nodes)
                indexed_files += 1
                update_document_status(
                    db,
                    document.id,
                    DocumentStatus.INDEXED,
                    index_count=len(nodes),
                    error_message="",
                )
            except Exception as e:
                failed_count += 1
                update_document_status(
                    db,
                    document.id,
                    DocumentStatus.FAILED,
                    error_message=str(e),
                )
                logger.error(f"[RebuildIndex] 索引失败: {file_path}: {e}")

        self._flush_vector_store()
        if self.index.docstore:
            self.index.docstore.add_documents(indexed_nodes, allow_update=True)
        self._invalidate_bm25_cache()

        if owns_db:
            db.close()

        logger.info(
            f"[RebuildIndex] 重建完成: {indexed_files} 文件成功, "
            f"{failed_count} 失败, {total_nodes} 节点, {pruned_docs} 条失联记录已清理"
        )
        return {
            "status": "success",
            "total_files": len(valid_files),
            "indexed_files": indexed_files,
            "failed_files": failed_count,
            "skipped_orphans": skipped_orphans,
            "pruned_documents": pruned_docs,
            "total_nodes": total_nodes,
        }

    def delete_user_documents(self, user_id: int):
        if not self.index or not self.vector_store:
            return {"status": "error", "message": "索引未初始化"}

        try:
            result = self._remove_index_entries(owner_id=user_id)
            return {
                "status": "success",
                "message": "用户文档索引删除成功",
                **result,
            }
        except Exception as e:
            logger.error(f"[DeleteUserDocs] 用户 {user_id} 索引删除失败: {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

    def delete_document_by_path(self, file_path: str):
        """同时清理单个文档在 Milvus 与 BM25 中的节点。"""
        if not self.index or not self.vector_store:
            return {"status": "error", "message": "索引未初始化"}

        normalized_path = self._resolve_path(file_path)
        logger.info(f"[DeleteDoc] 开始删除索引节点: {normalized_path}")
        try:
            result = self._remove_index_entries(file_paths=[normalized_path])
            return {
                "status": "success",
                "message": (
                    f"文档索引删除成功（Milvus {result['vector_deleted']} 节点，"
                    f"BM25 {result['docstore_deleted']} 节点）"
                ),
                **result,
            }
        except Exception as e:
            logger.error(
                f"[DeleteDoc] 删除索引节点失败 (file_path={normalized_path}): {e}",
                exc_info=True,
            )
            return {"status": "error", "message": str(e)}

    def import_default_documents(self, data_path: Optional[str] = None, force: bool = False, 
                                  db=None) -> Dict[str, Any]:
        """
        导入 data/ 目录下的预设文档作为全局知识库（所有用户可见）
        
        设计逻辑：
        - data/ 目录下的文档视为管理员预设的通用知识，对所有用户可见（is_global=True）
        - owner_id 设为 0，表示系统预设文档
        - 支持增量更新，避免重复导入（通过 source_type='default' 判断）
        - 排除 app/uploads 目录（用户上传的文件）
        - 如果提供 db 参数，会在数据库中记录文档信息
        
        Args:
            data_path: 数据目录路径，默认为 settings.DOCUMENT_INDEX_PATH
            force: 是否强制重新导入（忽略已存在的预设文档）
            db: 数据库会话（可选，用于记录文档信息）
        
        Returns:
            导入结果统计信息
        """
        if data_path is None:
            data_path = os.getenv('DOCUMENT_INDEX_PATH', './app/data')
        try:
            data_path = self.resolve_allowed_index_path(data_path)
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        if not os.path.exists(data_path):
            return {"status": "error", "message": f"数据目录不存在: {data_path}"}

        from app.core.database import SessionLocal
        from app.crud.document_crud import upsert_document
        from app.crud.category_crud import get_or_create_category
        from app.models.document import Document, DocumentStatus, DocumentSource
        from app.models.user import User  # noqa: F401
        from app.models.category import Category  # noqa: F401
        from app.utils.file_utils import get_file_size

        owns_db = db is None
        if owns_db:
            db = SessionLocal()

        existing_defaults = db.query(Document).filter(
            Document.source_type == DocumentSource.DEFAULT
        ).all()
        existing_by_path = {
            os.path.abspath(doc.file_path): doc for doc in existing_defaults
        }
        pruned_count = 0
        for document in existing_defaults:
            if os.path.exists(document.file_path):
                continue
            self._remove_index_entries(file_paths=[document.file_path])
            db.delete(document)
            pruned_count += 1
        if pruned_count:
            db.commit()

        files = []
        excluded_dirs = ["uploads"]
        
        # 搜索所有文件，然后过滤扩展名（不区分大小写）
        all_files = []
        for ext_lower in ["*.pdf", "*.docx", "*.doc", "*.txt", "*.md"]:
            all_files.extend(glob.glob(os.path.join(data_path, "**", ext_lower), recursive=True))
            ext_upper = ext_lower.upper()
            all_files.extend(glob.glob(os.path.join(data_path, "**", ext_upper), recursive=True))
        
        # 去重（Windows下glob不区分大小写，可能重复）
        unique_files = list(set(all_files))
        
        # 过滤排除目录
        for file in unique_files:
            rel_path = os.path.relpath(file, data_path)
            if not any(excluded in rel_path.split(os.sep) for excluded in excluded_dirs):
                files.append(file)

        if not files:
            if owns_db:
                db.close()
            return {
                "status": "info",
                "message": "未找到需要导入的预设文档",
                "total_files_found": 0,
                "total_files_imported": 0,
                "pruned_files": pruned_count,
            }

        logger.info(f"发现 {len(files)} 个预设文档")

        changed_files = []
        skipped_count = 0
        failed_files = set()
        for file_path in files:
            file_path = os.path.abspath(file_path)
            try:
                file_hash = calculate_file_hash(file_path)
                file_size = get_file_size(file_path)
                file_ext = os.path.splitext(file_path)[1].lower()
                category_name = os.path.basename(os.path.dirname(file_path))
                if category_name == os.path.basename(data_path.rstrip(os.sep)):
                    category_name = ""

                category_id = None
                if category_name:
                    category = get_or_create_category(
                        db,
                        name=category_name,
                        owner_id=None,
                        is_global=True,
                    )
                    category_id = category.id

                document = upsert_document(
                    db=db,
                    file_name=os.path.basename(file_path),
                    file_path=file_path,
                    file_hash=file_hash,
                    file_size=file_size,
                    file_ext=file_ext,
                    owner_id=None,
                    is_global=True,
                    source_type=DocumentSource.DEFAULT,
                    category_id=category_id,
                )
                existing_by_path[file_path] = document

                unchanged = (
                    not force
                    and document.status in (DocumentStatus.INDEXED, DocumentStatus.FAILED)
                    and document.file_hash == file_hash
                )
                if unchanged:
                    skipped_count += 1
                else:
                    changed_files.append(file_path)
            except Exception as e:
                logger.warning(f"准备预设文档失败 {file_path}: {e}")
                failed_files.add(file_path)

        if not changed_files:
            if owns_db:
                db.close()
            return {
                "status": "info",
                "message": "预设文档均为最新版本，无需导入",
                "total_files_found": len(files),
                "total_files_imported": 0,
                "skipped_files": skipped_count,
                "failed_files": len(failed_files),
                "pruned_files": pruned_count,
            }

        # 使用 LlamaIndex 的 SimpleDirectoryReader 读取文件
        from llama_index.core import SimpleDirectoryReader
        
        logger.info("开始读取文档...")
        try:
            def file_metadata_func(file_path):
                rel_path = os.path.relpath(file_path, data_path)
                dir_path = os.path.dirname(file_path)
                category = os.path.basename(dir_path)
                if category == os.path.basename(data_path):
                    category = ""
                
                return {
                    "file_name": os.path.basename(file_path),
                    "file_path": file_path,
                    "category": category,
                    "owner_id": None,
                    "is_global": True,
                    "source_type": "default",
                    "created_at": str(os.path.getctime(file_path)),
                    "modified_at": str(os.path.getmtime(file_path))
                }
            
            reader = SimpleDirectoryReader(
                input_files=changed_files,
                file_metadata=file_metadata_func
            )
            
            documents = reader.load_data()
            logger.info(f"成功读取 {len(documents)} 个文档")
        except Exception as e:
            logger.warning(f"使用 LlamaIndex 读取预设文档失败，降级为原生方式: {str(e)}")
            documents = []
            for i, file_path in enumerate(changed_files, 1):
                file_ext = os.path.splitext(file_path)[1].lower()
                logger.info(f"读取文件 ({i}/{len(changed_files)}): {os.path.basename(file_path)}")
                
                try:
                    if file_ext in [".txt", ".md"]:
                        with open(file_path, "r", encoding="utf-8") as f:
                            content = f.read()
                    elif file_ext == ".pdf":
                        reader = PdfReader(file_path)
                        content = "\n".join([page.extract_text() for page in reader.pages])
                    elif file_ext in [".docx", ".doc"]:
                        import docx
                        doc_obj = docx.Document(file_path)
                        content = "\n".join([para.text for para in doc_obj.paragraphs])
                    else:
                        continue

                    if not content.strip():
                        logger.warning(f"文件内容为空，跳过: {file_path}")
                        continue

                    dir_path = os.path.dirname(file_path)
                    category = os.path.basename(dir_path)
                    if category == os.path.basename(data_path):
                        category = ""
                    
                    doc = LlamaDocument(
                        text=content,
                        metadata={
                            "file_name": os.path.basename(file_path),
                            "file_path": file_path,
                            "category": category,
                            "owner_id": None,
                            "is_global": True,
                            "source_type": "default",
                            "created_at": str(os.path.getctime(file_path)),
                            "modified_at": str(os.path.getmtime(file_path))
                        }
                    )
                    documents.append(doc)
                except Exception as e:
                    logger.warning(f"读取文件失败 {file_path}: {str(e)}")
                    continue

        from app.crud.document_crud import update_document_status

        if not documents:
            for file_path in changed_files:
                document = existing_by_path.get(os.path.abspath(file_path))
                if document:
                    update_document_status(
                        db,
                        document.id,
                        DocumentStatus.FAILED,
                        error_message="未能读取文档内容",
                    )
            if owns_db:
                db.close()
            return {"status": "error", "message": "未能成功读取任何预设文档"}

        logger.info("开始切分文档...")
        nodes = self.smart_splitter.split_documents(documents)
        self._assign_document_identity(nodes)
        logger.info(f"切分完成，生成 {len(nodes)} 个节点")

        nodes_by_path: Dict[str, int] = {}
        for node in nodes:
            raw_file_path = node.metadata.get("file_path")
            if not raw_file_path:
                continue
            file_path = os.path.abspath(raw_file_path)
            node.metadata["owner_id"] = None
            node.metadata["is_global"] = True
            node.metadata["source_type"] = "default"
            nodes_by_path[file_path] = nodes_by_path.get(file_path, 0) + 1

        # 替换而不是追加，force=True 重复执行也不会产生重复向量。
        for file_path in changed_files:
            self._remove_index_entries(file_paths=[file_path])

        if self.index:
            self.index.insert_nodes(nodes)
        else:
            self.index = VectorStoreIndex(nodes, vector_store=self.vector_store)
        self._flush_vector_store()
        self._invalidate_bm25_cache()

        success_paths = set(nodes_by_path)
        for file_path in changed_files:
            normalized_path = os.path.abspath(file_path)
            document = existing_by_path.get(normalized_path)
            if not document:
                continue
            if normalized_path in success_paths:
                update_document_status(
                    db,
                    document.id,
                    DocumentStatus.INDEXED,
                    index_count=nodes_by_path[normalized_path],
                    error_message="",
                )
                failed_files.discard(normalized_path)
            else:
                update_document_status(
                    db,
                    document.id,
                    DocumentStatus.FAILED,
                    error_message="文档未能读取或切分",
                )
                failed_files.add(normalized_path)

        if owns_db:
            db.close()

        return {
            "status": "success",
            "total_files_found": len(files),
            "total_files_imported": len(success_paths),
            "skipped_files": skipped_count,
            "failed_files": len(failed_files),
            "pruned_files": pruned_count,
            "total_nodes": len(nodes),
            "collection_name": os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks'),
            "is_global": True,
            "source_type": "default"
        }
