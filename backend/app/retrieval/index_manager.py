import os
import glob
import re
from typing import Dict, Any, List, Optional
from llama_index.readers.file import PDFReader
from pypdf import PdfReader
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import BaseRetriever
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.schema import NodeWithScore, Document as LlamaDocument

from app.agent.state import DocumentChunk
from app.utils.logger import logger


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
    def __init__(self, vector_retriever: BaseRetriever, bm25_retriever: BaseRetriever):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        super().__init__()

    def _retrieve(self, query: str, **kwargs) -> List[NodeWithScore]:
        vector_results = self.vector_retriever.retrieve(query, **kwargs)
        bm25_results = self.bm25_retriever.retrieve(query, **kwargs)
        
        merged_results = self._fuse_results_with_rrf(vector_results, bm25_results)
        return merged_results

    def _fuse_results_with_rrf(self, vector_results: List[NodeWithScore], 
                                bm25_results: List[NodeWithScore], k: int = 60) -> List[NodeWithScore]:
        node_scores = {}
        
        for rank, node in enumerate(vector_results, start=1):
            node_id = node.node.id_
            if node_id not in node_scores:
                node_scores[node_id] = {"node": node.node, "score": 0.0}
            node_scores[node_id]["score"] += 1.0 / (k + rank)
        
        for rank, node in enumerate(bm25_results, start=1):
            node_id = node.node.id_
            if node_id not in node_scores:
                node_scores[node_id] = {"node": node.node, "score": 0.0}
            node_scores[node_id]["score"] += 1.0 / (k + rank)
        
        sorted_results = sorted(
            node_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )
        
        return [NodeWithScore(node=item["node"], score=item["score"]) for item in sorted_results]


class Reranker:
    def __init__(self, model_name: str = os.getenv('RERANKER_MODEL_NAME', 'cross-encoder/ms-marco-MiniLM-L-6-v2')):
        self.model_name = model_name
        self.available = False
        self.model = None
        required_files = ["pytorch_model.bin", "config.json", "tokenizer.json"]
        
        # 设置环境变量，优先使用镜像
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        
        try:
            from sentence_transformers import CrossEncoder
            
            # 尝试查找本地模型
            model_path = None
            
            # 检查本地缓存
            cache_dir = os.path.expanduser(
                f"~/.cache/huggingface/hub/models--{model_name.replace('/', '--')}"
            )
            if os.path.exists(cache_dir):
                if all(os.path.exists(os.path.join(cache_dir, f)) for f in required_files):
                    model_path = cache_dir
                    logger.info(f"📦 使用本地reranker模型: {model_path}")
            
            # 如果没有本地模型，使用模型名称（从镜像下载）
            if model_path is None:
                logger.info(f"🌐 从HF镜像加载reranker模型: {model_name}")
                model_path = model_name
            
            self.model = CrossEncoder(model_path, device="cpu")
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
        self.vector_store = self._init_milvus_vector_store()
        self.index = self._load_or_create_index()
        self.reranker = Reranker()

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
            Settings.embed_model = embed_model
            logger.info(f"[INFO] DashScope Embedding loaded successfully, batch size: {embed_model.embed_batch_size}")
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
                    Document.status == DocumentStatus.INDEXED,
                    Document.is_enabled == True
                ).all()
                for doc in docs:
                    meta = {
                        "owner_id": doc.owner_id,
                        "is_global": doc.is_global,
                        "file_name": doc.file_name,
                    }
                    # 以多种 key 存储，提高匹配率
                    doc_meta_map[doc.file_path] = meta
                    doc_meta_map[os.path.abspath(doc.file_path)] = meta
                    doc_meta_map[doc.file_name] = meta
            finally:
                db.close()
        except Exception as e:
            logger.warning(f"加载文档元数据失败，BM25 将使用默认元数据: {e}")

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
                doc.metadata["owner_id"] = meta.get("owner_id", 0)
                doc.metadata["is_global"] = meta.get("is_global", True)

            nodes = self.smart_splitter.split_documents(documents)

            # 添加到 docstore（使用 add_documents 持久化，不写入向量库）
            for node in nodes:
                node.metadata["owner_id"] = node.metadata.get("owner_id", 0)
                node.metadata["is_global"] = node.metadata.get("is_global", True)

            try:
                index.docstore.add_documents(nodes, allow_update=True)
            except Exception:
                # 兜底：直接操作 kvstore
                for node in nodes:
                    index.docstore._kvstore.put(node.id_, node.to_dict())

            logger.info(f"[BM25] docstore 已加载 {len(nodes)} 个节点（来自 {len(files)} 个文件）")
        except Exception as e:
            logger.warning(f"加载 BM25 docstore 失败: {e}")

    def build_index(self, document_path: Optional[str] = None, 
                    owner_id: Optional[int] = None, is_global: bool = False) -> Dict[str, Any]:
        if document_path is None:
            document_path = os.getenv('DOCUMENT_INDEX_PATH', './app/data')

        if not os.path.exists(document_path):
            return {"status": "error", "message": f"路径不存在: {document_path}"}

        files = []
        for ext in ["*.pdf", "*.docx", "*.doc", "*.txt", "*.md"]:
            files.extend(glob.glob(os.path.join(document_path, "**", ext), recursive=True))

        if not files:
            return {"status": "error", "message": "未找到文档文件"}

        reader = SimpleDirectoryReader(
            input_dir=document_path,
            recursive=True,
            file_extractor={".pdf": PDFReader()}
        )

        documents = reader.load_data()

        for doc in documents:
            doc.metadata["owner_id"] = owner_id
            doc.metadata["is_global"] = is_global

        self.index = VectorStoreIndex.from_documents(
            documents=documents,
            vector_store=self.vector_store
        )

        return {
            "status": "success",
            "total_files": len(files),
            "total_documents": len(documents),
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
        
        valid_files = [fp for fp in file_paths if os.path.exists(fp)]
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
                    "created_at": str(os.path.getctime(x))
                }
            )
            
            documents = reader.load_data()
        except Exception as e:
            logger.warning(f"使用 LlamaIndex 读取文件失败，降级为原生方式: {str(e)}")
            documents = self._read_documents_fallback(file_paths, owner_id, is_global)
        
        if not documents:
            return {"status": "error", "message": "未能读取任何文档"}
        
        nodes = self.smart_splitter.split_documents(documents)
        
        for node in nodes:
            node.metadata["owner_id"] = owner_id
            node.metadata["is_global"] = is_global
        
        # 在数据库中记录文档信息
        if db:
            try:
                from app.crud.document_crud import create_document, get_document_by_hash
                from app.models.document import DocumentStatus, DocumentSource
                from app.utils.file_utils import calculate_file_hash, get_file_size
                
                for file_path in valid_files:
                    try:
                        file_hash = calculate_file_hash(file_path)
                        file_size = get_file_size(file_path)
                        file_ext = os.path.splitext(file_path)[1].lower()
                        
                        existing_doc = get_document_by_hash(db, file_hash)
                        if not existing_doc:
                            document = create_document(
                                db=db,
                                file_name=os.path.basename(file_path),
                                file_path=file_path,
                                file_hash=file_hash,
                                file_size=file_size,
                                file_ext=file_ext,
                                owner_id=owner_id,
                                is_global=is_global,
                                source_type=DocumentSource.UPLOAD
                            )
                            if hasattr(self, 'index') and self.index:
                                from app.crud.document_crud import update_document_status
                                update_document_status(db, document.id, DocumentStatus.INDEXED, index_count=0)
                    except Exception as e:
                        logger.warning(f"记录文档到数据库失败 {file_path}: {str(e)}")
            except Exception as e:
                logger.warning(f"数据库记录失败: {str(e)}")
        
        if self.index:
            self.index.insert_nodes(nodes)
        else:
            self.index = VectorStoreIndex(nodes, vector_store=self.vector_store)
        
        # 强制 flush 数据到 Milvus
        self._flush_vector_store()
        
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
                logger.info(
                    f"[AllowedDocs] user_id={user_id}, is_admin={is_admin}, "
                    f"允许 {len(paths)} 个文档: {[os.path.basename(p) for p in paths[:10]]}"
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
                      similarity_threshold: float = 0.7,
                      use_reranker: bool = True,
                      user_id: Optional[int] = None,
                      is_admin: bool = False) -> Dict[str, Any]:
        try:
            # 扩大召回范围到 3 倍，确保短文档不被遗漏
            retrieval_top_k = top_k * 3
            vector_retriever = self.index.as_retriever(similarity_top_k=retrieval_top_k)

            try:
                from llama_index.retrievers.bm25 import BM25Retriever
                bm25_retriever = BM25Retriever.from_defaults(
                    index=self.index,
                    similarity_top_k=retrieval_top_k
                )
                hybrid_retriever = HybridRetriever(vector_retriever, bm25_retriever)
                results = hybrid_retriever.retrieve(query)
            except ImportError:
                results = vector_retriever.retrieve(query)

            # 记录检索到的原始节点（过滤前）
            pre_filter_names = [r.node.metadata.get('file_name', '?') for r in results]
            logger.info(f"[HybridSearch] 原始检索 {len(results)} 个节点: {pre_filter_names[:10]}")

            results = self._filter_nodes_by_user(results, user_id, is_admin)

            post_filter_names = [r.node.metadata.get('file_name', '?') for r in results]
            logger.info(f"[HybridSearch] 权限过滤后 {len(results)} 个节点: {post_filter_names[:10]}")

            if use_reranker and self.reranker.available and results:
                results = self.reranker.rerank(query, results, top_n=top_k * 2)

            chunks = []
            seen_keys = set()

            for source_node in results:
                key = f"{source_node.node.metadata.get('file_name', '')}_{source_node.node.id_}"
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
                "reranker_used": use_reranker and self.reranker.available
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
        self.vector_store.delete_collection()
        self.index = VectorStoreIndex([])

    def rebuild_index(self, db=None) -> Dict[str, Any]:
        """
        重建索引：清空 Milvus 集合 → 重新索引 data/ 目录下所有文件。

        用于清理 Milvus 中的陈旧/孤立条目，确保向量库与磁盘文件一致。
        重建时从数据库读取文档元数据（owner_id, is_global, category_id）。
        """
        logger.info("[RebuildIndex] 开始重建索引...")

        # 1. 清空 Milvus 集合（使用 client.drop_collection）
        collection_name = os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks')
        try:
            if hasattr(self.vector_store, 'client') and self.vector_store.client.has_collection(collection_name):
                self.vector_store.client.drop_collection(collection_name)
                logger.info(f"[RebuildIndex] Milvus 集合 '{collection_name}' 已删除")
            else:
                logger.info("[RebuildIndex] Milvus 集合不存在，跳过删除")
        except Exception as e:
            logger.warning(f"[RebuildIndex] 清空 Milvus 集合失败: {e}")

        # 2. 重新初始化索引
        self.index = VectorStoreIndex.from_vector_store(self.vector_store)

        # 3. 从数据库加载文档元数据
        doc_meta_map = {}
        if db:
            try:
                from app.models.document import Document, DocumentStatus
                from app.models.user import User  # 确保关系映射器能找到 User
                from app.models.category import Category  # 确保关系映射器能找到 Category
                docs = db.query(Document).filter(
                    Document.status == DocumentStatus.INDEXED,
                    Document.is_enabled == True
                ).all()
                for doc in docs:
                    # 以 file_path 和 file_name 两种 key 存储，提高匹配率
                    meta = {
                        "owner_id": doc.owner_id,
                        "is_global": doc.is_global,
                        "file_name": doc.file_name,
                        "category_id": doc.category_id,
                    }
                    doc_meta_map[doc.file_path] = meta
                    doc_meta_map[os.path.abspath(doc.file_path)] = meta
                    doc_meta_map[doc.file_name] = meta
                logger.info(f"[RebuildIndex] 从数据库加载 {len(docs)} 条文档元数据")
            except Exception as e:
                logger.warning(f"[RebuildIndex] 加载数据库元数据失败: {e}")

        # 4. 扫描预设目录和上传目录所有文件
        scan_dirs = []
        data_path = os.getenv('DOCUMENT_INDEX_PATH', './app/data')
        if os.path.exists(data_path):
            scan_dirs.append(data_path)
        upload_dir = os.getenv('UPLOAD_DIR', './app/uploads')
        if os.path.exists(upload_dir) and os.path.abspath(upload_dir) not in [os.path.abspath(d) for d in scan_dirs]:
            scan_dirs.append(upload_dir)

        if not scan_dirs:
            return {"status": "error", "message": "数据目录和上传目录均不存在"}

        files = []
        for scan_dir in scan_dirs:
            for ext in ["*.pdf", "*.docx", "*.doc", "*.txt", "*.md"]:
                files.extend(glob.glob(os.path.join(scan_dir, "**", ext), recursive=True))

        # 去重
        seen = set()
        unique_files = []
        for f in files:
            abs_f = os.path.abspath(f)
            if abs_f not in seen:
                seen.add(abs_f)
                unique_files.append(f)
        files = unique_files

        if not files:
            return {"status": "error", "message": "未找到文档文件"}

        logger.info(f"[RebuildIndex] 找到 {len(files)} 个文件，开始索引...")

        # 5. 逐文件读取并索引
        total_nodes = 0
        indexed_files = 0
        failed_files = 0

        for file_path in files:
            try:
                file_path_norm = os.path.abspath(file_path)
                file_name = os.path.basename(file_path)

                # 查找元数据
                meta = doc_meta_map.get(file_path) or \
                       doc_meta_map.get(file_path_norm) or \
                       doc_meta_map.get(file_name, {})

                owner_id = meta.get("owner_id", 0)
                is_global = meta.get("is_global", True)

                # 读取文件
                reader = SimpleDirectoryReader(input_files=[file_path])
                documents = reader.load_data()

                # 设置元数据
                for doc in documents:
                    doc.metadata["owner_id"] = owner_id
                    doc.metadata["is_global"] = is_global
                    doc.metadata["file_path"] = file_path
                    doc.metadata["file_name"] = file_name
                    if meta.get("category_id"):
                        doc.metadata["category_id"] = meta["category_id"]

                # 分割并插入
                nodes = self.smart_splitter.split_documents(documents)
                for node in nodes:
                    node.metadata["owner_id"] = owner_id
                    node.metadata["is_global"] = is_global
                    node.metadata["file_path"] = file_path
                    node.metadata["file_name"] = file_name

                self.index.insert_nodes(nodes)
                total_nodes += len(nodes)
                indexed_files += 1
                logger.info(f"[RebuildIndex] 已索引: {file_name} ({len(nodes)} 节点, owner={owner_id}, global={is_global})")

            except Exception as e:
                logger.error(f"[RebuildIndex] 索引失败: {file_path}: {e}")
                failed_files += 1

        # 6. 刷新向量库
        self._flush_vector_store()

        # 7. 重建 BM25 docstore
        self._load_docstore_for_bm25(self.index)

        logger.info(f"[RebuildIndex] 重建完成: {indexed_files} 文件成功, {failed_files} 失败, {total_nodes} 节点")

        return {
            "status": "success",
            "total_files": len(files),
            "indexed_files": indexed_files,
            "failed_files": failed_files,
            "total_nodes": total_nodes,
        }

    def delete_user_documents(self, user_id: int):
        if not self.index or not self.vector_store:
            return {"status": "error", "message": "索引未初始化"}
        
        try:
            self.vector_store.delete(
                filter={"owner_id": user_id, "is_global": False}
            )
            return {"status": "success", "message": "用户文档删除成功"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def delete_document_by_path(self, file_path: str):
        """
        根据文件路径删除单个文档（同时清理 Milvus 向量库 + BM25 docstore）

        Args:
            file_path: 文件路径

        Returns:
            删除结果
        """
        if not self.index or not self.vector_store:
            return {"status": "error", "message": "索引未初始化"}

        file_name = os.path.basename(file_path)
        bm25_deleted = 0
        errors = []

        # 1. 从 Milvus 向量库删除
        try:
            self.vector_store.delete(filter={"file_path": file_path})
        except Exception as e:
            errors.append(f"向量库删除失败: {e}")
            logger.warning(f"[DeleteDoc] Milvus 删除失败 (file_path={file_path}): {e}")

        # 2. 从 BM25 docstore 删除（关键：防止删除后 BM25 仍能检索到）
        try:
            docs = self.index.docstore.docs
            nodes_to_delete = []
            for node_id, node in docs.items():
                node_meta = getattr(node, 'metadata', {}) or {}
                node_file_path = node_meta.get("file_path", "")
                node_file_name = node_meta.get("file_name", "")
                # 同时匹配 file_path 和 file_name，提高命中率
                if (node_file_path and node_file_path == file_path) or \
                   (node_file_name and node_file_name == file_name):
                    nodes_to_delete.append(node_id)

            for node_id in nodes_to_delete:
                try:
                    self.index.docstore.delete(node_id)
                    bm25_deleted += 1
                except Exception as e:
                    logger.warning(f"[DeleteDoc] docstore 删除节点失败 {node_id}: {e}")

            if bm25_deleted > 0:
                logger.info(f"[DeleteDoc] 从 BM25 docstore 删除 {bm25_deleted} 个节点 (file={file_name})")
            else:
                logger.info(f"[DeleteDoc] BM25 docstore 中未找到匹配节点 (file={file_name})")
        except Exception as e:
            errors.append(f"docstore删除失败: {e}")
            logger.warning(f"[DeleteDoc] BM25 docstore 清理失败: {e}")

        if errors:
            return {"status": "error", "message": "; ".join(errors)}
        return {"status": "success", "message": f"文档删除成功（清理 {bm25_deleted} 个BM25节点）"}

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
            doc_path = os.getenv('DOCUMENT_INDEX_PATH', './app/data')
            if not os.path.isabs(doc_path):
                # 基准目录为项目根目录 backend/（__file__ 在 backend/app/retrieval/ 下，向上取两层）
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
                doc_path = os.path.join(project_root, doc_path)
            data_path = os.path.abspath(doc_path)

        if not os.path.exists(data_path):
            return {"status": "error", "message": f"数据目录不存在: {data_path}"}

        # 通过数据库检查是否已导入
        if not force and db:
            try:
                from app.crud.document_crud import get_documents_by_hash
                from app.models.document import DocumentStatus
                
                for ext in ["*.pdf", "*.docx", "*.doc", "*.txt", "*.md"]:
                    for file_path in glob.glob(os.path.join(data_path, "**", ext), recursive=True):
                        rel_path = os.path.relpath(file_path, data_path)
                        if "uploads" not in rel_path.split(os.sep):
                            from app.utils.file_utils import calculate_file_hash
                            file_hash = calculate_file_hash(file_path)
                            docs = get_documents_by_hash(db, file_hash)
                            for doc in docs:
                                if doc.source_type == "default" and doc.status == DocumentStatus.INDEXED:
                                    return {"status": "info", "message": "预设文档已存在，跳过导入（使用 force=True 强制重新导入）"}
            except Exception:
                pass

        if not force:
            try:
                if self.index:
                    retriever = self.index.as_retriever(similarity_top_k=100)
                    results = retriever.retrieve("system")
                    for node in results:
                        if node.node.metadata.get("source_type") == "default":
                            return {"status": "info", "message": "预设文档已存在，跳过导入（使用 force=True 强制重新导入）"}
            except Exception:
                pass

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
            return {"status": "info", "message": "未找到需要导入的预设文档"}

        logger.info(f"发现 {len(files)} 个预设文档")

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
                input_files=files,
                file_metadata=file_metadata_func
            )
            
            documents = reader.load_data()
            logger.info(f"成功读取 {len(documents)} 个文档")
        except Exception as e:
            logger.warning(f"使用 LlamaIndex 读取预设文档失败，降级为原生方式: {str(e)}")
            documents = []
            for i, file_path in enumerate(files, 1):
                file_ext = os.path.splitext(file_path)[1].lower()
                logger.info(f"读取文件 ({i}/{len(files)}): {os.path.basename(file_path)}")
                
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

        if not documents:
            return {"status": "error", "message": "未能成功读取任何预设文档"}

        logger.info(f"开始切分文档...")
        nodes = self.smart_splitter.split_documents(documents)
        logger.info(f"切分完成，生成 {len(nodes)} 个节点")
        
        for node in nodes:
            node.metadata["owner_id"] = None
            node.metadata["is_global"] = True
            node.metadata["source_type"] = "default"

        logger.info(f"开始构建索引...")
        if self.index:
            logger.info("插入节点到现有索引...")
            self.index.insert_nodes(nodes)
        else:
            logger.info("创建新索引...")
            self.index = VectorStoreIndex(nodes, vector_store=self.vector_store)
        logger.info("索引构建完成")

        # 强制 flush 数据到 Milvus
        self._flush_vector_store()

        # 在数据库中记录文档信息
        if db:
            try:
                from app.crud.document_crud import create_document, update_document_status
                from app.crud.category_crud import get_or_create_category
                from app.models.document import DocumentStatus, DocumentSource
                from app.utils.file_utils import calculate_file_hash, get_file_size

                for file_path in files:
                    try:
                        file_hash = calculate_file_hash(file_path)
                        file_size = get_file_size(file_path)
                        file_ext = os.path.splitext(file_path)[1].lower()
                        dir_path = os.path.dirname(file_path)
                        category_name = os.path.basename(dir_path)
                        if category_name == os.path.basename(data_path):
                            category_name = ""

                        # 通过分类名称查找或创建 Category，得到 category_id
                        category_id = None
                        if category_name:
                            try:
                                category = get_or_create_category(
                                    db,
                                    name=category_name,
                                    owner_id=None,
                                    is_global=True
                                )
                                category_id = category.id
                            except Exception as cat_err:
                                logger.warning(f"获取/创建分类「{category_name}」失败: {cat_err}")

                        document = create_document(
                            db=db,
                            file_name=os.path.basename(file_path),
                            file_path=file_path,
                            file_hash=file_hash,
                            file_size=file_size,
                            file_ext=file_ext,
                            owner_id=None,
                            is_global=True,
                            source_type=DocumentSource.DEFAULT,
                            category_id=category_id
                        )
                        update_document_status(db, document.id, DocumentStatus.INDEXED, index_count=0)
                    except Exception as e:
                        logger.warning(f"记录文档到数据库失败 {file_path}: {str(e)}")
            except Exception as e:
                logger.warning(f"数据库记录失败: {str(e)}")

        return {
            "status": "success",
            "total_files_found": len(files),
            "total_files_imported": len(documents),
            "total_nodes": len(nodes),
            "collection_name": os.getenv('MILVUS_COLLECTION_NAME', 'enterprise_file_chunks'),
            "is_global": True,
            "source_type": "default"
        }