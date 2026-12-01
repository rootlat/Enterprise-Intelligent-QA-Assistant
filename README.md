# 企业智能问答助手

Enterprise Intelligent Q&A Assistant —— 基于 RAG（检索增强生成）和 LangGraph 工作流的企业级智能问答系统。

## 项目简介

本项目是一个企业级智能问答助手，采用 RAG 架构结合 LangGraph 多智能体工作流，支持文档检索问答、工具调用（MCP 协议）、流式输出等功能。系统包含完整的前后端实现，支持多用户权限管理、文档上传与分类管理。

### 核心特性

- **RAG 检索增强生成**: 向量检索 + BM25 关键词检索 + 加权 RRF 融合，可选 Reranker 重排
- **LangGraph 工作流**: chat / simple / retrieval / complex / tool 多路径协作
- **模型分级**: 普通问题使用 `qwen-plus`，复杂问题使用 `qwen3.8-max`，辅助任务使用 `qwen-flash`
- **MCP 工具调用**: 支持 Model Context Protocol，可扩展外部工具（如地图查询、时间查询等）
- **流式输出**: SSE Token 流式返回，工作流只执行一次，最终状态可复用
- **启动预热**: 启动阶段初始化 Embedding、Milvus 和 BM25，避免首次检索冷加载
- **权限管理**: JWT 认证 + RBAC 角色控制（普通用户 / 管理员）
- **文档生命周期**: 支持增量导入、幂等重建、Milvus/BM25/文件/MySQL 同步清理
- **多用户隔离**: 用户文档权限隔离，管理员可管理所有文档
- **会话记忆**: Redis 消息缓存 + 快模型增量摘要

## 技术栈

### 后端

| 组件 | 技术 |
|------|------|
| Web 框架 | FastAPI |
| 工作流引擎 | LangGraph |
| LLM 框架 | LangChain |
| 向量数据库 | Milvus |
| 关系数据库 | MySQL |
| 缓存 | Redis |
| 文档索引 | LlamaIndex |
| LLM | 阿里云通义千问 (DashScope) |
| 模型分级 | `qwen-plus`（普通回答）、`qwen3.8-max`（复杂问题）、`qwen-flash`（分类/验证/摘要） |
| 嵌入模型 | text-embedding-v4 (DashScope) |
| 重排序模型 | 可选 `BAAI/bge-reranker-base`，默认关闭 |
| 工具协议 | MCP (Model Context Protocol) |

### 前端

| 组件 | 技术 |
|------|------|
| 框架 | Vue 3 (Composition API + `<script setup>`) |
| 语言 | TypeScript |
| 构建工具 | Vite 5 |
| UI 组件库 | Element Plus |
| 状态管理 | Pinia |
| 路由 | Vue Router 4 |
| HTTP 客户端 | Axios |
| Markdown 渲染 | marked + DOMPurify |
| 图标 | Lucide Icons |

## 系统架构

```text
用户提问
  ↓
Supervisor（任务分类）
  ├─ chat / simple ───────────────→ QAAgent ───────────────→ Synthesizer
  ├─ retrieval / complex ─────────→ Retriever → QAAgent
  │                                              ↓
  │                                Validator ─┬─→ Synthesizer
  │                                           └─→ Corrector → Validator
  └─ tool ────────────────────────→ ToolAgent → ToolSynthesizer
                                                     ↓
                                                Synthesizer
                                                     ↓
                                                SSE 输出
```

### 工作流节点说明

| 节点 | 职责 |
|------|------|
| Supervisor | 分类为 `chat/simple/retrieval/complex/tool` |
| Retriever | 向量 + BM25 混合检索、权限过滤、可选重排 |
| QAAgent | 基于上下文生成回答；普通问题使用 `qwen-plus`，复杂问题使用 `qwen3.8-max` |
| Validator | 验证回答依据和置信度；chat/simple 不验证 |
| Corrector | 修正不合格回答，默认最多 2 次，由 `MAX_CORRECTION_ATTEMPTS` 控制 |
| ToolAgent | 调用 MCP 工具获取外部信息 |
| ToolSynthesizer | 合成工具调用结果 |
| Synthesizer | 从最终状态提取答案，不重复调用回答模型 |

## 快速开始

### 环境要求

- Python >= 3.10
- Node.js >= 18
- MySQL >= 8.0
- Redis >= 6.0
- Milvus >= 2.3

### 1. 克隆项目

```bash
git clone <repository-url>
cd Enterprise-Intelligent-QA-Assistant
```

### 2. 后端配置

```bash
cd backend

# 创建虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 复制环境变量模板并修改配置
copy .env.example .env
# Linux/macOS: cp .env.example .env
# 编辑 .env 文件，填入你的 API Key、数据库密码等配置
```

**必须配置的环境变量：**

| 变量 | 说明 |
|------|------|
| `LLM_API_KEY` | 阿里云 DashScope API Key |
| `MYSQL_PASSWORD` | MySQL 数据库密码 |
| `JWT_SECRET_KEY` | JWT 签名密钥（请生成随机字符串） |
| `ADMIN_PASSWORD` | 默认管理员密码（首次启动自动创建） |
| `LLM_MODEL_NAME` | 普通回答模型，默认 `qwen-plus` |
| `COMPLEX_LLM_MODEL_NAME` | 复杂问题模型，默认 `qwen3.8-max` |
| `FAST_LLM_MODEL_NAME` | 分类、验证、纠错、摘要快模型，默认 `qwen-flash` |
| `PREWARM_INDEX_ON_STARTUP` | 是否在启动阶段预热索引和 BM25，默认 `true` |

### 3. 启动基础设施服务

```bash
# 启动 MySQL 并创建数据库
mysql -u root -p -e "CREATE DATABASE enterprise_rag_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"

# 启动 Redis
redis-server

# 启动 Milvus（建议使用 Docker）
# 参考: https://milvus.io/docs/install_standalone-docker.md
```

### 4. 启动后端

```bash
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

首次启动会自动：

- 创建数据库表
- 执行版本化数据库迁移
- 创建默认管理员账号
- 预热 Embedding、Milvus 和 BM25 docstore
- 增量导入 `app/data/` 目录下的预设文档

启用 `PREWARM_INDEX_ON_STARTUP=true` 时，启动会比原先多约 15–25 秒，但应用开始接收请求后，首次检索不需要再次冷加载索引。

默认模型配置：

```env
LLM_MODEL_NAME=qwen-plus
LLM_MAX_TOKENS=1024
COMPLEX_LLM_MODEL_NAME=qwen3.8-max
COMPLEX_LLM_MAX_TOKENS=2048
FAST_LLM_MODEL_NAME=qwen-flash
FAST_LLM_MAX_TOKENS=512
```

### 5. 启动前端

```bash
cd frontend
npm install
npm run dev
```

前端默认运行在 `http://localhost:5173`，API 请求通过 Vite 代理转发到后端 `http://127.0.0.1:8000`。

### 6. 访问系统

- 前端界面: http://localhost:5173
- API 文档 (Swagger): http://localhost:8000/docs
- API 文档 (ReDoc): http://localhost:8000/redoc

## 项目结构

```
Enterprise-Intelligent-QA-Assistant/
├── backend/                        # 后端
│   ├── app/
│   │   ├── agent/                  # LangGraph 工作流
│   │   │   ├── nodes/              # 工作流节点（每个节点独立 .py 文件）
│   │   │   │   ├── base.py         # 节点基类
│   │   │   │   ├── supervisor.py   # 任务分类节点
│   │   │   │   ├── retriever.py    # 检索节点
│   │   │   │   ├── qa_agent.py     # 问答生成节点
│   │   │   │   ├── validator.py    # 验证节点
│   │   │   │   ├── corrector.py    # 修正节点
│   │   │   │   ├── tool_agent.py   # 工具调用节点
│   │   │   │   ├── tool_synthesizer.py  # 工具合成节点
│   │   │   │   └── synthesizer.py  # 最终合成节点
│   │   │   ├── state.py            # 工作流状态定义
│   │   │   └── workflow.py         # 工作流编排
│   │   ├── core/                   # 核心基础设施
│   │   │   ├── database.py         # MySQL 连接
│   │   │   ├── migrations.py       # 版本化数据库迁移
│   │   │   └── redis.py            # Redis 连接
│   │   ├── crud/                   # 数据访问层
│   │   ├── data/                   # 预设知识库文档（按分类组织）
│   │   ├── dependencies/           # FastAPI 依赖注入（认证等）
│   │   ├── mcp/                    # MCP 工具集成
│   │   │   ├── client.py           # MCP 客户端管理器
│   │   │   ├── mcp.json            # MCP 服务配置
│   │   │   └── tools/              # 自定义 MCP 工具
│   │   ├── prompts/                # Prompt 模板（YAML，按节点拆分）
│   │   ├── retrieval/              # 检索与索引管理
│   │   │   └── index_manager.py    # 索引管理器（Milvus + BM25 + Reranker）
│   │   ├── routers/                # API 路由
│   │   │   ├── auth.py             # 认证接口
│   │   │   ├── qa.py               # 问答接口
│   │   │   └── conversation.py     # 会话接口
│   │   ├── services/               # 业务逻辑层
│   │   ├── utils/                  # 工具函数
│   │   │   ├── logger.py           # 日志配置
│   │   │   ├── file_utils.py       # 文件处理工具
│   │   │   └── exception_handlers.py  # 异常处理
│   │   ├── logs/                   # 系统日志（按天滚动，自动生成）
│   │   ├── clear_milvus.py         # 向量库清理脚本
│   │   └── main.py                 # 应用入口
│   ├── .env.example                # 环境变量模板
│   ├── requirements.txt            # Python 依赖
│   ├── requirements-dev.txt        # 测试依赖
│   ├── pytest.ini                  # Pytest 配置
│   ├── tests/                      # 关键链路测试
│   └── 项目架构与流程详解.md        # 后端架构与流程文档
├── frontend/                       # 前端
│   ├── src/
│   │   ├── api/                    # API 接口封装
│   │   │   ├── auth.ts             # 认证接口
│   │   │   ├── conversation.ts     # 会话接口
│   │   │   └── qa.ts               # 问答接口
│   │   ├── router/                 # 路由配置（含权限守卫）
│   │   ├── stores/                 # Pinia 状态管理
│   │   ├── utils/
│   │   │   └── axios.ts            # Axios 实例（含 Token 自动刷新）
│   │   ├── views/                  # 页面组件
│   │   │   ├── Chat.vue            # 问答界面（SSE 流式 + Markdown 渲染）
│   │   │   ├── Login.vue           # 登录页
│   │   │   ├── Register.vue        # 注册页
│   │   │   ├── Profile.vue         # 个人中心
│   │   │   └── Upload.vue          # 文档管理（管理员）
│   │   ├── App.vue                 # 根组件
│   │   └── main.ts                 # 应用入口
│   ├── package.json
│   └── vite.config.ts              # Vite 配置（含 API 代理）
├── README.md                       # 项目总览（本文件）
└── .gitignore
```

## API 接口列表

### 认证接口

| 方法 | 路径 | 说明 | 权限 |
|------|------|------|------|
| POST | `/api/auth/register` | 用户注册 | 公开 |
| POST | `/api/auth/login` | 用户登录 | 公开 |
| POST | `/api/auth/refresh` | 刷新 Access Token | 公开 |
| GET | `/api/auth/me` | 获取当前用户信息 | 登录 |
| PUT | `/api/auth/me` | 更新用户信息 | 登录 |
| DELETE | `/api/auth/me` | 删除当前账号 | 登录 |
| POST | `/api/auth/logout` | 退出登录 | 登录 |
| GET | `/api/auth/users/{user_id}` | 获取指定用户 | 管理员 |

Refresh 接口使用 JSON：

```json
{
  "refresh_token": "..."
}
```

### 问答接口

| 方法 | 路径 | 说明 | 权限 |
|------|------|------|------|
| POST | `/api/qa/ask` | 问答（完整返回） | 登录 |
| GET | `/api/qa/ask/stream` | 流式问答（SSE 打字机效果） | 登录 |
| POST | `/api/qa/upload` | 上传文档 | 管理员 |
| GET | `/api/qa/documents` | 获取文档列表 | 登录 |
| GET | `/api/qa/documents/{id}` | 获取文档详情 | 登录 |
| DELETE | `/api/qa/documents/{id}` | 删除文档 | 文档所有者/管理员 |
| POST | `/api/qa/documents/delete` | 删除当前用户全部私有文档 | 登录 |
| PUT | `/api/qa/documents/{id}/category` | 更新文档分类 | 管理员 |
| POST | `/api/qa/documents/{id}/toggle-enabled` | 启用/禁用文档 | 管理员 |

### 索引管理接口

| 方法 | 路径 | 说明 | 权限 |
|------|------|------|------|
| POST | `/api/qa/index/build` | 构建索引（仅允许数据/上传目录） | 管理员 |
| GET | `/api/qa/index/stats` | 获取索引统计 | 登录 |
| POST | `/api/qa/index/delete` | 删除索引 | 管理员 |
| POST | `/api/qa/index/rebuild` | 重建索引 | 管理员 |
| POST | `/api/qa/index/import-defaults` | 导入预设文档 | 管理员 |

### 分类管理接口

| 方法 | 路径 | 说明 | 权限 |
|------|------|------|------|
| GET | `/api/qa/documents/categories` | 获取分类列表 | 登录 |
| POST | `/api/qa/documents/categories` | 创建分类 | 管理员 |
| PUT | `/api/qa/documents/categories/{id}` | 更新分类 | 管理员 |
| DELETE | `/api/qa/documents/categories/{id}` | 删除分类 | 管理员 |

### 会话接口

| 方法 | 路径 | 说明 | 权限 |
|------|------|------|------|
| GET | `/api/conversations` | 获取会话列表 | 登录 |
| POST | `/api/conversations` | 创建会话 | 登录 |
| GET | `/api/conversations/{uuid}` | 获取会话详情 | 会话所有者 |
| DELETE | `/api/conversations/{uuid}` | 删除会话 | 会话所有者 |
| GET | `/api/conversations/{uuid}/messages` | 获取会话消息 | 会话所有者 |

### 工具接口

| 方法 | 路径 | 说明 | 权限 |
|------|------|------|------|
| GET | `/api/qa/tools/list` | 列出可用 MCP 工具 | 登录 |

> 完整的交互式 API 文档请访问 `http://localhost:8000/docs`（Swagger UI）或 `http://localhost:8000/redoc`（ReDoc）。

## 默认账号

首次启动时自动创建管理员账号，可通过环境变量配置：

| 字段 | 环境变量 | 默认值 |
|------|----------|--------|
| 用户名 | `ADMIN_USERNAME` | admin |
| 邮箱 | `ADMIN_EMAIL` | admin@example.com |
| 密码 | `ADMIN_PASSWORD` | please-change-me |

> **安全提示**: 请在首次登录后立即修改管理员密码。

## 开发说明

### 数据库迁移与测试

应用启动时自动执行版本化迁移，迁移记录保存在 `schema_migrations` 表：

```bash
cd backend
python -m app.core.migrations
```

安装开发依赖并运行关键链路测试：

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
```

当前测试覆盖问答、认证刷新、SSE 单次执行、模型分级、增量摘要、文档生命周期、路径权限、数据库迁移和启动预热。

### 启动预热

```env
PREWARM_INDEX_ON_STARTUP=true
STRICT_STARTUP_CHECK=false
```

- `PREWARM_INDEX_ON_STARTUP=true`：应用开始接收请求前加载 Embedding、Milvus 和 BM25。
- `STRICT_STARTUP_CHECK=false`：Milvus 不可用时记录告警并继续启动。
- IndexManager 使用线程锁初始化，启动任务和请求不会重复加载索引。

### SSE 与会话记忆

- `/api/qa/ask/stream` 使用 SSE 返回 Token。
- 工作流只执行一次，没有 Token 事件时直接复用最终状态，不会二次重跑。
- `answer_complete` 在验证和纠错完成后发送。
- 最近对话保留 10 条；更早消息由 `qwen-flash` 生成摘要并缓存在 Redis。
- 摘要使用 `up_to_id` 增量更新，避免每轮重新摘要全部历史。

### 日志

系统日志存储在 `backend/app/logs/` 目录，每天一个文件，文件名格式为 `app-YYYY-MM-DD.log`（如 `app-2026-07-28.log`），保留 30 天，UTF-8 编码。

- 控制台输出 INFO 及以上级别
- 文件记录 DEBUG 及以上全量日志
- 跨天自动切换新文件，超期日志自动清理

### 向量库清理

如需重置向量数据库和上传文件：

```bash
cd backend
python app/clear_milvus.py            # 交互式清理（需确认）
python app/clear_milvus.py --force    # 强制清理（无确认提示）
```

该脚本会清空：Milvus 集合数据、MySQL 文档记录、本地上传文件。

### MCP 工具扩展

1. 在 `backend/app/mcp/mcp.json` 中配置 MCP 服务
2. 在 `backend/app/mcp/tools/` 目录下添加自定义工具脚本
3. 重启后端服务，工具会自动加载

### Prompt 管理

Prompt 模板按节点拆分，独立存放在 `backend/app/prompts/` 目录下（YAML 格式），通过 `loader.py` 统一加载。

### 文档处理

- **支持格式**: PDF、DOCX、DOC、TXT、Markdown
- **切分策略**: SmartParagraphSplitter（段落优先 → 句子切分 → 滑动窗口重叠）
- **去重机制**: 基于 MD5 内容哈希去重
- **权限隔离**: 全局文档所有用户可见，用户上传文档仅本人和管理员可见
- **稳定文档 ID**: 每个文件使用内容哈希生成 `doc:<md5>`
- **增量导入**: 哈希未变化时跳过，`force=true` 时重新索引
- **删除一致性**: 依次清理 Milvus、BM25、本地文件和 MySQL
- **重建一致性**: 管理员重建时清除旧集合并以 MySQL 与允许目录重新构建

### 前端开发

```bash
cd frontend
npm run dev      # 开发模式（热更新）
npm run build    # 生产构建
npm run preview  # 预览生产构建
```

开发模式下 API 请求通过 Vite 代理转发到后端，配置见 `vite.config.ts`。

## 许可证

本项目仅供学习和参考使用。
