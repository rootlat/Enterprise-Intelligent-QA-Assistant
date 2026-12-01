<script setup lang="ts">
import { ref, reactive, nextTick, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { useUserStore } from '@/stores/user'
import { streamQuestion, type SSEMessage } from '@/api/qa'
import { logout } from '@/api/auth'
import {
   getConversationList,
   createConversation,
   getConversationDetail,
   deleteConversation,
   type SessionResponse,
   type MessageResponse,
} from '@/api/conversation'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
   Send,
   MessageCircle,
   User,
   Bot,
   Loader2,
   Settings,
   LogOut,
   Plus,
   Trash2,
   ChevronLeft,
   ChevronRight,
   Upload,
} from 'lucide-vue-next'
import { marked } from 'marked'
import DOMPurify from 'dompurify'

// 配置 marked 选项
marked.setOptions({
   breaks: true,
   gfm: true,
})

// Markdown 渲染函数
function renderMarkdown(content: string): string {
   // 修复 LLM 偶发输出孤立 bullet marker 导致的空 <li></li>
   // 例："交流\n- " → 最后一行 bullet 没内容，marked 会渲染成空列表项
   // 在 markdown 层面先清理末尾的孤立 bullet
   let cleaned = content
   // 1. 清理尾部孤立 bullet（`- `、`-`、`* `、`·`、`•` 后无内容）
   cleaned = cleaned.replace(/(\n|\r\n)\s*[-*·•]\s*$/gm, '')
   // 2. 清理表格最后空行（避免多余分隔线）
   // 3. 清理末尾多余空行
   cleaned = cleaned.replace(/\n{3,}/g, '\n\n').trim()

   let html = marked.parse(cleaned) as string
   // 4. marked 渲染后再清理一次空 <li></li>
   html = html.replace(/<li>\s*<\/li>/gi, '')
   // 5. 清理空列表（清完空 li 后可能 <ul><ul></ul>）
   html = html.replace(/<(ul|ol)>\s*<\/(ul|ol)>/gi, '')

   return DOMPurify.sanitize(html)
}

interface ChatMessage {
   id: number
   content: string
   role: 'user' | 'assistant' | 'system'
   timestamp: Date
   loading?: boolean
   _streaming?: boolean
}

const router = useRouter()
const userStore = useUserStore()
const message = ref('')
const messages = ref<ChatMessage[]>([])
const loading = ref(false)
const sessionUuid = ref<string | undefined>(undefined)
const userMenuVisible = ref(false)
const sidebarVisible = ref(true)
const conversations = ref<SessionResponse[]>([])
const loadingConversations = ref(false)
const activeConversationId = ref<string | undefined>(undefined)

// 按会话 UUID 缓存消息，防止切换会话时丢失正在流式生成的回答
const messagesCache = new Map<string, ChatMessage[]>()
// 当前正在流式输出的会话 UUID（用于判断是否需要滚动到底部）
const streamingSessionUuid = ref<string | undefined>(undefined)
// 流式请求序号：避免上一轮请求的收尾逻辑影响新发起的提问
let streamSeq = 0
const activeStreamSeq = ref(0)

let hideTimeout: ReturnType<typeof setTimeout> | null = null
const MENU_HIDE_DELAY = 200
let messageIdCounter = 0

async function loadConversations() {
   loadingConversations.value = true
   try {
      const response = await getConversationList()
      if (response.code === 200) {
         conversations.value = response.data || []
         if (conversations.value.length > 0 && !activeConversationId.value) {
            await selectConversation(conversations.value[0])
         }
         else if (conversations.value.length === 0) {
            await createNewConversation()
         }
      }
   }
   catch (error: any) {
      ElMessage.error(error.response?.data?.error || '加载对话列表失败')
   }
   finally {
      loadingConversations.value = false
   }
}

async function createNewConversation() {
   const currentConversation = conversations.value.find((c) => c.session_uuid === activeConversationId.value)
   if (currentConversation && currentConversation.message_count === 0) {
      await selectConversation(currentConversation)
      return
   }

   try {
      const response = await createConversation()
      if (response.code === 200) {
         const newSession = response.data
         conversations.value.unshift(newSession)
         await selectConversation(newSession)
         ElMessage.success('新建对话成功')
      }
   }
   catch (error: any) {
      ElMessage.error(error.response?.data?.error || '创建对话失败')
   }
}

async function selectConversation(session: SessionResponse) {
   // 切换前，将当前会话消息缓存（保留正在流式生成的回答）
   if (activeConversationId.value && messages.value.length > 0) {
      messagesCache.set(activeConversationId.value, messages.value)
   }

   activeConversationId.value = session.session_uuid
   sessionUuid.value = session.session_uuid

   // 优先从缓存恢复（包含正在流式生成的消息）
   const cached = messagesCache.get(session.session_uuid)
   if (cached) {
      messages.value = cached
      messageIdCounter = Math.max(...messages.value.map((m) => m.id), 0)
      await nextTick()
      await nextTick()
      scrollToBottom()
      return
   }

   // 无缓存，从后端加载
   messages.value = []
   try {
      const response = await getConversationDetail(session.session_uuid)
      if (response.code === 200) {
         const detail = response.data
         if (detail.messages) {
            messages.value = detail.messages.map((msg: MessageResponse) => ({
               id: msg.id,
               content: msg.content,
               role: msg.role === 'user' ? 'user' : 'assistant',
               timestamp: new Date(msg.created_at),
               _streaming: false,
            }))
            messageIdCounter = Math.max(...messages.value.map((m) => m.id), 0)
         }
      }
   }
   catch (error: any) {
      ElMessage.error(error.response?.data?.error || '加载对话失败')
   }

   const currentIndex = conversations.value.findIndex((c) => c.session_uuid === session.session_uuid)
   if (currentIndex > -1) {
      conversations.value[currentIndex].message_count = messages.value.length
   }

   await nextTick()
   await nextTick()
   scrollToBottom()
}

async function deleteConversationItem(session: SessionResponse) {
   await ElMessageBox.confirm(`确定删除对话「${session.title}」？`, '确认删除', {
      confirmButtonText: '确定',
      cancelButtonText: '取消',
      type: 'warning',
   })

   try {
      const response = await deleteConversation(session.session_uuid)
      if (response.code === 200) {
         const index = conversations.value.findIndex((c) => c.session_uuid === session.session_uuid)
         if (index > -1) {
            conversations.value.splice(index, 1)
         }

         if (activeConversationId.value === session.session_uuid) {
            messages.value = []
            sessionUuid.value = undefined
            activeConversationId.value = undefined
            messagesCache.delete(session.session_uuid)

            if (conversations.value.length > 0) {
               await selectConversation(conversations.value[0])
            }
         }

         ElMessage.success('删除成功')
      }
   }
   catch (error: any) {
      if (error !== 'cancel') {
         ElMessage.error(error.response?.data?.error || '删除失败')
      }
   }
}

async function handleSend() {
   if (!message.value.trim() || loading.value) return

   if (!sessionUuid.value) {
      await createNewConversation()
      if (!sessionUuid.value) return
   }

   const userMessage: ChatMessage = {
      id: ++messageIdCounter,
      content: message.value.trim(),
      role: 'user',
      timestamp: new Date(),
   }
   messages.value.push(userMessage)
   message.value = ''
   loading.value = true
   const currentStream = ++streamSeq
   activeStreamSeq.value = currentStream

   const assistantMessage = reactive<ChatMessage>({
      id: ++messageIdCounter,
      content: '',
      role: 'assistant',
      timestamp: new Date(),
      loading: true,
      _streaming: true,   // 标记为流式输出中
   })
   messages.value.push(assistantMessage)

   // 捕获当前会话 UUID，防止切换会话后 SSE 回调更新错误的会话
   const currentSessionUuid = sessionUuid.value
   streamingSessionUuid.value = currentSessionUuid

   const currentIndex = conversations.value.findIndex((c) => c.session_uuid === currentSessionUuid)
   if (currentIndex > -1) {
      conversations.value[currentIndex].message_count += 1
      conversations.value[currentIndex].updated_at = new Date().toISOString()
      const firstMessage = messages.value[0]
      if (firstMessage && firstMessage.role === 'user') {
         conversations.value[currentIndex].title = firstMessage.content.length > 50 ? firstMessage.content.substring(0, 50) + '...' : firstMessage.content
      }
      conversations.value.unshift(conversations.value.splice(currentIndex, 1)[0])
   }

   await nextTick()
   scrollToBottom()

   try {
      let sessionError = false
      await streamQuestion(
         userMessage.content,
         currentSessionUuid,
         // onToken — 通过对象引用直接更新，切换会话后仍写入缓存中的同一对象
         (token: string) => {
            assistantMessage.content += token
            assistantMessage.loading = false
            // 仅当用户还在当前流式会话时才滚动
            if (activeConversationId.value === currentSessionUuid) {
               nextTick(scrollToBottom)
            }
         },
         // onDone
         (newSessionUuid?: string, hasError?: boolean) => {
            assistantMessage._streaming = false
            assistantMessage.loading = false

            if (hasError) {
               sessionError = true
               if (!assistantMessage.content) {
                  assistantMessage.content = '抱歉，生成回答时遇到错误，请重试。'
               }
               streamingSessionUuid.value = undefined
               return
            }

            // 更新 sessionUuid（如果后端创建了新会话）
            if (newSessionUuid && newSessionUuid !== currentSessionUuid) {
               // 迁移缓存：旧 UUID → 新 UUID
               const cached = messagesCache.get(currentSessionUuid)
               if (cached) {
                  messagesCache.delete(currentSessionUuid)
                  messagesCache.set(newSessionUuid, cached)
               }
               // 仅当用户还在当前流式会话时才切换视图
               if (activeConversationId.value === currentSessionUuid) {
                  sessionUuid.value = newSessionUuid
                  activeConversationId.value = newSessionUuid
               }
               streamingSessionUuid.value = undefined
               loadConversations()
            } else {
               const idx = conversations.value.findIndex((c) => c.session_uuid === currentSessionUuid)
               if (idx > -1) {
                  conversations.value[idx].message_count += 1
                  conversations.value[idx].updated_at = new Date().toISOString()
               }
               streamingSessionUuid.value = undefined
            }
         },
         // onMessage — 不再显示系统消息，仅用于内部状态跟踪
         (event: SSEMessage) => {
            // 后端回答正文已输出完毕：立即解锁输入框，校验/纠错在后台继续
            if (event.type === 'answer_complete') {
               if (activeStreamSeq.value === currentStream) {
                  loading.value = false
               }
               return
            }
            // 后端纠错重答：清空当前气泡，避免拼接两段回答
            if (event.type === 'reset') {
               assistantMessage.content = ''
               return
            }
            if (event.type === 'error' && event.message) {
               console.error('[SSE Error]', event.message)
            }
         }
      )

      // 如果流结束但内容为空，显示错误信息
      if (!sessionError && !assistantMessage.content) {
         assistantMessage.content = '抱歉，未能生成回答'
         assistantMessage._streaming = false
      }
   } catch (error: any) {
      console.error('流式请求失败:', error)
      assistantMessage.loading = false
      assistantMessage._streaming = false
      assistantMessage.content = error.message || '网络错误，请重试'
   } finally {
      assistantMessage._streaming = false
      assistantMessage.loading = false
      // 只有最新一轮请求才能重置全局输入状态，避免旧请求收尾影响新提问
      if (activeStreamSeq.value === currentStream) {
         loading.value = false
         streamingSessionUuid.value = undefined
      }
      await nextTick()
      if (activeConversationId.value === currentSessionUuid) {
         scrollToBottom()
      }
   }
}




function scrollToBottom() {
   const container = document.querySelector('.chat-container')
   if (container) {
      container.scrollTop = container.scrollHeight
   }
}

function handleKeydown(event: KeyboardEvent) {
   if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      handleSend()
   }
}

function openUserMenu() {
   if (hideTimeout) {
      clearTimeout(hideTimeout)
      hideTimeout = null
   }
   userMenuVisible.value = true
}

function closeUserMenu() {
   hideTimeout = setTimeout(() => {
      userMenuVisible.value = false
      hideTimeout = null
   }, MENU_HIDE_DELAY)
}

function cancelCloseUserMenu() {
   if (hideTimeout) {
      clearTimeout(hideTimeout)
      hideTimeout = null
   }
}

function goToProfile() {
   userMenuVisible.value = false
   router.push('/profile')
}

async function handleLogout() {
   try {
      await logout()
      userStore.logout()
      ElMessage.success('退出登录成功')
      router.push('/login')
   }
   catch {
      userStore.logout()
      router.push('/login')
   }
}

function toggleSidebar() {
   sidebarVisible.value = !sidebarVisible.value
}

function goToUpload() {
   userMenuVisible.value = false
   router.push('/upload')
}

function formatTime(dateStr: string): string {
   const date = new Date(dateStr)
   const now = new Date()
   const diff = now.getTime() - date.getTime()
   const days = Math.floor(diff / (1000 * 60 * 60 * 24))

   if (days === 0) {
      return date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
   }
   if (days === 1) {
      return '昨天'
   }
   if (days < 7) {
      return `${days}天前`
   }
   return date.toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' })
}

onMounted(() => {
   loadConversations()
})
</script>

<template>
   <div class="chat-layout">
      <header class="chat-header">
         <div class="header-content">
            <div class="sidebar-toggle" @click="toggleSidebar">
               <ChevronLeft v-if="sidebarVisible" :size="20" />
               <ChevronRight v-else :size="20" />
            </div>
            <div class="logo-title">
               <MessageCircle :size="24" class="logo-icon" />
               <h1>企业智能问答助手</h1>
            </div>
            <div class="user-menu-container" @mouseenter="openUserMenu" @mouseleave="closeUserMenu">
               <div class="user-info">
                  <div class="user-avatar">
                     <User :size="20" />
                  </div>
                  <span class="username">{{ userStore.user?.full_name || userStore.user?.username }}</span>
               </div>
               <div v-show="userMenuVisible" class="user-menu" @mouseenter="cancelCloseUserMenu"
                  @mouseleave="closeUserMenu">
                  <button class="menu-item" @click="goToProfile">
                     <Settings :size="16" />
                     <span>修改用户信息</span>
                  </button>
                  <button v-if="userStore.user?.role === 'admin'" class="menu-item" @click="goToUpload">
                     <Upload :size="16" />
                     <span>知识管理</span>
                  </button>
                  <button class="menu-item logout" @click="handleLogout">
                     <LogOut :size="16" />
                     <span>退出登录</span>
                  </button>
               </div>
            </div>
         </div>
      </header>

      <div class="chat-body">
         <aside class="chat-sidebar" :class="{ collapsed: !sidebarVisible }">
            <div class="sidebar-header">
               <h3>对话列表</h3>
               <button class="new-conversation-btn" @click="createNewConversation">
                  <Plus :size="18" />
                  <span>新建对话</span>
               </button>
            </div>

            <div class="conversation-list">
               <div v-if="loadingConversations" class="loading-conversations">
                  <Loader2 :size="18" class="loader" />
                  <span>加载中...</span>
               </div>

               <div v-else-if="conversations.length === 0" class="empty-conversations">
                  <MessageCircle :size="32" />
                  <p>暂无对话</p>
                  <button class="empty-create-btn" @click="createNewConversation">
                     开始新对话
                  </button>
               </div>

               <div v-for="session in conversations" :key="session.session_uuid" class="conversation-item"
                  :class="{ active: activeConversationId === session.session_uuid }"
                  @click="selectConversation(session)">
                  <div class="conversation-info">
                     <h4 class="conversation-title">{{ session.title }}</h4>
                     <div class="conversation-meta">
                        <span class="message-count">{{ session.message_count }} 条消息</span>
                        <span class="update-time">{{ formatTime(session.updated_at) }}</span>
                     </div>
                  </div>
                  <button class="delete-btn" @click.stop="deleteConversationItem(session)">
                     <Trash2 :size="14" />
                  </button>
               </div>
            </div>
         </aside>

         <main class="chat-main">
            <div class="chat-container">
               <div class="message-list">
                  <div v-if="messages.length === 0" class="welcome-message">
                     <div class="welcome-icon">
                        <Bot :size="48" />
                     </div>
                     <h2>欢迎使用企业智能问答助手</h2>
                     <p>请输入您的问题，我将为您提供专业的回答</p>
                  </div>

                  <div v-for="msg in messages" :key="msg.id" class="message-item" :class="msg.role">
                     <!-- ... 头像部分 ... -->
                     <div class="message-content">
                        <div class="message-bubble">
                           <div v-if="msg.loading" class="loading-indicator">
                              <Loader2 :size="20" class="loader" />
                              <span>思考中...</span>
                           </div>
                           <!-- 系统消息 -->
                           <div v-else-if="msg.role === 'system'" class="system-message-text"
                              v-html="renderMarkdown(msg.content)"></div>
                           <!-- 助手消息：根据 _streaming 决定显示方式 -->
                           <div v-else-if="msg.role === 'assistant'">
                              <!-- 流式过程中显示纯文本 -->
                              <div class="message-text markdown-body" v-html="renderMarkdown(msg.content)"></div>
                           </div>
                           <!-- 其他（如用户消息） -->
                           <div v-else class="message-text markdown-body" v-html="renderMarkdown(msg.content)"></div>
                        </div>
                        <div class="message-time">{{ msg.timestamp.toLocaleString() }}</div>
                     </div>
                  </div>

                  <!-- 系统消息已移除 -->
               </div>
            </div>

            <div class="chat-footer">
               <div class="input-wrapper">
                  <textarea v-model="message" placeholder="输入您的问题..." class="message-input" rows="1"
                     @keydown="handleKeydown"></textarea>
                  <button class="send-btn" :disabled="loading || !message.trim()" @click="handleSend">
                     <Send :size="20" />
                  </button>
               </div>
               <div class="hint-text">
                  <span>按 Enter 发送，Shift + Enter 换行</span>
               </div>
            </div>
         </main>
      </div>
   </div>
</template>

<style scoped>
.chat-layout {
   height: 100vh;
   display: flex;
   flex-direction: column;
   background: #f5f7fa;
}

.chat-body {
   flex: 1;
   display: flex;
   overflow: hidden;
}

.chat-header {
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   padding: 16px 24px;
   box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.header-content {
   display: flex;
   align-items: center;
   justify-content: space-between;
   max-width: 1400px;
   margin: 0 auto;
   gap: 16px;
}

.sidebar-toggle {
   display: flex;
   align-items: center;
   justify-content: center;
   width: 36px;
   height: 36px;
   border-radius: 8px;
   cursor: pointer;
   color: white;
   transition: background 0.3s ease;
}

.sidebar-toggle:hover {
   background: rgba(255, 255, 255, 0.1);
}

.logo-title {
   display: flex;
   align-items: center;
   gap: 12px;
   color: white;
   flex: 1;
}

.logo-icon {
   opacity: 0.9;
}

.logo-title h1 {
   font-size: 20px;
   font-weight: 600;
   margin: 0;
}

.user-menu-container {
   position: relative;
   display: flex;
   align-items: center;
   gap: 12px;
   color: white;
   cursor: pointer;
   padding: 4px 16px;
   border-radius: 8px;
   transition: background 0.3s ease;
}

.user-menu-container:hover {
   background: rgba(255, 255, 255, 0.1);
}

.user-info {
   display: flex;
   align-items: center;
   gap: 12px;
}

.user-avatar {
   width: 36px;
   height: 36px;
   background: rgba(255, 255, 255, 0.2);
   border-radius: 50%;
   display: flex;
   align-items: center;
   justify-content: center;
}

.username {
   font-size: 14px;
   font-weight: 500;
}

.user-menu {
   position: absolute;
   top: calc(100% + 4px);
   right: 0;
   background: white;
   border-radius: 8px;
   box-shadow: 0 4px 16px rgba(0, 0, 0, 0.15);
   padding: 4px 0;
   min-width: 160px;
   z-index: 1000;
}

.menu-item {
   display: flex;
   align-items: center;
   gap: 8px;
   width: 100%;
   padding: 10px 16px;
   background: transparent;
   border: none;
   font-size: 14px;
   color: #333;
   cursor: pointer;
   transition: background 0.2s ease;
   text-align: left;
}

.menu-item:hover {
   background: #f5f7fa;
}

.menu-item.logout {
   color: #ff4d4f;
}

.menu-item.logout:hover {
   background: #fff0f0;
}

.chat-sidebar {
   width: 280px;
   background: white;
   border-right: 1px solid #e8e8e8;
   display: flex;
   flex-direction: column;
   transition: width 0.3s ease;
   flex-shrink: 0;
}

.chat-sidebar.collapsed {
   width: 60px;
}

.chat-sidebar.collapsed .sidebar-header h3,
.chat-sidebar.collapsed .new-conversation-btn span,
.chat-sidebar.collapsed .conversation-info,
.chat-sidebar.collapsed .delete-btn,
.chat-sidebar.collapsed .empty-conversations p,
.chat-sidebar.collapsed .empty-create-btn,
.chat-sidebar.collapsed .loading-conversations span {
   display: none;
}

.chat-sidebar.collapsed .sidebar-header {
   padding: 16px;
}

.chat-sidebar.collapsed .new-conversation-btn {
   padding: 10px;
   justify-content: center;
}

.chat-sidebar.collapsed .conversation-item {
   padding: 10px;
   justify-content: center;
}

.sidebar-header {
   padding: 16px;
   border-bottom: 1px solid #e8e8e8;
   display: flex;
   align-items: center;
   justify-content: space-between;
}

.sidebar-header h3 {
   font-size: 16px;
   font-weight: 600;
   margin: 0;
   color: #333;
}

.new-conversation-btn {
   display: flex;
   align-items: center;
   gap: 6px;
   padding: 6px 12px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border: none;
   border-radius: 6px;
   font-size: 13px;
   cursor: pointer;
   transition: all 0.3s ease;
}

.new-conversation-btn:hover {
   transform: translateY(-1px);
   box-shadow: 0 2px 8px rgba(102, 126, 234, 0.4);
}

.conversation-list {
   flex: 1;
   overflow-y: auto;
   padding: 8px;
}

.loading-conversations {
   display: flex;
   align-items: center;
   justify-content: center;
   gap: 8px;
   padding: 40px 0;
   color: #999;
}

.empty-conversations {
   display: flex;
   flex-direction: column;
   align-items: center;
   justify-content: center;
   padding: 60px 20px;
   color: #999;
}

.empty-conversations MessageCircle {
   margin-bottom: 16px;
   opacity: 0.5;
}

.empty-conversations p {
   margin: 0 0 16px 0;
   font-size: 14px;
}

.empty-create-btn {
   padding: 8px 24px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border: none;
   border-radius: 6px;
   font-size: 14px;
   cursor: pointer;
   transition: all 0.3s ease;
}

.empty-create-btn:hover {
   transform: translateY(-1px);
   box-shadow: 0 2px 8px rgba(102, 126, 234, 0.4);
}

.conversation-item {
   display: flex;
   align-items: center;
   justify-content: space-between;
   padding: 12px;
   border-radius: 8px;
   cursor: pointer;
   transition: all 0.2s ease;
   margin-bottom: 4px;
}

.conversation-item:hover {
   background: #f5f7fa;
}

.conversation-item.active {
   background: rgba(102, 126, 234, 0.1);
   border-left: 3px solid #667eea;
}

.conversation-info {
   flex: 1;
   min-width: 0;
}

.conversation-title {
   font-size: 14px;
   font-weight: 500;
   margin: 0 0 6px 0;
   color: #333;
   overflow: hidden;
   text-overflow: ellipsis;
   white-space: nowrap;
}

.conversation-meta {
   display: flex;
   align-items: center;
   gap: 12px;
   font-size: 12px;
   color: #999;
}

.delete-btn {
   display: flex;
   align-items: center;
   justify-content: center;
   width: 28px;
   height: 28px;
   border: none;
   background: transparent;
   border-radius: 6px;
   cursor: pointer;
   color: #999;
   opacity: 0;
   transition: all 0.2s ease;
}

.conversation-item:hover .delete-btn {
   opacity: 1;
}

.delete-btn:hover {
   background: #fff0f0;
   color: #ff4d4f;
}

.chat-main {
   flex: 1;
   display: flex;
   flex-direction: column;
   overflow: hidden;
}

.chat-container {
   flex: 1;
   overflow-y: auto;
   padding: 16px 24px;
}

.message-list {
   max-width: 1400px;
   margin: 0 auto;
   min-height: 100%;
   display: flex;
   flex-direction: column;
}

.welcome-message {
   text-align: center;
   padding: 80px 20px;
   color: #666;
}

.welcome-icon {
   width: 100px;
   height: 100px;
   margin: 0 auto 24px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   border-radius: 50%;
   display: flex;
   align-items: center;
   justify-content: center;
   color: white;
}

.welcome-message h2 {
   font-size: 24px;
   font-weight: 600;
   color: #333;
   margin: 0 0 12px 0;
}

.welcome-message p {
   font-size: 14px;
   margin: 0;
}

.message-item {
   display: flex;
   gap: 12px;
   margin-bottom: 20px;
}

.message-item.user {
   flex-direction: row-reverse;
}

.message-item.user .message-content {
   align-items: flex-end;
}

.message-item.user .message-bubble {
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border-radius: 16px 16px 4px 16px;
}

.message-avatar {
   width: 40px;
   height: 40px;
   border-radius: 50%;
   display: flex;
   align-items: center;
   justify-content: center;
   flex-shrink: 0;
}

.message-item.user .message-avatar {
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
}

.message-item.assistant .message-avatar {
   background: #e8e8e8;
   color: #666;
}

.message-content {
   max-width: 70%;
   display: flex;
   flex-direction: column;
   gap: 6px;
}

.message-bubble {
   padding: 12px 16px;
   background: white;
   border-radius: 16px 16px 16px 4px;
   box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.loading-indicator {
   display: flex;
   align-items: center;
   gap: 8px;
   color: #999;
}

.loader {
   animation: spin 1s linear infinite;
}

@keyframes spin {
   from {
      transform: rotate(0deg);
   }

   to {
      transform: rotate(360deg);
   }
}

.message-text {
   font-size: 14px;
   line-height: 1.6;
   word-break: break-word;
}

/* Markdown 渲染样式 */
.markdown-body {
   color: inherit;
   line-height: 1.7;
   word-break: break-word;
}

.markdown-body :deep(h1),
.markdown-body :deep(h2),
.markdown-body :deep(h3),
.markdown-body :deep(h4),
.markdown-body :deep(h5),
.markdown-body :deep(h6) {
   margin-top: 16px;
   margin-bottom: 10px;
   font-weight: 600;
   line-height: 1.4;
}

.markdown-body :deep(h1) {
   font-size: 1.4em;
   border-bottom: 2px solid rgba(102, 126, 234, 0.15);
   padding-bottom: 6px;
}

.markdown-body :deep(h2) {
   font-size: 1.25em;
   border-bottom: 1px solid rgba(102, 126, 234, 0.1);
   padding-bottom: 4px;
}

.markdown-body :deep(h3) {
   font-size: 1.1em;
}

.markdown-body :deep(p) {
   margin: 8px 0;
}

.markdown-body :deep(strong) {
   font-weight: 600;
   color: #555;
}

.markdown-body :deep(ul),
.markdown-body :deep(ol) {
   margin: 8px 0;
   padding-left: 24px;
}

.markdown-body :deep(ul) {
   list-style: disc;
}

.markdown-body :deep(ol) {
   list-style: decimal;
}

.markdown-body :deep(li) {
   margin: 4px 0;
}

.markdown-body :deep(li > ul),
.markdown-body :deep(li > ol) {
   margin: 4px 0;
}

.markdown-body :deep(hr) {
   border: none;
   border-top: 1px solid #e8e8e8;
   margin: 16px 0;
}

.markdown-body :deep(blockquote) {
   margin: 8px 0;
   padding: 8px 16px;
   border-left: 4px solid #667eea;
   background: rgba(102, 126, 234, 0.05);
   color: #666;
   border-radius: 0 6px 6px 0;
}

.markdown-body :deep(code) {
   padding: 2px 6px;
   background: rgba(0, 0, 0, 0.06);
   border-radius: 4px;
   font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
   font-size: 0.9em;
}

.markdown-body :deep(pre) {
   margin: 12px 0;
   padding: 12px 16px;
   background: #f6f8fa;
   border-radius: 8px;
   overflow-x: auto;
   line-height: 1.5;
}

.markdown-body :deep(pre code) {
   padding: 0;
   background: transparent;
   font-size: 0.85em;
}

.markdown-body :deep(table) {
   margin: 12px 0;
   border-collapse: collapse;
   width: 100%;
   font-size: 0.9em;
}

.markdown-body :deep(table th),
.markdown-body :deep(table td) {
   padding: 8px 12px;
   border: 1px solid #e8e8e8;
   text-align: left;
}

.markdown-body :deep(table th) {
   background: #f6f8fa;
   font-weight: 600;
}

.markdown-body :deep(table tr:nth-child(even)) {
   background: #fafafa;
}

.markdown-body :deep(a) {
   color: #667eea;
   text-decoration: none;
}

.markdown-body :deep(a:hover) {
   text-decoration: underline;
}

.markdown-body :deep(hr) {
   margin: 16px 0;
   border: none;
   border-top: 1px solid #e8e8e8;
}

.markdown-body :deep(img) {
   max-width: 100%;
   height: auto;
   border-radius: 4px;
}

.message-time {
   font-size: 12px;
   color: #999;
}

.chat-footer {
   background: white;
   padding: 16px 24px;
   border-top: 1px solid #e8e8e8;
   box-shadow: 0 -2px 8px rgba(0, 0, 0, 0.05);
}

.input-wrapper {
   max-width: 1400px;
   margin: 0 auto;
   display: flex;
   gap: 12px;
}

.message-input {
   flex: 1;
   padding: 14px 16px;
   border: 1px solid #e8e8e8;
   border-radius: 12px;
   font-size: 14px;
   resize: none;
   outline: none;
   transition: all 0.3s ease;
   min-height: 48px;
   max-height: 150px;
}

.message-input:focus {
   border-color: #667eea;
   box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
}

.message-input::placeholder {
   color: #ccc;
}

.send-btn {
   width: 48px;
   height: 48px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border: none;
   border-radius: 12px;
   cursor: pointer;
   display: flex;
   align-items: center;
   justify-content: center;
   transition: all 0.3s ease;
   flex-shrink: 0;
}

.send-btn:hover:not(:disabled) {
   transform: translateY(-2px);
   box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
}

.send-btn:disabled {
   opacity: 0.5;
   cursor: not-allowed;
}

.hint-text {
   text-align: center;
   margin-top: 8px;
   font-size: 12px;
   color: #999;
}
</style>
