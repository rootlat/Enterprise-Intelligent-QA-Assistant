import service from '@/utils/axios'

export interface ResponseModel<T = unknown> {
   code: number
   message: string
   data: T
}

export interface UploadResult {
   file_name: string
   status: 'success' | 'failed' | 'skipped' | 'error'
   message?: string
   document_id?: number
   file_size?: string
   index_count?: number
   duplicate_id?: number
   duplicate_file?: string
}

export interface UploadSummary {
   total: number
   uploaded: number
   skipped: number
   failed: number
}

export interface Document {
   id: number
   file_name: string
   file_path: string
   file_hash: string
   file_size: number
   file_size_formatted: string
   file_ext: string
   owner_id: number
   is_global: boolean
   status: 'uploaded' | 'indexing' | 'indexed' | 'failed'
   source_type: 'upload' | 'default'
   category_id: number | null
   category_name: string | null
   is_enabled: boolean
   index_count: number
   error_message?: string
   created_at: string
   updated_at: string
}

export interface DocumentsStats {
   total: number
   uploaded: number
   indexing: number
   indexed: number
   failed: number
   global?: number
   personal?: number
   enabled?: number
   disabled?: number
}

export interface DocumentsResponse {
   documents: Document[]
   stats: DocumentsStats
}

export interface Category {
   id: number
   name: string
   description?: string | null
   owner_id: number | null
   is_global: boolean
   document_count?: number
   created_at: string
   updated_at: string
}

export interface CategoriesResponse {
   categories: Category[]
}

export interface QAResponse {
   final_response?: string
   user_query: string
   task_type: string
   retrieval_result?: any
   qa_answer?: string
   validation_result?: any
   requires_human_review: boolean
   execution_history?: any[]
   session_uuid?: string
}

export async function askQuestion(query: string, sessionUuid?: string): Promise<ResponseModel<QAResponse>> {
   return service.post('/qa/ask', {
      query,
      session_uuid: sessionUuid,
   })
}

export interface SSEMessage {
   type: 'start' | 'session_created' | 'phase' | 'context_loaded' | 'info' | 'token' | 'reset' | 'done' | 'error' | 'node_executed' | 'diagnostic' | 'answer_complete'
   content?: string
   message?: string
   phase?: string
   chunk_count?: number
   session_uuid?: string
   has_error?: boolean
   response_length?: number
   node?: string
   tool_count?: number
   suggestion?: string
}

/**
 * 流式问答接口，通过 EventSource 接收 SSE 事件
 */
export async function streamQuestion(
   query: string,
   sessionUuid?: string,
   onToken?: (token: string) => void,
   onDone?: (sessionUuid?: string, error?: boolean) => void,
   onMessage?: (event: SSEMessage) => void
): Promise<string> {
   const userStore = (await import('@/stores/user')).useUserStore()
   const token = userStore.token || ''
   
   const url = `/api/qa/ask/stream?query=${encodeURIComponent(query)}${sessionUuid ? '&session_uuid=' + encodeURIComponent(sessionUuid) : ''}`
   
   const response = await fetch(url, {
      method: 'GET',
      headers: {
         'Authorization': `Bearer ${token}`,
         'Accept': 'text/event-stream',
      },
   })
   
   if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`)
   }
   
   const reader = response.body?.getReader()
   if (!reader) {
      throw new Error('无法读取响应流')
   }
   
   const decoder = new TextDecoder()
   let buffer = ''
   let fullResponse = ''
   let doneReceived = false
   let latestSessionUuid = sessionUuid || undefined
   let hasError = false

   try {
      while (true) {
         const { done, value } = await reader.read()

         if (done) break

         buffer += decoder.decode(value, { stream: true })

         // 按行分割处理 SSE 数据
         const lines = buffer.split('\n')
         buffer = lines.pop() || ''  // 最后一条可能不完整，保留到下一次

         for (const line of lines) {
            if (line.startsWith('data: ')) {
               const dataStr = line.slice(6)

               // 跳过 [DONE] 标记
               if (dataStr === '[DONE]') {
                  doneReceived = true
                  continue
               }

               try {
                  const event: SSEMessage = JSON.parse(dataStr)

                  if (onMessage) onMessage(event)

                  // 跟踪 session_uuid
                  if (event.session_uuid) {
                     latestSessionUuid = event.session_uuid
                  }

                  // 跟踪错误状态
                  if (event.type === 'error') {
                     hasError = true
                  }

                  // 纠错重答：丢弃已累积的初版回答
                  if (event.type === 'reset') {
                     fullResponse = ''
                  }

                  if (event.type === 'token' && event.content) {
                     fullResponse += event.content
                     if (onToken) onToken(event.content)
                  }
               } catch {
                  // 忽略无法解析的数据
               }
            }
         }
      }

      // 处理剩余 buffer
      if (buffer.trim()) {
         const lines = buffer.split('\n')
         for (const line of lines) {
            if (line.startsWith('data: ')) {
               const dataStr = line.slice(6)
               if (dataStr === '[DONE]') {
                  doneReceived = true
                  break
               }
               try {
                  const event: SSEMessage = JSON.parse(dataStr)
                  if (onMessage) onMessage(event)
                  if (event.session_uuid) {
                     latestSessionUuid = event.session_uuid
                  }
                  if (event.type === 'error') {
                     hasError = true
                  }
                  if (event.type === 'reset') {
                     fullResponse = ''
                  }
                  if (event.type === 'token' && event.content) {
                     fullResponse += event.content
                     if (onToken) onToken(event.content)
                  }
               } catch { /* skip */ }
            }
         }
      }

   } finally {
      reader.releaseLock()
   }

   if (onDone) {
      onDone(latestSessionUuid, hasError || !doneReceived)
   }

   return fullResponse
}

export async function buildIndex(documentPath?: string, isGlobal?: boolean): Promise<ResponseModel<Record<string, unknown>>> {
   return service.post('/qa/index/build', null, {
      params: {
         document_path: documentPath,
         is_global: isGlobal,
      },
   })
}

export interface IndexStats {
   total_documents: number
   total_chunks: number
   index_size: number
   collection_name: string
   dimension: number
}

export interface ToolInfo {
   name: string
   description: string
   parameters?: Record<string, any>
}

export interface ToolsResponse {
   tools: ToolInfo[]
}

export async function getIndexStats(): Promise<ResponseModel<IndexStats>> {
   return service.get('/qa/index/stats')
}

export async function deleteIndex(): Promise<ResponseModel<Record<string, unknown>>> {
   return service.post('/qa/index/delete')
}

export async function listTools(): Promise<ResponseModel<ToolsResponse>> {
   return service.get('/qa/tools/list')
}

export async function uploadDocuments(
   files: File[],
   isGlobal: boolean = false,
   categoryId?: number | null
): Promise<ResponseModel<{ results: UploadResult[]; summary: UploadSummary }>> {
   const formData = new FormData()
   files.forEach((file) => {
      formData.append('files', file)
   })
   // 将空字符串/null 统一转为 undefined（不发送该参数），后端默认为未分类
   const safeCategoryId = (categoryId === null || categoryId === undefined || String(categoryId) === '' || Number.isNaN(Number(categoryId)))
      ? undefined
      : Number(categoryId)
   return service.post('/qa/upload', formData, {
      headers: {
         'Content-Type': 'multipart/form-data',
      },
      params: {
         is_global: isGlobal,
         category_id: safeCategoryId,
      },
   })
}

export async function listDocuments(
   status?: string,
   sourceType?: string,
   categoryId?: number | null,
   isEnabled?: boolean | null,
   search?: string
): Promise<ResponseModel<DocumentsResponse>> {
   const safeCategoryId = (categoryId === null || categoryId === undefined || String(categoryId) === '' || Number.isNaN(Number(categoryId)))
      ? undefined
      : Number(categoryId)
   return service.get('/qa/documents', {
      params: {
         status,
         source_type: sourceType,
         category_id: safeCategoryId,
         is_enabled: isEnabled ?? undefined,
         search: search?.trim() || undefined,
      },
   })
}

export async function getDocument(documentId: number): Promise<ResponseModel<Document>> {
   return service.get(`/qa/documents/${documentId}`)
}

export async function deleteDocument(documentId: number): Promise<ResponseModel<Record<string, unknown>>> {
   return service.delete(`/qa/documents/${documentId}`)
}

export async function deleteUserDocuments(): Promise<ResponseModel<Record<string, unknown>>> {
   return service.post('/qa/documents/delete')
}

export async function toggleDocumentEnabled(documentId: number): Promise<ResponseModel<{ id: number; is_enabled: boolean }>> {
   return service.post(`/qa/documents/${documentId}/toggle-enabled`)
}

export async function updateDocumentCategory(
   documentId: number,
   categoryId: number | null
): Promise<ResponseModel<Document>> {
   return service.put(`/qa/documents/${documentId}/category`, {
      category_id: categoryId,
   })
}

export async function getDocumentCategories(): Promise<ResponseModel<CategoriesResponse>> {
   return service.get('/qa/documents/categories')
}

export async function createCategory(
   name: string,
   description?: string
): Promise<ResponseModel<Category>> {
   return service.post('/qa/documents/categories', {
      name,
      description,
   })
}

export async function updateCategory(
   categoryId: number,
   name?: string,
   description?: string
): Promise<ResponseModel<Category>> {
   return service.put(`/qa/documents/categories/${categoryId}`, {
      name,
      description,
   })
}

export async function deleteCategory(
   categoryId: number,
   reassignTo?: number | null
): Promise<ResponseModel<Record<string, unknown>>> {
   return service.delete(`/qa/documents/categories/${categoryId}`, {
      params: {
         reassign_to: reassignTo ?? undefined,
      },
   })
}

export async function importDefaultDocuments(force: boolean = false): Promise<ResponseModel<Record<string, unknown>>> {
   return service.post('/qa/index/import-defaults', null, {
      params: {
         force,
      },
   })
}
