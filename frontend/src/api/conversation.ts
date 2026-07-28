import service from '@/utils/axios'

export interface SessionResponse {
   id: number
   session_uuid: string
   user_id: number
   title: string
   message_count: number
   created_at: string
   updated_at: string
}

export interface MessageResponse {
   id: number
   session_id: number
   role: string
   content: string
   created_at: string
}

export interface ConversationDetail {
   session: SessionResponse
   messages: MessageResponse[]
}

export interface ResponseModel<T = unknown> {
   code: number
   message: string
   data: T
}

export async function getConversationList(
   limit: number = 20,
   offset: number = 0
): Promise<ResponseModel<SessionResponse[]>> {
   return service.get('/conversations', {
      params: { limit, offset },
   })
}

export async function createConversation(
   title?: string
): Promise<ResponseModel<SessionResponse>> {
   return service.post('/conversations', null, {
      params: { title },
   })
}

export async function getConversationDetail(
   sessionUuid: string,
   limit: number = 100,
   offset: number = 0
): Promise<ResponseModel<ConversationDetail>> {
   return service.get(`/conversations/${sessionUuid}`, {
      params: { limit, offset },
   })
}

export async function deleteConversation(
   sessionUuid: string
): Promise<ResponseModel<{ deleted: boolean }>> {
   return service.delete(`/conversations/${sessionUuid}`)
}

export async function getConversationMessages(
   sessionUuid: string,
   limit: number = 100,
   offset: number = 0
): Promise<ResponseModel<MessageResponse[]>> {
   return service.get(`/conversations/${sessionUuid}/messages`, {
      params: { limit, offset },
   })
}
