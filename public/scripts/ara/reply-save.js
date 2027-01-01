/** The last reply of the chat, for "Correct a stat": it's corrected with lines of results in its text */
import { chat, getCurrentChatId, isGenerating, saveChatConditional, syncMesToSwipe, updateMessageBlock } from '../../script.js';
import { eventSource, event_types } from '../events.js';

/** `{ id, text, chat_id }`, or null if the AI didn't write one yet */
export function replyGetLast() {
    const id = chat.findLastIndex(({ is_user, is_system }) => !is_user && !is_system);
    return id < 0 ? null : { id, text: chat[id].mes, chat_id: getCurrentChatId() };
}

/** Changes the text of a reply, if it's still the same one */
export async function replySave({ id, text, chat_id }, textNew) {
    if (isGenerating()) {
        throw new Error('Wait for the reply to end first');
    }
    const message = chat[id];
    if (chat_id !== getCurrentChatId() || message?.mes !== text) {
        throw new Error('The reply changed since then. Open this again');
    }
    message.mes = textNew;
    await eventSource.emit(event_types.MESSAGE_EDITED, id);
    syncMesToSwipe(id);
    updateMessageBlock(id, message);
    await eventSource.emit(event_types.MESSAGE_UPDATED, id);
    await saveChatConditional();
}
