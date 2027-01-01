/**
 * The id of each chat, for the game server. The name of a chat isn't enough: it can change, and two characters can have chats with the same one.
 * It's in the metadata of the chat, in its file. A branch, a checkpoint or an imported file is a copy, and has the id of the other chat in it.
 * So the id is saved with the name and the owner that it was made for. If they aren't the ones of this chat, it's a copy or it was renamed.
 */
import { characters, chat_metadata, getCurrentChatId, getRequestHeaders, this_chid } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { groups, selected_group } from '../group-chats.js';
import { getStringHash } from '../utils.js';
import { logError } from './log.js';
import { rpgIsOn } from './player-config.js';

/** In `chat_metadata`: `{ uid, name, owner, from }`. `from` is `[{ uid, name }]`, the chat that it was copied from, and then the one of that */
const FIELD = 'ara_chat';
const SOURCES_MAX = 10;
const NAME_LENGTH = 60;

/** The ones of the chats that were opened, by name. A summary can end after the player goes to another chat */
const identities = new Map();
/** The ones that are being found out */
const pending = new Map();

const ownerGetOpen = () => selected_group ? `group:${selected_group}` : characters[this_chid]?.avatar ?? '';

/** It starts with the name, so the files and the logs of the server can be recognized. The same chat always gets the same one, until it's saved */
function uidCreate({ name, owner, integrity }) {
    const text = JSON.stringify([name, owner, integrity]);
    return `${name.slice(0, NAME_LENGTH).trim()} ${getStringHash(text).toString(36)}${getStringHash(text, 1).toString(36)}`;
}

/** If there's still a chat with this name */
async function chatExists(owner, name) {
    if (owner.startsWith('group:')) {
        return Boolean(groups.find(({ id }) => `group:${id}` === owner)?.chats?.includes(name));
    }
    const response = await fetch('/api/characters/chats', { method: 'POST', headers: getRequestHeaders(), body: JSON.stringify({ avatar_url: owner, simple: true }) });
    if (!response.ok) {
        throw new Error('SillyTavern can\'t say which chats there are');
    }
    const files = await response.json();
    // Without the folder of the character, it's an object
    return Array.isArray(files) && files.some(({ file_id, file_name }) => (file_id ?? String(file_name).replace(/\.jsonl$/, '')) === name);
}

/**
 * @param {object} saved What the file has
 * @param {{ name: string, owner: string, main_chat?: string, integrity?: string }} now
 */
async function identityFind(saved, now) {
    const { name, owner } = now;
    if (!saved?.uid) {
        return { uid: uidCreate(now), name, owner };
    }
    if (saved.name === name && saved.owner === owner) {
        return saved;
    }
    // The other chat could have been renamed after this copy was made, so it isn't enough to look for it
    const isCopy = now.main_chat === saved.name || / imported$/.test(name) || await chatExists(String(saved.owner), saved.name);
    if (!isCopy) {
        return { ...saved, name, owner };
    }
    const from = [{ uid: saved.uid, name: saved.name }, ...(Array.isArray(saved.from) ? saved.from : [])].slice(0, SOURCES_MAX);
    return { uid: uidCreate(now), name, owner, from };
}

/** Finds the one of the open chat. SillyTavern saves it with the chat, the next time that it does */
async function identityGetOpen(name) {
    const owner = ownerGetOpen();
    const metadata = chat_metadata;
    const saved = metadata[FIELD];
    if (saved?.uid && saved.name === name && saved.owner === owner) {
        identities.set(name, saved);
        return saved;
    }
    const key = JSON.stringify([owner, name]);
    if (!pending.has(key)) {
        const { main_chat, integrity } = metadata;
        pending.set(key, identityFind(saved, { name, owner, main_chat, integrity }).finally(() => pending.delete(key)));
    }
    const identity = await pending.get(key);
    metadata[FIELD] = identity;
    identities.set(name, identity);
    return identity;
}

/** What the game server needs to know which chat it is. `chat_id` is its name */
export async function chatIdentityGet(chat_id) {
    const identity = chat_id && chat_id === getCurrentChatId() ? await identityGetOpen(chat_id) : identities.get(chat_id);
    return identity ? { chat_uid: identity.uid, chat_from: identity.from } : {};
}

/** At once when a chat is opened, before a branch of it can be made */
export function chatIdInit() {
    eventSource.on(event_types.CHAT_CHANGED, () => {
        if (rpgIsOn()) {
            chatIdentityGet(getCurrentChatId()).catch(error => logError('The id of the chat', error));
        }
    });
}
