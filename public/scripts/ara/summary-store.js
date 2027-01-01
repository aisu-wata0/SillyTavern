/**
 * The summaries of each chat, and which one the Summary tab shows. Who makes a summary never looks at what is shown, so the player can look
 * at another one meanwhile. Nothing here uses the page, so `tests/ara/summary-store.mjs` can test it.
 *
 * An entry is `{ summary, request, isAhead }`. `summary` is the one of the game server, its `idxEndGlobal` is the last message that it has.
 * `request` is what the server needs to check the text, only until it's saved. `isAhead` is for the ones made before they were needed.
 */

const draftKeyGet = (chat_id, idx) => JSON.stringify([chat_id, idx]);

export function summaryStoreCreate() {
    /** chat_id -> (idxEndGlobal -> entry) */
    const chats = new Map();
    /** What the player wrote and didn't save. It's kept when another summary is shown */
    const drafts = new Map();
    /** Without `idx` it's the last one */
    let selected = { chat_id: null, idx: null };

    const chatGet = (chat_id) => chats.get(chat_id) ?? new Map();
    const idxsGet = (chat_id) => [...chatGet(chat_id).keys()].sort((a, b) => a - b);

    function entrySet(chat_id, idx, entry) {
        if (!chats.has(chat_id)) {
            chats.set(chat_id, new Map());
        }
        chats.get(chat_id).set(idx, entry);
    }

    function entryDelete(chat_id, idx) {
        chats.get(chat_id)?.delete(idx);
        if (chatGet(chat_id).size === 0) {
            chats.delete(chat_id);
        }
    }

    /** The one that is shown, or null */
    function selectedGet() {
        const { chat_id } = selected;
        const idxs = idxsGet(chat_id);
        if (idxs.length === 0) {
            return null;
        }
        const idx = idxs.includes(selected.idx) ? selected.idx : idxs.at(-1);
        return { ...chatGet(chat_id).get(idx), chat_id, idx, draft: drafts.get(draftKeyGet(chat_id, idx)) };
    }

    return {
        selectedGet,
        idxsGet,
        entryGet: (chat_id, idx) => chatGet(chat_id).get(idx) ?? null,
        chatsGet: () => [...chats.keys()],
        hasDraft: (chat_id, idx) => drafts.has(draftKeyGet(chat_id, idx)),

        /** Shows another chat, or another summary of it */
        select(chat_id, idx = null) {
            selected = { chat_id, idx };
        },

        /**
         * Takes the list that the server sends in each answer: idxEndGlobal -> its versions, the last one is used.
         * One that the server doesn't have anymore stays if it has a text, the player could want it back.
         */
        update(chat_id, versionsByIdx) {
            if (!chat_id || !versionsByIdx) {
                return;
            }
            for (const [key, versions] of Object.entries(versionsByIdx)) {
                const summary = Array.isArray(versions) ? versions.at(-1) : null;
                if (summary) {
                    const idx = Number(key);
                    entrySet(chat_id, idx, { summary, request: null, isAhead: chatGet(chat_id).get(idx)?.isAhead ?? false });
                }
            }
            for (const [idx, { summary }] of [...chatGet(chat_id)]) {
                if (!Object.hasOwn(versionsByIdx, idx) && !summary.summary) {
                    entryDelete(chat_id, idx);
                }
            }
        },

        /** The server asked for this one. It has no text yet */
        add(request, { isAhead = false } = {}) {
            const { chat_id, summary } = request;
            const shown = selectedGet();
            entrySet(chat_id, summary.idxEndGlobal, { summary, request, isAhead });
            if (!isAhead) {
                selected = { chat_id, idx: summary.idxEndGlobal };
            } else if (shown && selected.idx === null) {
                // The player could be reading or changing the one that was the last
                selected = { chat_id: shown.chat_id, idx: shown.idx };
            }
        },

        /** The server accepted this text */
        save(chat_id, summary, { isAhead = false } = {}) {
            entrySet(chat_id, summary.idxEndGlobal, { summary, request: null, isAhead });
        },

        /** The player deleted it */
        remove(chat_id, idx) {
            entryDelete(chat_id, idx);
            drafts.delete(draftKeyGet(chat_id, idx));
        },

        /** What is written for the shown one. The same text as the saved one isn't a draft */
        draftSet(text) {
            const shown = selectedGet();
            if (!shown) {
                return;
            }
            const key = draftKeyGet(shown.chat_id, shown.idx);
            if (text === (shown.summary.summary ?? '')) {
                drafts.delete(key);
            } else {
                drafts.set(key, text);
            }
        },

        /** With `text`, only if the player didn't write something else since then */
        draftDelete(chat_id, idx, text) {
            const key = draftKeyGet(chat_id, idx);
            if (text === undefined || drafts.get(key) === text) {
                drafts.delete(key);
            }
        },

        chatDelete(chat_id) {
            idxsGet(chat_id).forEach(idx => drafts.delete(draftKeyGet(chat_id, idx)));
            chats.delete(chat_id);
        },

        chatRename(from, to) {
            for (const idx of idxsGet(from)) {
                entrySet(to, idx, chatGet(from).get(idx));
                const draft = drafts.get(draftKeyGet(from, idx));
                if (draft !== undefined) {
                    drafts.set(draftKeyGet(to, idx), draft);
                }
            }
            this.chatDelete(from);
            if (selected.chat_id === from) {
                selected = { ...selected, chat_id: to };
            }
        },
    };
}
