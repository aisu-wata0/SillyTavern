/**
 * Makes the summaries that the game server asks for when the chat is too long for the AI. The server gives what to ask the AI (`body`), the AI
 * is asked from here, and its text goes back to `/promptSummary`, which checks and saves it. Only one is made at a time.
 */
import { getCurrentChatId } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { Popup } from '../popup.js';
import { controllerCreateFrom, promiseStopWith } from './abort.js';
import { AiError, aiAsk } from './ai-request.js';
import { errorGetText, logDebug, logWarn } from './log.js';
import { noticeShow } from './notices.js';
import { configGet } from './player-config.js';
import { privateFieldsRestore } from './private-fields.js';
import { ServerError, serverRequest } from './server.js';
import { summaryStoreCreate } from './summary-store.js';
import { summaryShow, summaryViewInit } from './summary-view.js';

const DELAY_DEFAULT_SECONDS = 3;
/** The server refuses the player, and another summary doesn't change that */
const STATUS_REFUSED = [401, 403, 429];

/** The server didn't accept the text. `request` is the next thing to ask for, if it's another one */
class SummaryError extends Error {
    constructor({ error, summaryAgain, summaryPart, summary_request }) {
        const text = errorGetText(error).replace(/^(?:\w*Error: )+/, '');
        super(text.includes('failed to fit on context') ? 'The summary is too big. Edit it, or write it again, without what the card already says or isn\'t important' : text);
        this.name = 'SummaryError';
        this.canTryAgain = Boolean(summaryAgain);
        this.isPart = Boolean(summaryPart && summary_request);
        this.request = summary_request ?? null;
        // The player can write it there
        this.action = 'summary';
    }
}

const store = summaryStoreCreate();
/** The last one of the queue. It never fails */
let queue = Promise.resolve();
let queueLength = 0;
/** What is being done now: `{ kind, text, cancel }` */
let busy = null;
/** Why the last one failed */
let problem = null;

function show() {
    const shown = store.selectedGet();
    const chat_id = shown?.chat_id;
    summaryShow({ shown, busy, problem, chats: store.chatsGet(), summaries: store.idxsGet(chat_id).map(idx => ({ idx, hasDraft: store.hasDraft(chat_id, idx) })) });
}

/** The summaries of an answer of the server */
export function summariesUpdate(game) {
    store.update(game?.chat_id, game?.summaries);
    show();
}

// # One at a time

/**
 * Runs `action(signal)` after the ones before it.
 * @param {'write'|'save'} kind
 * @param {AbortSignal?} signal
 * @param {(signal: AbortSignal) => Promise<any>} action
 */
function queueAdd(kind, signal, action) {
    const run = async () => {
        signal?.throwIfAborted();
        const { controller, release } = controllerCreateFrom(signal);
        busy = { kind, text: 'Waiting for the summary…', cancel: () => controller.abort(new Error('The summary was cancelled')) };
        problem = null;
        show();
        try {
            return await action(controller.signal);
        } catch (error) {
            // What the browser fails with has another text than the reason
            const reason = controller.signal.aborted ? controller.signal.reason : error;
            // The reason of the stop button isn't a text for the player
            problem = signal?.aborted ? 'it was stopped' : errorGetText(reason);
            throw reason;
        } finally {
            release();
            busy = null;
            show();
        }
    };
    queueLength += 1;
    const result = queue.then(run);
    queue = result.then(() => { }, () => { }).then(() => { queueLength -= 1; });
    return result;
}

/** Waits for the ones that are being made. It only fails if the player stops waiting, not when they fail */
export async function summariesWait(signal) {
    if (queueLength > 0) {
        // It's probably the one that this message needs, asking for another would be a waste
        noticeShow('info', 'Waiting for the summary that is being written', { slot: 'summary' });
    }
    while (queueLength > 0) {
        await promiseStopWith(queue, signal);
    }
}

// # Making one

/** What the AI wrote and the server didn't get, `{ key, text }`. It's sent again, asking the AI for it again would cost the same twice */
let unsent = null;
const unsentGetKey = ({ chat_id, summary: { idxEndGlobal, messagesHash } }) => JSON.stringify([chat_id, idxEndGlobal, messagesHash]);

/** Gives the server the text of the AI. Only a text that the server refuses is written again */
async function summaryWriteAndSend(request, options) {
    const key = unsentGetKey(request);
    if (unsent?.key !== key) {
        unsent = { key, text: await summaryWrite(request, options.signal) };
    }
    try {
        const data = await summarySend(request, unsent.text, options);
        unsent = null;
        return data;
    } catch (error) {
        if (error instanceof SummaryError) {
            unsent = null;
        }
        throw error;
    }
}

/** What the AI has to be asked. The server only sends it with a new request, for the saved ones it has to be asked for */
async function summaryBodyGet({ chat_id, summary }, signal) {
    if (summary.body) {
        return summary.body;
    }
    const { idxEndGlobal, messagesHash } = summary;
    return (await serverRequest('/summaryBody', { summary: { idxEndGlobal, messagesHash } }, { chat_id, signal })).body;
}

/** How it goes. If the player hides these, they're only in the list of the bell */
const progressShow = (type, text, chat_id) => noticeShow(type, text, { slot: 'summary', chat_id, isHidden: Boolean(configGet().summary.toastsDisable), actions: type === 'success' ? ['summary'] : [] });

async function summaryWrite(request, signal) {
    progressShow('info', `Writing the summary of ${request.summary.idxEndGlobal + 1} messages`, request.chat_id);
    const text = await aiAsk(privateFieldsRestore(await summaryBodyGet(request, signal), request.chat_id), signal);
    signal.throwIfAborted();
    return text ?? '';
}

/**
 * Gives a text to the server, which saves it.
 * @param {object} request A `summary_request` of the server, or only `{ chat_id, summary }` for one that it already has
 * @throws {SummaryError} If it isn't good
 */
async function summarySend({ chat_id, summary, messagesPrepped, generate_data, sheet }, text, { isEdit = false, isAhead = false, signal }) {
    const data = await serverRequest('/promptSummary', {
        summary, messagesPrepped, generate_data, sheet, summary_text: text, summary_edit: isEdit, summary_mock: isAhead,
        // It can count the tokens of the whole chat
    }, { chat_id, signal, timeoutMs: configGet().request_result_timeout_ms });
    const { game } = data;
    summariesUpdate(game);
    if (game?.error || game?.summaryAgain) {
        throw new SummaryError(game);
    }
    if (game?.summary) {
        store.save(chat_id, game.summary, { isAhead });
        show();
    }
    return data;
}

function errorCanTryAgain(error) {
    if (error instanceof ServerError) {
        return !STATUS_REFUSED.includes(error.status);
    }
    return error instanceof SummaryError || error instanceof AiError ? error.canTryAgain : error instanceof TypeError;
}

function delayWait(signal) {
    const seconds = Number(configGet().summary.retryAttemptDelaySeconds) || DELAY_DEFAULT_SECONDS;
    return promiseStopWith(new Promise(resolve => setTimeout(resolve, seconds * 1000)), signal);
}

/**
 * Makes a summary, and asks again when it isn't good. Returns the answer of the server, with the prompt that has the summary in it.
 * A long story needs more than one: the server asks for the next part, and each part has all of the attempts.
 */
async function summaryMake(request, { isAhead = false, signal }) {
    const retries = Math.max(0, Number(configGet().summary.retryAttempts) || 0);
    let retriesLeft = retries;
    // Saved ones keep their text until there's another
    const requestShow = () => {
        if (request.generate_data) {
            store.add(request, { isAhead });
        }
        show();
    };
    while (true) {
        requestShow();
        try {
            return await summaryWriteAndSend(request, { isAhead, signal });
        } catch (error) {
            if (!signal.aborted && error.isPart) {
                progressShow('info', 'The story is long, so it\'s summarized in parts. Writing the next one', request.chat_id);
                retriesLeft = retries;
                request = error.request;
                continue;
            }
            // If it was too long, there's another request that asks for a shorter one
            request = error.request ?? request;
            if (signal.aborted || retriesLeft === 0 || !errorCanTryAgain(error)) {
                // The player can still write it in the panel
                requestShow();
                throw error;
            }
            logWarn('The summary failed, trying again', error);
            retriesLeft -= 1;
            if (!(error instanceof SummaryError)) {
                // The AI or the server could be busy
                await delayWait(signal);
            }
            progressShow('info', `The summary failed, trying again: ${errorGetText(error)}`, request.chat_id);
        }
    }
}

/** The one that a prompt needs. Returns the answer of the server, as the one of `/prompt` */
export async function summaryMakeForPrompt(request, signal) {
    const data = await queueAdd('write', signal, (signalOfThis) => summaryMake(request, { signal: signalOfThis }));
    progressShow('success', 'The summary is ready', request.chat_id);
    return data;
}

/** After a reply, makes the one that the next message is going to need. Problems are only told, that message asks for it again */
export async function summaryMakeAhead(game) {
    const request = game?.promptPreemptive?.game?.summary_request;
    if (!configGet().summary.preemptive || !request) {
        return;
    }
    try {
        await queueAdd('write', null, (signal) => summaryMake(request, { isAhead: true, signal }));
        progressShow('success', 'The summary for your next message is ready', request.chat_id);
    } catch (error) {
        logWarn('The summary wasn\'t made ahead of time', error);
        noticeShow('warning', `The summary for your next message wasn't made ahead of time. ${errorGetText(error)}`, { slot: 'summary', chat_id: request.chat_id, actions: [error.action ?? 'summary'] });
    }
}

// # What the player does in the tab

const requestGet = ({ chat_id, summary, request }) => request ?? { chat_id, summary };

/** Runs something that the player asked for. It isn't a part of a message, so the sheets in the answers are old and aren't used */
async function playerRun(kind, name, action) {
    try {
        await queueAdd(kind, null, action);
    } catch (error) {
        logWarn(name, error);
        noticeShow('error', `${name}. ${errorGetText(error)}`, { actions: [error.action ?? 'summary'] });
    }
}

/** Saves the text of the tab. An empty one deletes the summary */
async function summaryEdit() {
    const shown = store.selectedGet();
    const text = shown && (shown.draft ?? shown.summary.summary ?? '');
    if (!shown) {
        return;
    }
    await playerRun('save', 'The summary wasn\'t saved', async (signal) => {
        await summarySend(requestGet(shown), text, { isEdit: true, signal });
        store.draftDelete(shown.chat_id, shown.idx, text);
        if (!text.trim()) {
            store.remove(shown.chat_id, shown.idx);
        }
    });
}

/** The AI writes the one of the tab again */
async function summaryWriteAgain() {
    const shown = store.selectedGet();
    if (!shown) {
        return;
    }
    if (shown.draft !== undefined && !await Popup.show.confirm('Lose your changes?', 'This summary has changes that you didn\'t save. They are lost when it\'s written again.')) {
        return;
    }
    await playerRun('write', 'The summary wasn\'t written again', async (signal) => {
        await summaryMake(requestGet(shown), { signal });
        store.draftDelete(shown.chat_id, shown.idx, shown.draft);
    });
}

const fileGetChat = (fileName) => String(fileName).replace(/\.jsonl$/, '');

export function summariesInit() {
    summaryViewInit({
        chatSelect: (chat_id) => { store.select(chat_id); show(); },
        summarySelect: (idx) => { store.select(store.selectedGet().chat_id, idx); show(); },
        write: (text) => { store.draftSet(text); show(); },
        save: summaryEdit,
        again: summaryWriteAgain,
        discard: () => {
            const { chat_id, idx } = store.selectedGet();
            store.draftDelete(chat_id, idx);
            show();
        },
        cancel: () => busy?.cancel(),
    });
    eventSource.on(event_types.CHAT_CHANGED, () => {
        problem = null;
        store.select(getCurrentChatId() ?? null);
        show();
    });
    for (const event of [event_types.CHAT_DELETED, event_types.GROUP_CHAT_DELETED]) {
        eventSource.on(event, (chat_id) => { store.chatDelete(fileGetChat(chat_id)); show(); });
    }
    eventSource.on(event_types.CHAT_RENAMED, ({ oldFileName, newFileName }) => { store.chatRename(fileGetChat(oldFileName), fileGetChat(newFileName)); show(); });
    show();
    logDebug('The summaries are ready');
}
