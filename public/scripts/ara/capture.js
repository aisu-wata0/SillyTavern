/**
 * The bug button of the panel: downloads what made the last reply of the chat, to find out later why the AI or the game server got
 * something wrong. Each reply is kept in this browser when it ends, so it also works after the page is loaded again.
 */
import { localforage } from '../../lib.js';
import { chat, displayVersion, getCurrentChatId, isGenerating } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { oai_settings } from '../openai.js';
import { download } from '../utils.js';
import { errorGetText, logError } from './log.js';
import { loginGet } from './login.js';
import { noticeShow } from './notices.js';
import { isPrivateField, secretsFind } from './private-fields.js';
import { serverConfigGet } from './server.js';

/** What is saved of the request to the AI. Only these, the others can have keys or addresses */
const FIELDS = [
    'messages',
    'chat_completion_source', 'model', 'type', 'stream', 'n',
    'temperature', 'top_p', 'top_k', 'top_a', 'min_p', 'frequency_penalty', 'presence_penalty', 'repetition_penalty', 'seed', 'stop', 'logit_bias',
    'max_tokens', 'max_completion_tokens', 'reasoning_effort', 'verbosity', 'include_reasoning', 'show_thoughts',
    'assistant_prefill', 'use_sysprompt', 'custom_prompt_post_processing', 'middleout', 'safe_prompt', 'json_schema', 'tools', 'tool_choice',
    'enable_web_search', 'provider', 'quantizations', 'allow_fallbacks', 'use_fallback', 'char_name', 'user_name', 'group_names',
];
const CAPTURES_MAX = 10;

/** By `<start of the reply> <chat>`, so their order is the one of the time */
const captures = localforage.createInstance({ name: 'SillyTavern_ARA_captures' });
/** They're written one after the other */
let saving = Promise.resolve();

const requestPick = (generate_data) => Object.fromEntries(FIELDS.filter(name => generate_data[name] !== undefined).map(name => [name, generate_data[name]]));

// # While the reply is written

/** The start of a capture. `started` is how the message of the chat is found later */
export function captureStart({ type, chat_id, started, generate_data }) {
    // The address can have a password
    const config = JSON.parse(JSON.stringify(serverConfigGet(), (name, value) => name === 'url' || isPrivateField(name) ? undefined : value));
    return {
        chat_id,
        type: type ?? 'normal',
        // SillyTavern can have a wrong date here, and the reply can't depend on it
        started: new Date(Number.isNaN(Number(started)) ? Date.now() : started).toISOString(),
        sillyTavern: displayVersion,
        prompt: { generate_data: requestPick(generate_data), config },
        secrets: secretsFind(generate_data, [loginGet()?.accessToken]),
        hasCustomBody: [generate_data.custom_include_body, generate_data.custom_exclude_body,
            generate_data.additional_parameters?.include_body, generate_data.additional_parameters?.exclude_body].some(Boolean),
    };
}

/** What the game server did with the prompt, and what the AI is going to get */
export function captureAddPrompt(capture, { game, generate_data }) {
    Object.assign(capture, { before: game?.sheet, debugInfo: game?.debugInfo, request: requestPick(generate_data) });
}

/** The reply as the AI wrote it */
export function captureAddReply(capture, { raw, hasToolCalls }) {
    Object.assign(capture, { raw, hasToolCalls });
}

/** The second request, that asks for the results. Returns a function that saves what the AI answers in each attempt */
export function captureAddReview(capture, request) {
    const raw = [];
    capture.review = { request: requestPick(request), raw };
    return (attempt, text) => { raw[attempt] = text; };
}

/** The request before the reply, that asks for notes. Returns a function that saves what the AI answers in each attempt */
export function captureAddBriefing(capture, request) {
    const raw = [];
    capture.briefing = { request: requestPick(request), raw };
    return (attempt, text) => { raw[attempt] = text; };
}

/** The answer of the game server to the reply. `sent` is what it got */
export function captureAddResult(capture, { game, sent }) {
    const { replyLast, sheet, repairs, debugInfo } = game ?? {};
    capture.result = { replyLast, sheet, repairs, sent: { ...sent, generate_data_prev: requestPick(sent.generate_data_prev) } };
    capture.debugInfo = debugInfo ?? capture.debugInfo;
}

/** Text of a capture, without what is known to be secret, nor images */
function captureGetText({ secrets, ...capture }) {
    let files = 0;
    const text = JSON.stringify(capture, (_name, value) => {
        if (typeof value === 'string' && value.length > 1000 && /^data:|^[A-Za-z0-9+/=]+$/.test(value)) {
            files += 1;
            return `[${value.length} characters of a file]`;
        }
        return value;
    });
    const hidden = secrets.reduce((all, secret) => all.replaceAll(JSON.stringify(secret).slice(1, -1), '[hidden]'), text);
    return JSON.stringify({ ...JSON.parse(hidden), files });
}

/** Keeps it in this browser. Problems here never stop a reply */
async function captureWrite(capture) {
    try {
        await captures.setItem(`${capture.started} ${capture.chat_id}`, captureGetText(capture));
        const keys = (await captures.keys()).sort();
        await Promise.all(keys.slice(0, -CAPTURES_MAX).map(key => captures.removeItem(key)));
    } catch (error) {
        logError('The prompt could not be kept for debugging', error);
    }
}

/**
 * The reply ended, failed or was stopped.
 * @param {object} capture
 * @param {object} end
 * @param {string?} end.text What SillyTavern got
 * @param {string} [end.reasoning]
 * @param {'finished'|'failed'|'stopped'} end.status
 * @param {any} [end.error]
 * @param {{ start: string }?} [end.continued] See `continuedGet`
 */
export function captureFinish(capture, { text, reasoning, status, error, continued }) {
    if (!text) {
        return;
    }
    const { raw = text, ...rest } = capture;
    const whole = continued ? continued.start + oai_settings.continue_postfix + text : text;
    const finished = {
        ...rest,
        status,
        error: error ? errorGetText(error) : undefined,
        reply: { raw, reasoning, final: continued && capture.result?.replyLast || whole },
    };
    saving = saving.then(() => captureWrite(finished));
}

// # The button

/** Captures of older versions have another name for the reply that the game server corrected */
function captureParse(text) {
    const capture = JSON.parse(text);
    for (const part of [capture.result, capture.result?.sent]) {
        if (part && 'lastReply' in part) {
            part.replyLast = part.lastReply;
            delete part.lastReply;
        }
    }
    return capture;
}

function textIsSame(a, b) {
    const clean = (text) => String(text ?? '').replace(/\s+/g, ' ').trim();
    return clean(a) === clean(b);
}

/** The one that has this key, or null */
async function captureRead(key) {
    await saving;
    const text = await captures.getItem(key);
    return text ? captureParse(text) : null;
}

/** The one of this message, or null. Two replies can have the same text, so it's only used in the same chat */
async function captureFind(message, chat_id) {
    await saving;
    const keys = (await captures.keys()).sort().reverse();
    const all = await Promise.all(keys.map(async key => captureParse(await captures.getItem(key))));
    const started = new Date(message.gen_started ?? NaN).getTime();
    return all.find(capture => new Date(capture.started).getTime() === started)
        ?? all.find(capture => capture.chat_id === chat_id && capture.reply && textIsSame(capture.reply.final, message.mes))
        ?? null;
}

/** What couldn't be saved, so nobody takes it for complete */
function missingFind(capture, message) {
    const { reply, result, before, debugInfo, status, hasToolCalls } = capture;
    return [
        status === 'stopped' && 'The end of the reply: it was stopped.',
        status === 'failed' && `The end of the reply: there was an error. ${capture.error ?? ''}`.trim(),
        hasToolCalls && 'The corrected reply and the stats after it: this reply only called tools.',
        !result && status === 'finished' && !hasToolCalls && 'The corrected reply and the stats after it: the game server did not answer.',
        result && !result.replyLast && 'The corrected reply: the game server had an error.',
        // Only in the ones of older versions, now there's no reply without the game server
        capture.usedServer === false && 'The prompt of the game server: it had an error, so the AI got the one of SillyTavern.',
        before === undefined && 'The stats before the reply.',
        !debugInfo && 'The version and the sign rules of the game server: it is too old to send them.',
        capture.files > 0 && `${capture.files} images or files of the prompt, only their size is here.`,
        capture.hasCustomBody && 'The custom body of the API connection: it was used, but it could have keys.',
        reply && !textIsSame(reply.final, message.mes) && 'The text of the chat is not the one that was received, both are here. It was edited, it is another of several swipes, or SillyTavern changed it, for example with a regex.',
    ].filter(Boolean);
}

/** What the player downloads */
function captureGetFile(capture, message) {
    const { reply, result, prompt, request, before, debugInfo } = capture;
    return {
        format: 2,
        captured: new Date().toISOString(),
        missing: missingFind(capture, message),
        versions: { sillyTavern: capture.sillyTavern, gameServer: debugInfo?.server ?? null },
        reply: {
            chat_id: capture.chat_id,
            type: capture.type,
            started: capture.started,
            status: capture.status,
            /** As the AI wrote it. For "continue", only what it added */
            raw: reply?.raw ?? null,
            reasoning: reply?.reasoning || null,
            /** The second request, that asks for the results. `raw` has each answer of it */
            review: capture.review ?? null,
            /** The request before the reply, that asks for notes. They're in `request` too */
            briefing: capture.briefing ?? null,
            corrected: result?.replyLast ?? null,
            inChat: message.mes,
        },
        stats: { before: before ?? null, after: result?.sheet ?? null },
        repairs: result?.repairs ?? [],
        unclear: debugInfo?.unclear ?? [],
        signs: debugInfo?.signs ?? null,
        /** What SillyTavern sent to the AI */
        request: request ?? null,
        /** Requests to the game server, to read this reply again: `/prompt` and then `/resultGet`. Without the login */
        replay: { prompt, resultGet: result?.sent ?? null },
    };
}

/** Downloads what made the last reply of this chat, or the one that started at `started` */
export async function captureDownload(started = null) {
    if (isGenerating()) {
        noticeShow('warning', 'Wait until the reply is finished');
        return;
    }
    try {
        const chat_id = getCurrentChatId();
        const ofNotice = started && chat_id ? await captureRead(`${started} ${chat_id}`) : null;
        // The reply of an old notice can have another swipe now, so its text is the one of the capture
        const message = ofNotice ? { mes: ofNotice.reply?.final } : chat.findLast(({ is_user, is_system }) => !is_user && !is_system);
        const capture = ofNotice ?? (!started && message && chat_id ? await captureFind(message, chat_id) : null);
        if (!capture) {
            noticeShow('warning', `Nothing was saved, the prompt of ${started ? 'that' : 'the last'} reply isn't in this browser. It only has the last ${CAPTURES_MAX} replies that were written in it with the RPG on`);
            return;
        }
        const file = captureGetFile(capture, message);
        download(JSON.stringify(file, null, 2), `ARA capture ${capture.started.replaceAll(':', '-').slice(0, 19)}.json`, 'application/json');
        const warning = 'It has the whole prompt, with the card and the story, but not your keys or login.';
        if (file.missing.length > 0) {
            noticeShow('warning', `The prompt was downloaded, but it isn't complete. Missing: ${file.missing.join(' ')} ${warning}`, { timeOut: 15000 });
        } else {
            noticeShow('success', `The prompt was downloaded. ${warning}`);
        }
    } catch (error) {
        logError(error);
        noticeShow('error', `The prompt couldn't be captured: ${errorGetText(error)}`);
    }
}

/** The captures of a chat are deleted with it */
async function capturesDeleteOf(chat_id) {
    await saving;
    const name = String(chat_id).replace(/\.jsonl$/, '');
    const keys = await captures.keys();
    await Promise.all(keys.filter(key => key.slice(key.indexOf(' ') + 1) === name).map(key => captures.removeItem(key)));
}

export function captureInit() {
    document.querySelector('#ARA_button_capture').addEventListener('click', () => captureDownload());
    eventSource.on(event_types.CHAT_DELETED, capturesDeleteOf);
    eventSource.on(event_types.GROUP_CHAT_DELETED, capturesDeleteOf);
}
