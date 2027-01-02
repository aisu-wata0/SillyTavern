/**
 * The briefing: before a reply, the AI is asked for private notes about the rules, the sheet and the moment of the story. They go in the
 * request of that reply, and nowhere else. It's off by default. If it fails, the reply is made without them.
 */
import { substituteParams } from '../../script.js';
import { controllerCreateFrom } from './abort.js';
import { aiAsk } from './ai-request.js';
import { captureAddBriefing } from './capture.js';
import { errorGetText, logDebug, logError } from './log.js';
import { promptComplete, replyIsRefused, textFill, thinkingRemove } from './messages-text.js';
import { noticeShow } from './notices.js';
import { configGet } from './player-config.js';
import { presetExclude } from './preset-texts.js';

const WORDS_DEFAULT = 300;
/** Longer notes are cut. The game server leaves space for this, see `src/prompt/briefing.js` there */
const WORDS_EXTRA = 1.5;
/** For languages without spaces between the words */
const WORD_LENGTH_MAX = 9;
const NOT_FINISHED = '[The last reply of the story isn\'t finished. The next one goes on from where it ends, so write the notes for the rest of it.]';

const isText = (text) => typeof text === 'string' && text.trim() !== '';
const wordsGet = ({ words }) => Number(words) > 0 ? Number(words) : WORDS_DEFAULT;

/** What the AI is asked: the one of the card, if the player lets it, or the one of the settings */
export const briefingGetPrompt = (briefing, game) => briefing.cardCanOverride && isText(game?.briefingPrompt) ? game.briefingPrompt : briefing.prompt;

/** The notes without what could be taken for a part of the reply, and not longer than the space that they have */
export function notesClean(text, words) {
    const clean = thinkingRemove(text).replace(/<think>[\s\S]*?<\/think>/gi, '').replace(/^[ \t]*```(?:ara-)?json[\s\S]*?(?:^[ \t]*```|$(?![\s\S]))/gim, '').replace(/^[ \t]*(?:```|~~~).*$/gm, '').replace(/<\/?private_notes>/gi, '').replace(/\n{3,}/g, '\n\n').trim();
    const limit = Math.ceil(words * WORDS_EXTRA);
    const end = [...clean.matchAll(/\S+/g)][limit]?.index ?? clean.length;
    return clean.slice(0, Math.min(end, limit * WORD_LENGTH_MAX)).trim();
}

/**
 * Writes the notes in the messages of a reply: before the last instructions, so these are still the last thing that the AI reads.
 * @param {object[]} messages
 * @param {string} notes
 * @param {{ isContinue?: boolean, prefill?: object? }} info In "continue" the AI goes on with the last message, so they're before it
 */
export function notesAdd(messages, notes, { isContinue = false, prefill = null } = {}) {
    let at = messages.length;
    if (prefill && !isContinue && messages.at(-1)?.role === 'assistant' && messages.at(-1).content === prefill.content) {
        at -= 1;
    }
    while (at > 0 && messages[at - 1].role === 'system') {
        at -= 1;
    }
    if (isContinue && at > 0) {
        at -= 1;
    }
    // A chat without messages yet: after the card
    return messages.toSpliced(at || messages.length, 0, { role: 'system', content: notes });
}

/** The request for the notes. `generate_data` is the one of the game server, before the prefill is added */
export function briefingRequestCreate(generate_data, { briefing, game, presetTexts, prefill, isContinue }) {
    const messages = promptComplete(generate_data.messages, { prefill });
    const names = { cardName: generate_data.char_name, charName: game?.sheet?.charName ?? game?.sheet?.plain?.charName };
    const base = { ...generate_data, messages: prefill ? messages.slice(0, -1) : messages };
    const { tools, tool_choice, json_schema, n, ...request } = briefing.presetExclude ? presetExclude(base, presetTexts, names) : base;
    const question = textFill(substituteParams(briefingGetPrompt(briefing, game)), 'words', String(wordsGet(briefing)));
    return {
        ...request,
        messages: [...request.messages, { role: 'user', content: isContinue ? `${NOT_FINISHED}\n\n${question}` : question }],
        stream: false,
        // It would answer with the start of a reply
        assistant_prefill: undefined,
        request_images: false,
        reasoning_effort: briefing.reasoning_effort || 'medium',
        verbosity: briefing.verbosity || 'low',
    };
}

/**
 * Asks for the notes of the next reply. Returns null when it's off or there are none, the reply doesn't need them.
 * It fails only when the player stops, with the reason of the stop button.
 * @param {object} generate_data
 * @param {{ game: object, presetTexts: object[], prefill: object?, isContinue: boolean, chat_id: string, signal: AbortSignal, capture: object }} turn
 * @returns {Promise<string?>} As they go in the prompt
 */
export async function briefingMake(generate_data, { game, presetTexts, prefill, isContinue, chat_id, signal, capture }) {
    const { briefing } = configGet();
    if (!briefing?.enabled || !isText(briefingGetPrompt(briefing, game))) {
        return null;
    }
    noticeShow('info', 'Planning the reply…', { slot: 'briefing', chat_id, isKept: false });
    const request = briefingRequestCreate(generate_data, { briefing, game, presetTexts, prefill, isContinue });
    const attemptSave = captureAddBriefing(capture, request);
    const attempts = Math.max(1, Number(briefing.attempts) || 1);
    let problem = null;
    for (let attempt = 0; attempt < attempts; attempt++) {
        const { controller, release } = controllerCreateFrom(signal);
        try {
            const text = await aiAsk(request, controller.signal) ?? '';
            signal.throwIfAborted();
            attemptSave(attempt, text);
            const notes = replyIsRefused(text) ? '' : notesClean(text, wordsGet(briefing));
            if (notes) {
                logDebug('The notes for the reply', notes);
                noticeShow('success', 'The reply is planned, writing it…', { slot: 'briefing', chat_id, isKept: false });
                return isText(briefing.format) && briefing.format.includes('{notes}') ? textFill(briefing.format, 'notes', notes) : notes;
            }
            problem = new Error('The AI refused, or its answer was empty');
        } catch (error) {
            if (signal.aborted) {
                throw signal.reason;
            }
            problem = error;
            if (error.canTryAgain === false) {
                break;
            }
        } finally {
            release();
        }
    }
    logError('The reply wasn\'t planned', problem);
    noticeShow('warning', `The reply is written without planning it. ${errorGetText(problem)}`, { slot: 'briefing', chat_id, started: capture.started });
    return null;
}
