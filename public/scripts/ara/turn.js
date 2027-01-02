/**
 * A message of the player with the RPG on, from the prompt to the corrected reply. `sendOpenAIRequest` of SillyTavern calls `turnStart` before
 * it asks the AI, and the turn that it returns gets the reply. The steps:
 * 1. The game server makes the prompt (`/prompt`). If the chat is too long it asks for a summary first, see `summaries.js`.
 *    With the briefing on, the AI is then asked for notes that go in the prompt, see `briefing.js`.
 * 2. SillyTavern asks the AI.
 * 3. If the card or the settings want a review, the AI is asked again, only for the results.
 * 4. The game server reads the results and corrects them (`/resultGet`). It says if the next message needs a summary, which is made meanwhile.
 * 5. With the results in JSON (`results.format`) there's no step 3. If they're missing or broken, the AI is asked for them with a schema, and
 *    the game server gets the reply again with them.
 */
import { chat, extractMessageFromData, generation_started } from '../../script.js';
import { Popup } from '../popup.js';
import { oai_settings } from '../openai.js';
import { extractReasoningFromData } from '../reasoning.js';
import { ToolManager } from '../tool-calling.js';
import { controllerCreateFrom } from './abort.js';
import { AiError, aiAsk, aiRequest } from './ai-request.js';
import { briefingMake, notesAdd } from './briefing.js';
import { captureAddPrompt, captureAddReply, captureAddResult, captureAddReview, captureFinish, captureStart } from './capture.js';
import { continueGetOptions, continuePrefillIsUsed } from './continue-prefill.js';
import { errorGetText, logError } from './log.js';
import { noticeClose, noticeShow, noticesReplyStart } from './notices.js';
import { loginRequire } from './login.js';
import { continuedGet, continuePrefillTake, joinGet, prefillFind, promptComplete, reasoningJoin, replyIsRefused, responseAddReasoning, responseSetText, reviewCreate, reviewIsRefused, reviewJoin } from './messages-text.js';
import { configGet, rpgIsOn } from './player-config.js';
import { presetExclude, presetRemove, presetTextsGet } from './preset-texts.js';
import { privateFieldsRestore, privateFieldsTake } from './private-fields.js';
import { resultsAreJson, resultsRequestCreate, schemaRemove, streamHide } from './results-json.js';
import { serverRequest } from './server.js';
import { sheetUpdate } from './sheet-view.js';
import { summariesUpdate, summariesWait, summaryMakeAhead, summaryMakeForPrompt } from './summaries.js';

/** These aren't a reply of the story: background requests, and the player's own message */
const TYPES_WITHOUT_RESULTS = ['quiet', 'impersonate'];
const REVIEW_ATTEMPTS_DEFAULT = 8;
const JSON_ATTEMPTS_DEFAULT = 2;
const REPAIRS_SHOWN_MAX = 5;
/** Key of the notice that stays until a message is sent */
const NOT_SENT = 'not sent';

/** What an answer of the game server has for the panel */
function gameShow(game) {
    sheetUpdate(game);
    summariesUpdate(game);
}

const gameCheckError = (game) => {
    if (game?.error) {
        throw new Error(errorGetText(game.error));
    }
};

// # Prompt

/** Asks the game server for the prompt. Without it the message isn't sent: the AI would get the card with its code, and no sheet */
async function promptGet(generate_data, { type, chat_id, signal, jsonSchema }) {
    loginRequire();
    await summariesWait(signal);
    const body = { generate_data: privateFieldsTake(generate_data, chat_id), isContinue: type === 'continue', isWithoutResults: Boolean(jsonSchema) || TYPES_WITHOUT_RESULTS.includes(type) };
    let data = await serverRequest('/prompt', body, { chat_id, signal });
    gameCheckError(data.game);
    gameShow(data.game);
    if (data.game?.summary_request) {
        data = await summaryMakeForPrompt(data.game.summary_request, signal);
        gameShow(data.game);
    }
    if (!data.generate_data) {
        throw new Error('The game server didn\'t send the prompt');
    }
    return { game: data.game ?? {}, generate_data: privateFieldsRestore(data.generate_data, chat_id) };
}

// # Reply

/** What the requests for the results are made from. The settings can leave out the prompts of the player's preset */
function reviewGetSource({ messages, generate_data, presetTexts, game }) {
    if (!configGet().review?.presetExclude) {
        return { messages, generate_data };
    }
    const names = { cardName: generate_data.char_name, charName: game.sheet?.charName ?? game.sheet?.plain?.charName };
    return { messages: presetRemove(messages, presetTexts), generate_data: presetExclude(generate_data, presetTexts, names) };
}

/**
 * Tells the player what the game server repaired in the results of a new reply.
 * `repairs`: [{ type, status: 'repaired' or 'not_applied', text }], older servers don't send it.
 */
function repairsShow(repairs, { chat_id, started }) {
    const shown = (Array.isArray(repairs) ? repairs : []).filter(repair => typeof repair?.text === 'string' && repair.text).slice(0, REPAIRS_SHOWN_MAX);
    if (shown.length === 0) {
        return;
    }
    const isProblem = shown.some(({ status }) => status !== 'repaired');
    noticeShow(isProblem ? 'warning' : 'info', shown.map(({ text }) => text.slice(0, 300)).join(' '), { slot: 'results', chat_id, started, actions: isProblem ? ['sheet', 'capture'] : [] });
}

/** What is done once, with the last answer of the game server about a reply */
function resultFinish(game, capture) {
    repairsShow(game?.repairs, capture);
    // It's for the next message, this one doesn't wait for it
    summaryMakeAhead(game);
}

/** If the AI has to be asked for the results in JSON */
const resultsAreMissing = (game) => resultsAreJson(game) && Boolean(game.resultsJson.schema && game.resultsJson.prompt);

/**
 * Gives the reply to the game server, which reads its results. Returns its answer, or null if it failed or the player stopped.
 * When `resultsAreMissing`, `resultFinish` is still to be done.
 * @param {{ replyLast: string, generate_data_prev: object, continued?: object, resultsAnswer?: string }} sent `generate_data_prev` is the request without the reply
 * @param {object} turn
 */
async function resultGet(sent, { chat_id, signal, capture }) {
    try {
        const body = { ...sent, generate_data_prev: privateFieldsTake(sent.generate_data_prev, chat_id) };
        const { game } = await serverRequest('/resultGet', body, { chat_id, signal, timeoutMs: configGet().request_result_timeout_ms });
        if (signal.aborted) {
            return null;
        }
        gameCheckError(game);
        captureAddResult(capture, { game, sent });
        gameShow(game);
        if (!resultsAreMissing(game)) {
            resultFinish(game, capture);
        }
        return game ?? null;
    } catch (error) {
        if (!signal.aborted) {
            // The reply is fine without it
            logError('The results of the reply weren\'t read', error);
            noticeShow('error', `The results of this reply weren't read. ${errorGetText(error)}`, { slot: 'results', chat_id, started: capture.started, actions: [error.action, 'capture'] });
        }
        return null;
    }
}

/** AIs that didn't accept the schema, so it isn't tried each time. By the service and the model */
const withoutSchema = new Set();

/** Asks for the results in JSON. Returns what the AI answered */
async function resultsAsk(request, signal) {
    const name = `${request.chat_completion_source} ${request.model}`;
    if (withoutSchema.has(name)) {
        return await aiAsk(schemaRemove(request), signal);
    }
    try {
        return await aiAsk(request, signal);
    } catch (error) {
        if (signal.aborted || error.canTryAgain === false) {
            throw error;
        }
        const answer = await aiAsk(schemaRemove(request), signal);
        withoutSchema.add(name);
        return answer;
    }
}

/**
 * Gives the reply to the game server. If its results in JSON are missing or broken, the AI is asked for them, and the game server gets
 * the reply again with its answer. Yields the reply as it is until then. Returns the corrected reply, or null as `resultGet`.
 */
async function* resultsComplete(sent, turn) {
    const { signal, capture, continued, prefill } = turn;
    const { generate_data } = reviewGetSource(turn);
    let game = await resultGet(sent, turn);
    if (!resultsAreMissing(game)) {
        return game?.replyLast ?? null;
    }
    yield game.replyLast;
    const { prompt, schema } = game.resultsJson;
    const request = resultsRequestCreate(game.replyLast, { prompt, schema, generate_data, isContinued: Boolean(continued), prefill, review: configGet().review });
    const attemptSave = captureAddReview(capture, request);
    const attempts = Number(configGet().results?.jsonAttempts ?? JSON_ATTEMPTS_DEFAULT);
    let problem = null;
    for (let attempt = 0; attempt < attempts; attempt++) {
        try {
            const resultsAnswer = await resultsAsk(request, signal);
            attemptSave(attempt, resultsAnswer);
            const answered = await resultGet({ ...sent, resultsAnswer }, turn);
            if (!answered) {
                break;
            }
            if (!resultsAreMissing(answered)) {
                return answered.replyLast;
            }
            // With an answer that can't be read, it's the same as before
            game = answered;
        } catch (error) {
            problem = error;
            if (signal.aborted || error.canTryAgain === false) {
                break;
            }
        }
    }
    if (signal.aborted) {
        return null;
    }
    if (problem) {
        logError('The AI wasn\'t asked for the results', problem);
    }
    resultFinish(game, capture);
    // The AI can have written them as text, and those count too
    if (game.resultsJson.status === 'missing' && !game.replyLast.includes('```')) {
        const reason = problem ? errorGetText(problem) : 'The AI didn\'t write them.';
        noticeShow('warning', `This reply has no results, so the sheet didn't change. ${reason}`, { slot: 'results', chat_id: turn.chat_id, started: capture.started, actions: ['capture'] });
    }
    return game.replyLast ?? null;
}

/** Yields the corrected reply as `{ text, continued }`, for what SillyTavern shows after the start of "continue". The last one is the final one */
async function* replyCorrect(text, turn) {
    const { continued, generate_data_prev } = turn;
    if (!continued) {
        const steps = resultsComplete({ replyLast: text, generate_data_prev }, turn);
        let step = await steps.next();
        for (; !step.done; step = await steps.next()) {
            yield { text: step.value ?? text };
        }
        yield { text: step.value ?? text };
        return;
    }
    // The whole reply, or a result block that started in the first part would be broken
    const { start, isShown } = continued;
    const postfix = oai_settings.continue_postfix;
    const replyLast = start + (joinGet(continued, text)?.join ?? postfix) + text;
    const partGet = (corrected) => {
        if (corrected?.startsWith(start)) {
            return { text: corrected.slice(start.length), continued: { join: '' } };
        }
        return corrected && isShown ? { text: corrected, continued: { replace: true } } : { text, continued: joinGet(continued, text) };
    };
    const steps = resultsComplete({ replyLast, generate_data_prev: continued.generate_data_prev, continued: { postfix, textBefore: start } }, turn);
    let step = await steps.next();
    for (; !step.done; step = await steps.next()) {
        yield partGet(step.value);
    }
    yield partGet(step.value);
}

/** How many more times the player wants to ask, 0 to keep the reply as it is */
async function attemptsAsk() {
    const answer = await Popup.show.input('The AI didn\'t write the results', 'How many more times should it be asked? Without them, the reply stays as the AI wrote it.', '2', { okButton: 'Ask again', cancelButton: 'Keep the reply' });
    return Math.max(0, parseInt(answer) || 0);
}

/** Asks the AI for the results of a reply. Yields what SillyTavern shows meanwhile, and returns the text with the results, or the same one */
async function* reviewRun(reply, review, { signal, stream, continued, capture }) {
    const step = (text, chunk) => ({ text, reasoning: chunk?.reasoning, logprobs: chunk?.logprobs, continued: joinGet(continued, text) });
    const attemptSave = captureAddReview(capture, review.request);
    let attemptsLeft = Number(configGet().review?.attempts) || REVIEW_ATTEMPTS_DEFAULT;
    try {
        for (let attempt = 0; attemptsLeft > 0; attempt++) {
            const { controller, release } = controllerCreateFrom(signal);
            let results = '';
            attemptSave(attempt, results);
            try {
                for await (const chunk of aiRequest(review.request, { signal: controller.signal, stream })) {
                    results = chunk.text;
                    attemptSave(attempt, results);
                    yield step(`${review.story}\n${results}`, chunk);
                    if (signal.aborted || replyIsRefused(results)) {
                        controller.abort('Stopped or refused');
                        break;
                    }
                }
            } finally {
                release();
            }
            if (signal.aborted) {
                return reply;
            }
            if (!reviewIsRefused(results)) {
                return reviewJoin(reply, review, results);
            }
            yield step(reply);
            attemptsLeft -= 1;
            if (attemptsLeft === 0) {
                attemptsLeft = await attemptsAsk();
            }
        }
    } catch (error) {
        if (!signal.aborted) {
            // The reply is still good without it
            logError('The review failed', error);
            noticeShow('error', `The AI couldn't be asked for the results of the reply. ${errorGetText(error)}`);
            yield step(reply);
        }
    }
    return reply;
}

/**
 * What happens after the AI finishes a reply, with streaming on or off. Yields the text to show each time that it changes.
 * It's still a part of the generation, so the player can't go to another swipe before the text is in the right one. When they stop, it stays
 * as it was.
 */
async function* replyFinish(reply, turn, { hasToolCalls }) {
    const { type, jsonSchema, continued, signal } = turn;
    captureAddReply(turn.capture, { raw: reply, hasToolCalls });
    // After tools there's another request, with the real reply. In "continue", without `continued` the message is of the player
    const isReply = !hasToolCalls && !jsonSchema && !TYPES_WITHOUT_RESULTS.includes(type) && (type !== 'continue' || continued);
    if (!isReply || signal.aborted || !reply?.trim() || replyIsRefused(reply)) {
        return;
    }
    // In JSON, the game server says if the AI has to be asked again
    const review = resultsAreJson(turn.game) ? null : reviewCreate(reply, { ...turn, ...reviewGetSource(turn), reviewPrompt: turn.game.reviewPrompt, review: configGet().review });
    const text = review ? yield* reviewRun(reply, review, turn) : reply;
    if (signal.aborted) {
        return;
    }
    for await (const corrected of replyCorrect(text, turn)) {
        if (signal.aborted) {
            return;
        }
        if (corrected.text !== text || corrected.continued) {
            yield corrected;
        }
    }
}

// # For SillyTavern

/** The bug button is for the replies, the others would only take their place */
function turnEnd({ type, capture, continued, release }, end) {
    release();
    if (!TYPES_WITHOUT_RESULTS.includes(type)) {
        captureFinish(capture, { ...end, continued });
    }
}

/** The stream of SillyTavern, with the steps after the reply at its end */
const streamWrap = (streamData, turn) => async function* () {
    const { continued, signal } = turn;
    let last = null;
    let status = 'stopped';
    let error = null;
    try {
        for await (const chunk of streamData()) {
            last = { ...chunk, continued: joinGet(continued, chunk.text) };
            yield resultsAreJson(turn.game) ? { ...last, text: streamHide(chunk.text) } : last;
            if (replyIsRefused(chunk.text)) {
                // The rest isn't needed
                turn.stop();
                break;
            }
        }
        if (last) {
            const { text, toolCalls, state, swipes } = last;
            for await (const step of replyFinish(text, turn, { hasToolCalls: toolCalls?.length > 0 })) {
                const reasoning = state?.reasoning && step.reasoning ? reasoningJoin(state.reasoning, step.reasoning) : last.state?.reasoning;
                last = { text: step.text, logprobs: step.logprobs, continued: step.continued, swipes, toolCalls, state: { ...state, reasoning } };
                yield last;
            }
        }
        status = signal.aborted ? 'stopped' : 'finished';
    } catch (problem) {
        status = signal.aborted ? 'stopped' : 'failed';
        error = problem;
        throw problem;
    } finally {
        turnEnd(turn, { text: last?.text, reasoning: last?.state?.reasoning, status, error });
    }
};

/** The same for a response without streaming. It changes its text, in the format of its provider */
async function dataFinish(data, turn) {
    const { continued, signal } = turn;
    const text = extractMessageFromData(data, 'openai');
    let last = { text, continued: joinGet(continued, text) };
    let reasoning = null;
    for await (const step of replyFinish(text, turn, { hasToolCalls: ToolManager.hasToolCalls(data) })) {
        last = step;
        reasoning = step.reasoning || reasoning;
    }
    if (last.text !== text) {
        responseSetText(data, last.text);
    }
    if (reasoning) {
        responseAddReasoning(data, reasoning);
    }
    // `joinContinued` of script.js uses it
    data.continued = last.continued;
    turnEnd(turn, { text: last.text, reasoning: extractReasoningFromData(data), status: signal.aborted ? 'stopped' : 'finished' });
    return data;
}

/**
 * Starts a turn. SillyTavern sends `generate_data` with `signal`, and gives the stream to `streamWrap`, or the response to `dataFinish`.
 * With the RPG off, or if the request isn't of a chat, they do nothing.
 * @param {object} request
 * @param {string} request.type Of `Generate`
 * @param {object[]} request.messages
 * @param {object} request.generate_data
 * @param {string?} [request.chat_id]
 * @param {AbortSignal} request.signal Of the stop button
 * @param {boolean} request.stream
 * @param {object?} [request.jsonSchema]
 */
export async function turnStart({ type, messages, generate_data, chat_id, signal, stream, jsonSchema = null }) {
    if (!rpgIsOn() || !chat_id) {
        return { generate_data, signal, streamWrap: (streamData) => streamData, dataFinish: async (data) => data };
    }
    noticesReplyStart();
    // Another prompt can be made while this waits
    const presetTexts = presetTextsGet();
    const capture = captureStart({ type, chat_id, started: generation_started, generate_data });
    let prefill = prefillFind(messages, type);
    let prefillAdd = (data) => data;
    if (type === 'continue') {
        const taken = continuePrefillTake(generate_data, continueGetOptions(chat.at(-1)?.mes));
        if (taken.text !== null) {
            generate_data = taken.generate_data;
            if (await continuePrefillIsUsed(taken.text, signal)) {
                prefill = taken.prefill;
                prefillAdd = taken.add;
            }
        }
    }
    let prompt;
    try {
        prompt = await promptGet(generate_data, { type, chat_id, signal, jsonSchema });
    } catch (error) {
        if (signal.aborted) {
            throw signal.reason;
        }
        logError('There is no prompt', error);
        // The AI was only asked for a summary, and the player can write it
        const action = error?.action ?? (error instanceof AiError ? 'summary' : undefined);
        noticeShow('error', `Your message wasn't sent to the AI. ${errorGetText(error)}`, { key: NOT_SENT, chat_id, actions: [action] });
        throw error;
    }
    noticeClose(NOT_SENT);
    const { game } = prompt;
    const isContinue = type === 'continue';
    const prefillLast = isContinue ? null : prefill;
    const notes = jsonSchema || TYPES_WITHOUT_RESULTS.includes(type) ? null
        : await briefingMake(prompt.generate_data, { game, presetTexts, prefill: prefillLast, isContinue, chat_id, signal, capture });
    const messagesReady = promptComplete(prompt.generate_data.messages, { prefill: prefillLast, planningStr: game.planningStr });
    const messagesWithNotes = notes ? notesAdd(messagesReady, notes, { isContinue, prefill: prefillLast }) : messagesReady;
    const request = prefillAdd({ ...prompt.generate_data, messages: messagesWithNotes });
    captureAddPrompt(capture, { game, generate_data: request });

    const { controller, release } = controllerCreateFrom(signal);
    const turn = {
        type, messages, chat_id, signal, stream, jsonSchema, game, prefill, presetTexts, capture, release,
        generate_data: request,
        generate_data_prev: generate_data,
        continued: continuedGet(type, generate_data, chat.at(-1)?.mes),
        /** Only for the request to the AI, the rest of the turn goes on */
        stop: () => controller.abort('The AI refused'),
    };
    return {
        generate_data: request,
        signal: controller.signal,
        streamWrap: (streamData) => streamWrap(streamData, turn),
        dataFinish: (data) => dataFinish(data, turn),
    };
}
