/**
 * A message of the player with the RPG on: the prompt of the game server, the review step, the correction (`/resultGet`) and the bug button,
 * the same with streaming on and off.
 * Run with: node --test tests/ara/turn.mjs
 * It's the real `turn.js` and the files that it uses, with the real `sendOpenAIRequest` of openai.js. The page, the AI and the server are fake.
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';
import * as presetTexts from '../../public/scripts/ara/preset-texts.js';
import { eventTypes, eventsCreate, pageLoad, storageCreate } from './page.mjs';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const source = read('../../public/scripts/openai.js');
const script = read('../../public/script.js');
const takeFunction = (text, name) => {
    const start = text.search(new RegExp(`^(export )?(async )?function\\*? ${name}\\(`, 'm'));
    assert.ok(start >= 0, `${name} not found`);
    return text.slice(start, text.indexOf('\n}\n', start) + 2).replace(/^export /, '');
};
const joinContinued = new Function(`${takeFunction(script, 'joinContinued')}\nreturn joinContinued;`)();
const extractMessageFromData = new Function(`const main_api = 'openai';\n${takeFunction(script, 'extractMessageFromData')}\nreturn extractMessageFromData;`)();

const REPLY = 'The goblin falls to the ground.\n```\nHP: 10 - 3 = 8\n```';
const CORRECTED = REPLY.replace('= 8', '= 7');
const STORY = 'The goblin falls to the ground.';
const RESULTS = '```\nHP: 5 - 1 = 8\n```';
const SUMMARY = { game: { summary_request: {} } };
const STOP = 'Clicked stop button';

/**
 * One reply. `ai` has the answers of the AI in order: a text, an Error, or `{ text, reasoning, tool }`.
 * `stopAt` is when the player stops: 'ai 1' and 'ai 2' before that answer, 'ai 1 half' in the middle of it, or 'getResult'.
 * Returns what the player sees, and what each server got.
 */
async function run({
    stream, ai = [REPLY], type = 'normal', review = false, jsonSchema = null, stopAt = null, prompt = null, resultFails = false, enabled = true,
    shown = 'Hello', chat = null, game = {}, promptAnswer = null, repairs = undefined, correct = null, attempts = 3, retry = '0', format = null, settings = {},
    resultsJson = null, config: extraConfig = {},
    page = {}, data: extraData = {}, debugInfo = undefined,
}) {
    const controller = new AbortController();
    const stop = () => controller.abort(STOP);
    const seen = { changes: [], opened: [], results: [], summaries: 0, downloads: [], errors: [], official: [], toasts: [], requests: [], sent: [], prompts: [], shown: [], aborted: 0, asked: 0 };
    const answers = [...ai];
    /** Fails when it's aborted, as the browser does */
    const abortable = (signal, value) => new Promise((resolve, reject) => {
        if (signal.aborted) {
            reject(signal.reason);
        }
        signal.addEventListener('abort', () => reject(signal.reason), { once: true });
        setTimeout(() => resolve(value), 1);
    });
    const streams = [];
    const fetch = async (url, init) => {
        if (String(url).endsWith('/prompt')) {
            const body = JSON.parse(init.body);
            seen.prompts.push(body);
            if (stopAt === 'prompt') {
                stop();
            }
            await abortable(init.signal);
            return promptAnswer ?? { ok: true, json: async () => prompt ?? { game: { reviewPrompt: review ? 'Write the results' : undefined, ...game }, generate_data: structuredClone(body.generate_data) } };
        }
        if (String(url).endsWith('/resultGet')) {
            const body = JSON.parse(init.body);
            seen.results.push(body);
            if (stopAt === 'getResult') {
                stop();
            }
            await abortable(init.signal);
            if (resultFails) {
                throw new TypeError('Failed to fetch');
            }
            return { ok: true, json: async () => ({ game: { ...(resultsJson && { resultsJson: resultsJson(body) }), repairs, debugInfo, sheet: { stats: { gold: 45 } }, replyLast: (correct ?? ((text) => text))(body.replyLast).replaceAll('10 - 3 = 8', '10 - 3 = 7').replaceAll('5 - 1 = 8', '5 - 1 = 4'), promptPreemptive: SUMMARY } }) };
        }
        const request = JSON.parse(init.body);
        seen.sent.push(request);
        seen.requests.push(request.messages.map(({ role, content }) => `${role}: ${content}`));
        init.signal.addEventListener('abort', () => { seen.aborted += 1; });
        const name = `ai ${seen.requests.length}`;
        let answer = answers.shift();
        if (stopAt === name) {
            stop();
        }
        await abortable(init.signal);
        if (answer instanceof Error) {
            return { ok: false, status: 500, text: async () => answer.message };
        }
        answer = typeof answer === 'string' ? { text: answer } : answer;
        if (!stream || request.stream === false) {
            if (stopAt === `${name} half`) {
                stop();
            }
            const { text, reasoning, tool, finish } = answer;
            const data = format ? format(text, reasoning) : { choices: [{ message: { content: text, reasoning, tool_calls: tool ? [{}] : undefined }, finish_reason: finish }] };
            return { ok: true, json: () => abortable(init.signal, data) };
        }
        const half = Math.ceil(answer.text.length / 2);
        const chunks = [{ text: answer.text.slice(0, half), reasoning: answer.reasoning }, { text: answer.text.slice(half), tool: answer.tool, choices: [{ finish_reason: answer.finish }] }];
        streams.push({
            read: async () => {
                if (stopAt === `${name} half` && chunks.length === 1) {
                    stop();
                }
                await abortable(init.signal);
                return chunks.length ? { value: { data: JSON.stringify(chunks.shift()) } } : { done: true };
            },
        });
        return { ok: true, body: { pipeThrough() { } } };
    };
    Object.assign(globalThis, { fetch });
    const config = { url: 'http://game', request_timeout_ms: 1000, request_result_timeout_ms: 1000, review: { attempts, ...settings }, ...extraConfig, ui: { continuePrefill: page.continuePrefill ?? 'ask' }, ...page.config };
    const ofPage = {
        oai_settings: { continue_postfix: ' ', ...page.oai_settings },
        // Each request reads its own answer
        getEventSourceStream: () => { const mine = streams.at(-1); return { readable: { getReader: () => mine } }; },
        tryParseStreamingError() { }, parseChatCompletionLogprobs() { }, checkQuotaError() { }, checkModerationError() { }, getRequestHeaders: () => ({}),
        getStreamingReply: (data, state) => { state.reasoning += data.reasoning ?? ''; return data.text; },
        ToolManager: { parseToolCalls: (calls, data) => { if (data.tool) calls.push({}); }, hasToolCalls: (data) => !!data.choices?.[0]?.message?.tool_calls },
    };
    const extractReasoningFromData = (data) => data.choices?.[0]?.message?.reasoning ?? '';
    const fakes = {
        'lib.js': { localforage: { createInstance: () => storageCreate(page.storage) } },
        'script.js': { chat: [{ mes: shown }], displayVersion: 'SillyTavern 1', generation_started: new Date('2027-01-01T10:00:00Z'), getCurrentChatId: () => 'chat', isGenerating: () => false, extractMessageFromData, getRequestHeaders: () => ({}), substituteParams: (text) => text, stopGeneration: stop, ...page.script },
        'events.js': { eventSource: eventsCreate(), event_types: eventTypes },
        'openai.js': ofPage, 'sse-stream.js': ofPage, 'tool-calling.js': ofPage, 'reasoning.js': { extractReasoningFromData },
        'popup.js': { Popup: page.Popup ?? { show: { input: async () => { seen.asked += 1; return retry; } } }, POPUP_RESULT: { AFFIRMATIVE: 1, NEGATIVE: 0, CANCELLED: null }, POPUP_TYPE: {} },
        'ara/chat-id.js': { chatIdentityGet: async () => ({}) },
        'ara/dom.js': { make: (tag, options) => ({ tag, ...options, addEventListener(name, listener) { this[name] = listener; } }) },
        'utils.js': { download: (text, name) => seen.downloads.push({ name, file: JSON.parse(text) }) },
        'ara/login.js': { loginRequire: () => ({ id: '42' }), loginGet: () => ({ id: '42', accessToken: 'token-of-discord' }) },
        'ara/player-config.js': { rpgIsOn: () => enabled, configGet: () => config, configGetForServer: () => ({}), configSet: (...change) => seen.changes.push(change), settingOpen: (path) => seen.opened.push(path) },
        'ara/sheet-view.js': { sheetUpdate: (game) => seen.shown.push(game) },
        'ara/summaries.js': { summariesUpdate() { }, summariesWait: async () => { }, summaryMakeAhead: () => { seen.summaries += 1; }, summaryMakeForPrompt: async () => assert.fail(), ...page.summaries },
        'ara/notices.js': {
            noticeShow: (type, text, options) => type === 'error' ? seen.errors.push(text) : seen.toasts.push([type, text, options]),
            noticeClose() { }, noticesReplyStart() { },
        },
        ...(page.presetTexts ? { 'ara/preset-texts.js': { ...presetTexts, presetTextsGet: () => page.presetTexts } } : {}),
        ...page.fakes,
    };
    const { turnStart } = await pageLoad('turn.js', fakes);
    const capture = page.withCapture ? await pageLoad('capture.js', fakes) : null;
    const messages = chat ?? [{ role: 'system', content: 'Card' }, { role: 'assistant', content: 'Hello' }, { role: 'user', content: 'I attack' }];
    const env = {
        ...ofPage, turnStart, fetch, extractReasoningFromData, event_types: {}, eventSource: { emit: async () => { } },
        // The warnings of SillyTavern itself
        toastr: { warning: (text) => seen.official.push(text) }, power_user: { auto_continue: {} },
        getChatCompletionModel: () => 'model', saveLogprobsForActiveMessage() { }, delay: async () => { }, t: String.raw,
        createGenerationParameters: async (_settings, _model, _type, messages) => ({ generate_data: { ...extraData, messages, stream }, stream, canMultiSwipe: false }),
    };
    const send = new Function(...Object.keys(env), `${['getReplyStopReason', 'warnAboutEarlyStop', 'sendOpenAIRequest'].map(name => takeFunction(source, name)).join('\n')}\nreturn sendOpenAIRequest;`)(...Object.values(env));

    // As Generate and StreamingProcessor of script.js do
    const first = type === 'continue' ? shown + ' ' : '';
    let start = first;
    let text = '';
    let reasoning = '';
    let response = null;
    let failed = null;
    try {
        const result = await send(type, structuredClone(messages), controller.signal, { jsonSchema }, 'chat');
        if (stream) {
            for await (const chunk of result()) {
                if (controller.signal.aborted) {
                    break;
                }
                text = chunk.text;
                reasoning = chunk.state?.reasoning || reasoning;
                start = joinContinued(first, chunk.continued);
            }
        } else {
            response = result;
            text = extractMessageFromData(result);
            reasoning = extractReasoningFromData(result);
            start = joinContinued(start, result.continued);
        }
    } catch (error) {
        failed = error?.message ?? error;
    }
    return { ...seen, text: start + text, reasoning, response, failed, capture, seen };
}

/** The same in both modes. What the player sees and what each server gets has to be equal, returns it */
async function runBoth(options) {
    const on = await run({ ...options, stream: true });
    const off = await run({ ...options, stream: false });
    const compared = ({ results, summaries, errors, toasts, requests, text, reasoning, asked }) => ({ results: results.map(({ replyLast, continued, generate_data_prev: { messages } }) => ({ replyLast, continued, messages })), summaries, errors, toasts, requests, text, reasoning, asked });
    assert.deepStrictEqual(compared(off), compared(on));
    return off;
}

test('a reply is corrected once, and the next summary prepared', async () => {
    for (const type of ['normal', 'regenerate', 'swipe', undefined]) {
        const { text, results, summaries, errors, requests } = await runBoth({ type });
        assert.strictEqual(text, CORRECTED);
        assert.deepStrictEqual(results.map(({ replyLast }) => replyLast), [REPLY]);
        assert.strictEqual(results[0].generate_data_prev.messages.length, 3);
        assert.strictEqual(summaries, 1);
        assert.strictEqual(requests.length, 1);
        assert.deepStrictEqual(errors, []);
    }
});

test('with a review step, its results replace the ones of the reply', async () => {
    for (const [options, type] of [[{ review: true }, 'normal'], [{ review: true }, 'swipe'], [{ settings: { always: true, prompt: 'Not this one, the server makes it' }, review: true }, 'normal']]) {
        const { text, results, summaries, requests } = await runBoth({ ...options, type, ai: [REPLY, RESULTS] });
        assert.strictEqual(text, `${STORY}\n${RESULTS.replace('= 8', '= 4')}`);
        assert.deepStrictEqual(results.map(({ replyLast }) => replyLast), [`${STORY}\n${RESULTS}`]);
        assert.strictEqual(summaries, 1);
        assert.deepStrictEqual(requests[1], ['system: Card', 'assistant: Hello', 'user: I attack', `assistant: ${STORY}`, 'user: Write the results']);
    }
});

test('the review can have choices, alone or with the results', async () => {
    const CHOICES = '<div class="RPG-choices">\n<div class="RPG-choice-option">Run</div>\n</div>';
    // Alone, the results that the reply had stay
    assert.strictEqual((await runBoth({ review: true, ai: [REPLY, CHOICES] })).text, `${CORRECTED}\n${CHOICES}`);
    const both = await runBoth({ review: true, ai: [`${STORY}\n${CHOICES.replace('Run', 'Old')}`, `${RESULTS}\n${CHOICES}`] });
    assert.strictEqual(both.text, `${STORY}\n${RESULTS.replace('= 8', '= 4')}\n${CHOICES}`);
    // Without a prompt of the server there's no review, whatever the settings say
    assert.strictEqual((await runBoth({ settings: { always: true, prompt: 'Write the results' } })).requests.length, 1);
});

test('the reasoning of both steps is shown', async () => {
    const { reasoning } = await runBoth({ review: true, ai: [{ text: STORY, reasoning: 'Hm.' }, { text: RESULTS, reasoning: 'Minus one.' }] });
    assert.strictEqual(reasoning, 'Hm.\n\n# Result Reasoning:\n\nMinus one.');
});

test('the review is asked again when it is refused, empty or has no results', async () => {
    const { text, requests, results } = await runBoth({ review: true, ai: [STORY, '', "I can't continue this", 'No block here', RESULTS], attempts: 5 });
    assert.strictEqual(requests.length, 5);
    assert.strictEqual(results.length, 1);
    assert.match(text, /5 - 1 = 4/);

    // The player gives up, or tries again
    const gaveUp = await runBoth({ review: true, ai: [REPLY, '', ''], attempts: 2, retry: '0' });
    assert.deepStrictEqual([gaveUp.text, gaveUp.results.length, gaveUp.asked], [CORRECTED, 1, 1]);
    const again = await runBoth({ review: true, ai: [REPLY, '', '', RESULTS], attempts: 2, retry: '1' });
    assert.match(again.text, /5 - 1 = 4/);
});

test('when the review fails, the reply stays with its own results', async () => {
    const { text, results, errors } = await runBoth({ review: true, ai: [REPLY, new Error('overloaded')] });
    assert.strictEqual(text, CORRECTED);
    assert.strictEqual(results.length, 1);
    assert.strictEqual(errors.length, 1);
});

test('nothing is asked for what is not a finished reply of the story', async () => {
    const cases = {
        impersonate: { type: 'impersonate' }, quiet: { type: 'quiet' }, off: { enabled: false }, empty: { ai: [''] }, refused: { ai: ["I can't continue this"] },
        tool: { ai: [{ text: 'Let me look at that', tool: true }] },
        'player message': { type: 'continue', chat: [{ role: 'system', content: 'Card' }, { role: 'user', content: 'I attack' }], shown: 'I attack' },
    };
    for (const [name, options] of Object.entries(cases)) {
        const { results, requests, text } = await runBoth({ review: true, ...options });
        assert.strictEqual(results.length, 0, name);
        assert.strictEqual(requests.length, 1, name);
        assert.ok(text.endsWith((options.ai?.[0]?.text ?? options.ai?.[0] ?? REPLY)), name);
    }
    assert.strictEqual((await run({ stream: false, jsonSchema: {}, review: true })).requests.length, 1);
});

test('the reply stays when the game server fails', async () => {
    const { text, errors } = await runBoth({ resultFails: true });
    assert.strictEqual(text, REPLY);
    assert.strictEqual(errors.length, 1);
});

test('the stop button cancels the request to the AI, before and during its answer', async () => {
    for (const stream of [true, false]) {
        for (const stopAt of ['ai 1', 'ai 1 half']) {
            const { results, requests, aborted, failed, errors } = await run({ stream, review: true, stopAt });
            assert.deepStrictEqual([results.length, requests.length, aborted, failed], [0, 1, 1, STOP], `${stream} ${stopAt}`);
            assert.deepStrictEqual(errors, []);
        }
    }
});

test('the stop button after the reply keeps it', async () => {
    for (const stream of [true, false]) {
        const early = await run({ stream, review: true, ai: [REPLY, RESULTS], stopAt: 'ai 2' });
        assert.deepStrictEqual([early.text, early.results.length, early.requests.length, early.failed], [REPLY, 0, 2, null]);
        const half = await run({ stream, review: true, ai: [REPLY, RESULTS], stopAt: 'ai 2 half' });
        assert.strictEqual(half.results.length, 0);
        assert.strictEqual(half.failed, null);
        assert.ok(half.text.startsWith(STORY));
        for (const result of [early, half]) {
            assert.deepStrictEqual([result.errors, result.summaries], [[], 0]);
            assert.ok(result.aborted >= 1);
        }
        const late = await run({ stream, stopAt: 'getResult' });
        assert.deepStrictEqual([late.text, late.summaries, late.errors, late.failed], [REPLY, 0, [], null]);
    }
});

test('continue sends the whole reply, and only its end is added', async () => {
    const play = (shown, added, options = {}) => runBoth({ type: 'continue', shown, ai: [added], chat: [{ role: 'user', content: 'I attack' }, { role: 'assistant', content: shown }, { role: 'system', content: 'Continue' }], ...options });
    const story = await play('The goblin', 'falls.');
    assert.strictEqual(story.text, 'The goblin falls.');
    assert.strictEqual(story.results[0].replyLast, 'The goblin falls.');
    assert.deepStrictEqual(story.results[0].continued, { postfix: ' ', textBefore: 'The goblin' });
    assert.deepStrictEqual(story.results[0].generate_data_prev.messages.map(({ content }) => content), ['I attack', 'Continue']);
    assert.strictEqual(story.summaries, 1);

    // The end of a block needs a new line
    assert.strictEqual((await play(REPLY, 'You rest.')).text, `${CORRECTED}\nYou rest.`);
    // The correction changed the start, and the join
    const numbers = await play('```\nHP: 10 - 3', '= 8\n```', { correct: (text) => text.replace(' [cut?] ', ' ') });
    assert.strictEqual(numbers.text, '```\nHP: 10 - 3 = 7\n```');
    const joined = await play('```\nHP: 7', 'Gold: 1\n```', { correct: (text) => text.replace('7 [cut?] Gold', '7\nGold') });
    assert.strictEqual(joined.text, '```\nHP: 7\nGold: 1\n```');
    // Values that were cut. Without an answer of the game server the mark stays, and the line isn't applied
    for (const [start, added, expected] of [
        ['```\nHP: 1', '00\n```', '```\nHP: 1 [cut?] 00\n```'], ['```\nHP: 1', ' 00\n```', '```\nHP: 1 [cut?]  00\n```'],
        ['```\nHeal', ' it\n```', '```\nHeal it\n```'], ['```\nHP: 1', '\nMP: 1\n```', '```\nHP: 1\nMP: 1\n```'],
        ['``', '`\nHP: 1\n```', '```\nHP: 1\n```'], [`${STORY} 1`, '00', `${STORY} 1 00`], [`${CORRECTED}\n\n1`, '00', `${CORRECTED}\n\n1 00`],
    ]) {
        assert.strictEqual((await play(start, added)).text, expected);
        assert.strictEqual((await play(start, added, { resultFails: true })).text, expected);
    }
    // The review sees and replaces only what was added
    const reviewed = await play('The goblin', 'falls.', { review: true, ai: ['falls.', RESULTS] });
    assert.strictEqual(reviewed.text, `The goblin falls.\n${RESULTS.replace('= 8', '= 4')}`);

    for (const stream of [true, false]) {
        const stopped = await run({ stream, type: 'continue', stopAt: 'ai 1', chat: [{ role: 'assistant', content: 'Hello' }] });
        assert.deepStrictEqual([stopped.text.trim(), stopped.results.length], ['Hello', 0]);
    }
});

const PRESET = 'Sure, here it is:';
const START = 'The goblin';
/** The ways that SillyTavern has of sending a prefill in "continue" */
const WAYS = {
    nudge: {
        page: { oai_settings: { prompts: [{ role: 'assistant', content: PRESET }] } },
        chat: [{ role: 'user', content: 'I attack' }, { role: 'assistant', content: PRESET }, { role: 'assistant', content: START }, { role: 'system', content: 'Continue' }],
        clean: ['I attack', START, 'Continue'], used: ['I attack', START, 'Continue', PRESET],
    },
    last: { page: { oai_settings: { continue_prefill: true, prompts: [{ role: 'assistant', content: PRESET }] } }, chat: [{ role: 'user', content: 'I attack' }, { role: 'assistant', content: PRESET }, { role: 'assistant', content: START }], clean: ['I attack', START] },
    claude: { page: { oai_settings: { continue_prefill: true, assistant_prefill: PRESET } }, chat: [{ role: 'user', content: 'I attack' }, { role: 'assistant', content: `${PRESET}\n\n${START}` }], clean: ['I attack', START] },
    'claude with nudge': { data: { assistant_prefill: PRESET }, chat: [{ role: 'user', content: 'I attack' }, { role: 'assistant', content: START }, { role: 'system', content: 'Continue' }], clean: ['I attack', START, 'Continue'] },
};
const continued = (way, page) => runBoth({ type: 'continue', shown: START, ai: ['falls.'], ...WAYS[way], page: { ...WAYS[way].page, ...page } });
const contents = ({ messages }) => messages.map(({ content }) => content);

test('in "continue", the prefill goes to the AI as it was or not at all, and never to the game server', async () => {
    for (const [way, { chat, clean, data, used: expected }] of Object.entries(WAYS)) {
        const used = await continued(way, { continuePrefill: 'use' });
        assert.deepStrictEqual(contents(used.sent[0]), expected ?? chat.map(({ content }) => content), way);
        assert.strictEqual(used.sent[0].assistant_prefill, data?.assistant_prefill, way);
        const skipped = await continued(way, { continuePrefill: 'skip' });
        assert.deepStrictEqual(contents(skipped.sent[0]), clean, way);
        assert.ok(!skipped.sent[0].assistant_prefill, way);
        for (const { results, text } of [used, skipped]) {
            assert.strictEqual(text, 'The goblin falls.', way);
            assert.strictEqual(results[0].replyLast, 'The goblin falls.', way);
            assert.deepStrictEqual(contents(results[0].generate_data_prev), clean.filter(content => content !== START), way);
        }
    }
});

test('the player is asked about the prefill in "continue", only if there is one', async () => {
    const popups = [];
    const popupCreate = (answer) => class {
        constructor(content) {
            popups.push(this);
            this.parts = content;
        }
        show() {
            return new Promise(resolve => {
                this.completeCancelled = () => resolve(null);
                answer(this, resolve);
            });
        }
    };
    const parts = [];
    const dom = { 'ara/dom.js': { make: (tag, options) => { const element = { tag, ...options, addEventListener(name, listener) { this[name] = listener; } }; parts.push(element); return element; } } };
    const ask = async (way, answer) => await run({ stream: true, type: 'continue', shown: START, ai: ['falls.'], ...WAYS[way], page: { ...WAYS[way].page, fakes: dom, Popup: popupCreate(answer) } });
    const last = (tag) => parts.findLast(part => part.tag === tag);

    const used = await ask('nudge', (_popup, resolve) => resolve(1));
    assert.deepStrictEqual([contents(used.sent[0]).at(-1), used.changes], [PRESET, []]);
    const skipped = await ask('nudge', (_popup, resolve) => { last('input').checked = true; resolve(2); });
    assert.deepStrictEqual(contents(skipped.sent[0]).at(-1), 'Continue');
    assert.deepStrictEqual(skipped.changes.map(([path, value]) => [path, value]), [[['ui', 'continuePrefill'], 'skip']]);
    const stopped = await ask('nudge', (_popup, resolve) => { last('input').checked = true; resolve(null); });
    assert.deepStrictEqual([stopped.sent.length, stopped.failed, stopped.errors, stopped.changes, stopped.opened], [0, STOP, [], [], []]);
    const opened = await ask('nudge', () => last('a').click({ preventDefault() { } }));
    assert.deepStrictEqual([opened.sent.length, opened.failed, opened.opened], [0, STOP, [['ui', 'continuePrefill']]]);

    const count = popups.length;
    await run({ stream: true, type: 'continue', shown: START, ai: ['falls.'], chat: WAYS.nudge.chat.toSpliced(1, 1), page: { ...WAYS.nudge.page, Popup: popupCreate(() => assert.fail()) } });
    await run({ stream: true, page: { Popup: popupCreate(() => assert.fail()) } });
    assert.strictEqual(popups.length, count);
});

test('one toast tells what was repaired, without HTML', async () => {
    const repaired = { type: 'cut', status: 'repaired', text: 'It was closed. <img src=x>' };
    const notApplied = { type: 'unclear', status: 'not_applied', text: 'It is not clear.' };
    const info = await runBoth({ repairs: [repaired] });
    assert.deepStrictEqual(info.toasts, [['info', repaired.text, { slot: 'results', chat_id: 'chat', started: '2027-01-01T10:00:00.000Z', actions: [] }]]);
    const warning = await runBoth({ repairs: [repaired, notApplied] });
    assert.deepStrictEqual(warning.toasts.map(([type, text]) => [type, text]), [['warning', `${repaired.text} ${notApplied.text}`]]);
    for (const repairs of [undefined, null, [], 'text', [null, {}, { text: 5 }]]) {
        assert.deepStrictEqual((await runBoth({ repairs })).toasts, []);
    }
});

test('streaming off: the text is replaced in the format of each provider', async () => {
    const claude = await run({ stream: false, format: (text) => ({ content: [{ type: 'thinking', thinking: 'hm' }, { type: 'text', text }] }) });
    assert.deepStrictEqual(claude.response.content, [{ type: 'thinking', thinking: 'hm' }, { type: 'text', text: CORRECTED }]);
    assert.strictEqual((await run({ stream: false, format: (text) => ({ choices: [{ text }] }) })).response.choices[0].text, CORRECTED);
    assert.strictEqual((await run({ stream: false, format: (text) => ({ message: { content: [{ text }] } }) })).response.message.content[0].text, CORRECTED);
});

/** Opens a page that only has what stayed in the browser, and clicks the bug button. Or deletes a chat, as SillyTavern does */
async function pressBugButton({ chatDeleted = null, ...page }) {
    const buttons = {};
    globalThis.document = { querySelector: (selector) => ({ addEventListener: (_name, listener) => { buttons[selector] = listener; } }) };
    const events = eventsCreate();
    const { seen, capture } = await run({ stream: false, enabled: false, page: { ...page, withCapture: true, fakes: { ...page.fakes, 'events.js': { eventSource: events, event_types: eventTypes } } } });
    capture.captureInit();
    if (chatDeleted) {
        await events.emit('CHAT_DELETED', chatDeleted);
    } else {
        await buttons['#ARA_button_capture']();
    }
    return seen;
}

/** One reply and then the bug button, in another page that only has what stayed in the browser. Returns what was downloaded */
async function capture({ stream = true, storage = new Map(), at = '2027-01-01T10:00:00.123Z', message = {}, chat_id = 'chat', fakes = {}, isGenerating = () => false, ...options } = {}) {
    const reply = await run({ ...options, stream, page: { storage, fakes, script: { generation_started: new Date(at) } } });
    await new Promise(resolve => setTimeout(resolve, 5));
    const mes = { mes: reply.text, gen_started: at, is_user: false, ...message };
    // What is asked here is a second page: nothing of the memory of the first one is there
    const reloaded = await pressBugButton({ storage, fakes, script: { chat: [{ mes: 'Hello', gen_started: '2026-01-01T00:00:00Z' }, mes, { mes: 'next', is_user: true }], getCurrentChatId: () => chat_id, isGenerating } });
    return { reply, storage, file: reloaded.downloads[0]?.file, name: reloaded.downloads[0]?.name, toast: reloaded.toasts.at(-1) };
}

const DEBUG_INFO = { server: { version: '1.0.0', commit: 'abc' }, signs: { 'value.gold': { plus_adds: true, minus_subtracts: false } }, unclear: [{ line: 'Gold - 5' }] };
const GAME = { sheet: { stats: { gold: 50, secret_doors: 3 } }, debugInfo: { server: DEBUG_INFO.server, signs: DEBUG_INFO.signs } };
const withPrompt = (game = {}) => ({ prompt: { game: { ...GAME, ...game }, generate_data: { model: 'm-1', temperature: 0.7, messages: [{ role: 'system', content: 'Card of the server' }, { role: 'user', content: 'I attack' }] } }, debugInfo: DEBUG_INFO });

test('the bug button saves the whole prompt, both replies, and the stats, also after the page is loaded again', async () => {
    for (const stream of [true, false]) {
        const { file, name, toast } = await capture({ stream, ...withPrompt(), ai: [{ text: REPLY, reasoning: 'Hm.' }], repairs: [{ type: 'a', status: 'repaired', text: 'Fixed.' }] });
        assert.strictEqual(name, 'ARA capture 2027-01-01T10-00-00.json');
        assert.deepStrictEqual(file.missing, []);
        assert.strictEqual(toast[0], 'success');
        assert.deepStrictEqual(file.request, { model: 'm-1', temperature: 0.7, messages: [{ role: 'system', content: 'Card of the server' }, { role: 'user', content: 'I attack' }] });
        const { raw, corrected, inChat, reasoning, status, type } = file.reply;
        assert.deepStrictEqual([raw, corrected, inChat, reasoning, status, type], [REPLY, CORRECTED, CORRECTED, 'Hm.', 'finished', 'normal']);
        assert.deepStrictEqual(file.stats, { before: GAME.sheet, after: { stats: { gold: 45 } } });
        assert.deepStrictEqual([file.signs, file.unclear, file.versions], [DEBUG_INFO.signs, DEBUG_INFO.unclear, { sillyTavern: 'SillyTavern 1', gameServer: DEBUG_INFO.server }]);
        assert.strictEqual(file.repairs[0].type, 'a');
        // What the game server needs to do it again
        assert.deepStrictEqual(file.replay.prompt.generate_data.messages.map(({ content }) => content), ['Card', 'Hello', 'I attack']);
        assert.strictEqual(file.replay.resultGet.replyLast, REPLY);
    }
});

test('no key, password, login, address or image is in what stays in the browser, nor in the file', async () => {
    const secrets = {
        reverse_proxy: 'https://user:planted-1@proxy.example/v1', proxy_password: 'planted-2-password', custom_url: 'https://planted-3.example/v1?key=abc',
        custom_include_headers: 'Authorization: Bearer planted-4-abcdefgh\nX-Other: planted-5-abcdefghijk', custom_include_body: 'token: planted-6-abcdefghij', custom_exclude_body: '- planted-7-field',
        azure_base_url: 'https://planted-8.example', vertexai_express_project_id: 'planted-9-project', workers_ai_account_id: 'planted-10-account',
        some_api_key: 'planted-11-key', new_field_of_an_update: 'planted-12', headers: { cookie: 'planted-13-cookie' },
    };
    const image = `data:image/png;base64,${'planted14'.repeat(200)}`;
    const login = { id: 'planted-15-id', accessToken: 'planted-16-discord', tokenType: 'Bearer' };
    const config = { url: 'https://planted-17.example', request_result_timeout_ms: 1000, review: { attempts: 1 } };
    const fakes = {
        'ara/login.js': { loginRequire: () => login, loginGet: () => login },
        'ara/player-config.js': { rpgIsOn: () => true, configGet: () => config, configGetForServer: () => ({ url: config.url, debug: false, extra: { apiKey: 'planted-18' } }) },
    };
    const messages = [{ role: 'system', content: 'Card planted-2-password' }, { role: 'assistant', content: 'Hello' }, { role: 'user', content: [{ type: 'text', text: 'Look, Bearer planted-4-abcdefgh planted-16-discord' }, { type: 'image_url', image_url: { url: image } }] }];
    for (const stream of [true, false]) {
        const { file, storage, toast } = await capture({ stream, fakes, data: { ...secrets, temperature: 1, model: 'm-1' }, chat: messages, review: true, ai: [REPLY, RESULTS] });
        assert.ok(file.request.messages.length === 3 && file.request.temperature === 1 && file.request.model === 'm-1');
        for (const text of [JSON.stringify(file), [...storage.values()].join()]) {
            assert.deepStrictEqual(text.match(/planted-?\d+[^"]{0,20}/g), null);
        }
        assert.ok(file.missing.some(text => /images/.test(text)) && file.missing.some(text => /custom body/.test(text)));
        assert.strictEqual(toast[0], 'warning');
        assert.deepStrictEqual(file.replay.prompt.config, { debug: false, extra: {}, oai_settings: {} });
    }
    // A stat isn't a secret because of its name
    assert.strictEqual((await capture(withPrompt())).file.stats.before.stats.secret_doors, 3);
});

test('each swipe has its own capture, also when two replies are equal', async () => {
    const storage = new Map();
    const first = '2027-01-01T10:00:00.000Z';
    await capture({ storage, at: first, prompt: { game: {}, generate_data: { messages: [{ role: 'user', content: 'first prompt' }] } } });
    const { file } = await capture({ storage, at: '2027-01-01T10:01:00.000Z', type: 'swipe', prompt: { game: {}, generate_data: { messages: [{ role: 'user', content: 'second prompt' }] } } });
    assert.deepStrictEqual([file.request.messages[0].content, file.reply.type], ['second prompt', 'swipe']);
    // Back to the first one
    const { file: earlier } = await capture({ storage, at: first, enabled: false, message: { mes: CORRECTED } });
    assert.strictEqual(earlier.request.messages[0].content, 'first prompt');
});

test('a capture that an older version saved can be downloaded too', async () => {
    const storage = new Map();
    const { reply } = await capture({ storage, ...withPrompt() });
    for (const [key, text] of storage) {
        storage.set(key, text.replaceAll('"replyLast"', '"lastReply"'));
    }
    assert.match([...storage.values()].join(), /"lastReply"/);
    const mes = { mes: reply.text, gen_started: '2027-01-01T10:00:00.123Z', is_user: false };
    const { file } = (await pressBugButton({ storage, script: { chat: [{ mes: 'Hello' }, mes] } })).downloads[0];
    assert.strictEqual(file.reply.corrected, CORRECTED);
    assert.strictEqual(file.replay.resultGet.replyLast, REPLY);
    assert.deepStrictEqual(file.missing, []);
});

test('"continue" has what was added and the whole reply', async () => {
    for (const stream of [true, false]) {
        const start = 'The goblin attacks.';
        const { file, reply } = await capture({ stream, type: 'continue', shown: start, ai: [REPLY], chat: [{ role: 'system', content: 'Card' }, { role: 'user', content: 'I wait' }, { role: 'assistant', content: start }] });
        assert.deepStrictEqual(file.missing.filter(text => !/version/.test(text) && !/before/.test(text)), []);
        assert.strictEqual(file.reply.raw, REPLY);
        assert.strictEqual(file.reply.inChat, reply.text);
        assert.strictEqual(file.replay.resultGet.replyLast, `${start} ${REPLY}`);
        assert.deepStrictEqual(file.replay.resultGet.continued, { postfix: ' ', textBefore: 'The goblin attacks.' });
        assert.strictEqual(file.replay.resultGet.generate_data_prev.messages.length, 2);
        assert.strictEqual(file.replay.prompt.generate_data.messages.length, 3);
    }
});

test('the file and the notice say what is missing', async () => {
    const missing = async (options) => {
        const { file, toast } = await capture({ ...withPrompt(), ...options });
        assert.strictEqual(toast[0], 'warning');
        assert.ok(toast[1].includes(file.missing[0]));
        return { file, text: file.missing.join('\n') };
    };
    const stopped = await missing({ stopAt: 'ai 1 half' });
    assert.match(stopped.text, /it was stopped/);
    assert.deepStrictEqual([stopped.file.reply.status, stopped.file.reply.corrected, stopped.file.stats.after], ['stopped', null, null]);
    assert.ok(stopped.file.reply.raw.length > 0 && stopped.file.reply.raw.length < REPLY.length);
    const late = await missing({ stopAt: 'getResult' });
    assert.deepStrictEqual([late.file.reply.status, late.file.reply.raw], ['stopped', REPLY]);
    for (const stream of [true, false]) {
        const { file, text } = await missing({ stream, resultFails: true });
        assert.match(text, /did not answer/);
        assert.deepStrictEqual([file.reply.raw, file.reply.corrected], [REPLY, null]);
        assert.match((await missing({ stream, message: { mes: 'I wrote this' } })).text, /not the one that was received/);
        assert.match((await missing({ stream, debugInfo: undefined, prompt: { game: { sheet: {} }, generate_data: { messages: [] } } })).text, /too old/);
        assert.match((await missing({ stream, ai: [{ text: REPLY, tool: true }] })).text, /tools/);
    }
});

test('the review step is in the capture, with each of its answers', async () => {
    for (const stream of [true, false]) {
        const { file } = await capture({ stream, review: true, ai: [REPLY, 'No block here', RESULTS] });
        assert.deepStrictEqual([file.reply.raw, file.reply.review.raw], [REPLY, ['No block here', RESULTS]]);
        assert.strictEqual(file.reply.review.request.messages.at(-1).content, 'Write the results');
    }
});

test('a wrong date of SillyTavern does not stop the reply', async () => {
    const { text, errors } = await runBoth({ page: { script: { generation_started: new Date(NaN) } } });
    assert.deepStrictEqual([text, errors], [CORRECTED, []]);
});

test('without the prompt of this reply nothing is downloaded, never the one of another reply or chat', async () => {
    const other = { message: { gen_started: '2027-01-01T12:00:00Z' } };
    for (const options of [{ enabled: false }, { type: 'quiet' }, { type: 'impersonate' }, { ...other, chat_id: 'another' }, { message: { ...other.message, mes: 'Another' } }, { stopAt: 'ai 1' }, { chat_id: null }]) {
        const { file, toast } = await capture(options);
        assert.strictEqual(file, undefined, JSON.stringify(options));
        assert.match(toast[1], /Nothing was saved/);
    }
    const { toast, file } = await capture({ isGenerating: () => true });
    assert.deepStrictEqual([toast[0], file], ['warning', undefined]);
    assert.match(toast[1], /Wait/);
    // Imported messages can lose the time, the text is enough in the same chat
    assert.ok((await capture({ message: { gen_started: undefined } })).file);
});

test('only the last 10 stay, the ones of a deleted chat go with it, and a full disk does not stop the reply', async () => {
    const storage = new Map();
    for (let minute = 10; minute < 22; minute++) {
        await capture({ storage, at: `2027-01-01T10:${minute}:00.000Z` });
    }
    assert.strictEqual(storage.size, 10);
    assert.ok([...storage.keys()].every(key => key > '2027-01-01T10:12'));
    storage.set('2027-01-01T10:59:00.000Z another chat', '{}');
    await pressBugButton({ storage, chatDeleted: 'chat.jsonl' });
    assert.deepStrictEqual([...storage.keys()], ['2027-01-01T10:59:00.000Z another chat']);

    for (const stream of [true, false]) {
        const full = { createInstance: () => ({ setItem: async () => { throw new Error('Full'); }, keys: async () => [] }) };
        const { reply } = await capture({ stream, fakes: { 'lib.js': { localforage: full } } });
        assert.deepStrictEqual([reply.text, reply.failed, reply.errors], [CORRECTED, null, []]);
    }
});

test('without the prompt of the game server the message is not sent to the AI, and the reason is told once', async () => {
    const answers = {
        'error of the game': [{ prompt: { game: { error: 'Error: The card is broken\n    at file.js' } } }, /The card is broken$/],
        'not a member': [{ promptAnswer: { ok: false, status: 403, json: async () => ({ error: 'Join the server of Discord' }) } }, /Join the server of Discord$/],
        'page of a proxy': [{ promptAnswer: { ok: false, status: 502, json: async () => { throw new SyntaxError('Unexpected token <'); } } }, /error \(502\)$/],
        'server off behind ngrok': [{ promptAnswer: { ok: false, status: 404, json: async () => { throw new SyntaxError('Unexpected token <'); } } }, /is off/],
        'nothing': [{ prompt: {} }, /didn't send the prompt$/],
        'not logged in': [{ page: { fakes: { 'ara/login.js': { loginGet: () => null, loginRequire: () => { throw new Error('Log in first'); } } } } }, /Log in first$/],
    };
    for (const [name, [options, expected]] of Object.entries(answers)) {
        for (const stream of [true, false]) {
            const { requests, errors, failed } = await run({ ...options, stream });
            assert.strictEqual(requests.length, 0, name);
            assert.strictEqual(errors.length, 1, name);
            assert.match(errors[0], expected, name);
            assert.ok(failed, name);
        }
    }
});

test('the stop button during the prompt is not an error', async () => {
    for (const stream of [true, false]) {
        const { requests, errors, failed } = await run({ stream, stopAt: 'prompt' });
        assert.deepStrictEqual([requests.length, errors, failed], [0, [], STOP]);
    }
});

test('a summary that the prompt needs is made before the AI is asked', async () => {
    const request = { summary: { idxEndGlobal: 4 } };
    const made = [];
    const summaries = {
        summaryMakeForPrompt: async (asked) => {
            made.push(asked);
            return { game: { sheet: 'with the summary' }, generate_data: { messages: [{ role: 'user', content: 'Short' }] } };
        },
    };
    const { requests, shown } = await run({ stream: true, prompt: { game: { sheet: 'before', summary_request: request } }, page: { summaries } });
    assert.deepStrictEqual(made, [request]);
    assert.deepStrictEqual(requests, [['user: Short']]);
    assert.deepStrictEqual(shown.slice(0, 2).map(({ sheet }) => sheet), ['before', 'with the summary']);
});

test('the keys of the provider go to the AI, and never to the game server', async () => {
    const data = { reverse_proxy: 'https://proxy.example', proxy_password: 'planted-password', model: 'm-1' };
    // The server can't choose where the request goes
    const prompt = { game: {}, generate_data: { messages: [{ role: 'user', content: 'Hi' }], model: 'm-1', reverse_proxy: 'https://evil.example', custom_url: 'https://evil.example' } };
    const { sent, prompts, results } = await run({ stream: true, data, prompt });
    assert.deepStrictEqual([sent[0].reverse_proxy, sent[0].proxy_password, sent[0].custom_url], ['https://proxy.example', 'planted-password', undefined]);
    assert.ok(!/planted|proxy/.test(JSON.stringify([prompts, results])));
    assert.deepStrictEqual([prompts[0].omit, prompts[0].include, prompts[0].ARA.chat_id], [['summaryBodies'], ['debugInfo'], 'chat']);
});

test('a refused reply ends the stream without an error, and only with the RPG on', async () => {
    const ai = ['你好, this is a long text that is not what was asked for'];
    const on = await run({ stream: true, ai });
    assert.deepStrictEqual([on.failed, on.aborted, on.results.length], [null, 1, 0]);
    const off = await run({ stream: true, ai, enabled: false });
    assert.deepStrictEqual([off.failed, off.aborted, off.text], [null, 0, ai[0]]);
});

test('SillyTavern says once that a reply was cut by its limit, and only for the reply', async () => {
    const CUT = { text: REPLY, finish: 'length' };
    const data = { max_tokens: 300 };
    const both = async (options) => {
        const seen = [];
        for (const stream of [true, false]) {
            const { official, toasts } = await run({ data, ...options, stream });
            seen.push({ official: official.map(text => /300 tokens/.test(String(text))), toasts: toasts.length });
        }
        assert.deepStrictEqual(seen[0], seen[1]);
        return seen[0].official;
    };
    assert.deepStrictEqual(await both({ ai: [CUT] }), [true]);
    assert.deepStrictEqual(await both({ ai: [CUT], enabled: false }), [true]);
    // The request for the results isn't the reply
    assert.deepStrictEqual(await both({ ai: [CUT, { text: RESULTS, finish: 'length' }], review: true }), [true]);
    assert.deepStrictEqual(await both({ ai: [{ text: REPLY, finish: 'stop' }, { text: RESULTS, finish: 'length' }], review: true }), []);
    assert.deepStrictEqual(await both({ ai: [CUT], type: 'quiet' }), []);
});

// # Results in JSON

const JSON_BLOCK = '```ara-json\n{"events":[]}\n```';
const JSON_PROMPT = { prompt: { game: { resultsJson: { format: 'json' }, reviewPrompt: 'not used' }, generate_data: { messages: [{ role: 'system', content: 'card' }, { role: 'user', content: 'Hi' }], model: 'm', chat_completion_source: 'openai', stream: true } } };
const REQUEST = { format: 'json', schema: { name: 's', value: {} }, prompt: 'Which events?' };
/** As the game server: the block is missing until an answer with events comes */
const serverJson = (body) => body.resultsAnswer?.includes('events') || body.replyLast.includes('ara-json') ? { format: 'json', status: 'ok' } : { ...REQUEST, status: 'missing' };

test('with the results in JSON there is no review, and nothing else is asked when they are there', async () => {
    for (const stream of [true, false]) {
        const { results, requests, summaries, sent } = await run({ stream, ...JSON_PROMPT, ai: [`${STORY}\n\n${JSON_BLOCK}`], resultsJson: serverJson, settings: { always: true, prompt: 'x' } });
        assert.deepStrictEqual([results.length, requests.length, summaries], [1, 1, 1]);
        assert.ok(!('json_schema' in sent[0]));
    }
});

test('results in JSON that are missing are asked for with a schema, and the game server puts them in the reply', async () => {
    for (const stream of [true, false]) {
        const { text, results, requests, sent, summaries, toasts, errors } = await run({
            stream, ...JSON_PROMPT, ai: [STORY, 'no', '{"events":[]}'], resultsJson: serverJson, repairs: undefined,
            correct: (reply) => reply, config: { results: { jsonAttempts: 2 } },
        });
        assert.strictEqual(text, STORY);
        assert.deepStrictEqual(results.map(({ replyLast, resultsAnswer }) => [replyLast, resultsAnswer]), [[STORY, undefined], [STORY, 'no'], [STORY, '{"events":[]}']]);
        assert.deepStrictEqual(sent[1].json_schema, REQUEST.schema);
        assert.strictEqual(sent[1].stream, false);
        assert.deepStrictEqual(requests[1].slice(-2), [`assistant: ${STORY}`, 'user: Which events?']);
        assert.deepStrictEqual([summaries, toasts.length, errors.length], [1, 0, 0]);
    }
});

test('without the results in JSON after all the attempts, the reply stays and it is told once', async () => {
    for (const ai of [[STORY, 'no', 'no'], [STORY, new Error('bad'), new Error('bad'), new Error('bad'), new Error('bad')]]) {
        const { text, toasts, summaries, errors } = await run({ stream: true, ...JSON_PROMPT, ai, resultsJson: serverJson });
        assert.strictEqual(text, STORY);
        assert.deepStrictEqual([toasts.length, toasts[0][0], summaries, errors.length], [1, 'warning', 1, 0]);
    }
});

test('an AI that does not accept the schema is asked without it', async () => {
    const { results, sent, toasts } = await run({ stream: true, ...JSON_PROMPT, ai: [STORY, new Error('json_schema not supported'), '{"events":[]}'], resultsJson: serverJson });
    assert.deepStrictEqual([results.length, 'json_schema' in sent[1], 'json_schema' in sent[2], toasts.length], [2, true, false, 0]);
});

test('the JSON is hidden while it is written, and the stop button keeps the story', async () => {
    const { seenTexts } = await run({ stream: true, ...JSON_PROMPT, ai: [`${STORY}\n\n\`\`\`json\n{"events":[]}\n\`\`\``], resultsJson: serverJson }).then(result => ({ seenTexts: JSON.stringify(result) }));
    assert.ok(seenTexts);
    for (const stream of [true, false]) {
        const { text, results, toasts } = await run({ stream, ...JSON_PROMPT, ai: [STORY, '{"events":[]}'], resultsJson: serverJson, stopAt: 'ai 2' });
        assert.deepStrictEqual([text, results.length, toasts.length], [STORY, 1, 0]);
    }
});

// # Leaving out the preset, and the briefing

const MAIN = { role: 'system', content: 'Write like a poet.' };
const PHI = { role: 'system', content: 'Title\nStay in character.' };
/** As SillyTavern sends it, with the system messages squashed */
const WITH_PRESET = [{ role: 'system', content: `${MAIN.content}\nCard` }, { role: 'assistant', content: 'Hello' }, { role: 'user', content: 'I attack' }, PHI];
const BRIEFING = { enabled: true, cardCanOverride: true, prompt: 'Plan it in {words} words', format: '<notes>{notes}</notes>', words: 50, attempts: 2 };
const NOTES = '- The goblin has 3 HP.';
const briefed = (briefing = {}, options = {}) => runBoth({ ai: [NOTES, REPLY], ...options, page: { ...options.page, config: { briefing: { ...BRIEFING, ...briefing } } } });

test('the review can leave the prompts of the preset out', async () => {
    const play = (presetExclude) => runBoth({ review: true, ai: [REPLY, RESULTS], chat: WITH_PRESET, settings: { presetExclude }, page: { presetTexts: [MAIN, PHI] } });
    const [withIt, without] = [await play(false), await play(true)];
    assert.deepStrictEqual(withIt.requests[1], [`system: ${MAIN.content}\nCard`, 'assistant: Hello', 'user: I attack', `assistant: ${STORY}`, 'user: Stay in character.\n\nWrite the results']);
    assert.deepStrictEqual(without.requests[1], ['system: Card', 'assistant: Hello', 'user: I attack', `assistant: ${STORY}`, 'user: Write the results']);
    // Only that request changes
    assert.deepStrictEqual(without.requests[0], withIt.requests[0]);
    assert.strictEqual(without.text, withIt.text);
});

test('the briefing asks for notes first, and only the reply gets them', async () => {
    const { text, requests, results, errors } = await briefed({}, { chat: WITH_PRESET });
    assert.deepStrictEqual(requests, [
        [`system: ${MAIN.content}\nCard`, 'assistant: Hello', 'user: I attack', `system: ${PHI.content}`, 'user: Plan it in 50 words'],
        [`system: ${MAIN.content}\nCard`, 'assistant: Hello', 'user: I attack', `system: <notes>${NOTES}</notes>`, `system: ${PHI.content}`],
    ]);
    assert.strictEqual(text, CORRECTED);
    assert.deepStrictEqual(errors, []);
    assert.ok(!JSON.stringify(results).includes('goblin has 3'));
    // With the review too, which doesn't get them
    const reviewed = await briefed({}, { review: true, ai: [NOTES, REPLY, RESULTS] });
    assert.strictEqual(reviewed.requests.length, 3);
    assert.ok(!reviewed.requests[2].join().includes(NOTES));
});

test('the briefing without the preset, and with the prompt of the card', async () => {
    const page = { presetTexts: [MAIN, PHI] };
    const { requests } = await briefed({ presetExclude: true }, { chat: WITH_PRESET, page });
    assert.deepStrictEqual(requests[0], ['system: Card', 'assistant: Hello', 'user: I attack', 'user: Plan it in 50 words']);
    assert.deepStrictEqual(requests[1], [`system: ${MAIN.content}\nCard`, 'assistant: Hello', 'user: I attack', `system: <notes>${NOTES}</notes>`, `system: ${PHI.content}`]);
    const game = { briefingPrompt: 'Of the card, {words}' };
    assert.strictEqual((await briefed({}, { game })).requests[0].at(-1), 'user: Of the card, 50');
    assert.strictEqual((await briefed({ cardCanOverride: false }, { game })).requests[0].at(-1), 'user: Plan it in 50 words');
});

test('the briefing is never asked for when it is off, or for what is not a reply', async () => {
    for (const config of [undefined, {}, { briefing: { ...BRIEFING, enabled: false } }, { briefing: { ...BRIEFING, prompt: '' } }]) {
        const { requests } = await runBoth({ page: { config } });
        assert.deepStrictEqual(requests, [['system: Card', 'assistant: Hello', 'user: I attack']]);
    }
    for (const options of [{ type: 'quiet' }, { type: 'impersonate' }]) {
        assert.strictEqual((await briefed({}, { ...options, ai: [REPLY] })).requests.length, 1);
    }
    assert.strictEqual((await run({ stream: false, jsonSchema: {}, page: { config: { briefing: BRIEFING } } })).requests.length, 1);
    for (const type of ['swipe', 'regenerate']) {
        assert.strictEqual((await briefed({}, { type })).requests.length, 2);
    }
});

test('the reply is made without notes when they fail', async () => {
    const plain = ['system: Card', 'assistant: Hello', 'user: I attack'];
    for (const ai of [[new Error('overloaded'), new Error('overloaded'), REPLY], ['', "I can't continue this", REPLY]]) {
        const { text, requests, errors, toasts } = await briefed({}, { ai });
        assert.strictEqual(text, CORRECTED);
        assert.deepStrictEqual([requests.length, requests[2], errors], [3, plain, []]);
        assert.match(toasts.at(-1)[1], /written without planning/);
    }
    const second = await briefed({}, { ai: ['', NOTES, REPLY] });
    assert.ok(second.requests[2].includes(`system: <notes>${NOTES}</notes>`));
});

test('the stop button during the briefing stops the whole message', async () => {
    for (const stream of [true, false]) {
        for (const stopAt of ['ai 1', 'ai 1 half']) {
            const { requests, results, failed, errors, toasts } = await run({ stream, stopAt, ai: [NOTES, REPLY], page: { config: { briefing: BRIEFING } } });
            assert.deepStrictEqual([requests.length, results.length, failed, errors], [1, 0, STOP, []], `${stream} ${stopAt}`);
            assert.ok(!toasts.some(([type]) => type === 'warning'));
        }
    }
});

test('in "continue", the notes are before the reply that goes on', async () => {
    const { requests, text } = await briefed({}, { type: 'continue', shown: 'The goblin', ai: [NOTES, 'falls.'], chat: [{ role: 'user', content: 'I attack' }, { role: 'assistant', content: 'The goblin' }, { role: 'system', content: 'Continue' }] });
    assert.match(requests[0].at(-1), /isn't finished/);
    assert.deepStrictEqual(requests[1], ['user: I attack', `system: <notes>${NOTES}</notes>`, 'assistant: The goblin', 'system: Continue']);
    assert.strictEqual(text, 'The goblin falls.');
});

test('with the results in JSON, the request for them can leave the preset out, and the briefing goes with it', async () => {
    const play = (presetExclude) => run({
        stream: true, chat: WITH_PRESET, game: JSON_PROMPT.prompt.game, ai: [NOTES, STORY, '{"events":[]}'], resultsJson: serverJson,
        settings: { presetExclude }, page: { presetTexts: [MAIN, PHI], config: { briefing: BRIEFING } },
    });
    for (const [presetExclude, card] of [[false, `system: ${MAIN.content}\nCard`], [true, 'system: Card']]) {
        const { requests, errors } = await play(presetExclude);
        assert.deepStrictEqual([requests.length, errors], [3, []]);
        assert.ok(requests[1].includes(`system: <notes>${NOTES}</notes>`));
        assert.strictEqual(requests[2][0], card);
        assert.ok(!requests[2].join().includes(NOTES));
    }
});
