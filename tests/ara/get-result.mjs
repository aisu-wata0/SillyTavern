/**
 * What happens when the AI finishes a reply: the review step and the correction (`/resultGet`), the same with streaming on and off.
 * Run with: node --test tests/ara/get-result.mjs
 * openai.js needs the whole page to be imported, so this takes its real functions out of the text and gives them a fake page, AI and server.
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const source = read('../../public/scripts/openai.js');
const script = read('../../public/script.js');
const takeFunction = (text, name) => {
    const start = text.search(new RegExp(`^(export )?(async )?function\\*? ${name}\\(`, 'm'));
    assert.ok(start >= 0, `${name} not found`);
    return text.slice(start, text.indexOf('\n}\n', start) + 2).replace(/^export /, '');
};
const functions = [
    'sendOpenAIRequest', 'ARA_getResult', 'ARA_finishReply', 'ARA_correctReply', 'ARA_createReview', 'ARA_getContinued', 'ARA_getJoin', 'ARA_replaceReply',
    'ARA_joinReasoning', 'ARA_addReasoning', 'ARA_showRepairs', 'abortControllerFrom', 'ARA_injectLatestStoryLine', 'processResponseStream', 'promptWasRejected',
    'promptWasRejectedFinished', 'prompResultWasRejected', 'removeResult', 'removeThinking', 'textFirstLine', 'textAfterFirstLine',
    'errIsUserAbort', 'fetchWithTimeout',
    'ARA_captureRequest', 'ARA_getSecrets', 'ARA_captureToText', 'ARA_captureStart', 'ARA_captureFinish', 'ARA_captureStream', 'ARA_captureSave', 'ARA_captureDeleteChat',
    'ARA_captureParse', 'ARA_captureFind', 'ARA_isSameText', 'ARA_captureFile', 'ARA_capture', 'ARA_isPrivateField', 'ARA_pickFields', 'ARA_removePrivateFields',
];
const code = [
    source.match(/^const ARA_NOT_A_REPLY = .*$/m)[0],
    source.match(/^const ARA_INCLUDE = .*$/m)[0],
    source.match(/^const ARA_PRIVATE_FIELDS = [^;]*;$/m)[0],
    source.match(/^const ARA_CAPTURE_SETTINGS = [^;]*;$/m)[0],
    source.match(/^const ARA_captures = .*$/m)[0],
    source.match(/^const ARA_CAPTURES_MAX = .*$/m)[0],
    ...functions.map(name => takeFunction(source, name)),
    takeFunction(script, 'extractMessageFromData'),
    'return { send: sendOpenAIRequest, ARA_capture, ARA_captureDeleteChat, ARA_captureFind, ARA_captureFile };',
].join('\n');
const joinContinued = new Function(`${takeFunction(script, 'joinContinued')}\nreturn joinContinued;`)();

const REPLY = 'The goblin falls to the ground.\n```\nHP: 10 - 3 = 8\n```';
const CORRECTED = REPLY.replace('= 8', '= 7');
const STORY = 'The goblin falls to the ground.';
const RESULTS = '```\nHP: 5 - 1 = 8\n```';
const SUMMARY = { game: { summary_request: {} } };
const STOP = 'Clicked stop button';

/** As localforage, `map` is what stays when the page is loaded again */
const fakeStorage = (map) => ({
    setItem: async (key, value) => map.set(key, value), getItem: async (key) => map.get(key) ?? null, removeItem: async (key) => map.delete(key), keys: async () => [...map.keys()],
});

/**
 * One reply. `ai` has the answers of the AI in order: a text, an Error, or `{ text, reasoning, tool }`.
 * `stopAt` is when the player stops: 'ai 1' and 'ai 2' before that answer, 'ai 1 half' in the middle of it, or 'getResult'.
 * Returns what the player sees, and what each server got.
 */
async function run({
    stream, ai = [REPLY], type = 'normal', review = false, jsonSchema = null, stopAt = null, prompt = null, resultFails = false, enabled = true,
    shown = 'Hello', chat = null, repairs = undefined, correct = null, attempts = 3, retry = '0', format = null, settings = {},
    page = {}, data: extraData = {}, debugInfo = undefined,
}) {
    const controller = new AbortController();
    const stop = () => controller.abort(STOP);
    const seen = { results: [], summaries: 0, downloads: [], errors: [], toasts: [], requests: [], aborted: 0, asked: 0 };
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
            return { ok: true, json: async () => ({ game: { repairs, debugInfo, sheet: { stats: { gold: 45 } }, replyLast: (correct ?? ((text) => text))(body.replyLast).replaceAll('10 - 3 = 8', '10 - 3 = 7').replaceAll('5 - 1 = 8', '5 - 1 = 4'), promptPreemptive: SUMMARY } }) };
        }
        const request = JSON.parse(init.body);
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
        if (!stream) {
            if (stopAt === `${name} half`) {
                stop();
            }
            const { text, reasoning, tool } = answer;
            const data = format ? format(text, reasoning) : { choices: [{ message: { content: text, reasoning, tool_calls: tool ? [{}] : undefined } }] };
            return { ok: true, json: () => abortable(init.signal, data) };
        }
        const half = Math.ceil(answer.text.length / 2);
        const chunks = [{ text: answer.text.slice(0, half), reasoning: answer.reasoning }, { text: answer.text.slice(half), tool: answer.tool }];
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
    const env = {
        oai_settings: { continue_postfix: ' ' }, power_user: { absoluteRPGAdventure: enabled }, main_api: 'openai', fetch, chat: [{ mes: shown }],
        console: { log() { }, info() { }, warn() { }, error() { }, debug() { } },
        ARA: { id: '42' }, ARA_headers: {}, ARA_OMIT: ['summaryBodies'], ARA_msg_suffix: '',
        ARA_local: { privateFields: {}, config: { url: 'http://game', request_result_timeout_ms: 1000, review: { attempts, ...settings } } },
        getChatCompletionModel: () => 'model', event_types: {}, eventSource: { emit: async () => { } }, getRequestHeaders: () => ({}),
        createGenerationParameters: async (_settings, _model, _type, messages) => ({ generate_data: { ...extraData, messages, stream }, stream, canMultiSwipe: false }),
        ARA_prompt: async (data) => prompt ?? { game: { reviewPrompt: review ? 'Write the results' : undefined }, generate_data: structuredClone(data) },
        ARA_get: async () => true, ARA_requestConfig: () => ({}), ARA_checkRefused() { }, ARA_show() { },
        ARA_showErrorMsg: (message) => seen.errors.push(message), toastr: { success: (...toast) => seen.toasts.push(['success', ...toast]), error: (message) => seen.errors.push(message), info: (...toast) => seen.toasts.push(['info', ...toast]), warning: (...toast) => seen.toasts.push(['warning', ...toast]) },
        ARA_summary_exclusive: (action) => action(), ARA_summary_preemptive: () => { seen.summaries += 1; }, ARA_injectToLatestMessages() { },
        getEventSourceStream: () => ({ readable: { getReader: () => ({ read: () => streams.at(-1).read() }) } }),
        tryParseStreamingError() { }, parseChatCompletionLogprobs() { }, checkQuotaError() { }, checkModerationError() { },
        getStreamingReply: (data, state) => { state.reasoning += data.reasoning ?? ''; return data.text; },
        extractReasoningFromData: (data) => data.choices?.[0]?.message?.reasoning ?? '',
        saveLogprobsForActiveMessage() { }, delay: async () => { }, t: String.raw,
        ToolManager: { parseToolCalls: (calls, data) => { if (data.tool) calls.push({}); }, hasToolCalls: (data) => !!data.choices?.[0]?.message?.tool_calls },
        prompt: () => { seen.asked += 1; return retry; },
        localforage: { createInstance: () => fakeStorage(page.storage ?? new Map()) }, displayVersion: 'SillyTavern 1', generation_started: new Date('2027-01-01T10:00:00Z'),
        is_send_press: false, getCurrentChatId: () => 'chat', download: (text, name) => seen.downloads.push({ name, file: JSON.parse(text) }),
        ...page.env,
    };
    // `getReader` is called right after its fetch, keep the stream of each one
    env.getEventSourceStream = () => { const mine = streams.at(-1); return { readable: { getReader: () => mine } }; };
    const messages = chat ?? [{ role: 'system', content: 'Card' }, { role: 'assistant', content: 'Hello' }, { role: 'user', content: 'I attack' }];
    const { send, ...capture } = new Function(...Object.keys(env), code)(...Object.values(env));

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
            text = new Function('data', `const main_api = 'openai';\n${takeFunction(script, 'extractMessageFromData')}\nreturn extractMessageFromData(data);`)(result);
            reasoning = env.extractReasoningFromData(result);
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
    for (const [options, type] of [[{ review: true }, 'normal'], [{ review: true }, 'swipe'], [{ settings: { always: true, prompt: 'Write the results' } }, 'normal']]) {
        const { text, results, summaries, requests } = await runBoth({ ...options, type, ai: [REPLY, RESULTS] });
        assert.strictEqual(text, `${STORY}\n${RESULTS.replace('= 8', '= 4')}`);
        assert.deepStrictEqual(results.map(({ replyLast }) => replyLast), [`${STORY}\n${RESULTS}`]);
        assert.strictEqual(summaries, 1);
        assert.deepStrictEqual(requests[1], ['system: Card', 'assistant: Hello', 'user: I attack', `assistant: ${STORY}`, 'user: Write the results']);
    }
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
        tool: { ai: [{ text: 'Let me look at that', tool: true }] }, 'failed prompt': { prompt: { game: { error: 'broken' } } },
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
    assert.deepStrictEqual(story.results[0].continued, { postfix: ' ' });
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

test('one toast tells what was repaired, without HTML', async () => {
    const repaired = { type: 'cut', status: 'repaired', text: 'It was closed. <img src=x>' };
    const notApplied = { type: 'unclear', status: 'not_applied', text: 'It is not clear.' };
    const info = await runBoth({ repairs: [repaired] });
    assert.deepStrictEqual(info.toasts, [['info', repaired.text, 'Absolute RPG Adventure', { escapeHtml: true, timeOut: 5000 }]]);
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

/** One reply and then the bug button, in another page that only has what stayed in the browser. Returns what was downloaded */
async function capture({ stream = true, storage = new Map(), at = '2027-01-01T10:00:00.123Z', message = {}, chat_id = 'chat', env = {}, ...options } = {}) {
    const reply = await run({ ...options, stream, page: { storage, env: { generation_started: new Date(at), ...env } } });
    await new Promise(resolve => setTimeout(resolve, 5));
    const mes = { mes: reply.text, gen_started: at, is_user: false, ...message };
    // What is asked here is a second page: nothing of the memory of the first one is there
    const reloaded = await run({
        stream: false, enabled: false,
        page: { storage, env: { chat: [{ mes: 'Hello', gen_started: '2026-01-01T00:00:00Z' }, mes, { mes: 'next', is_user: true }], getCurrentChatId: () => chat_id, ...env } },
    });
    await reloaded.capture.ARA_capture();
    return { reply, storage, file: reloaded.seen.downloads[0]?.file, name: reloaded.seen.downloads[0]?.name, toast: reloaded.seen.toasts.at(-1), reloaded };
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
    const env = {
        ARA: { id: 'planted-15-id', accessToken: 'planted-16-discord', tokenType: 'Bearer' },
        ARA_requestConfig: () => ({ url: 'https://planted-17.example', debug: false, extra: { apiKey: 'planted-18' } }),
    };
    const messages = [{ role: 'system', content: 'Card planted-2-password' }, { role: 'assistant', content: 'Hello' }, { role: 'user', content: [{ type: 'text', text: 'Look, Bearer planted-4-abcdefgh planted-16-discord' }, { type: 'image_url', image_url: { url: image } }] }];
    for (const stream of [true, false]) {
        const { file, storage, toast } = await capture({ stream, env, data: { ...secrets, temperature: 1, model: 'm-1' }, chat: messages, review: true, ai: [REPLY, RESULTS] });
        assert.ok(file.request.messages.length === 3 && file.request.temperature === 1 && file.request.model === 'm-1');
        for (const text of [JSON.stringify(file), [...storage.values()].join()]) {
            assert.deepStrictEqual(text.match(/planted-?\d+[^"]{0,20}/g), null);
        }
        assert.ok(file.missing.some(text => /images/.test(text)) && file.missing.some(text => /custom body/.test(text)));
        assert.strictEqual(toast[0], 'warning');
        assert.deepStrictEqual(file.replay.prompt.config, { debug: false, extra: {} });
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
    const { reloaded } = await capture({ storage, at: first, enabled: false, message: { mes: CORRECTED } });
    assert.strictEqual(reloaded.seen.downloads[0].file.request.messages[0].content, 'first prompt');
});

test('a capture that an older version saved can be downloaded too', async () => {
    const storage = new Map();
    const { reply } = await capture({ storage, ...withPrompt() });
    for (const [key, text] of storage) {
        storage.set(key, text.replaceAll('"replyLast"', '"lastReply"'));
    }
    assert.match([...storage.values()].join(), /"lastReply"/);
    const mes = { mes: reply.text, gen_started: '2027-01-01T10:00:00.123Z', is_user: false };
    const page = await run({ stream: false, enabled: false, page: { storage, env: { chat: [{ mes: 'Hello' }, mes], getCurrentChatId: () => 'chat' } } });
    await page.capture.ARA_capture();
    const { file } = page.seen.downloads[0];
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
        assert.deepStrictEqual(file.replay.resultGet.continued, { postfix: ' ' });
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
        assert.match((await missing({ stream, prompt: { game: GAME, generate_data: null } })).text, /had an error/);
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

test('without the prompt of this reply nothing is downloaded, never the one of another reply or chat', async () => {
    const other = { message: { gen_started: '2027-01-01T12:00:00Z' } };
    for (const options of [{ enabled: false }, { type: 'quiet' }, { type: 'impersonate' }, { ...other, chat_id: 'another' }, { message: { ...other.message, mes: 'Another' } }, { stopAt: 'ai 1' }, { chat_id: null }]) {
        const { file, toast } = await capture(options);
        assert.strictEqual(file, undefined, JSON.stringify(options));
        assert.match(toast[1], /Nothing was saved/);
    }
    const { toast, file } = await capture({ env: { is_send_press: true } });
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
    const { reloaded } = await capture({ storage, enabled: false });
    await reloaded.capture.ARA_captureDeleteChat('chat.jsonl');
    assert.deepStrictEqual([...storage.keys()], ['2027-01-01T10:59:00.000Z another chat']);

    for (const stream of [true, false]) {
        const full = { createInstance: () => ({ setItem: async () => { throw new Error('Full'); }, keys: async () => [] }) };
        const { reply } = await capture({ stream, env: { localforage: full } });
        assert.deepStrictEqual([reply.text, reply.failed, reply.errors], [CORRECTED, null, []]);
    }
});
