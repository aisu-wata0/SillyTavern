/**
 * When the game server gets the finished reply (`/getResult`). Run with: node --test tests/ara/get-result.mjs
 * openai.js needs the whole page to be imported, so this takes its real functions out of the text and gives them a fake page, AI and server.
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const source = read('../../public/scripts/openai.js');
const takeFunction = (text, name) => {
    const start = text.search(new RegExp(`^(export )?(async )?function ${name}\\(`, 'm'));
    assert.ok(start >= 0, `${name} not found`);
    return text.slice(start, text.indexOf('\n}\n', start) + 2).replace(/^export /, '');
};
const functions = [
    'sendOpenAIRequest', 'ARA_getResult', 'ARA_finishReply', 'ARA_replaceReply', 'ARA_injectLatestStoryLine', 'processResponseStream',
    'promptWasRejected', 'promptWasRejectedFinished', 'prompResultWasRejected', 'removeResult', 'removeThinking', 'textFirstLine',
    'textAfterFirstLine', 'errIsUserAbort', 'fetchWithTimeout',
];
const code = [
    source.match(/^const ARA_NOT_A_NEW_REPLY = .*$/m)[0],
    ...functions.map(name => takeFunction(source, name)),
    takeFunction(read('../../public/script.js'), 'extractMessageFromData'),
    'return sendOpenAIRequest;',
].join('\n');

const REPLY = 'The goblin falls to the ground.\n```\nHP: 10 - 3 = 8\n```';
const CORRECTED = REPLY.replace('= 8', '= 7');
const SUMMARY = { game: { summary_request: {} } };

/** One reply. Returns what the player sees, and what the game server got */
async function run({
    stream = true, type = 'normal', review = false, chunks = null, response = null, jsonSchema = null, stopAt = null, stopDuring = null,
    prompt = null, resultFails = false, enabled = true,
} = {}) {
    const controller = new AbortController();
    const seen = { results: [], summaries: 0, errors: [] };
    const aiReplies = [chunks ?? [REPLY.slice(0, 15), REPLY.slice(15)], ['Result:\n', '```\nHP: 1\n```']];
    const fetch = async (url, init) => {
        if (String(url).endsWith('/getResult')) {
            const body = JSON.parse(init.body);
            seen.results.push(body);
            if (stopDuring === 'getResult') {
                controller.abort('Clicked stop button');
                throw init.signal.reason;
            }
            if (resultFails) {
                throw new TypeError('Failed to fetch');
            }
            return { ok: true, json: async () => ({ game: { lastReply: body.lastReply.replace('= 8', '= 7'), promptPreemptive: SUMMARY } }) };
        }
        if (stopDuring === 'reply') {
            controller.abort('Clicked stop button');
        }
        return { ok: true, body: { pipeThrough() { } }, json: async () => response ?? { choices: [{ message: { content: REPLY } }] } };
    };
    const env = {
        oai_settings: {}, power_user: { absoluteRPGAdventure: enabled }, main_api: 'openai', fetch, console: { log() { }, info() { }, warn() { }, error() { }, debug() { } },
        ARA: { id: '42' }, ARA_headers: {}, ARA_msg_suffix: '', ARA_local: { config: { url: 'http://game', request_result_timeout_ms: 1000 } },
        getChatCompletionModel: () => 'model', event_types: {}, eventSource: { emit: async () => { } }, getRequestHeaders: () => ({}),
        createGenerationParameters: async (_settings, _model, _type, messages) => ({ generate_data: { messages }, stream, canMultiSwipe: false }),
        ARA_prompt: async (data) => prompt ?? { game: { reviewPrompt: review ? 'Write the results' : undefined }, generate_data: structuredClone(data) },
        ARA_get: async () => true, ARA_requestConfig: () => ({}), ARA_removePrivateFields: (data) => data, ARA_checkRefused() { }, ARA_show() { },
        ARA_showErrorMsg: (message) => seen.errors.push(message), toastr: { error: (message) => seen.errors.push(message) },
        ARA_summary_exclusive: (action) => action(), ARA_summary_preemptive: () => { seen.summaries += 1; }, ARA_injectToLatestMessages() { },
        getEventSourceStream: () => {
            const reply = aiReplies.shift();
            return { readable: { getReader: () => ({ read: async () => reply.length ? { value: { data: JSON.stringify({ text: reply.shift() }) } } : { done: true } }) } };
        },
        tryParseStreamingError() { }, getStreamingReply: (data) => data.text, parseChatCompletionLogprobs() { }, checkQuotaError() { }, checkModerationError() { },
        saveLogprobsForActiveMessage() { }, delay: async () => { }, t: String.raw,
        ToolManager: { parseToolCalls: (calls) => { if (chunks?.tool) calls.push({}); }, hasToolCalls: (data) => !!data.choices?.[0]?.message?.tool_calls },
        prompt: () => '0',
    };
    const send = new Function(...Object.keys(env), code)(...Object.values(env));
    const result = await send(type, [{ role: 'system', content: 'Card' }, { role: 'assistant', content: 'Hello' }, { role: 'user', content: 'I attack' }],
        controller.signal, { jsonSchema }, 'chat');
    if (!stream) {
        return { ...seen, text: result.choices?.[0]?.message?.content, response: result };
    }
    let last = {};
    let count = 0;
    for await (const chunk of result()) {
        last = chunk;
        count += 1;
        if (count === stopAt) {
            // As StreamingProcessor does
            controller.abort('Clicked stop button');
            break;
        }
    }
    return { ...seen, text: last.text, last };
}

for (const stream of [true, false]) {
    const name = stream ? 'streaming on' : 'streaming off';

    test(`${name}: the reply is corrected once, and the next summary prepared`, async () => {
        for (const type of ['normal', 'regenerate', undefined]) {
            const { text, results, summaries, errors } = await run({ stream, type });
            assert.strictEqual(text, CORRECTED);
            assert.strictEqual(results.length, 1);
            assert.strictEqual(results[0].lastReply, REPLY);
            assert.strictEqual(results[0].generate_data_prev.messages.length, 3);
            assert.strictEqual(summaries, 1);
            assert.deepStrictEqual(errors, []);
        }
    });

    test(`${name}: not for swipes, nor what isn't a new reply`, async () => {
        for (const type of ['swipe', 'continue', 'impersonate', 'quiet']) {
            const { text, results } = await run({ stream, type });
            assert.strictEqual(text, REPLY);
            assert.strictEqual(results.length, 0, type);
        }
    });

    test(`${name}: not after a stop`, async () => {
        const stopped = await run({ stream, stopDuring: 'reply' });
        assert.strictEqual(stopped.results.length, 0);
        const late = await run({ stream, stopDuring: 'getResult' });
        assert.strictEqual(late.text, REPLY);
        assert.strictEqual(late.summaries, 0);
        assert.deepStrictEqual(late.errors, []);
    });

    test(`${name}: not when the game is off or its prompt failed, and the reply stays when the server fails`, async () => {
        assert.strictEqual((await run({ stream, enabled: false })).results.length, 0);
        assert.strictEqual((await run({ stream, prompt: { game: { error: 'broken' } } })).results.length, 0);
        const failed = await run({ stream, resultFails: true });
        assert.strictEqual(failed.text, REPLY);
        assert.strictEqual(failed.errors.length, 1);
    });
}

test('streaming: not when stopped in the middle, empty, refused or calling a tool', async () => {
    assert.strictEqual((await run({ stopAt: 1 })).results.length, 0);
    assert.strictEqual((await run({ chunks: [''] })).results.length, 0);
    assert.strictEqual((await run({ chunks: ["I can't continue this"] })).results.length, 0);
    assert.strictEqual((await run({ chunks: Object.assign(['Let me look at that'], { tool: true }) })).results.length, 0);
});

test('streaming off: not for empty replies, tools or JSON', async () => {
    for (const message of [{ content: '' }, { content: 'Let me look', tool_calls: [{}] }]) {
        assert.strictEqual((await run({ stream: false, response: { choices: [{ message }] } })).results.length, 0);
    }
    assert.strictEqual((await run({ stream: false, jsonSchema: {} })).results.length, 0);
});

test('streaming off: the text is replaced in the format of each provider', async () => {
    const claude = await run({ stream: false, response: { content: [{ type: 'thinking', thinking: 'hm' }, { type: 'text', text: REPLY }] } });
    assert.deepStrictEqual(claude.response.content, [{ type: 'thinking', thinking: 'hm' }, { type: 'text', text: CORRECTED }]);
    assert.strictEqual((await run({ stream: false, response: { choices: [{ text: REPLY }] } })).response.choices[0].text, CORRECTED);
    assert.strictEqual((await run({ stream: false, response: { message: { content: [{ text: REPLY }] } } })).response.message.content[0].text, CORRECTED);
});

test('with a review step: once, after it, and not when it is stopped', async () => {
    const { results, summaries, text } = await run({ review: true });
    assert.strictEqual(results.length, 1);
    assert.match(results[0].lastReply, /goblin[\s\S]*HP: 1\n/);
    assert.match(text, /HP: 1\n/);
    assert.strictEqual(summaries, 1);
    for (const stopAt of [3, 4, 5]) {
        assert.strictEqual((await run({ review: true, stopAt })).results.length, 0);
    }
});
