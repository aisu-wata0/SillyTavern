/**
 * Small parts of the client for the Absolute RPG Adventure server.
 * Run with: node --test tests/ara/client.mjs
 * The files need the whole page to be imported, so this takes the real functions out of their text.
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const script = read('../../public/script.js');
const openai = read('../../public/scripts/openai.js');
const takeFunction = (text, name) => {
    const start = text.search(new RegExp(`^(export )?(async )?function\\*? ${name}\\(`, 'm'));
    assert.ok(start >= 0, `${name} not found`);
    return text.slice(start, text.indexOf('\n}\n', start) + 2).replace(/^export /, '');
};
/** The functions, with `env` as what they use of the page */
const load = (text, names, env) => new Function(...Object.keys(env), `${names.map(name => takeFunction(text, name)).join('\n')}\nreturn { ${names.join(', ')} };`)(...Object.values(env));

test('background requests of extensions are not of a chat', () => {
    const calls = takeFunction(script, 'generateRawData').match(/sendOpenAIRequest\(.*\)/g);
    assert.deepStrictEqual(calls, ['sendOpenAIRequest(\'quiet\', generateData, abortController.signal, { jsonSchema })']);
});

test('the game server gets the chat of the group or of the character, and nothing without one', async () => {
    const ask = async (page) => {
        const chats = [];
        const { sendGenerationRequest, sendStreamingRequest } = load(script, ['sendGenerationRequest', 'sendStreamingRequest', 'getCurrentChatId'], {
            main_api: 'openai', abortController: { signal: {} }, streamingProcessor: { abortController: { signal: {} } },
            sendOpenAIRequest: async (_type, _prompt, _signal, _options, chat_id) => chats.push(chat_id),
            characters: [{ chat: 'of the character' }], groups: [{ id: 'g', chat_id: 'of the group' }], selected_group: null, this_chid: undefined, ...page,
        });
        await sendGenerationRequest('normal', {});
        await sendStreamingRequest('normal', {});
        return chats;
    };
    assert.deepStrictEqual(await ask({ this_chid: 0 }), ['of the character', 'of the character']);
    assert.deepStrictEqual(await ask({ this_chid: 0, selected_group: 'g' }), ['of the group', 'of the group']);
    assert.deepStrictEqual(await ask({}), [undefined, undefined]);
});

test('the config comes from the settings, or from the copy in the browser, or is the default', () => {
    const start = (settings, stored = {}) => {
        const ARA_local = {};
        const page = load(openai, ['ARA_settingsSetText', 'loadAbsoluteRPGAdventureSettings', 'ARA_configLoad'], {
            ARA_local, ARA_config_default_txt: 'default', ARA_updateConfigText: text => text,
            ARA_parse_config_txt: (text) => { if (text === 'broken') throw new Error(text); return { text }; },
            ARA_configSetUI: () => {}, ARA_configReset: () => {}, saveSettingsDebounced: () => {},
            ARA_msg_suffix: '', console: { info() {}, error() {} },
            localStorage: { getItem: key => stored[key] ?? null, setItem: (key, value) => { stored[key] = value; } },
        });
        page.loadAbsoluteRPGAdventureSettings(settings);
        assert.strictEqual(stored['ARA_local.config_text'], ARA_local.config_text);
        return ARA_local.config.text;
    };
    assert.strictEqual(start({ AbsoluteRPGAdventure: 'saved' }, { 'ARA_local.config_text': 'copy' }), 'saved');
    assert.strictEqual(start({}, { 'ARA_local.config_text': 'copy' }), 'copy');
    assert.strictEqual(start({}), 'default');
    assert.strictEqual(start({}, { 'ARA_local.config_text': 'broken' }), 'default');
});

test('the regexes of the default config work', () => {
    const text = openai.match(/const ARA_config_default_txt = ARA_updateConfigText\((".*")\);?\n/)[1];
    const config = new Function(`return ${new Function(`return ${text}`)()}`)();
    const regexes = [];
    const find = (value, key) => {
        if (typeof value === 'string' && /regex/i.test(key)) regexes.push(value);
        else if (value && typeof value === 'object') Object.entries(value).forEach(([name, inside]) => find(inside, name));
    };
    find(config, '');
    assert.ok(regexes.length >= 3);
    const matches = (example) => regexes.some(regex => example.match(new RegExp(regex))?.[0] === example);
    for (const example of ['[a note]', '(OOC: hello)', '<instruct>be brief</instruct>']) {
        assert.ok(matches(example), example);
    }
});

test('long replies with blacklisted words are accepted from a length that can be changed', () => {
    const filtered = (options, text) => load(read('../../public/scripts/power-user.js'), ['generatedTextFiltered'], {
        console: { log() {} },
        power_user: { auto_swipe_minimum_length: 5, auto_swipe_blacklist: ['bad'], auto_swipe_blacklist_threshold: 1, ...options },
    }).generatedTextFiltered(text);
    const long = 'bad ' + 'x'.repeat(1000);
    assert.strictEqual(filtered({ auto_swipe_acceptable_length: 1000 }, long), false);
    assert.strictEqual(filtered({ auto_swipe_acceptable_length: 2000 }, long), true);
    assert.strictEqual(filtered({ auto_swipe_acceptable_length: 0 }, long), true);
    assert.strictEqual(filtered({ auto_swipe_acceptable_length: 1000 }, 'a bad one'), true);
    assert.strictEqual(filtered({ auto_swipe_acceptable_length: 1000 }, 'abc'), true);
    assert.strictEqual(filtered({ auto_swipe_acceptable_length: 1000 }, ''), false);
});

test('configs saved with the old default are the same as the new one', () => {
    const start = openai.indexOf('const ARA_SERVER_URL = ');
    const code = openai.slice(start, openai.indexOf('/** Headers of every request', start));
    const update = new Function(`${code}\nreturn ARA_updateConfigText;`)();
    const text = new Function(`return ${openai.match(/const ARA_config_default_txt = ARA_updateConfigText\((".*")\);?\n/)[1]}`)();
    const right = update(text);
    assert.strictEqual(update(right), right);
    const lost = [String.raw`"\\[[\\s\\S]+?\\]"`, String.raw`"\\(OOC:?[\\s\\S]*?\\)"`, String.raw`"<instruct>[\\s\\S]+?</instruct>"`, String.raw`"\\d+"`];
    const old = lost.reduce((all, regex) => {
        assert.ok(all.includes(regex), regex);
        return all.replaceAll(regex, () => regex.replaceAll('\\\\', '\\'));
    }, right);
    assert.notStrictEqual(old, right);
    assert.strictEqual(update(old), right);
});

test('a summary in parts continues with the next part, each with all of the attempts', async () => {
    const added = [];
    const answers = ['fails', 'part', 'fails', 'part', 'part', 'done'];
    const { ARA_summaryIfRequested } = load(openai, ['ARA_summaryIfRequested'], {
        ARA_local: { config: { summary: { retryAttempts: 2 } } }, ARA_msg_suffix: '', delay: async () => {},
        console: { info() {}, warn() {} }, toastr: { info() {} }, ARA_showErrorMsg: assert.fail,
        ARA_summary_add: (request) => added.push(request),
        ARA_summary_regenerate: async () => {
            const answer = answers.shift();
            if (answer === 'done') return { generate_data: {}, game: {} };
            throw Object.assign(new Error(answer), answer === 'part' ? { isPart: true, summary_request: `after ${added.length}` } : {});
        },
    });
    assert.ok((await ARA_summaryIfRequested({ summary_request: 'first' })).generate_data);
    assert.deepStrictEqual(added, ['first', 'after 1', 'after 2', 'after 3']);
});

test('the prompt of a saved summary is asked for only when it is written again', async () => {
    const asked = [];
    const shown = [];
    let answer = { ok: true, status: 200, json: async () => ({ body: { messages: ['saved'] } }) };
    const { ARA_getSummaryBody } = load(openai, ['ARA_getSummaryBody'], {
        ARA_local: { config: { url: 'http://game' } }, ARA: { id: '1' }, ARA_headers: {}, ARA_requestConfig: () => ({}),
        ARA_showErrorMsg: error => shown.push(error),
        fetch: async (url, { body }) => { asked.push([url, JSON.parse(body)]); return answer; },
    });
    assert.deepStrictEqual(await ARA_getSummaryBody({ chat_id: 'chat', summary: { body: { messages: ['new'] } } }), { messages: ['new'] });
    assert.strictEqual(asked.length, 0);
    assert.deepStrictEqual(await ARA_getSummaryBody({ chat_id: 'chat', summary: { idxEndGlobal: 4, messagesHash: 'a', summary: 'long' } }), { messages: ['saved'] });
    assert.deepStrictEqual(asked, [['http://game/summaryBody', { summary: { idxEndGlobal: 4, messagesHash: 'a' }, ARA: { id: '1', config: {}, chat_id: 'chat' } }]]);
    answer = { ok: false, status: 404, json: async () => ({ error: 'not saved' }) };
    await assert.rejects(ARA_getSummaryBody({ chat_id: 'chat', summary: { idxEndGlobal: 4 } }), /not saved/);
    assert.deepStrictEqual(shown, ['not saved']);
});

test('every request to the game server says what it does not need', () => {
    for (const name of ['ARA_prompt', 'ARA_getResult', 'ARA_summary_req_update']) {
        assert.ok(takeFunction(openai, name).includes('omit: ARA_OMIT'), name);
    }
});
