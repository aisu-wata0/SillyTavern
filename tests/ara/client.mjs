/**
 * The client of the Absolute RPG Adventure server: the parts in the files of SillyTavern, the login, the settings and the requests.
 * Run with: node --test tests/ara/client.mjs
 * The files of SillyTavern need the whole page to be imported, so this takes the real functions out of their text.
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';
import config_default from '../../public/scripts/ara/config-default.js';
import { settingGetHash, settingsGetAll, toSavedText } from '../../public/scripts/ara/config-store.js';
import { eventTypes, eventsCreate, localStorageCreate, pageLoad } from './page.mjs';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const script = read('../../public/script.js');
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

test('the config comes from the settings, or from the copy in the browser, or is the default', async () => {
    globalThis.document = { body: { classList: { toggle() { } } } };
    const start = async (text, values = {}) => {
        globalThis.localStorage = localStorageCreate(values);
        const config = await pageLoad('player-config.js', {
            'ara/config-default.js': { default: { a: 1, url: 'of the file', ui: {} } },
            'ara/sheet-view.js': {}, 'ara/result-blocks.js': {}, 'ara/panel.js': {}, 'ara/notices.js': {},
            'ara/config-old-defaults.js': { default: { a: [settingGetHash(0)] } },
        });
        config.configLoad(text);
        return config.configGetForServer();
    };
    const KEY = 'ARA_local.config_text';
    assert.deepStrictEqual(await start(toSavedText({ a: 2 }), { [KEY]: toSavedText({ a: 3 }) }), { a: 2 });
    assert.deepStrictEqual(await start(undefined, { [KEY]: toSavedText({ a: 3 }) }), { a: 3 });
    assert.deepStrictEqual(await start(undefined), {});
    // The whole config, as older versions saved it. The old address is the default one now
    const stored = {};
    const old = '{\n url: "https://aisu-wata-ara.hf.space", // mine\n a: 0, b: 60 * 1000 }';
    assert.deepStrictEqual(await start(old, stored), { b: 60000 });
    assert.strictEqual(stored[`${KEY}_old`], old);
    // Only the changes can have a value that was a default before, the player chose it
    assert.deepStrictEqual(await start(toSavedText({ a: 0 })), { a: 0 });
    const broken = {};
    assert.deepStrictEqual(await start('{ broken', broken), {});
    assert.strictEqual(broken[`${KEY}_broken`], '{ broken');
});

test('the regexes of the default config work', () => {
    const regexes = settingsGetAll(config_default).filter(([path]) => /regex$/i.test(path.at(-1))).flatMap(([, value]) => value);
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
    assert.strictEqual(filtered({ auto_swipe_on_empty_response: true }, ' '), true);
});

/** Opens the page at an address, with what the browser has saved. Returns the login file and what it did */
async function loginOpen({ hash = '', values = {}, state = 'mine', user = { id: 7, global_name: 'Mary' } } = {}) {
    const seen = { shown: [], toasts: [], address: null };
    if (hash && state) {
        values['ARA_local.loginState'] = state;
    }
    globalThis.localStorage = localStorageCreate(values);
    globalThis.window = {
        location: { hash, pathname: '/', search: '?a=1' },
        history: { state: null, replaceState: (_state, _title, url) => { seen.address = url; } },
    };
    globalThis.fetch = async () => user ? { ok: true, status: 200, json: async () => user } : { ok: false, status: 401, json: async () => ({ message: '401: Unauthorized' }) };
    const login = await pageLoad('login.js', {
        'ara/panel.js': { LOGIN_START: '#ara-login', loginGetUrl: () => 'discord', panelShowLogin: (state) => seen.shown.push(state) },
        'ara/notices.js': { noticeShow: (type, text, { actions }) => seen.toasts.push(`${type}: ${text} (${actions})`) },
    });
    await login.loginInit();
    return { ...seen, ...login, values };
}
const savedLogin = (expiresAt) => ({ 'ARA.accessToken': 'abc', 'ARA.tokenType': 'Bearer', 'ARA.expiresIn': '604800', 'ARA.expiresAt': expiresAt.toUTCString(), 'ARA.id': '7' });
const inHours = (hours) => new Date(Date.now() + hours * 3600000);

test('the login of Discord is taken out of the address and saved', async () => {
    const { loginGet, address, values, shown, toasts } = await loginOpen({ hash: '#access_token=abc&token_type=Bearer&expires_in=604800&scope=identify&state=mine&other=1' });
    assert.strictEqual(address, '/?a=1#other=1');
    const { id, accessToken, tokenType } = loginGet();
    assert.deepStrictEqual([id, accessToken, tokenType], [7, 'abc', 'Bearer']);
    assert.ok(new Date(values['ARA.expiresAt']) > inHours(160));
    assert.deepStrictEqual([shown.at(-1).isLoggedIn, shown.at(-1).name, toasts], [true, 'Mary', []]);
    // Without the name it works too, and nothing wrong is saved
    const unknown = await loginOpen({ hash: '#access_token=abc&token_type=Bearer&expires_in=604800&state=mine', user: null });
    assert.strictEqual(unknown.loginGet().accessToken, 'abc');
    assert.ok(!('ARA.id' in unknown.values));
    const refused = await loginOpen({ hash: '#error=access_denied&error_description=The+resource+owner+denied+the+request&state=mine' });
    assert.strictEqual(refused.loginGet(), null);
    assert.match(refused.toasts.join(), /denied/);
});

test('a login that did not start in this browser is not used', async () => {
    const link = '#access_token=abc&token_type=Bearer&expires_in=604800';
    for (const options of [{ hash: link }, { hash: `${link}&state=other` }, { hash: `${link}&state=mine`, state: null }, { hash: `${link}&state=`, state: null }]) {
        const { loginGet, address, toasts } = await loginOpen(options);
        assert.deepStrictEqual([loginGet(), address], [null, '/?a=1']);
        assert.match(toasts.join(), /didn't start in this browser.*\(login\)/);
    }
    // The one before stays, and the good one still works after that
    const values = savedLogin(inHours(1));
    const kept = await loginOpen({ hash: `${link.replace('abc', 'evil')}&state=other`, values });
    assert.deepStrictEqual([kept.loginGet().accessToken, values['ARA_local.loginState']], ['abc', 'mine']);
    // It's used once
    assert.ok(!('ARA_local.loginState' in (await loginOpen({ hash: `${link}&state=mine` })).values));
});

test('the address of a login has the state, and 127.0.0.1 starts it in localhost', async () => {
    const values = {};
    globalThis.localStorage = localStorageCreate(values);
    const { loginGetUrl, LOGIN_START } = await pageLoad('panel.js');
    globalThis.window = { location: { protocol: 'http:', hostname: 'localhost', port: '8000' } };
    const url = new URL(loginGetUrl());
    assert.match(url.searchParams.get('state'), /^[0-9a-f]{32}$/);
    assert.deepStrictEqual([url.searchParams.get('state'), url.searchParams.get('redirect_uri')], [values['ARA_local.loginState'], 'http://localhost:8000']);
    globalThis.window.location.hostname = '127.0.0.1';
    assert.strictEqual(loginGetUrl(), `http://localhost:8000/${LOGIN_START}`);
    await loginOpen({ hash: LOGIN_START });
    assert.strictEqual(globalThis.window.location.href, 'discord');
});

test('an old login is deleted, also if the page was open when it expired', async () => {
    const good = await loginOpen({ values: savedLogin(inHours(1)) });
    assert.strictEqual(good.loginRequire().accessToken, 'abc');
    const now = Date.now;
    Date.now = () => now() + 2 * 3600000;
    try {
        assert.throws(() => good.loginRequire(), /expired/);
        assert.deepStrictEqual(good.values, {});
        assert.strictEqual(good.shown.at(-1).isExpired, true);
    } finally {
        Date.now = now;
    }
    const old = await loginOpen({ values: savedLogin(inHours(-1)) });
    assert.strictEqual(old.loginGet(), null);
    assert.deepStrictEqual(old.toasts, ['warning: Your Discord login expired (login)']);
    // What older versions left
    const broken = await loginOpen({ values: { 'ARA.accessToken': 'null', 'ARA.id': 'undefined' } });
    assert.throws(() => broken.loginRequire(), { message: /aren't logged in/, action: 'login' });
});

/** One request to a server that answers with `answer`, a function gets the signal */
async function ask(answer, options = {}) {
    const asked = [];
    globalThis.fetch = async (url, init) => { asked.push({ url, body: JSON.parse(init.body) }); return await answer(init.signal); };
    const { serverRequest } = await pageLoad('server.js', {
        'openai.js': { oai_settings: { openai_max_context: 1000, proxy_password: 'planted' } },
        'ara/login.js': { loginRequire: () => ({ id: '1' }) },
        'ara/chat-id.js': { chatIdentityGet: async (name) => ({ chat_uid: `${name} 1`, chat_from: undefined }) },
        'ara/player-config.js': { configGet: () => ({ url: 'http://game', request_timeout_ms: 20 }), configGetForServer: () => ({ debug: true }) },
    });
    return { asked, answer: await serverRequest('/path', { a: 1 }, { chat_id: 'chat', ...options }) };
}
const jsonAnswer = (status, data) => () => ({ ok: status < 400, status, json: async () => data });
const untilAborted = (signal) => new Promise((_resolve, reject) => signal.aborted ? reject(signal.reason) : signal.addEventListener('abort', () => reject(signal.reason)));

test('every request to the game server has the login, the settings that it needs, and what it can leave out', async () => {
    const { asked, answer } = await ask(jsonAnswer(200, { b: 2 }));
    assert.deepStrictEqual(answer, { b: 2 });
    assert.deepStrictEqual(asked, [{
        url: 'http://game/path',
        body: { a: 1, canShowJson: true, omit: ['summaryBodies'], include: ['debugInfo'], ARA: { id: '1', chat_id: 'chat', chat_uid: 'chat 1', config: { debug: true, oai_settings: { openai_max_context: 1000 } } } },
    }]);
});

test('what goes wrong with the game server is told in words', async () => {
    await assert.rejects(ask(jsonAnswer(400, { error: 'Not a number', id: 'gold' })), { message: 'Not a number', id: 'gold', status: 400, action: undefined });
    await assert.rejects(ask(() => { throw new TypeError('Failed to fetch'); }), { message: 'The game server doesn\'t answer', status: 0, action: 'server' });
    await assert.rejects(ask(jsonAnswer(401, { error: 'Login again' })), { action: 'login' });
    // Also if only the start of the answer came
    await assert.rejects(ask(untilAborted), /didn't answer in 0 seconds/);
    await assert.rejects(ask((signal) => ({ ok: true, status: 200, json: () => untilAborted(signal) })), /didn't answer/);
    // The player stopped it
    const controller = new AbortController();
    setTimeout(() => controller.abort('Clicked stop button'), 2);
    await assert.rejects(ask(untilAborted, { signal: controller.signal }), error => error === 'Clicked stop button');
});

test('a reply that is corrected by hand has to be the same one', async () => {
    const chat = [{ mes: 'Hello' }, { mes: 'Hi', is_user: true }];
    const events = eventsCreate();
    const calls = [];
    events.on('MESSAGE_EDITED', () => calls.push('edited'));
    const page = { chat, isGenerating: () => false, getCurrentChatId: () => 'chat', syncMesToSwipe: () => calls.push('swipe'), updateMessageBlock: () => calls.push('shown'), saveChatConditional: async () => calls.push('saved') };
    const { replyGetLast, replySave } = await pageLoad('reply-save.js', { 'script.js': page, 'events.js': { eventSource: events, event_types: eventTypes } });
    const reply = replyGetLast();
    assert.deepStrictEqual(reply, { id: 0, text: 'Hello', chat_id: 'chat' });
    await replySave(reply, 'Hello\nGold = 4');
    assert.deepStrictEqual([chat[0].mes, calls], ['Hello\nGold = 4', ['edited', 'swipe', 'shown', 'saved']]);
    await assert.rejects(replySave(reply, 'Again'), /changed/);
});
