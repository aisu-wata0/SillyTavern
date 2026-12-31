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
