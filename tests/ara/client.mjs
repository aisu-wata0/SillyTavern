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
