/**
 * The RPG settings inside the file of a card, and the question when one is imported.
 * Run with: node --test tests/ara/card-settings.mjs
 */
import test from 'node:test';
import assert from 'node:assert';
import { createConfigStore } from '../../public/scripts/ara/config-store.js';
import { createCardSettings } from '../../public/scripts/ara/card-settings.js';

const defaults = { url: 'a', voting: { url: 'b', enabled: false }, userName: 'Human', summary: { enabled: false, turns: 2 }, words: ['x', 'y'] };

/** A SillyTavern with card files. `answer` is what the player says to the question */
function create(files = {}) {
    const world = { files, answer: true, questions: [], errors: [], isBroken: false, writes: 0 };
    let sync = null;
    let pending = Promise.resolve();
    world.store = createConfigStore({
        defaults, onChange: (_store, change) => {
            if (change?.cards?.length) {
                pending = Promise.all([pending, sync.save(change.cards)]);
            }
        },
    });
    sync = createCardSettings({
        store: world.store,
        read: async (key) => key in files ? { name: key, value: files[key] } : null,
        write: async (key, text) => {
            if (world.isBroken) {
                throw new Error('No space');
            }
            world.writes++;
            files[key] = text || undefined;
        },
        ask: async (question) => {
            world.questions.push(question);
            return world.answer;
        },
        onError: (error) => world.errors.push(error.message),
    });
    world.done = async () => { await pending; await new Promise(resolve => setTimeout(resolve)); };
    world.open = async (key) => {
        world.store.setContext({ card: { key, name: key }, hasChat: true });
        world.store.setScope('card');
        await sync.check(key);
        await world.done();
    };
    world.reload = () => world.store.load(JSON.parse(JSON.stringify(world.store.saved)));
    return world;
}

test('what the player changes goes to the file, also with undo and reset', async () => {
    const { store, files, open, done, questions, reload } = create({ 'a.png': undefined });
    await open('a.png');
    store.set(['words'], ['z'], 'Words');
    store.set(['summary', 'turns'], 5, 'Turns');
    await done();
    assert.strictEqual(files['a.png'], '{"summary":{"turns":5},"words":["z"]}');
    store.undo();
    await done();
    assert.strictEqual(files['a.png'], '{"words":["z"]}');
    store.reset(['words'], 'Words');
    await done();
    assert.strictEqual(files['a.png'], undefined);
    store.undo();
    await done();
    reload();
    await open('a.png');
    assert.deepStrictEqual([questions.length, store.config.words], [0, ['z']]);
});

test('addresses, the name of the player and unknown settings never go to the file, or come from it', async () => {
    const world = create({ 'a.png': undefined, 'b.png': JSON.stringify({ url: 'http://bad', voting: { url: 'http://bad', enabled: true }, userName: 'You', apiKey: 'secret', words: 1 }) });
    const { store, files, open, done } = world;
    await open('a.png');
    store.replace({ url: 'x', userName: 'Aisu', apiKey: 'secret', voting: { enabled: true, url: 'x' } }, 'All');
    await done();
    assert.strictEqual(files['a.png'], '{"voting":{"enabled":true}}');
    assert.strictEqual(store.config.userName, 'Aisu');
    await open('b.png');
    assert.deepStrictEqual(world.questions[0].overrides, { voting: { enabled: true } });
    assert.deepStrictEqual(store.config, { ...defaults, voting: { url: 'b', enabled: true } });
});

test('a new card asks once, and its settings are only used after a yes', async () => {
    const world = create({ 'yes.png': '{"words":["new"]}', 'no.png': '{"words":["new"]}' });
    await world.open('yes.png');
    assert.deepStrictEqual(world.store.config.words, ['new']);
    world.answer = false;
    await world.open('no.png');
    assert.deepStrictEqual(world.store.config.words, ['x', 'y']);
    assert.strictEqual(world.files['no.png'], '{"words":["new"]}');
    world.reload();
    await world.open('yes.png');
    await world.open('no.png');
    assert.strictEqual(world.questions.length, 2);
    assert.strictEqual(world.writes, 0);
    // Another version of the card asks again
    world.files['no.png'] = '{"words":["newer"]}';
    world.answer = true;
    await world.open('no.png');
    assert.deepStrictEqual([world.questions.length, world.questions[2].hasOwn, world.store.config.words], [3, false, ['newer']]);
    // And over the settings of the player it says so
    world.store.set(['words'], ['mine'], 'Words');
    await world.done();
    world.files['no.png'] = '{"words":["newest"]}';
    world.answer = false;
    await world.open('no.png');
    assert.deepStrictEqual([world.questions[3].hasOwn, world.store.config.words, world.files['no.png']], [true, ['mine'], '{"words":["newest"]}']);
});

test('settings from before, and the ones of a replaced file without any, go to the file', async () => {
    const world = create({ 'a.png': undefined });
    world.store.load({ $layers: { profiles: {}, active: '', cards: { 'a.png': { overrides: { words: [] } } } } });
    await world.open('a.png');
    assert.strictEqual(world.files['a.png'], '{"words":[]}');
    world.files['a.png'] = undefined;
    await world.open('a.png');
    assert.strictEqual(world.files['a.png'], '{"words":[]}');
    assert.strictEqual(world.questions.length, 0);
});

test('a file that can\'t be written is tried again, and never asks about the settings of the player', async () => {
    const world = create({ 'a.png': undefined });
    await world.open('a.png');
    world.store.set(['words'], ['z'], 'Words');
    await world.done();
    world.isBroken = true;
    world.store.set(['words'], ['w'], 'Words');
    await world.done();
    assert.deepStrictEqual(world.errors, ['No space']);
    world.isBroken = false;
    world.reload();
    await world.open('a.png');
    assert.deepStrictEqual([world.files['a.png'], world.questions.length], ['{"words":["w"]}', 0]);
});

test('renamed, copied and broken files, and groups', async () => {
    const world = create({ 'a.png': '{"words":["z"]}', 'broken.png': '{"words":' });
    await world.open('a.png');
    world.files['b.png'] = world.files['c.png'] = world.files['a.png'];
    world.store.copyCard('a.png', 'c.png');
    world.store.moveCard('a.png', 'b.png');
    await world.open('b.png');
    await world.open('c.png');
    await world.open('broken.png');
    assert.strictEqual(world.questions.length, 1);
    await world.open('group:1');
    world.store.set(['words'], [], 'Words');
    await world.done();
    assert.deepStrictEqual([world.errors, 'group:1' in world.files], [[], false]);
});
