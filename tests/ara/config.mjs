/**
 * The settings of Absolute RPG Adventure: overrides, undo and redo, JSON, and the configs saved by older versions.
 * Run with: node --test tests/ara/config.mjs
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';
import defaults from '../../public/scripts/ara/config-default.js';
import oldDefaults from '../../public/scripts/ara/config-old-defaults.js';
import { SECTIONS, UNUSED } from '../../public/scripts/ara/config-fields.js';
import {
    createConfigStore, findProblems, getOverrides, getSetting, hashSetting, isSavedAsOverrides, listSettings, mergeConfig, parseConfigText, toSavedText, withoutOldDefaults,
} from '../../public/scripts/ara/config-store.js';

const small = { url: 'a', summary: { enabled: false, turns: 2 }, words: ['x', 'y'], empty: {} };
const create = () => {
    const changes = [];
    const store = createConfigStore({ defaults: small, onChange: (_store, change) => changes.push(change) });
    return { store, changes };
};

test('only what is different is an override, and it can be completed again', () => {
    const config = { ...small, summary: { enabled: true, turns: 2 }, words: ['x'], mine: { a: 1 } };
    const overrides = getOverrides(config, small);
    assert.deepStrictEqual(overrides, { summary: { enabled: true }, words: ['x'], mine: { a: 1 } });
    assert.deepStrictEqual(mergeConfig(overrides, small), config);
    assert.deepStrictEqual(getOverrides(defaults, defaults), {});
    assert.deepStrictEqual(mergeConfig({}, defaults), defaults);
});

test('what was removed from a list stays removed, also all of it', () => {
    assert.deepStrictEqual(mergeConfig({ words: ['y'] }, small).words, ['y']);
    assert.deepStrictEqual(mergeConfig({ words: [] }, small).words, []);
    assert.deepStrictEqual(getOverrides({ words: [] }, small), { words: [] });
});

test('null and another kind of value are the default', () => {
    for (const wrong of [{ summary: 1 }, { summary: null }, { words: 'x' }, { url: null }, { url: {} }, { summary: [] }]) {
        assert.deepStrictEqual(mergeConfig(wrong, small), small, JSON.stringify(wrong));
        assert.deepStrictEqual(getOverrides(wrong, small), {}, JSON.stringify(wrong));
    }
});

test('undo and redo of a change, of the undo icon and of a reset of everything', () => {
    const { store, changes } = create();
    const path = ['summary', 'turns'];
    assert.ok(store.set(path, 5, 'Turns'));
    assert.ok(store.isOverridden(path));
    assert.ok(store.reset(path, 'Turns'));
    assert.deepStrictEqual(store.overrides, {});
    assert.ok(store.undo());
    assert.strictEqual(store.config.summary.turns, 5);
    assert.deepStrictEqual(changes.at(-1), { type: 'undo', label: 'Turns', path });
    assert.ok(store.redo());
    assert.strictEqual(store.config.summary.turns, 2);
    store.undo();
    store.set(['words'], ['y'], 'Words');
    assert.strictEqual(store.redoLabel, undefined);
    assert.strictEqual(store.redo(), false);
    store.replace({}, 'Reset all');
    assert.deepStrictEqual(store.config, small);
    store.undo();
    assert.deepStrictEqual(store.overrides, { summary: { turns: 5 }, words: ['y'] });
    store.undo();
    store.undo();
    assert.deepStrictEqual(store.overrides, {});
    assert.strictEqual(store.undo(), false);
});

test('writing the default, or the same value, is not a change', () => {
    const { store, changes } = create();
    assert.strictEqual(store.set(['url'], 'a', 'Address'), false);
    store.set(['url'], 'b', 'Address');
    assert.strictEqual(store.set(['url'], 'b', 'Address'), false);
    assert.ok(store.set(['url'], 'a', 'Address'));
    assert.deepStrictEqual(store.overrides, {});
    assert.strictEqual(changes.length, 2);
});

test('nothing changes the defaults, and random changes are undone one by one', () => {
    const before = JSON.stringify(defaults);
    const store = createConfigStore({ defaults });
    const paths = listSettings(defaults).map(([path]) => path);
    let seed = 7;
    const random = (max) => (seed = (seed * 16807) % 2147483647) % max;
    const states = [store.overrides];
    for (let i = 0; i < 150; i++) {
        const path = paths[random(paths.length)];
        const value = getSetting(defaults, path);
        const isReset = random(3) === 0;
        const next = Array.isArray(value) ? value.slice(random(value.length + 1)) : typeof value === 'number' ? value + random(3) : typeof value === 'string' ? value + 'x'.repeat(random(3)) : !value;
        if (isReset ? store.reset(path, 'x') : store.set(path, next, 'x')) {
            states.push(store.overrides);
        }
        assert.deepStrictEqual(getOverrides(store.config, defaults), store.overrides);
    }
    for (const state of states.slice(0, -1).reverse()) {
        store.undo();
        assert.deepStrictEqual(store.overrides, state);
    }
    for (const state of states.slice(1)) {
        store.redo();
        assert.deepStrictEqual(store.overrides, state);
    }
    assert.strictEqual(JSON.stringify(defaults), before);
});

test('both kinds of JSON give the same settings back', () => {
    const { store } = create();
    store.replace({ url: 'b', words: ['"\\d+"\n'], mine: { a: [{ b: null }] } }, 'x');
    for (const config of [store.overrides, store.config]) {
        assert.deepStrictEqual(store.compare(parseConfigText(JSON.stringify(config, null, 2))), []);
    }
    assert.deepStrictEqual(store.compare({ url: 'c' }), [['url'], ['words'], ['mine', 'a']]);
});

test('the text can have comments, other quotes and names without quotes, like the old config', () => {
    const text = String.raw`{
        // one "comment"
        url: 'it\'s', /* two { */ "a b": [1, -2.5, .5, 1e3,],
        long: ` + '`line 1\nline 2 \\d \\`x\\``' + String.raw`, regex: "\\[[\\s\\S]+?\\]", code: "\u0041\x41", no: null, $x_1: true,
    }`;
    assert.deepStrictEqual(parseConfigText(text), new Function(`return ${text}`)());
    const source = fs.readFileSync(new URL('../../public/scripts/ara/config-default.js', import.meta.url), 'utf8').split('export default ')[1].trim().replace(/;$/, '');
    assert.deepStrictEqual(parseConfigText(source), defaults);
});

test('a text with an error says where, and code never runs', () => {
    globalThis.wasRun = false;
    const wrong = {
        '{ "a": 1': /"}" is missing in line 1/, '{ "a" 1 }': /":" is missing after "a"/, '{ "a": 1 "b": 2 }': /comma/, '{\n"a": "x\n}': /isn't closed in line 2/,
        '[1]': /between { }/, '': /A value is missing/, '{} x': /more text/, '{ "a": (globalThis.wasRun = true) }': /can't be read/, '{ a: 60 * 1000 }': /comma/,
        '{ "__proto__": { "x": 1 } }': /name of a setting/, '{ a: `${globalThis.wasRun = true}` }': /can't be used/, '{ a: truely }': /can't be read/, '{ a: 1px }': /can't be read/,
    };
    for (const [text, reason] of Object.entries(wrong)) {
        assert.throws(() => parseConfigText(text), reason, text);
    }
    assert.strictEqual(globalThis.wasRun, false);
});

test('values of another kind are refused with their name', () => {
    assert.deepStrictEqual(findProblems({ url: 1, summary: { enabled: 0, turns: '2' }, words: ['x', 1], mine: 'anything' }, small), [
        'url has to be a text between " "', 'summary.turns has to be a number', 'words can only have texts',
    ]);
    assert.deepStrictEqual(findProblems(defaults, defaults), []);
});

test('what is saved can be read by older versions, which use it as code', () => {
    const overrides = { url: 'b', words: ['\\d'] };
    const text = toSavedText(overrides);
    assert.ok(isSavedAsOverrides(text));
    assert.deepStrictEqual(new Function(`return ${text}`)(), overrides);
    assert.deepStrictEqual(parseConfigText(text), overrides);
});

test('the defaults of older versions are not changes of the player', () => {
    const old = { summary: { enabled: true, bufferInitial: 'old' }, context_max_tokens: 5800, models: { claude: { user: 'H' } } };
    const list = { 'summary.bufferInitial': [hashSetting('old')], 'context_max_tokens': [hashSetting(5800)] };
    assert.deepStrictEqual(withoutOldDefaults(old, defaults, list), { summary: { enabled: true }, models: { claude: { user: 'H' } } });
    // The one of 2024, with a regex that had lost its backslashes
    assert.deepStrictEqual(withoutOldDefaults({ url: 'http://mine', summary: { preemptive: 2, msg_regexes: { roles: { user: { ooc_bracket: { regex: '[[sS]+?]' } } } } }, game: { injection: { format_system: '{cardJailbreaks} \n {original}' } } }, defaults, oldDefaults), { url: 'http://mine' });
});

test('the form has every setting, each once, and its regexes work', () => {
    const names = SECTIONS.flatMap(({ fields }) => Object.keys(fields));
    assert.strictEqual(new Set(names).size, names.length);
    for (const name of names) {
        assert.notStrictEqual(getSetting(defaults, name.split('.')), undefined, name);
    }
    const missing = listSettings(defaults).map(([path]) => path.join('.')).filter(name => !names.includes(name) && !UNUSED.includes(name));
    assert.deepStrictEqual(missing, []);
    for (const [name, field] of SECTIONS.flatMap(({ fields }) => Object.entries(fields))) {
        const value = getSetting(defaults, name.split('.'));
        if (field.regex) {
            [value].flat().forEach(regex => new RegExp(regex));
        } else {
            assert.ok(!/regex(Start|End|es)?$/i.test(name) || name.endsWith('cropAfterMatchRegex'), `${name} should have regex: true`);
        }
        if (field.options) {
            assert.ok(field.options.includes(value), name);
        }
        if (typeof value === 'number') {
            const shown = Number((value / (field.scale ?? 1)).toPrecision(12));
            assert.ok(!(shown < field.min) && !(shown > field.max), name);
        }
        assert.ok(field.type !== 'line' || !String(value).includes('\n'), name);
    }
});
