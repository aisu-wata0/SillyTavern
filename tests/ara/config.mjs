/**
 * The settings of Absolute RPG Adventure: overrides, undo and redo, JSON, and the configs saved by older versions.
 * Run with: node --test tests/ara/config.mjs
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';
import defaults from '../../public/scripts/ara/config-default.js';
import oldDefaults from '../../public/scripts/ara/config-old-defaults.js';
import NAMES_OLD from '../../public/scripts/ara/config-old-names.js';
import { SECTIONS, UNUSED } from '../../public/scripts/ara/config-fields.js';
import {
    createConfigStore, findProblems, getOverrides, getSetting, hashSetting, isSavedAsOverrides, listSettings, mergeConfig, namesUpdate, parseConfigText, toSavedText, withoutOldDefaults,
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
    assert.deepStrictEqual(changes.at(-1), { type: 'undo', label: 'Turns', path, isChat: false, cards: [] });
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

const openChat = (store, chat = null, key = 'mary.png') => store.setContext({ card: { key, name: key }, chat, hasChat: true });

test('the layers: defaults, Default profile, profile, card and chat', () => {
    const { store, changes } = create();
    const turns = ['summary', 'turns'];
    store.set(turns, 3, 'Turns');
    store.addProfile('Long story');
    assert.deepStrictEqual([store.overrides, store.shown.summary.turns, store.getSource(turns)], [{}, 3, 'the Default profile']);
    store.set(turns, 4, 'Turns');
    openChat(store);
    store.setScope('card');
    assert.strictEqual(store.getSource(turns), 'the profile "Long story"');
    store.set(turns, 5, 'Turns');
    assert.strictEqual(changes.at(-1).isChat, false);
    store.setScope('chat');
    assert.deepStrictEqual([store.shown.summary.turns, store.getSource(turns)], [5, 'this card']);
    store.set(turns, 6, 'Turns');
    assert.strictEqual(changes.at(-1).isChat, true);
    assert.strictEqual(store.config.summary.turns, 6);
    store.setScope('all');
    assert.deepStrictEqual([store.shown.summary.turns, store.getHidingLayer(turns), store.getHidingLayer(['words'])], [4, 'this chat', null]);
    // Another card, without anything of its own
    openChat(store, null, 'shiho.png');
    assert.strictEqual(store.config.summary.turns, 4);
    openChat(store);
    assert.strictEqual(store.config.summary.turns, 5);
    store.setContext({});
    assert.deepStrictEqual([store.config.summary.turns, store.canUse('card'), store.canUse('chat')], [4, false, false]);
});

test('a layer can go back to the original value, over another that changed it', () => {
    const { store } = create();
    store.set(['url'], 'b', 'Address');
    store.set(['summary', 'enabled'], true, 'Enabled');
    openChat(store);
    store.setScope('chat');
    assert.ok(store.set(['summary', 'enabled'], false, 'Enabled'));
    assert.deepStrictEqual([store.overrides, store.config.summary.enabled], [{ summary: { enabled: false } }, false]);
    const other = create().store;
    other.load(JSON.parse(JSON.stringify(store.saved)));
    openChat(other, JSON.parse(JSON.stringify(store.chat)));
    assert.deepStrictEqual(other.config, store.config);
});

test('a card and a chat can choose a profile, and a deleted one is skipped', () => {
    const { store } = create();
    store.addProfile('A');
    store.set(['words'], ['a'], 'Words');
    store.addProfile('B', true);
    assert.deepStrictEqual(store.overrides, { words: ['a'] });
    store.set(['words'], ['b'], 'Words');
    const [a, b] = store.profiles.map(({ id }) => id);
    store.setProfile('');
    openChat(store);
    store.setScope('card');
    assert.strictEqual(store.profile, undefined);
    store.setProfile(a);
    assert.deepStrictEqual(store.config.words, ['a']);
    store.setScope('chat');
    store.setProfile(b);
    assert.deepStrictEqual(store.config.words, ['b']);
    store.setProfile('');
    assert.deepStrictEqual(store.config.words, small.words);
    store.setProfile(b);
    store.renameProfile(b, 'B2');
    assert.strictEqual(store.getSource(['words']), 'the profile "B2"');
    store.deleteProfile(b);
    assert.deepStrictEqual([store.profile, store.config.words], [undefined, ['a']]);
    store.undo();
    assert.deepStrictEqual([store.profile, store.config.words], [b, ['b']]);
    assert.strictEqual(store.setProfile('missing'), false);
});

test('an undo of the chat is lost with the chat, and the others stay', () => {
    const { store } = create();
    openChat(store);
    store.set(['url'], 'b', 'Address');
    store.setScope('chat');
    store.set(['words'], [], 'Words');
    store.setScope('all');
    store.set(['summary', 'turns'], 9, 'Turns');
    openChat(store, { overrides: { words: ['mine'] } });
    store.undo();
    assert.deepStrictEqual([store.config.summary.turns, store.config.words, store.undoLabel], [2, ['mine'], 'Address']);
    store.undo();
    assert.deepStrictEqual([store.config.url, store.config.words, store.undo()], ['a', ['mine'], false]);
    // An undo shows the scope that it changes
    store.setScope('chat');
    store.set(['words'], ['x'], 'Words');
    store.setScope('all');
    store.undo();
    assert.strictEqual(store.scope, 'chat');
});

test('a chat of someone else can\'t change where the login is sent, or break anything', () => {
    const { store } = create();
    openChat(store, JSON.parse('{ "profile": 5, "overrides": { "url": "http://evil", "voting": { "url": "http://evil" }, "words": "x", "summary": { "turns": 7 }, "__proto__": { "bad": 1 } } }'));
    assert.deepStrictEqual(store.config, { ...small, summary: { enabled: false, turns: 7 } });
    assert.strictEqual(store.config.bad, undefined);
    store.setScope('chat');
    assert.deepStrictEqual([store.set(['url'], 'c', 'Address'), store.canSet(['url']), store.compare({ url: 'c', summary: { turns: 7 } })], [false, false, []]);
    store.replace({ url: 'c', words: [] }, 'JSON');
    assert.deepStrictEqual([store.config.url, store.config.words], ['a', []]);
    for (const wrong of [5, [], { overrides: [] }, { overrides: null }]) {
        openChat(store, wrong);
        assert.deepStrictEqual(store.config, small);
    }
});

test('the layers are saved with the settings, and a card can be renamed', () => {
    const { store } = create();
    assert.deepStrictEqual(store.saved, {});
    openChat(store);
    store.setScope('card');
    store.set(['words'], [], 'Words');
    assert.deepStrictEqual(store.saved, { $layers: { profiles: {}, active: '', cards: { 'mary.png': { overrides: { words: [] } } } } });
    assert.ok(store.moveCard('mary.png', 'anna.png'));
    assert.deepStrictEqual([Object.keys(store.saved.$layers.cards), store.config.words], [['anna.png'], []]);
    assert.ok(store.moveCard('anna.png', null));
    assert.deepStrictEqual(store.saved, {});
    store.load({ url: 'b', $layers: { profiles: { x: { name: 'X', overrides: { words: 'wrong', summary: { turns: 2 } } }, y: 1 }, active: 'gone', cards: [] } });
    assert.deepStrictEqual(store.saved.$layers, { profiles: { x: { name: 'X', overrides: { summary: { turns: 2 } } } }, active: 'gone', cards: {} });
    assert.strictEqual(store.config.url, 'b');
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
            assert.ok(!/regex(Start|End|es)?$/i.test(name) || name.endsWith('cropAfterTexts'), `${name} should have regex: true`);
        }
        if (field.options) {
            assert.ok((Array.isArray(field.options) ? field.options : Object.keys(field.options)).includes(value), name);
        }
        if (typeof value === 'number') {
            const shown = Number((value / (field.scale ?? 1)).toPrecision(12));
            assert.ok(!(shown < field.min) && !(shown > field.max), name);
        }
        assert.ok(field.type !== 'line' || !String(value).includes('\n'), name);
    }
});

/** The default settings as an older version had them, with another value in each setting that has a new name */
const withOldNames = () => NAMES_OLD.reduce((config, [path, nameNew]) => {
    const pathOld = path.replace('*', 'default').split('.');
    const pathNew = [...pathOld.slice(0, -1), nameNew];
    const value = getSetting(defaults, pathNew);
    const changed = typeof value === 'boolean' ? !value : Array.isArray(value) ? ['mine'] : typeof value === 'string' ? 'mine' : value === undefined ? ['mine'] : Object.fromEntries(Object.entries(value).map(([key, inside]) => [key, typeof inside === 'string' ? 'mine' : { ...inside, mine: 'x' }]));
    const setIn = (inside, [key, ...rest]) => ({ ...inside, [key]: rest.length ? setIn(inside?.[key], rest) : changed });
    return setIn(config, pathOld);
}, {});

test('every older name of a setting has a place in the new ones', () => {
    for (const [path, nameNew] of NAMES_OLD) {
        const parts = path.replace('*', 'default').split('.');
        assert.strictEqual(getSetting(defaults, parts), undefined, path);
        // This one is optional, it uses the one of the first line
        if (nameNew !== 'lineLastFilterRegexes') {
            assert.notStrictEqual(getSetting(defaults, [...parts.slice(0, -1), nameNew]), undefined, nameNew);
        }
    }
});

test('saved settings with the older names keep their values, in every layer', () => {
    const old = withOldNames();
    const before = JSON.stringify(old);
    const now = namesUpdate(old);
    assert.strictEqual(JSON.stringify(old), before);
    assert.deepStrictEqual(namesUpdate(now), now);
    assert.strictEqual(now.ui.sheetMini, !defaults.ui.sheetMini);
    assert.strictEqual(now.summary.toastsDisable, !defaults.summary.toastsDisable);
    assert.deepStrictEqual(now.models.default.summary.cropAfterTexts, ['mine']);
    assert.deepStrictEqual(getOverrides(parseConfigText(toSavedText(old)), defaults), getOverrides(now, defaults));

    const store = createConfigStore({ defaults });
    const layers = { profiles: { p: { name: 'P', overrides: old } }, active: '', cards: { 'a.png': { overrides: old } } };
    for (const saved of [{ ...old, $layers: layers }, parseConfigText(toSavedText({ ...old, $layers: layers }))]) {
        store.load(saved);
        // Under the other layers, the value of the default is a change too
        const expected = getOverrides(now, defaults, true);
        assert.deepStrictEqual(store.saved.$layers.profiles.p.overrides, expected);
        assert.deepStrictEqual(store.saved.$layers.cards['a.png'].overrides, expected);
        const { $layers: _, ...base } = store.saved;
        assert.deepStrictEqual(base, getOverrides(now, defaults));
        store.setContext({ hasChat: true, chat: { overrides: old } });
        assert.strictEqual(store.config.results.blockLastOnly, !defaults.results.blockLastOnly);
        store.setScope('chat');
        assert.deepStrictEqual(store.overrides, expected);
        store.setScope('all');
    }
    // In the file of a card
    assert.strictEqual(store.toCardText(JSON.stringify(old)), store.toCardText(now));
    assert.notStrictEqual(store.toCardText(old), '');
    assert.deepStrictEqual(findProblems(now, defaults).filter(problem => !/lineLastFilterRegexes/.test(JSON.stringify(problem))), []);
});

test('with both names of a setting, the new one stays', () => {
    assert.deepStrictEqual(namesUpdate({ ui: { miniSheet: false, sheetMini: true } }), { ui: { sheetMini: true } });
    for (const odd of [{ ui: null }, { models: [] }, { models: { a: null, b: 5 } }, {}]) {
        assert.deepStrictEqual(namesUpdate(odd), odd);
    }
});
