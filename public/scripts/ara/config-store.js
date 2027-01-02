/**
 * The settings of Absolute RPG Adventure. They're in layers, and each one only has what it changes (`overrides`):
 * the defaults, the Default profile, the chosen profile, the card and the chat. The last one that has a setting wins.
 * Nothing here uses the page, so `tests/ara/config.mjs` can test it.
 */

import NAMES_OLD from './config-old-names.js';

/** At the start of saved settings that only have what the player changed. Older versions saved the whole config */
const OVERRIDES_MARK = '/* overrides only */';
const HISTORY_MAX = 200;

const isMap = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const copy = (value) => value === undefined ? undefined : JSON.parse(JSON.stringify(value));
const has = (object, key) => Object.prototype.hasOwnProperty.call(object, key);

/** If two settings are the same. The order only matters in lists */
export function isSame(a, b) {
    if (Array.isArray(a) && Array.isArray(b)) {
        return a.length === b.length && a.every((value, i) => isSame(value, b[i]));
    }
    if (isMap(a) && isMap(b)) {
        const keys = Object.keys(a);
        return keys.length === Object.keys(b).length && keys.every(key => has(b, key) && isSame(a[key], b[key]));
    }
    return a === b;
}

/** If `value` can be used where the default is `fallback`. Something else would break what reads it */
const isSameKind = (value, fallback) => Array.isArray(value) === Array.isArray(fallback) && isMap(value) === isMap(fallback);

/** The complete config. A list of the player replaces the whole default one, so what was removed from it stays removed */
export function configMerge(overrides, defaults) {
    const config = copy(defaults);
    for (const [key, value] of Object.entries(overrides ?? {})) {
        // A chat can come from someone else
        if (key === '__proto__' || value === null || value === undefined || (has(defaults, key) && !isSameKind(value, defaults[key]))) {
            continue;
        }
        config[key] = isMap(value) && has(defaults, key) ? configMerge(value, defaults[key]) : copy(value);
    }
    return config;
}

/** Only what is different from the defaults. With `keepSame`, only what can't be used is left out */
export function overridesGet(config, defaults, keepSame = false) {
    const overrides = {};
    for (const [key, value] of Object.entries(config ?? {})) {
        if (key === '__proto__' || value === null || value === undefined) {
            continue;
        }
        if (!has(defaults, key)) {
            overrides[key] = copy(value);
        } else if (isMap(value) && isMap(defaults[key])) {
            const inside = overridesGet(value, defaults[key], keepSame);
            if (Object.keys(inside).length) {
                overrides[key] = inside;
            }
        } else if (isSameKind(value, defaults[key]) && (keepSame || !isSame(value, defaults[key]))) {
            overrides[key] = copy(value);
        }
    }
    return overrides;
}

/** What can't be used in a config that someone wrote, as texts. A switch can also be a number, like in older versions */
export function problemsFind(config, defaults, path = []) {
    return Object.entries(config).flatMap(([key, value]) => {
        const fallback = has(defaults, key) ? defaults[key] : undefined;
        if (fallback === undefined || value === null) {
            return [];
        }
        const name = [...path, key].join('.');
        const kinds = { object: 'between { }', list: 'a list between [ ]', number: 'a number', string: 'a text between " "', boolean: 'true or false' };
        const getKind = (value) => Array.isArray(value) ? 'list' : typeof value;
        const kind = getKind(fallback);
        if (getKind(value) !== kind && !(kind === 'boolean' && typeof value === 'number')) {
            return [`${name} has to be ${kinds[kind]}`];
        }
        if (kind === 'list' && fallback.every(item => typeof item === 'string') && !value.every(item => typeof item === 'string')) {
            return [`${name} can only have texts`];
        }
        return kind === 'object' ? problemsFind(value, fallback, [...path, key]) : [];
    });
}

/** Each setting as `[path, value]`, where the path is a list of names. An object without anything inside counts as one */
export function settingsGetAll(config, path = []) {
    return Object.entries(config).flatMap(([key, value]) => isMap(value) && Object.keys(value).length
        ? settingsGetAll(value, [...path, key])
        : [[[...path, key], value]]);
}

export function settingGet(config, path) {
    return path.reduce((inside, key) => isMap(inside) && has(inside, key) ? inside[key] : undefined, config);
}

/** Copy of the config with another value. `undefined` removes it, and the objects that are left empty */
export function withSetting(config, [key, ...rest], value) {
    const result = { ...config };
    const inside = rest.length ? withSetting(isMap(config?.[key]) ? config[key] : {}, rest, value) : value;
    if (inside === undefined || (rest.length && !Object.keys(inside).length)) {
        delete result[key];
    } else {
        result[key] = inside;
    }
    return result;
}

function renameIn(config, [key, ...rest], nameNew) {
    if (!isMap(config)) {
        return config;
    }
    if (key === '*') {
        return Object.fromEntries(Object.entries(config).map(([name, value]) => [name, renameIn(value, rest, nameNew)]));
    }
    if (!has(config, key)) {
        return config;
    }
    if (rest.length) {
        return { ...config, [key]: renameIn(config[key], rest, nameNew) };
    }
    const { [key]: value, ...others } = config;
    return has(others, nameNew) ? others : { ...others, [nameNew]: value };
}

/** The settings with the names of this version, see `config-old-names.js`. With both names, the new one stays */
export const namesUpdate = (config) => NAMES_OLD.reduce((result, [path, nameNew]) => renameIn(result, path.split('.'), nameNew), config);

const ESCAPES = { n: '\n', r: '\r', t: '\t', b: '\b', f: '\f', v: '\v', 0: '\0' };

/**
 * Reads JSON, and also what the config always allowed: comments, names without quotes, other quotes and commas at the end.
 * It never runs the text as code, because it can come from someone else.
 */
export function configTextParse(text) {
    let at = 0;
    const fail = (message) => {
        const before = text.slice(0, at).split('\n');
        throw new Error(`${message} in line ${before.length}, column ${before.at(-1).length + 1}`);
    };
    const take = (regex) => {
        regex.lastIndex = at;
        const match = regex.exec(text)?.[0];
        at += match?.length ?? 0;
        return match;
    };
    const skip = () => take(/(?:\s|\/\/[^\n]*|\/\*[\s\S]*?\*\/)*/y);
    const readString = () => {
        const quote = text[at++];
        let result = '';
        while (text[at] !== quote) {
            if (at >= text.length || (text[at] === '\n' && quote !== '`')) {
                fail('A text isn\'t closed');
            }
            if (quote === '`' && text.startsWith('${', at)) {
                fail('"${" can\'t be used between ` `');
            }
            if (text[at] !== '\\') {
                result += text[at++];
                continue;
            }
            at++;
            const code = take(/u[\da-f]{4}|x[\da-f]{2}/iy);
            if (code) {
                result += String.fromCharCode(parseInt(code.slice(1), 16));
            } else if (!take(/\r?\n/y)) {
                result += ESCAPES[text[at]] ?? text[at];
                at++;
            }
        }
        at++;
        return result;
    };
    const readInside = (end, readOne) => {
        at++;
        for (skip(); text[at] !== end; skip()) {
            readOne();
            skip();
            if (text[at] === ',') {
                at++;
            } else if (text[at] !== end) {
                fail(at >= text.length ? `"${end}" is missing` : 'A comma is missing');
            }
        }
        at++;
    };
    const readValue = () => {
        skip();
        if (text[at] === '{') {
            const result = {};
            readInside('}', () => {
                const key = /["'`]/.test(text[at] ?? '') ? readString() : take(/[\p{L}\p{N}_$]+/uy);
                if (!key || key === '__proto__') {
                    fail('The name of a setting is missing or can\'t be used');
                }
                skip();
                if (text[at] !== ':') {
                    fail(`":" is missing after "${key}"`);
                }
                at++;
                result[key] = readValue();
            });
            return result;
        }
        if (text[at] === '[') {
            const result = [];
            readInside(']', () => result.push(readValue()));
            return result;
        }
        if (/["'`]/.test(text[at] ?? '')) {
            return readString();
        }
        const number = take(/[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?(?![\w$])/iy);
        if (number) {
            return Number(number);
        }
        const word = take(/(?:true|false|null)(?![\w$])/y);
        return word ? JSON.parse(word) : fail(at >= text.length ? 'A value is missing' : 'This value can\'t be read');
    };

    const config = readValue();
    skip();
    if (at < text.length) {
        fail('There\'s more text after the end');
    }
    if (!isMap(config)) {
        throw new Error('The settings have to be between { }');
    }
    return namesUpdate(config);
}

/** Short text that identifies a value, for the list of old defaults. The old editor changed some spaces by itself, so they don't count */
export function settingGetHash(value) {
    const text = JSON.stringify(value, (_key, inside) => typeof inside === 'string' ? inside.replace(/\s+/g, ' ').trim() : inside);
    let hash = 5381;
    for (const char of text) {
        hash = (Math.imul(hash, 33) ^ char.codePointAt(0)) >>> 0;
    }
    return hash.toString(36);
}

/** Without the values that are a default, or were one in an older version. They were saved with the whole config, the player didn't choose them */
export function withoutOldDefaults(overrides, defaults, oldDefaults) {
    return settingsGetAll(overrides)
        .filter(([path, value]) => {
            const fallback = settingGet(defaults, path);
            const hashes = [...(oldDefaults[path.join('.')] ?? []), ...(fallback === undefined ? [] : [settingGetHash(fallback)])];
            return hashes.includes(settingGetHash(value));
        })
        .reduce((result, [path]) => withSetting(result, path, undefined), overrides);
}

export const isSavedAsOverrides = (text) => text.startsWith(OVERRIDES_MARK);

/** To save it. Older versions of this program can read it too, so it's in one line */
export const toSavedText = (overrides) => `${OVERRIDES_MARK} ${JSON.stringify(overrides)}`;

/** Where the profiles and the cards are saved, beside the settings of the Default profile. Older versions ignore it */
const LAYERS_KEY = '$layers';
/** The player has only one value of these, in every card, chat and profile. It's saved in the Default profile */
const ONLY_FOR_USER = ['ui.continuePrefill'];
const isOfUser = (path) => ONLY_FOR_USER.includes(path.join('.'));
/** A card or a chat can't change these. The login is sent to the addresses, and it could be a card of someone else */
const ONLY_FOR_ALL = ['url', 'voting.url', ...ONLY_FOR_USER];
/** These don't go in the file of a card either, the name is of the player */
const NOT_IN_CARD = [...ONLY_FOR_ALL, 'userName'];
export const SCOPES = ['all', 'card', 'chat'];

const withoutKeys = (overrides, keys) => keys.reduce((result, key) => withSetting(result, key.split('.'), undefined), overrides);
const idGetNew = (used) => {
    let id;
    do {
        id = Math.random().toString(36).slice(2, 8);
    } while (!id || has(used, id));
    return id;
};

/**
 * Keeps the settings of all the layers, with undo and redo. The form shows one `scope` at a time: all the chats (with the
 * profile that they use), the open card, or the open chat.
 * @param {object} options
 * @param {object} options.defaults
 * @param {(store: object, change: object?) => void} options.onChange Called after each change, to save and show it.
 *   `change.isChat` says if it's the chat that has to be saved, and not the settings. Without a change, only what is shown changed
 */
export function configStoreCreate({ defaults, onChange = () => { } }) {
    let past = [];
    let future = [];
    /** `base` is the Default profile. `active` is the profile of all the chats, '' is only the Default one */
    let data = { base: {}, profiles: {}, active: '', cards: {} };
    /** Of each card, the last settings that its file had: `{ hash, refused }`. An undo doesn't change them */
    let marks = {};
    /** Of the open chat: `{ profile, overrides }` */
    let chat = {};
    let context = { card: null, hasChat: false };
    let scope = 'all';

    const clean = (overrides) => isMap(overrides) ? overridesGet(namesUpdate(overrides), defaults, true) : {};
    const layerClean = (layer) => isMap(layer) ? {
        ...(typeof layer.profile === 'string' ? { profile: layer.profile } : {}),
        overrides: withoutKeys(clean(layer.overrides), ONLY_FOR_ALL),
    } : { overrides: {} };
    const getCard = () => (context.card && has(data.cards, context.card.key) && data.cards[context.card.key]) || { overrides: {} };
    const isProfile = (id) => id === '' || (typeof id === 'string' && has(data.profiles, id));

    /** The profile that a scope uses. One that doesn't exist anymore is skipped */
    const getProfile = (ofScope) => [
        ...(ofScope === 'chat' ? [chat.profile] : []),
        ...(ofScope !== 'all' ? [getCard().profile] : []),
        data.active, '',
    ].find(isProfile);

    /** The layers of a scope, the last one is the one that it edits */
    function getLayers(ofScope) {
        const profile = getProfile(ofScope);
        return [
            { name: 'the Default profile', overrides: data.base },
            ...(profile ? [{ name: `the profile "${data.profiles[profile].name}"`, overrides: data.profiles[profile].overrides }] : []),
            ...(ofScope !== 'all' ? [{ name: 'this card', overrides: getCard().overrides }] : []),
            ...(ofScope === 'chat' ? [{ name: 'this chat', overrides: chat.overrides ?? {} }] : []),
        ];
    }
    const merge = (layers) => layers.reduce((config, { overrides }) => configMerge(overrides, config), copy(defaults));

    const store = {
        defaults,
        /** What is used: all the layers of the open chat */
        config: copy(defaults),
        /** Of the scope that is shown: its own changes, what is below them, and both */
        overrides: {},
        inherited: copy(defaults),
        shown: copy(defaults),
        get scope() { return scope; },
        get context() { return context; },
        get chat() { return chat; },
        get undoLabel() { return past.at(-1)?.label; },
        get redoLabel() { return future.at(-1)?.label; },
        /** `[{ id, name }]`, without the Default one */
        get profiles() { return Object.entries(data.profiles).map(([id, { name }]) => ({ id, name })); },
        /** The profile that this scope chose. `undefined` uses the one of the scope before it */
        get profile() {
            const chosen = { all: data.active, card: getCard().profile, chat: chat.profile }[scope];
            return isProfile(chosen) ? chosen : scope === 'all' ? '' : undefined;
        },
        /** What is different from the defaults in what is used */
        get usedOverrides() { return overridesGet(store.config, defaults); },
        /** To save it in the settings */
        get saved() {
            const { base, ...layers } = data;
            const hasMarks = Object.keys(marks).length > 0;
            const isEmpty = !layers.active && !Object.keys(layers.profiles).length && !Object.keys(layers.cards).length && !hasMarks;
            return isEmpty ? base : { ...base, [LAYERS_KEY]: { ...layers, ...(hasMarks && { marks }) } };
        },
    };

    function refresh(change) {
        const layers = getLayers(scope);
        store.overrides = layers.at(-1).overrides;
        store.inherited = merge(layers.slice(0, -1));
        store.shown = configMerge(store.overrides, store.inherited);
        store.config = merge(getLayers('chat'));
        onChange(store, change);
    }

    /** The cards whose own settings aren't the same in both */
    const cardsGetChanged = (before, after) => [...new Set([...Object.keys(before.cards), ...Object.keys(after.cards)])]
        .filter(key => !isSame(before.cards[key]?.overrides ?? {}, after.cards[key]?.overrides ?? {}));

    /** Uses other data, or another chat, as one change that can be undone */
    function commit({ data: nextData = data, chat: nextChat = chat }, label, path = null) {
        if (isSame(nextData, data) && isSame(nextChat, chat)) {
            return false;
        }
        const isChat = nextChat !== chat;
        past = [...past, { label, path, scope, card: context.card?.key, isChat, before: { data, chat }, after: { data: nextData, chat: nextChat } }].slice(-HISTORY_MAX);
        future = [];
        const cards = cardsGetChanged(data, nextData);
        data = nextData;
        chat = nextChat;
        refresh({ type: 'change', label, path, isChat, cards });
        return true;
    }

    function withLayer(change) {
        if (scope === 'chat') {
            return { chat: { overrides: {}, ...chat, ...change } };
        }
        if (scope === 'card') {
            const card = { ...getCard(), ...change };
            const { [context.card.key]: _, ...cards } = data.cards;
            const isEmpty = card.profile === undefined && !Object.keys(card.overrides).length;
            return { data: { ...data, cards: isEmpty ? cards : { ...cards, [context.card.key]: card } } };
        }
        if ('profile' in change) {
            return { data: { ...data, active: change.profile ?? '' } };
        }
        const active = getProfile('all');
        return {
            data: active
                ? { ...data, profiles: { ...data.profiles, [active]: { ...data.profiles[active], ...change } } }
                : { ...data, base: change.overrides },
        };
    }

    /** What was saved, there's nothing to undo before it */
    store.load = (saved) => {
        const { [LAYERS_KEY]: layers, ...base } = saved ?? {};
        const readAll = (map, read) => Object.fromEntries(Object.entries(isMap(map) ? map : {}).filter(([, value]) => isMap(value)).map(([key, value]) => [key, read(value, key)]));
        past = [];
        future = [];
        data = {
            base: overridesGet(namesUpdate(base), defaults),
            profiles: readAll(layers?.profiles, ({ name, overrides }, id) => ({ name: String(name ?? id), overrides: withoutKeys(clean(overrides), ONLY_FOR_USER) })),
            active: typeof layers?.active === 'string' ? layers.active : '',
            cards: readAll(layers?.cards, layerClean),
        };
        marks = readAll(layers?.marks, ({ hash, refused }) => ({ hash: String(hash), ...(refused && { refused: true }) }));
        refresh(null);
    };
    /** Another chat was opened. `card` is `{ key, name }`, and `chat` what the chat has saved */
    store.contextSet = ({ card = null, chat: saved = null, hasChat = false }) => {
        context = { card, hasChat };
        chat = layerClean(saved);
        past = past.filter(({ isChat }) => !isChat);
        future = future.filter(({ isChat }) => !isChat);
        if ((scope === 'chat' && !hasChat) || (scope === 'card' && !card)) {
            scope = 'all';
        }
        refresh(null);
    };
    store.canUse = (name) => name === 'all' || (name === 'card' ? Boolean(context.card) : context.hasChat);
    store.scopeSet = (name) => {
        if (SCOPES.includes(name) && store.canUse(name)) {
            scope = name;
            refresh(null);
        }
    };
    store.overridesCount = (name) => settingsGetAll(getLayers(name).at(-1).overrides).length;
    /** If this scope can have this setting */
    store.canSet = (path) => scope === 'all' || !ONLY_FOR_ALL.includes(path.join('.'));
    /** What the overrides of this scope can't have, when they're changed all at once */
    const keysNotHere = () => scope !== 'all' ? ONLY_FOR_ALL : getProfile('all') ? ONLY_FOR_USER : [];
    /** What a setting would be without the change of this scope */
    store.inheritedGet = (path) => settingGet(isOfUser(path) ? defaults : store.inherited, path);

    /** Replaces all the overrides of the scope. Returns false if it was already like that */
    store.replace = (overrides, label) => {
        const { [LAYERS_KEY]: _, ...rest } = overrides;
        const after = overridesGet(rest, store.inherited);
        return commit(withLayer({ overrides: withoutKeys(after, keysNotHere()) }), label);
    };
    /** With the value that it would have anyway, it isn't an override */
    store.set = (path, value, label) => {
        if (!store.canSet(path)) {
            return false;
        }
        const isInherited = value === undefined || isSame(value, store.inheritedGet(path));
        const change = (overrides) => clean(withSetting(overrides, path, isInherited ? undefined : copy(value)));
        return commit(isOfUser(path) ? { data: { ...data, base: change(data.base) } } : withLayer({ overrides: change(store.overrides) }), label, path);
    };
    store.reset = (path, label) => store.set(path, undefined, label);
    /** Changes the value that the open chat uses: in the chat or in the card if they have their own, or else for all the chats */
    store.setUsed = (path, value, label) => store.setIn(store.scopeGetUsed(path), path, value, label);
    /** The scope that has the value that the open chat uses */
    store.scopeGetUsed = (path) => SCOPES.toReversed().find(name => name === 'all'
        || (store.canUse(name) && !isOfUser(path) && settingGet(getLayers(name).at(-1).overrides, path) !== undefined));
    /** What a scope has of its own, or undefined */
    store.ownGet = (name, path) => settingGet(getLayers(name).at(-1).overrides, path);
    /** Changes a setting in a scope, without changing the one that the form shows */
    store.setIn = (name, path, value, label) => {
        const before = scope;
        scope = name;
        refresh(null);
        const isChanged = store.set(path, value, label);
        store.scopeSet(before);
        return isChanged;
    };

    function goTo(change, type) {
        const { data: nextData, chat: nextChat } = type === 'undo' ? change.before : change.after;
        const cards = cardsGetChanged(data, nextData);
        data = nextData;
        if (change.isChat) {
            chat = nextChat;
        }
        // To see what it changed
        if (store.canUse(change.scope) && (change.scope !== 'card' || change.card === context.card?.key)) {
            scope = change.scope;
        }
        refresh({ type, label: change.label, path: change.path, isChat: change.isChat, cards });
        return true;
    }
    store.undo = () => {
        const change = past.at(-1);
        if (!change) {
            return false;
        }
        past = past.slice(0, -1);
        future = [...future, change];
        return goTo(change, 'undo');
    };
    store.redo = () => {
        const change = future.at(-1);
        if (!change) {
            return false;
        }
        future = future.slice(0, -1);
        past = [...past, change];
        return goTo(change, 'redo');
    };
    store.isOverridden = (path) => settingGet(isOfUser(path) ? data.base : store.overrides, path) !== undefined;
    /** The layer that an inherited value comes from */
    store.sourceGet = (path) => (isOfUser(path) ? [] : getLayers(scope)).slice(0, -1).findLast(({ overrides }) => settingGet(overrides, path) !== undefined)?.name ?? 'the original settings';
    /** The layer that decides this setting in the open chat, if it isn't what this scope shows */
    store.layerGetHiding = (path) => isSame(settingGet(store.config, path), settingGet(store.shown, path))
        ? null
        : getLayers('chat').findLast(({ overrides }) => settingGet(overrides, path) !== undefined)?.name ?? 'the original settings';
    /** Paths of what is different between the settings of this scope and `overrides` */
    store.compare = (overrides) => {
        const read = (layer) => new Map(settingsGetAll(overridesGet(layer, store.inherited)).filter(([path]) => !keysNotHere().includes(path.join('.'))).map(([path, value]) => [JSON.stringify(path), value]));
        const now = read(store.overrides);
        const next = read(overrides);
        return [...new Set([...now.keys(), ...next.keys()])]
            .filter(key => !now.has(key) || !next.has(key) || !isSame(now.get(key), next.get(key)))
            .map(key => JSON.parse(key));
    };

    // # Profiles

    const getName = (id) => id === undefined ? 'same as before' : id === '' ? 'Default' : data.profiles[id].name;
    store.profileSet = (id) => id !== undefined && !isProfile(id) ? false : commit(withLayer({ profile: id }), `Profile: ${getName(id)}`);
    /** Adds a profile, empty or with what the one of this scope changes, and uses it in this scope */
    store.profileAdd = (name, isCopy = false) => {
        const source = getProfile(scope);
        const id = idGetNew(data.profiles);
        const overrides = isCopy ? withoutKeys(source ? data.profiles[source].overrides : data.base, ONLY_FOR_USER) : {};
        const next = { ...data, profiles: { ...data.profiles, [id]: { name, overrides } } };
        if (scope === 'chat') {
            // The chat and the settings are saved in different places, so they're two changes
            commit({ data: next }, `New profile: ${name}`);
            return store.profileSet(id);
        }
        const before = data;
        data = next;
        const { data: after } = withLayer({ profile: id });
        data = before;
        return commit({ data: after }, `New profile: ${name}`);
    };
    store.profileRename = (id, name) => commit({ data: { ...data, profiles: { ...data.profiles, [id]: { ...data.profiles[id], name } } } }, `Profile: ${name}`);
    /** The cards and chats that used it go back to the one of all the chats */
    store.profileDelete = (id) => {
        const { [id]: deleted, ...profiles } = data.profiles;
        return deleted ? commit({ data: { ...data, profiles, active: data.active === id ? '' : data.active } }, `Deleted profile: ${deleted.name}`) : false;
    };

    // # Cards

    /** The card has another file now, or doesn't exist anymore when `to` is null */
    store.cardMove = (from, to) => {
        if (!has(data.cards, from) && !has(marks, from)) {
            return false;
        }
        const move = ({ [from]: moved, ...others }) => to && moved ? { ...others, [to]: moved } : others;
        data = { ...data, cards: move(data.cards) };
        marks = move(marks);
        if (to && context.card?.key === from) {
            context = { ...context, card: { ...context.card, key: to } };
        }
        // They have the old name
        past = [];
        future = [];
        refresh({ type: 'move', isChat: false });
        return true;
    };

    // ## In their files, see `card-settings.js`

    /** The settings that a file has, without what it can't have. Only the ones that exist, so nothing else is shared by accident */
    store.cardSettingsRead = (value) => {
        let overrides = value;
        if (typeof value === 'string') {
            try {
                overrides = configTextParse(value);
            } catch {
                return {};
            }
        }
        const known = settingsGetAll(clean(overrides)).filter(([path]) => settingGet(defaults, path) !== undefined);
        return withoutKeys(known.reduce((result, [path, setting]) => withSetting(result, path, setting), {}), NOT_IN_CARD);
    };
    /** As it's written in the file, '' without any. It's a text because SillyTavern joins objects, and what was removed would stay */
    store.cardGetText = (value) => {
        const settings = settingsGetAll(store.cardSettingsRead(value)).sort(([a], [b]) => a.join('.') < b.join('.') ? -1 : 1);
        return settings.length ? JSON.stringify(settings.reduce((result, [path, setting]) => withSetting(result, path, setting), {})) : '';
    };
    store.cardGetSavedText = (key) => store.cardGetText(data.cards[key]?.overrides);
    store.cardIsMarked = (key, text) => marks[key]?.hash === settingGetHash(text);
    store.cardIsRefused = (key, text) => store.cardIsMarked(key, text) && Boolean(marks[key].refused);
    store.cardSetMark = (key, text, refused) => {
        const { [key]: before, ...others } = marks;
        const mark = text ? { hash: settingGetHash(text), ...(refused && { refused: true }) } : undefined;
        if (!isSame(before, mark)) {
            marks = mark ? { ...others, [key]: mark } : others;
            onChange(store, { type: 'mark', isChat: false });
        }
    };
    /** Uses the settings of its file, in the place of the ones that the player had for it */
    store.cardImport = (key, value, name) => {
        const { overrides = {}, ...card } = data.cards[key] ?? {};
        const own = NOT_IN_CARD.map(path => path.split('.')).map(path => [path, settingGet(overrides, path)]).filter(([, setting]) => setting !== undefined);
        const next = own.reduce((result, [path, setting]) => withSetting(result, path, setting), store.cardSettingsRead(value));
        return commit({ data: { ...data, cards: { ...data.cards, [key]: { ...card, overrides: next } } } }, `Settings of the card ${name}`);
    };
    /** A copy of a card has its settings too */
    store.cardCopy = (from, to) => {
        const copyOf = (map) => has(map, from) ? { ...map, [to]: map[from] } : map;
        data = { ...data, cards: copyOf(data.cards) };
        marks = copyOf(marks);
        onChange(store, { type: 'mark', isChat: false });
    };
    return store;
}
