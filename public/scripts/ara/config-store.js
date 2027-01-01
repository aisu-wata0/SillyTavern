/**
 * The settings of Absolute RPG Adventure: what the player changed (`overrides`), and the defaults for everything else.
 * Nothing here uses the page, so `tests/ara/config.mjs` can test it.
 */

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
export function mergeConfig(overrides, defaults) {
    const config = copy(defaults);
    for (const [key, value] of Object.entries(overrides ?? {})) {
        if (value === null || value === undefined || (has(defaults, key) && !isSameKind(value, defaults[key]))) {
            continue;
        }
        config[key] = isMap(value) && has(defaults, key) ? mergeConfig(value, defaults[key]) : copy(value);
    }
    return config;
}

/** Only what is different from the defaults */
export function getOverrides(config, defaults) {
    const overrides = {};
    for (const [key, value] of Object.entries(config ?? {})) {
        if (value === null || value === undefined) {
            continue;
        }
        if (!has(defaults, key)) {
            overrides[key] = copy(value);
        } else if (isMap(value) && isMap(defaults[key])) {
            const inside = getOverrides(value, defaults[key]);
            if (Object.keys(inside).length) {
                overrides[key] = inside;
            }
        } else if (isSameKind(value, defaults[key]) && !isSame(value, defaults[key])) {
            overrides[key] = copy(value);
        }
    }
    return overrides;
}

/** What can't be used in a config that someone wrote, as texts. A switch can also be a number, like in older versions */
export function findProblems(config, defaults, path = []) {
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
        return kind === 'object' ? findProblems(value, fallback, [...path, key]) : [];
    });
}

/** Each setting as `[path, value]`, where the path is a list of names. An object without anything inside counts as one */
export function listSettings(config, path = []) {
    return Object.entries(config).flatMap(([key, value]) => isMap(value) && Object.keys(value).length
        ? listSettings(value, [...path, key])
        : [[[...path, key], value]]);
}

export function getSetting(config, path) {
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

const ESCAPES = { n: '\n', r: '\r', t: '\t', b: '\b', f: '\f', v: '\v', 0: '\0' };

/**
 * Reads JSON, and also what the config always allowed: comments, names without quotes, other quotes and commas at the end.
 * It never runs the text as code, because it can come from someone else.
 */
export function parseConfigText(text) {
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
    return config;
}

/** Short text that identifies a value, for the list of old defaults. The old editor changed some spaces by itself, so they don't count */
export function hashSetting(value) {
    const text = JSON.stringify(value, (_key, inside) => typeof inside === 'string' ? inside.replace(/\s+/g, ' ').trim() : inside);
    let hash = 5381;
    for (const char of text) {
        hash = (Math.imul(hash, 33) ^ char.codePointAt(0)) >>> 0;
    }
    return hash.toString(36);
}

/** Without the values that are a default, or were one in an older version. They were saved with the whole config, the player didn't choose them */
export function withoutOldDefaults(overrides, defaults, oldDefaults) {
    return listSettings(overrides)
        .filter(([path, value]) => {
            const fallback = getSetting(defaults, path);
            const hashes = [...(oldDefaults[path.join('.')] ?? []), ...(fallback === undefined ? [] : [hashSetting(fallback)])];
            return hashes.includes(hashSetting(value));
        })
        .reduce((result, [path]) => withSetting(result, path, undefined), overrides);
}

export const isSavedAsOverrides = (text) => text.startsWith(OVERRIDES_MARK);

/** To save it. Older versions of this program can read it too, so it's in one line */
export const toSavedText = (overrides) => `${OVERRIDES_MARK} ${JSON.stringify(overrides)}`;

/**
 * Keeps the overrides, with undo and redo.
 * @param {object} options
 * @param {object} options.defaults
 * @param {(store: object, change: object?) => void} options.onChange Called after each change, to save and show it
 */
export function createConfigStore({ defaults, onChange = () => { } }) {
    let past = [];
    let future = [];
    const store = {
        defaults,
        overrides: {},
        config: copy(defaults),
        get undoLabel() { return past.at(-1)?.label; },
        get redoLabel() { return future.at(-1)?.label; },
    };
    const apply = (overrides, change) => {
        store.overrides = overrides;
        store.config = mergeConfig(overrides, defaults);
        onChange(store, change);
    };

    /** Settings that were loaded, there's nothing to undo before them */
    store.load = (overrides) => {
        past = [];
        future = [];
        apply(getOverrides(overrides, defaults), null);
    };
    /** Replaces all the overrides. `path` is the setting that changed, if it was only one. Returns false if it was already like that */
    store.replace = (overrides, label, path = null) => {
        const after = getOverrides(overrides, defaults);
        if (isSame(after, store.overrides)) {
            return false;
        }
        past = [...past, { label, path, before: store.overrides, after }].slice(-HISTORY_MAX);
        future = [];
        apply(after, { type: 'change', label, path });
        return true;
    };
    store.set = (path, value, label) => store.replace(withSetting(store.overrides, path, value), label, path);
    store.reset = (path, label) => store.set(path, undefined, label);
    store.undo = () => {
        const change = past.at(-1);
        if (!change) {
            return false;
        }
        past = past.slice(0, -1);
        future = [...future, change];
        apply(change.before, { type: 'undo', label: change.label, path: change.path });
        return true;
    };
    store.redo = () => {
        const change = future.at(-1);
        if (!change) {
            return false;
        }
        future = future.slice(0, -1);
        past = [...past, change];
        apply(change.after, { type: 'redo', label: change.label, path: change.path });
        return true;
    };
    store.isOverridden = (path) => getSetting(store.overrides, path) !== undefined;
    /** Paths of what is different between the current settings and `overrides` */
    store.compare = (overrides) => {
        const now = new Map(listSettings(store.overrides).map(([path, value]) => [JSON.stringify(path), value]));
        const next = new Map(listSettings(getOverrides(overrides, defaults)).map(([path, value]) => [JSON.stringify(path), value]));
        return [...new Set([...now.keys(), ...next.keys()])]
            .filter(key => !now.has(key) || !next.has(key) || !isSame(now.get(key), next.get(key)))
            .map(key => JSON.parse(key));
    };
    return store;
}
