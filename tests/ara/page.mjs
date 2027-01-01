/**
 * Runs the real files of `public/scripts/ara` in Node, with a fake SillyTavern around them. Each page is new: nothing of another one stays.
 *
 *     const page = await pageLoad('turn.js', { 'script.js': { chat: [] }, 'ara/log.js': { toastShow() {} } });
 *
 * What the files import from SillyTavern comes from the fakes. A file of `ara` is real, if it has no fake here.
 */
import { register } from 'node:module';

register(new URL('./page-hooks.mjs', import.meta.url));

/** The fakes of each page, the modules of `page-hooks.mjs` read them */
globalThis.__araPages = new Map();

/**
 * @param {string} file Of `public/scripts/ara`
 * @param {Record<string, object>} fakes By path in `public`, without "scripts/", as 'events.js' or 'ara/login.js'
 * @returns {Promise<object>} What the file exports
 */
export async function pageLoad(file, fakes = {}) {
    const id = String(globalThis.__araPages.size + 1);
    globalThis.__araPages.set(id, fakes);
    return await import(`../../public/scripts/ara/${file}?page=${id}&fakes=${encodeURIComponent(Object.keys(fakes).filter(name => name.startsWith('ara/')).join())}`);
}

/** As the ones of SillyTavern */
export function eventsCreate() {
    const listeners = new Map();
    return {
        on: (name, listener) => listeners.set(name, [...listeners.get(name) ?? [], listener]),
        removeListener: (name, listener) => listeners.set(name, (listeners.get(name) ?? []).filter(other => other !== listener)),
        emit: async (name, ...args) => {
            for (const listener of listeners.get(name) ?? []) {
                await listener(...args);
            }
        },
    };
}

/** The names of the events are only used to tell them apart */
export const eventTypes = new Proxy({}, { get: (_target, name) => name });

/** As localforage, `map` is what stays when the page is loaded again */
export const storageCreate = (map = new Map()) => ({
    setItem: async (key, value) => map.set(key, value),
    getItem: async (key) => map.get(key) ?? null,
    removeItem: async (key) => map.delete(key),
    keys: async () => [...map.keys()],
});

/** As localStorage */
export const localStorageCreate = (values = {}) => ({
    values,
    getItem: (key) => values[key] ?? null,
    setItem: (key, value) => { values[key] = String(value); },
    removeItem: (key) => { delete values[key]; },
});
