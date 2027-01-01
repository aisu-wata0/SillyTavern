/**
 * A random text that goes to Discord with each login, and comes back with it. Without it, a link could log the player in as someone else,
 * because anyone can write a login in an address. It's kept in the browser, for when Discord returns in another tab.
 */
const KEY = 'ARA_local.loginState';

const stateCreate = () => [...crypto.getRandomValues(new Uint8Array(16))].map(byte => byte.toString(16).padStart(2, '0')).join('');

/** The one to send. It's the same until a login uses it */
export function loginStateGet() {
    let state = localStorage.getItem(KEY);
    if (!state) {
        state = stateCreate();
        localStorage.setItem(KEY, state);
    }
    return state;
}

/** If what came back is an answer to a login of this browser. It can only be used once */
export function loginStateUse(state) {
    const isMine = Boolean(state) && state === localStorage.getItem(KEY);
    if (isMine) {
        localStorage.removeItem(KEY);
    }
    return isMine;
}
