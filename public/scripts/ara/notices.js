/**
 * What the RPG tells the player while playing. Each notice is shown for a while over the page, and stays in the list of `notice-history.js`.
 * - Errors stay until they're closed, so nobody misses that a message wasn't sent.
 * - The ones about the same reply are lines of one notice, see `slot`.
 * - One that comes again only adds to its count.
 * Everything is shown as text, because it can come from the game server or a card.
 */
import { getCurrentChatId } from '../../script.js';
import { button, icon, make } from './dom.js';
import { historyAdd, historySetSeen } from './notice-history.js';

const TITLE = 'Absolute RPG';
/** From the least to the most important. An error has no time, it stays */
const TYPES = ['success', 'info', 'warning', 'error'];
const TIMES_MS = { success: 4000, info: 4000, warning: 10000, error: Infinity };

/** What the player can do about a notice, by name: `{ text, iconName, isOfChat, run }`. See `noticesInit` */
let actions = {};
/** The ones over the page, by key: `{ $toast, lines, timer }`. `lines` is a Map of `{ id, type, text, count, actions, timeOut, chat_id, started }` by slot */
const shown = new Map();
/** See `noticesInit` */
let lineOnAdd = () => { };
/** Changes with each message of the player, the notices of an older reply aren't mixed with the new ones */
let reply = 0;

/** The buttons of some notices, each only once. The ones about a chat can only be used while it's open */
export function noticeButtonsCreate(notices, onClick = () => { }) {
    const found = new Map(notices.flatMap(notice => notice.actions
        .filter(name => actions[name] && (!actions[name].isOfChat || notice.chat_id === getCurrentChatId()))
        .map(name => [name, notice])));
    return [...found].map(([name, notice]) => button(actions[name].iconName, actions[name].text, '', () => {
        onClick();
        actions[name].run(notice);
    }));
}

function close(key) {
    const notice = shown.get(key);
    if (notice) {
        shown.delete(key);
        clearTimeout(notice.timer);
        toastr.clear(notice.$toast, { force: true });
    }
}

/** The player saw it, so it isn't counted in the bell */
function closeByPlayer(key) {
    historySetSeen([...shown.get(key)?.lines.values() ?? []].map(({ id }) => id));
    close(key);
}

function timerStart(key) {
    const notice = shown.get(key);
    if (notice) {
        clearTimeout(notice.timer);
        const time = Math.max(...[...notice.lines.values()].map(({ type, timeOut }) => timeOut ?? TIMES_MS[type]));
        notice.timer = Number.isFinite(time) ? setTimeout(() => close(key), time) : null;
    }
}

function toastCreate(key, type) {
    // The time, the content and the click are of this file: the ones of toastr can't change later
    const $toast = toastr[type](' ', '', { timeOut: 0, extendedTimeOut: 0, tapToDismiss: false, closeButton: false, escapeHtml: true });
    const element = $toast?.[0];
    element?.addEventListener('mouseenter', () => clearTimeout(shown.get(key)?.timer));
    element?.addEventListener('mouseleave', () => timerStart(key));
    element?.addEventListener('click', ({ target }) => {
        // An error can be selected and copied. It has a button to close it
        if (!target.closest('button') && !element.classList.contains('toast-error')) {
            closeByPlayer(key);
        }
    });
    return $toast;
}

function draw(key) {
    const { $toast, lines } = shown.get(key);
    const element = $toast?.[0];
    if (!element) {
        return;
    }
    const all = [...lines.values()];
    const type = TYPES[Math.max(...all.map(line => TYPES.indexOf(line.type)))];
    element.classList.remove(...TYPES.map(name => `toast-${name}`));
    element.classList.add('ara-notice', `toast-${type}`);
    const closeButton = make('button', { type: 'button', className: 'ara-notice-close', title: 'Close', attributes: { 'aria-label': 'Close' }, on: { click: () => closeByPlayer(key) } }, icon('fa-xmark'));
    const buttons = noticeButtonsCreate(all, () => closeByPlayer(key));
    element.replaceChildren(...[
        closeButton,
        make('div', { className: 'toast-title', textContent: TITLE }),
        make('div', { className: 'toast-message' }, ...all.map(({ text, count }) => make('p', { textContent: text }, count > 1 ? make('b', { textContent: ` ×${count}` }) : null))),
        buttons.length > 0 && make('div', { className: 'ara-notice-actions' }, ...buttons),
    ].filter(Boolean));
}

/**
 * Tells something to the player.
 * @param {'info'|'success'|'warning'|'error'} type
 * @param {string} text
 * @param {object} [options]
 * @param {string} [options.slot] It's about the reply that is being made, and replaces the other one of the same slot, as "ready" after "writing"
 * @param {string} [options.key] Without a slot: the one that it replaces, and the name for `noticeClose`. Without it, only the same text is the same notice
 * @param {string[]} [options.actions] Buttons, see `noticesInit`
 * @param {string?} [options.chat_id] The open one if it isn't said
 * @param {string} [options.started] Start of the reply that it's about, for the bug button
 * @param {number} [options.timeOut] In ms
 * @param {boolean} [options.isHidden] Only in the list
 * @param {boolean} [options.isKept] With false it isn't in the list
 */
export function noticeShow(type, text, { slot, key = `${type} ${text}`, actions: names = [], chat_id = getCurrentChatId() ?? null, started = null, timeOut, isHidden = false, isKept = true } = {}) {
    const line = { type, text: String(text), actions: names.filter(Boolean), chat_id, started };
    const id = isKept ? historyAdd(line) : null;
    if (isHidden) {
        return;
    }
    const toastKey = slot ? `reply ${reply}` : key;
    if (shown.has(toastKey)) {
        lineOnAdd(type);
    }
    const notice = shown.get(toastKey) ?? { $toast: toastCreate(toastKey, type), lines: new Map(), timer: null };
    shown.set(toastKey, notice);
    const before = notice.lines.get(slot);
    const count = before?.type === type && before.text === line.text ? before.count + 1 : 1;
    notice.lines.set(slot, { ...line, id, timeOut, count });
    draw(toastKey);
    timerStart(toastKey);
}

/** What it said isn't true anymore */
export const noticeClose = (key) => close(key);

/** The player sent a message: what comes now is about another reply */
export const noticesReplyStart = () => { reply += 1; };

/** `onAdd` is called with the type of what is added to a notice that is already shown. SillyTavern tells about the new ones */
export function noticesInit(ofPlayer, { onAdd = () => { } } = {}) {
    actions = ofPlayer;
    lineOnAdd = onAdd;
}
