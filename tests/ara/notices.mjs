/** The notices of the RPG and their list: `node --test tests/ara/notices.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { eventTypes, eventsCreate, pageLoad, storageCreate } from './page.mjs';

const classesCreate = () => {
    const names = new Set();
    return { add: (...all) => all.forEach(name => names.add(name)), remove: (...all) => all.forEach(name => names.delete(name)), contains: (name) => names.has(name), toggle() { }, names };
};

/** The notices over the page, with a fake of toastr. `closed` has what the player saw */
async function noticesOpen() {
    const toasts = [];
    const seen = { added: [], closed: [], ran: [], chat_id: 'chat' };
    const make = (tag, { textContent = '', on } = {}, ...children) => ({ tag, on, text: textContent + children.filter(Boolean).map(child => child.text).join('') });
    const create = (type) => () => {
        const listeners = {};
        const toast = { type, isOpen: true, parts: [], listeners, classList: classesCreate(), addEventListener: (name, listener) => { listeners[name] = listener; }, replaceChildren: (...parts) => { toast.parts = parts; } };
        toasts.push(toast);
        return [toast];
    };
    globalThis.toastr = { ...Object.fromEntries(['info', 'success', 'warning', 'error'].map(type => [type, create(type)])), clear: ([toast]) => { toast.isOpen = false; } };
    const page = await pageLoad('notices.js', {
        'script.js': { getCurrentChatId: () => seen.chat_id },
        'ara/dom.js': { make, icon: () => ({ text: '' }), button: (_icon, text, _title, click) => ({ tag: 'button', text, on: { click } }) },
        'ara/notice-history.js': { historyAdd: (line) => seen.added.push(line), historySetSeen: (ids) => seen.closed.push(...ids) },
    });
    page.noticesInit({ login: { text: 'Log in', run: () => seen.ran.push('login') }, sheet: { text: 'Open the sheet', isOfChat: true, run: () => seen.ran.push('sheet') } });
    const open = () => toasts.filter(({ isOpen }) => isOpen);
    return { ...page, seen, toasts, open, texts: () => open().map(({ parts }) => parts.slice(2).map(({ text }) => text).join(' | ')) };
}

test('an error stays until it is closed, the others have their time', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { noticeShow, open, texts, toasts, seen } = await noticesOpen();
    noticeShow('error', 'Not sent');
    noticeShow('warning', 'Careful');
    noticeShow('success', 'Ready');
    t.mock.timers.tick(4000);
    assert.deepEqual(texts(), ['Not sent', 'Careful']);
    // The player is reading it
    toasts[1].listeners.mouseenter();
    t.mock.timers.tick(20000);
    assert.equal(open().length, 2);
    toasts[1].listeners.mouseleave();
    t.mock.timers.tick(10000);
    assert.deepEqual(texts(), ['Not sent']);
    // A click on an error can be to select its text
    toasts[0].listeners.click({ target: { closest: () => null } });
    assert.equal(open().length, 1);
    toasts[0].parts[0].on.click();
    assert.deepEqual([texts(), seen.closed], [[], [1]]);
});

test('the same one again is counted, and another with its key takes its place', async () => {
    const { noticeShow, noticeClose, texts } = await noticesOpen();
    noticeShow('error', 'No answer', { key: 'not sent' });
    noticeShow('error', 'No answer', { key: 'not sent' });
    noticeShow('error', 'No answer', { key: 'not sent' });
    assert.deepEqual(texts(), ['No answer ×3']);
    noticeShow('error', 'Expired', { key: 'not sent' });
    assert.deepEqual(texts(), ['Expired']);
    noticeClose('not sent');
    assert.deepEqual(texts(), []);
});

test('what is about one reply is in one notice, with the type of the worst', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { noticeShow, noticesReplyStart, texts, open } = await noticesOpen();
    noticeShow('info', 'Repaired', { slot: 'results', actions: ['sheet'] });
    noticeShow('warning', 'Unclear', { slot: 'unclear', actions: ['sheet'] });
    noticeShow('info', 'Writing', { slot: 'summary' });
    noticeShow('success', 'Ready', { slot: 'summary' });
    assert.deepEqual(texts(), ['RepairedUnclearReady | Open the sheet']);
    assert.deepEqual([...open()[0].classList.names], ['ara-notice', 'toast-warning']);
    noticesReplyStart();
    noticeShow('info', 'Of the next one', { slot: 'results' });
    assert.equal(open().length, 2);
    // What was closed doesn't come back with the next line
    t.mock.timers.tick(10000);
    noticeShow('success', 'Ready', { slot: 'summary' });
    assert.deepEqual(texts(), ['Ready']);
});

test('the buttons about a chat are only there while it is open, and using one closes the notice', async () => {
    const { noticeShow, noticeButtonsCreate, texts, open, seen } = await noticesOpen();
    noticeShow('error', 'Expired', { actions: ['login', 'sheet', undefined, 'unknown'], chat_id: 'other' });
    assert.deepEqual(texts(), ['Expired | Log in']);
    assert.deepEqual(noticeButtonsCreate([{ actions: ['login', 'sheet'], chat_id: 'chat' }]).map(({ text }) => text), ['Log in', 'Open the sheet']);
    noticeButtonsCreate([{ actions: ['sheet'], chat_id: 'chat' }])[0].on.click();
    assert.deepEqual([seen.ran, open().length], [['sheet'], 1]);
});

test('a hidden one is only in the list, and one that is not kept is only shown', async () => {
    const { noticeShow, texts, seen } = await noticesOpen();
    noticeShow('info', 'Writing', { isHidden: true });
    noticeShow('info', 'Copied!', { isKept: false });
    assert.deepEqual([texts(), seen.added.map(({ text }) => text)], [['Copied!'], ['Writing']]);
});

/** The list without its panel. `map` is what stays in the browser */
async function historyOpen(map) {
    const events = eventsCreate();
    globalThis.document = { querySelector: () => null };
    const page = await pageLoad('notice-history.js', {
        'lib.js': { localforage: { createInstance: () => storageCreate(map) } },
        'events.js': { eventSource: events, event_types: eventTypes },
    });
    return { ...page, add: (type, text, chat_id = 'chat') => page.historyAdd({ type, text, chat_id, actions: [], started: null }) };
}

test('the list has the newest first, also after the page is loaded again and with another tab', async () => {
    const map = new Map();
    const { add, historyGet, historySetSeen } = await historyOpen(map);
    add('info', 'Ready');
    add('error', 'No answer');
    const id = add('error', 'No answer');
    add('error', 'No answer', 'other chat');
    const texts = (list) => list.map(({ text, count, isSeen }) => [text, count, isSeen]);
    assert.deepEqual(texts(await historyGet()), [['No answer', 1, false], ['No answer', 2, false], ['Ready', 1, true]]);
    historySetSeen([id]);
    assert.deepEqual(texts(await historyGet())[1], ['No answer', 2, true]);

    const other = await historyOpen(map);
    other.add('info', 'Of the other tab');
    await other.historyGet();
    add('info', 'Of this one');
    assert.deepEqual((await historyGet()).slice(0, 3).map(({ text }) => text), ['Of this one', 'Of the other tab', 'No answer']);
});

test('only the last 100 stay', async () => {
    const { add, historyGet } = await historyOpen(new Map());
    for (let i = 0; i < 105; i++) {
        add('info', `${i}`);
    }
    const list = await historyGet();
    assert.deepEqual([list.length, list[0].text, list.at(-1).text], [100, '104', '5']);
});
