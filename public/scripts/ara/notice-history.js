/** The bell of the panel: the last notices of the RPG, kept in this browser. They're shown over the page by `notices.js` */
import { localforage } from '../../lib.js';
import { getCurrentChatId } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { Popup } from '../popup.js';
import { copyText } from '../utils.js';
import { button, icon, make, pressedSet } from './dom.js';
import { logError } from './log.js';

const NOTICES_MAX = 100;
const TEXT_MAX = 2000;
const KEY = 'list';
const ICONS = { success: 'fa-circle-check', info: 'fa-circle-info', warning: 'fa-triangle-exclamation', error: 'fa-circle-exclamation' };

const storage = localforage.createInstance({ name: 'SillyTavern_ARA_notices' });
/** The newest first: `{ id, date, type, text, count, actions, chat_id, started, isSeen }` */
let list = [];
/** Changes are made one after the other */
let saving = Promise.resolve();
let idLast = 0;

const find = (selector) => document.querySelector(selector);
const isProblem = ({ type }) => type === 'warning' || type === 'error';

/** Makes the buttons of a notice, see `noticeButtonsCreate` */
let buttonsCreate = () => [];
let isOnlyProblems = false;

const isShown = () => Boolean(find('#ara-panel')?.classList.contains('openDrawer') && !find('#ARA-notices').hidden);

/** `change` gets the saved list, because another tab can have added to it. Problems here never stop the game */
function listChange(change) {
    saving = saving.then(async () => {
        try {
            list = await storage.getItem(KEY) ?? list;
        } catch (error) {
            logError('The notices of before can\'t be read', error);
        }
        list = change(list).slice(0, NOTICES_MAX);
        show();
        await storage.setItem(KEY, list);
    }).catch((error) => logError('The notices can\'t be kept in the browser', error));
    return saving;
}

/** Adds a notice, and returns its id. If the last one is the same, it's counted again and has this id from now on */
export function historyAdd({ type, text, actions, chat_id, started }) {
    idLast += 1;
    const id = `${Date.now()} ${idLast} ${Math.random()}`;
    const notice = { id, date: Date.now(), type, text: text.slice(0, TEXT_MAX), count: 1, actions, chat_id, started, isSeen: !isProblem({ type }) };
    listChange(([last, ...others]) => {
        notice.isSeen ||= isShown();
        if (!last) {
            return [notice];
        }
        const isSame = ['type', 'text', 'chat_id'].every(name => last[name] === notice[name]);
        return isSame ? [{ ...notice, count: last.count + 1 }, ...others] : [notice, last, ...others];
    });
    return id;
}

const seenSet = (canSet) => listChange(all => all.map(notice => canSet(notice) ? { ...notice, isSeen: true } : notice));

/** The player closed these, or used one of their buttons */
export const historySetSeen = (ids) => seenSet(({ id }) => ids.includes(id));

/** What is kept, after the changes that are being saved */
export async function historyGet() {
    await saving;
    return list;
}

// # The bell and its list

function dateGetText(date) {
    const isToday = new Date(date).toDateString() === new Date().toDateString();
    return new Date(date).toLocaleString([], { ...(isToday ? {} : { dateStyle: 'short' }), timeStyle: 'short' });
}

function copyButtonCreate(notice) {
    const copy = button('fa-copy', '', 'Copy', async () => {
        await copyText([dateGetText(notice.date), notice.chat_id, notice.text].filter(Boolean).join('\n'));
        copy.replaceChildren(icon('fa-check'));
        setTimeout(() => copy.replaceChildren(icon('fa-copy')), 1500);
    });
    return copy;
}

const itemCreate = (notice) => make('li', { className: `ara-notice-item ara-notice-${notice.type}` },
    icon(ICONS[notice.type]),
    make('div', {},
        make('small', {}, make('span', { className: 'ara-hidden-text', textContent: `${notice.type}, ` }), [dateGetText(notice.date), notice.chat_id === getCurrentChatId() ? 'This chat' : notice.chat_id].filter(Boolean).join(' · ')),
        make('p', { textContent: notice.text }, notice.count > 1 ? make('b', { textContent: ` ×${notice.count}` }) : null),
        make('div', { className: 'ara-toolbar' }, ...buttonsCreate([notice]))),
    copyButtonCreate(notice));

function show() {
    const bell = find('#ARA_button_notices');
    if (!bell) {
        return;
    }
    const unseen = list.filter(notice => isProblem(notice) && !notice.isSeen).length;
    const title = `Notices of the RPG${unseen ? `. ${unseen} ${unseen === 1 ? 'problem' : 'problems'} that you haven't seen` : ''}`;
    bell.title = title;
    bell.setAttribute('aria-label', title);
    bell.querySelector('span').textContent = unseen || '';
    bell.classList.toggle('ara-has-problems', unseen > 0);
    if (!isShown()) {
        return;
    }
    const notices = list.filter(notice => !isOnlyProblems || isProblem(notice));
    find('#ARA-notices-list').replaceChildren(...notices.length > 0 ? notices.map(itemCreate)
        : [make('li', { className: 'ara-help', textContent: isOnlyProblems ? 'There are no problems.' : 'There is nothing yet. What the RPG tells you stays here.' })]);
}

/** Shows the list, and now its problems are seen */
function open() {
    show();
    if (list.some(({ isSeen }) => !isSeen)) {
        seenSet(() => true);
    }
}

const fileGetChat = (fileName) => String(fileName).replace(/\.jsonl$/, '');

export function historyInit(options) {
    ({ buttonsCreate } = options);
    const problems = button('fa-triangle-exclamation', 'Only problems', 'Hide the notices that aren\'t a problem', () => {
        isOnlyProblems = !isOnlyProblems;
        pressedSet(problems, isOnlyProblems);
        show();
    });
    pressedSet(problems, false);
    const clear = button('fa-trash-can', 'Clear', 'Delete all of the notices', async () => {
        if (list.length > 0 && await Popup.show.confirm('Delete all of the notices?', 'Only this list is deleted, nothing of your chats.')) {
            listChange(() => []);
        }
    });
    find('#ARA-notices').replaceChildren(
        make('div', { className: 'ara-toolbar' }, make('h4', { textContent: 'Notices' }), problems, clear),
        make('ul', { id: 'ARA-notices-list' }));
    find('#ARA_button_notices').addEventListener('click', ({ currentTarget }) => {
        const element = find('#ARA-notices');
        element.hidden = !element.hidden;
        currentTarget.setAttribute('aria-expanded', String(!element.hidden));
        open();
    });
    // The panel can be opened with the list in it
    new MutationObserver(() => isShown() && open()).observe(find('#ara-panel'), { attributeFilter: ['class'] });
    eventSource.on(event_types.CHAT_CHANGED, show);
    for (const event of [event_types.CHAT_DELETED, event_types.GROUP_CHAT_DELETED]) {
        // They can have parts of the story
        eventSource.on(event, (chat_id) => listChange(all => all.filter(notice => notice.chat_id !== fileGetChat(chat_id))));
    }
    eventSource.on(event_types.CHAT_RENAMED, ({ oldFileName, newFileName }) => listChange(all => all.map(notice => notice.chat_id === fileGetChat(oldFileName) ? { ...notice, chat_id: fileGetChat(newFileName) } : notice)));
    // Reads the ones of before
    listChange(all => all);
}
