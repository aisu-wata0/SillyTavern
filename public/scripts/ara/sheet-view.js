/** The sheet tab: the last sheet of each chat, and what the last reply changed. `sheet-data.js` reads the sheet */
import { localforage } from '../../lib.js';
import { getCurrentChatId } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { make } from './dom.js';
import { ARA_showHasSheet } from './panel.js';
import { getChanges, getNumbers, toSavedSheet } from './sheet-data.js';

const SHEETS_MAX = 100;
const savedSheets = localforage.createInstance({ name: 'SillyTavern_ARA_sheets' });
const find = (selector) => document.querySelector(selector);

/** `{ chat_id, sheet, context, unclear, date }` of the open chat, or null */
let current = null;
/** Draws the text of a sheet, in `openai.js` */
let render = () => { };
/** `ui` of the settings */
let getSettings = () => ({});
const listeners = [];

export const getShownGame = () => current;
/** `listener` gets what `getShownGame` returns, each time that it changes */
export const onGameShown = (listener) => listeners.push(listener);

export function createChangesList(sheet) {
    const changes = getChanges(sheet);
    return changes.length === 0 ? null : make('ul', { className: 'ara-changes', attributes: { 'aria-label': 'Changes of the last reply' } },
        ...changes.map(({ label, text, tone }) => make('li', { className: `ara-${tone}` }, make('span', { textContent: label }), ' ', make('b', { textContent: text }))));
}

const hasContent = (sheet) => Boolean(sheet?.render?.text || getNumbers(sheet).length);

/** For the cards that don't say how their sheet looks */
const createNumbersList = (sheet) => make('dl', { className: 'ara-numbers' },
    ...getNumbers(sheet).flatMap(({ label, value, max }) => [make('dt', { textContent: label }), make('dd', { textContent: max === undefined ? value : `${value}/${max}` })]));

/** Shows a sheet, also one that isn't the current one */
export function drawSheet(sheet) {
    const text = sheet?.render?.text;
    const element = find('#ARA-sheet');
    if (text) {
        render(element, text);
    } else {
        element.replaceChildren(...(hasContent(sheet) ? [createNumbersList(sheet)] : []));
    }
    find('#ARA-sheet-changes').replaceChildren(...[sheet && getSettings().lastChanges && createChangesList(sheet)].filter(Boolean));
}

function show() {
    drawSheet(current?.sheet);
    ARA_showHasSheet(hasContent(current?.sheet));
    listeners.forEach(listener => listener(current));
}

/** The settings changed, and they say what is shown */
export const updateSettings = show;

/** The oldest ones are deleted, a chat gets its sheet again with its next message */
async function save(game) {
    try {
        await savedSheets.setItem(game.chat_id, game);
        const keys = await savedSheets.keys();
        if (keys.length > SHEETS_MAX) {
            const all = await Promise.all(keys.map(async key => ({ key, date: (await savedSheets.getItem(key))?.date ?? 0 })));
            await Promise.all(all.sort((a, b) => b.date - a.date).slice(SHEETS_MAX).map(({ key }) => savedSheets.removeItem(key)));
        }
    } catch (error) {
        console.error('Absolute RPG: The sheet can\'t be kept in the browser', error);
    }
}

/** A sheet that the server sent. It's only shown if its chat is still the open one */
export function updateSheet(game) {
    if (!game?.chat_id || !hasContent(game.sheet)) {
        return;
    }
    const shown = {
        chat_id: game.chat_id,
        sheet: toSavedSheet(game.sheet),
        context: game.context ?? (current?.chat_id === game.chat_id ? current.context : undefined),
        unclear: game.debugInfo?.unclear ?? [],
        date: Date.now(),
    };
    save(shown);
    if (game.chat_id === getCurrentChatId()) {
        current = shown;
        show();
    }
}

async function onChatChanged() {
    const chat_id = getCurrentChatId();
    current = null;
    show();
    const saved = chat_id ? await savedSheets.getItem(chat_id) : null;
    // Another chat can be open now, or the server already sent a new one
    if (saved && chat_id === getCurrentChatId() && !current) {
        current = saved;
        show();
    }
}

const removeExtension = (name) => String(name).replace(/\.jsonl$/, '');

export function initSheetView(options) {
    ({ render, getSettings } = options);
    find('#ARA-sheet-top').append(make('div', { id: 'ARA-sheet-changes' }));
    eventSource.on(event_types.CHAT_CHANGED, onChatChanged);
    for (const event of [event_types.CHAT_DELETED, event_types.GROUP_CHAT_DELETED]) {
        eventSource.on(event, (chat_id) => savedSheets.removeItem(removeExtension(chat_id)));
    }
    eventSource.on(event_types.CHAT_RENAMED, async ({ oldFileName, newFileName }) => {
        const saved = await savedSheets.getItem(removeExtension(oldFileName));
        if (saved) {
            await savedSheets.setItem(removeExtension(newFileName), { ...saved, chat_id: removeExtension(newFileName) });
            await savedSheets.removeItem(removeExtension(oldFileName));
            await onChatChanged();
        }
    });
    show();
}
