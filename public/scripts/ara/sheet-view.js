/** The sheet tab: the last sheet of each chat, and what the last reply changed. `sheet-data.js` reads the sheet */
import { localforage } from '../../lib.js';
import { getCurrentChatId } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { contextMeterCreate } from './context-meter.js';
import { button, icon, make, pressedSet } from './dom.js';
import { miniSheetCreate } from './mini-sheet.js';
import { noticeShow } from './notices.js';
import { panelOpenTab, panelShowHasSheet } from './panel.js';
import { questLogCreate } from './quest-log.js';
import { changesGet, numbersGet, toSavedSheet } from './sheet-data.js';
import { statEditorCreate } from './stat-editor.js';
import { timeMachineCreate } from './time-machine.js';

const SHEETS_MAX = 100;
const savedSheets = localforage.createInstance({ name: 'SillyTavern_ARA_sheets' });
const find = (selector) => document.querySelector(selector);

/** `{ chat_id, sheet, context, unclear, date }` of the open chat, or null */
let current = null;
/** Draws the text of a sheet, see `sheet-html.js` */
let render = () => { };
/** `ui` of the settings */
let getSettings = () => ({});
/** The design of the results can be another one */
let onDesign = () => { };
let miniSheet = null;
/** Over the sheet, only one is open at a time: `{ name, element, button, open, close }` */
let tools = [];
let openTool = null;

export const gameGetShown = () => current;

export function changesListCreate(sheet) {
    const changes = changesGet(sheet);
    return changes.length === 0 ? null : make('ul', { className: 'ara-changes', attributes: { 'aria-label': 'Changes of the last reply' } },
        ...changes.map(({ label, text, tone }) => make('li', { className: `ara-${tone}` }, make('span', { textContent: label }), ' ', make('b', { textContent: text }))));
}

const hasContent = (sheet) => Boolean(sheet?.render?.text || numbersGet(sheet).length);

/** For the cards that don't say how their sheet looks */
const numbersListCreate = (sheet) => make('dl', { className: 'ara-numbers' },
    ...numbersGet(sheet).flatMap(({ label, value, max }) => [make('dt', { textContent: label }), make('dd', { textContent: max === undefined ? value : `${value}/${max}` })]));

/** Shows a sheet, also one that isn't the current one */
export function sheetShow(sheet) {
    const text = sheet?.render?.text;
    const element = find('#ARA-sheet');
    if (text) {
        render(element, text);
    } else {
        element.replaceChildren(...(hasContent(sheet) ? [numbersListCreate(sheet)] : []));
    }
    find('#ARA-sheet-changes').replaceChildren(...[sheet && getSettings().changesLast && changesListCreate(sheet)].filter(Boolean));
}

function toolSet(tool) {
    openTool?.close();
    openTool = tool;
    for (const { element, button: toggle } of tools) {
        element.hidden = element !== tool?.element;
        pressedSet(toggle, element === tool?.element);
    }
    tool?.open();
}

/** The lines that the game wasn't sure about, if the player wants to know */
function unclearListCreate() {
    const unclear = getSettings().warningUnclear ? current?.unclear ?? [] : [];
    return unclear.length === 0 ? null : make('div', { className: 'ara-warning ara-unclear' }, icon('fa-circle-question'),
        make('div', {}, make('b', { textContent: 'Lines of the last reply that might be wrong' }), make('ul', {}, ...unclear.map(({ line, reason }) => make('li', {}, make('code', { textContent: line }), `: ${reason}`)))));
}

function show() {
    sheetShow(current?.sheet);
    find('#ARA-sheet-unclear').replaceChildren(...[unclearListCreate()].filter(Boolean));
    find('#ARA-context').replaceChildren(...[getSettings().contextMeter && contextMeterCreate(current?.context)].filter(Boolean));
    find('#ARA-sheet-tools').hidden = !current;
    miniSheet.update(getSettings().isOn ? current : null, getSettings());
    panelShowHasSheet(hasContent(current?.sheet));
}

/** Another sheet: the quests are read again, and the others closed, what they show is old */
function showNew() {
    show();
    if (openTool?.name === 'quests' && current) {
        openTool.open();
    } else if (openTool && !openTool.isSaving) {
        toolSet(null);
    }
}

/** The settings changed, and they say what is shown */
export function sheetSettingsUpdate() {
    show();
    if (openTool?.name === 'history') {
        openTool.open();
    }
}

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
export function sheetUpdate(game) {
    if (!game?.chat_id || !hasContent(game.sheet)) {
        return;
    }
    const shown = {
        chat_id: game.chat_id,
        sheet: toSavedSheet(game.sheet),
        context: game.context ?? (current?.chat_id === game.chat_id ? current.context : undefined),
        unclear: game.debugInfo?.unclear ?? [],
        /** Of the code of the card, older servers don't send it */
        resultsDesign: game.resultsJson ? game.resultsJson.design : current?.chat_id === game.chat_id ? current.resultsDesign : undefined,
        date: Date.now(),
    };
    save(shown);
    if (game.chat_id === getCurrentChatId()) {
        current = shown;
        onDesign();
        showNew();
        if (getSettings().warningUnclear && shown.unclear.length > 0) {
            noticeShow('warning', ['These lines might be wrong:', ...shown.unclear.map(({ line }) => line)].join('\n'), { slot: 'unclear', actions: ['sheet'] });
        }
    }
}

async function onChatChanged() {
    const chat_id = getCurrentChatId();
    current = null;
    toolSet(null);
    show();
    const saved = chat_id ? await savedSheets.getItem(chat_id) : null;
    // Another chat can be open now, or the server already sent a new one
    if (saved && chat_id === getCurrentChatId() && !current) {
        current = saved;
        onDesign();
        show();
    }
}

const extensionRemove = (name) => String(name).replace(/\.jsonl$/, '');

export function sheetViewInit(options) {
    ({ render, getSettings, onDesign } = options);
    const toolDefinitions = [
        { name: 'history', iconName: 'fa-clock-rotate-left', text: 'Past', title: 'The sheet after any reply, and a graph of a stat', ...timeMachineCreate({ getGame: gameGetShown, request: options.requestHistory, onShow: (sheet) => sheetShow(sheet ?? current?.sheet) }) },
        { name: 'quests', iconName: 'fa-scroll', text: 'Quests', title: 'The open and complete quests', ...questLogCreate({ getGame: gameGetShown }) },
        {
            name: 'edit', iconName: 'fa-pen-to-square', text: 'Correct', title: 'Correct a stat that the AI got wrong', ...statEditorCreate({
                getGame: gameGetShown, getReply: options.getReply, request: options.requestEdit,
                saveReply: async (reply, text, game) => {
                    // Another tool or another chat can be opened until it's saved
                    const tool = openTool;
                    tool.isSaving = true;
                    try {
                        await options.saveReply(reply, text);
                        sheetUpdate({ ...game, chat_id: reply.chat_id, debugInfo: { unclear: [] } });
                    } finally {
                        tool.isSaving = false;
                    }
                },
            }),
        },
    ];
    tools = toolDefinitions.map(({ iconName, text, title, ...tool }) => {
        const entry = { ...tool, button: button(iconName, text, title, () => toolSet(openTool === entry ? null : entry)) };
        entry.element.hidden = true;
        pressedSet(entry.button, false);
        return entry;
    });
    find('#ARA-sheet-top').append(
        make('div', { id: 'ARA-sheet-tools', className: 'ara-toolbar' }, ...tools.map(({ button: toggle }) => toggle)),
        ...tools.map(({ element }) => element),
        make('div', { id: 'ARA-sheet-unclear' }),
        make('div', { id: 'ARA-sheet-changes' }));
    find('#ARA-tab-summary').prepend(make('div', { id: 'ARA-context' }));
    miniSheet = miniSheetCreate({ onClick: () => panelOpenTab('sheet') });
    eventSource.on(event_types.CHAT_CHANGED, onChatChanged);
    for (const event of [event_types.CHAT_DELETED, event_types.GROUP_CHAT_DELETED]) {
        eventSource.on(event, (chat_id) => savedSheets.removeItem(extensionRemove(chat_id)));
    }
    eventSource.on(event_types.CHAT_RENAMED, async ({ oldFileName, newFileName }) => {
        const saved = await savedSheets.getItem(extensionRemove(oldFileName));
        if (saved) {
            await savedSheets.setItem(extensionRemove(newFileName), { ...saved, chat_id: extensionRemove(newFileName) });
            await savedSheets.removeItem(extensionRemove(oldFileName));
            await onChatChanged();
        }
    });
    // The settings aren't loaded yet. The first chat that opens shows the rest
    panelShowHasSheet(false);
    find('#ARA-sheet-tools').hidden = true;
}
