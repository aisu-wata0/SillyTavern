/** The sheet tab: the last sheet of each chat, and what the last reply changed. `sheet-data.js` reads the sheet */
import { localforage } from '../../lib.js';
import { getCurrentChatId } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { createContextMeter } from './context-meter.js';
import { button, icon, make, setPressed } from './dom.js';
import { createMiniSheet } from './mini-sheet.js';
import { ARA_openTab, ARA_showHasSheet } from './panel.js';
import { createQuestLog } from './quest-log.js';
import { getChanges, getNumbers, toSavedSheet } from './sheet-data.js';
import { createStatEditor } from './stat-editor.js';
import { createTimeMachine } from './time-machine.js';

const SHEETS_MAX = 100;
const savedSheets = localforage.createInstance({ name: 'SillyTavern_ARA_sheets' });
const find = (selector) => document.querySelector(selector);

/** `{ chat_id, sheet, context, unclear, date }` of the open chat, or null */
let current = null;
/** Draws the text of a sheet, see `sheet-html.js` */
let render = () => { };
/** `ui` of the settings */
let getSettings = () => ({});
let miniSheet = null;
/** Over the sheet, only one is open at a time: `{ name, element, button, open, close }` */
let tools = [];
let openTool = null;

export const getShownGame = () => current;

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
    find('#ARA-sheet-changes').replaceChildren(...[sheet && getSettings().changesLast && createChangesList(sheet)].filter(Boolean));
}

function setTool(tool) {
    openTool?.close();
    openTool = tool;
    for (const { element, button: toggle } of tools) {
        element.hidden = element !== tool?.element;
        setPressed(toggle, element === tool?.element);
    }
    tool?.open();
}

/** The lines that the game wasn't sure about, if the player wants to know */
function createUnclearList() {
    const unclear = getSettings().warningUnclear ? current?.unclear ?? [] : [];
    return unclear.length === 0 ? null : make('div', { className: 'ara-warning ara-unclear' }, icon('fa-circle-question'),
        make('div', {}, make('b', { textContent: 'Lines of the last reply that might be wrong' }), make('ul', {}, ...unclear.map(({ line, reason }) => make('li', {}, make('code', { textContent: line }), `: ${reason}`)))));
}

function show() {
    drawSheet(current?.sheet);
    find('#ARA-sheet-unclear').replaceChildren(...[createUnclearList()].filter(Boolean));
    find('#ARA-context').replaceChildren(...[getSettings().contextMeter && createContextMeter(current?.context)].filter(Boolean));
    find('#ARA-sheet-tools').hidden = !current;
    miniSheet.update(getSettings().isOn ? current : null, getSettings());
    ARA_showHasSheet(hasContent(current?.sheet));
}

/** Another sheet: the quests are read again, and the others closed, what they show is old */
function showNew() {
    show();
    if (openTool?.name === 'quests' && current) {
        openTool.open();
    } else if (openTool && !openTool.isSaving) {
        setTool(null);
    }
}

/** The settings changed, and they say what is shown */
export function updateSettings() {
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
        showNew();
        if (getSettings().warningUnclear && shown.unclear.length > 0) {
            toastr.warning(shown.unclear.map(({ line }) => line).join('\n'), 'Absolute RPG: These lines might be wrong, see the sheet', { escapeHtml: true, timeOut: 10000 });
        }
    }
}

async function onChatChanged() {
    const chat_id = getCurrentChatId();
    current = null;
    setTool(null);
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
    const toolDefinitions = [
        { name: 'history', iconName: 'fa-clock-rotate-left', text: 'Past', title: 'The sheet after any reply, and a graph of a stat', ...createTimeMachine({ getGame: getShownGame, request: options.requestHistory, onShow: (sheet) => drawSheet(sheet ?? current?.sheet) }) },
        { name: 'quests', iconName: 'fa-scroll', text: 'Quests', title: 'The open and complete quests', ...createQuestLog({ getGame: getShownGame }) },
        {
            name: 'edit', iconName: 'fa-pen-to-square', text: 'Correct', title: 'Correct a stat that the AI got wrong', ...createStatEditor({
                getGame: getShownGame, getReply: options.getReply, request: options.requestEdit,
                saveReply: async (reply, text, game) => {
                    // Another tool or another chat can be opened until it's saved
                    const tool = openTool;
                    tool.isSaving = true;
                    try {
                        await options.saveReply(reply, text);
                        updateSheet({ ...game, chat_id: reply.chat_id, debugInfo: { unclear: [] } });
                    } finally {
                        tool.isSaving = false;
                    }
                },
            }),
        },
    ];
    tools = toolDefinitions.map(({ iconName, text, title, ...tool }) => {
        const entry = { ...tool, button: button(iconName, text, title, () => setTool(openTool === entry ? null : entry)) };
        entry.element.hidden = true;
        setPressed(entry.button, false);
        return entry;
    });
    find('#ARA-sheet-top').append(
        make('div', { id: 'ARA-sheet-tools', className: 'ara-toolbar' }, ...tools.map(({ button: toggle }) => toggle)),
        ...tools.map(({ element }) => element),
        make('div', { id: 'ARA-sheet-unclear' }),
        make('div', { id: 'ARA-sheet-changes' }));
    find('#ARA-tab-summary').prepend(make('div', { id: 'ARA-context' }));
    miniSheet = createMiniSheet({ onClick: () => ARA_openTab('sheet') });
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
    // The settings aren't loaded yet. The first chat that opens shows the rest
    ARA_showHasSheet(false);
    find('#ARA-sheet-tools').hidden = true;
}
