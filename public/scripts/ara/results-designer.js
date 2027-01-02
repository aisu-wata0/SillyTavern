/**
 * The designer of the results in JSON: a preset, the look of the whole block, of all the events, and of each one, with a preview that is
 * drawn as in the chat. `results-style.js` says what a design can have.
 */
import { Popup, POPUP_RESULT, POPUP_TYPE } from '../popup.js';
import { copyText } from '../utils.js';
import { button, disabledSet, icon, make, pressedSet } from './dom.js';
import { BLOCK_FIELDS, designClean, designComplete, designGetCode, designParse, EVENT_FIELDS, KINDS, PRESET_DEFAULT, PRESETS, valueClean } from './results-style.js';
import { resultsCreate } from './results-view.js';
import { labelGet } from './sheet-data.js';

const HISTORY_MAX = 100;
const SCOPES = { all: 'All chats', card: 'This card', chat: 'This chat' };
const ICONS = ['fa-coins', 'fa-heart', 'fa-droplet', 'fa-bolt', 'fa-star', 'fa-shield-halved', 'fa-hand-fist', 'fa-skull', 'fa-fire', 'fa-flask', 'fa-gem', 'fa-key', 'fa-scroll', 'fa-book', 'fa-trophy',
    'fa-crown', 'fa-shirt', 'fa-suitcase', 'fa-location-dot', 'fa-user', 'fa-wand-magic-sparkles', 'fa-dragon', 'fa-moon', 'fa-eye', '💰', '❤️', '💧', '⚡', '⭐', '🛡️', '⚔️', '💀', '🔥', '🧪', '💎', '🗝️', '📜', '🏆', '👑', '🌙'];
const HTML_EXAMPLES = {
    block: '<fieldset style="border: 1px solid; border-radius: 8px">\n  <legend>{title}</legend>\n  {events}\n</fieldset>',
    event: '{icon} <b>{label}</b>\n<span style="color: {color}">{value}</span>\n[[<small>({total})</small>]]\n[[<div><i>{reason}</i></div>]]',
};

/** One event of each kind, with the stats of the open chat if it has them */
function examplesCreate({ numbers, texts }) {
    const at = (list, i, fallback) => list[i % Math.max(1, list.length)] ?? fallback;
    return {
        events: [
            { type: 'stat_change', stat: at(numbers, 0, 'gold'), amount: -5, reason: 'A loaf of bread', shown: { before: 50, after: 45 } },
            { type: 'stat_change', stat: at(numbers, 1, 'health'), amount: 12, reason: 'A warm meal', shown: { before: 60, after: 72, max: 100 } },
            { type: 'stat_set', stat: at(numbers, 2, 'mana'), value: 30, reason: '', shown: { before: 80, after: 30, max: 120 } },
            { type: 'text_set', stat: at(texts, 0, 'outfit'), value: 'Traveling cloak', description: 'Gray, with a torn hood' },
            { type: 'list_add', stat: at(texts, 1, 'items'), value: 'Rusty key' },
            { type: 'list_remove', stat: at(texts, 1, 'items'), value: 'Lantern' },
            { type: 'count_add', stat: 'monsters_defeated', name: 'goblin', amount: 2 },
            { type: 'skill_unlock', skill: 'Lockpicking', description: 'Open simple locks' },
            { type: 'skill_xp', skill: 'Healing Magic', amount: 5, reason: 'Closed a wound', shown: { before: 5, after: 10, max: 20 } },
            { type: 'skill_level_up', skill: 'Healing Magic', effect: 'Heals twice as fast', shown: { level: 3 } },
            { type: 'quest_received', quest: 'The lost cat', description: 'Find the cat of the baker' },
            { type: 'quest_progress', quest: 'The lost cat', description: 'There are paw prints at the mill' },
            { type: 'quest_complete', quest: 'The lost cat', description: 'It was asleep in the flour' },
        ],
        corrections: ['Gold = 40'],
    };
}

// # Controls. Each one has `element`, `show(value)` and calls `onChange(value)`

const CONTROLS = {
    boolean: (_field, onChange) => {
        const input = make('input', { type: 'checkbox', on: { change: () => onChange(input.checked) } });
        return { element: input, input, show: (value) => { input.checked = value; } };
    },
    number: ({ min, max, step, unit }, onChange) => {
        const output = make('output');
        const input = make('input', { type: 'range', min, max, step, on: { input: () => onChange(Number(input.value)) } });
        return { element: make('div', { className: 'ara-number' }, input, output), input, show: (value) => { input.value = value; output.textContent = `${value}${unit}`; } };
    },
    select: ({ options }, onChange) => {
        const input = make('select', { className: 'text_pole', on: { change: () => onChange(input.value) } }, ...Object.entries(options).map(([value, textContent]) => make('option', { value, textContent })));
        return { element: input, input, show: (value) => { input.value = value; } };
    },
    text: (_field, onChange) => {
        const input = make('input', { type: 'text', className: 'text_pole', on: { input: () => onChange(input.value) } });
        return { element: input, input, show: (value) => textShow(input, value) };
    },
    /** With a text beside it, for colors with transparency and for gradients */
    color: (_field, onChange) => {
        const picker = make('input', { type: 'color', attributes: { 'aria-label': 'Pick a color' }, on: { input: () => { input.value = picker.value; onChange(picker.value); } } });
        const input = make('input', { type: 'text', className: 'text_pole', placeholder: 'Automatic', spellcheck: false, on: { input: () => onChange(input.value) } });
        return {
            element: make('div', { className: 'ara-number' }, picker, input), input,
            show: (value) => {
                textShow(input, value);
                picker.value = /^#[\da-f]{6}$/i.test(value) ? value : '#808080';
            },
        };
    },
    icon: (_field, onChange) => {
        const input = make('input', { type: 'text', className: 'text_pole', spellcheck: false, on: { input: () => onChange(input.value.trim()) } });
        const choices = make('details', { className: 'ara-icons' }, make('summary', { textContent: 'Choose one' }), make('div', {}, ...ICONS.map(name => {
            const isName = name.startsWith('fa-');
            return make('button', {
                type: 'button', className: 'menu_button', title: name, attributes: { 'aria-label': name }, textContent: isName ? '' : name,
                on: { click: () => { input.value = name; onChange(name); } },
            }, isName ? icon(name) : null);
        })));
        return { element: make('div', {}, input, choices), input, show: (value) => textShow(input, value) };
    },
    html: ({ example }, onChange) => {
        const input = make('textarea', { className: 'text_pole ara-text', rows: 5, spellcheck: false, on: { input: () => onChange(input.value) } });
        const start = button('fa-code', 'Start from an example', 'Writes an example here, to change it', () => { input.value = example; onChange(example); });
        return { element: make('div', {}, input, start), input, show: (value) => { textShow(input, value); start.hidden = Boolean(value); } };
    },
};

/** What is being written stays, with the cursor where it is */
function textShow(input, value) {
    if (input !== document.activeElement || input.value.trim() !== value.trim()) {
        input.value = value ?? '';
    }
}

let lastId = 0;

/**
 * The fields of a part of the design.
 * @param {object} fields
 * @param {object} access `getOwn()` has what this part changes, `getShown(own)` all its values with these changes, `set(own, name)` saves them
 */
function fieldsCreate(fields, example, { getOwn, getShown, set }) {
    const without = (name) => {
        const { [name]: _, ...others } = getOwn();
        return others;
    };
    const rows = Object.entries(fields).map(([name, field]) => {
        const error = make('small', { className: 'ara-error', attributes: { role: 'alert' } });
        const control = CONTROLS[field.type]({ ...field, example }, (value) => {
            const clean = valueClean(field, value);
            const isWrong = clean === undefined || (field.type === 'color' && clean !== '' && !CSS.supports('background', clean));
            error.textContent = isWrong ? 'This color can\'t be used' : '';
            if (!isWrong) {
                set(getShown(without(name))[name] === clean ? without(name) : { ...getOwn(), [name]: clean }, name);
            }
        });
        const id = `ara-design-${++lastId}`;
        control.input.id = id;
        const reset = button('fa-rotate-left', '', `Back to the one of before: ${field.label}`, () => { error.textContent = ''; set(without(name)); control.input.focus(); }, 'ara-reset');
        const isSwitch = field.type === 'boolean';
        const element = make('div', { className: 'ara-setting' },
            make('div', { className: 'ara-setting-head' }, isSwitch ? control.element : null, make('label', { htmlFor: id, textContent: field.label }), reset),
            isSwitch ? null : control.element, error,
            field.help ? make('small', { className: 'ara-help', textContent: field.help }) : null);
        return {
            element,
            update: () => {
                const isChanged = Object.hasOwn(getOwn(), name);
                element.classList.toggle('ara-changed', isChanged);
                reset.hidden = !isChanged;
                control.show(getShown(getOwn())[name] ?? '');
            },
        };
    });
    return { element: make('div', { className: 'ara-design-fields' }, ...rows.map(row => row.element)), update: () => rows.forEach(row => row.update()) };
}

// # Designer

/**
 * Opens the designer.
 * @param {object} options
 * @param {string} options.scope Where it's saved at first: 'all', 'card' or 'chat'
 * @param {(scope: string) => boolean} options.canUse
 * @param {(scope: string) => object} options.designGet The design that this place shows now
 * @param {(scope: string, design: object?) => void} options.save Without a design, this place has none of its own
 * @param {(scope: string) => boolean} options.hasOwn
 * @param {(scope: string) => string} options.hiddenGetReason Why the open chat wouldn't show what is saved there, or ''
 * @param {{ numbers: string[], texts: string[] }} options.stats Names of the stats of the open chat
 * @param {object?} options.last What `resultsRead` gives of the last reply
 */
export async function designerOpen({ scope, canUse, designGet, save, hasOwn, hiddenGetReason, stats, last }) {
    let design = designClean(designGet(scope));
    let saved = JSON.stringify(design);
    let past = [];
    let future = [];
    let lastChange = null;
    let tab = 'block';
    /** In "each event", which one */
    let chosen = stats.numbers[0] ?? 'gold';
    const names = new Set([...stats.numbers, ...stats.texts]);

    /** `name` is the field: while the same one changes, it's only one step to undo */
    function designSet(next, name = null) {
        const clean = designClean(next);
        if (JSON.stringify(clean) === JSON.stringify(design)) {
            return;
        }
        if (!name || name !== lastChange) {
            past = [...past, design].slice(-HISTORY_MAX);
        }
        lastChange = name;
        future = [];
        design = clean;
        update();
    }
    const goBack = (from, to) => {
        to.push(design);
        design = from.pop();
        lastChange = null;
        update();
    };

    // ## Presets

    const presetButtons = Object.entries(PRESETS).map(([style, { label, help }]) => {
        const sample = resultsCreate({
            events: [{ type: 'stat_change', stat: 'gold', amount: 5, reason: '', shown: { before: 10, after: 15 } }, { type: 'quest_complete', quest: 'The lost cat', description: '' }], corrections: [],
        }, { style });
        return {
            style,
            element: make('button', { type: 'button', className: 'ara-design-preset', title: help, on: { click: () => designSet({ style }) } }, make('b', { textContent: label }), make('div', { inert: true }, sample)),
        };
    });

    // ## Fields

    const withEvents = (events) => {
        const { events: _, ...others } = design;
        return Object.keys(events).length ? { ...others, events } : others;
    };
    const blockFields = fieldsCreate(BLOCK_FIELDS, HTML_EXAMPLES.block, {
        getOwn: () => Object.fromEntries(Object.entries(design).filter(([name]) => Object.hasOwn(BLOCK_FIELDS, name))),
        getShown: (own) => designComplete({ style: design.style, ...own }).block,
        set: (own, name) => designSet({ ...(design.style && { style: design.style }), ...own, event: design.event, events: design.events }, name && `block ${name}`),
    });
    const allFields = fieldsCreate(EVENT_FIELDS, HTML_EXAMPLES.event, {
        getOwn: () => design.event ?? {},
        getShown: (own) => designComplete({ ...design, event: own }).eventGet('', ''),
        set: (own, name) => designSet({ ...design, event: own }, name && `all ${name}`),
    });
    const isKind = (name) => Object.hasOwn(KINDS, name);
    const eventFields = fieldsCreate(EVENT_FIELDS, HTML_EXAMPLES.event, {
        getOwn: () => design.events?.[chosen] ?? {},
        getShown: (own) => designComplete(withEvents({ ...design.events, [chosen]: own })).eventGet(isKind(chosen) ? chosen : stats.texts.includes(chosen) ? 'text_set' : 'stat_change', isKind(chosen) ? '' : chosen),
        set: (own, name) => designSet(withEvents({ ...design.events, [chosen]: own }), name && `${chosen} ${name}`),
    });

    const eventSelect = make('select', { className: 'text_pole', attributes: { 'aria-label': 'Which event' }, on: { change: () => choose(eventSelect.value) } });
    const nameInput = make('input', { type: 'text', className: 'text_pole', placeholder: 'Another stat, skill or quest', attributes: { 'aria-label': 'Another stat, skill or quest' } });
    const nameAdd = () => {
        const name = nameInput.value.trim();
        if (name) {
            nameInput.value = '';
            choose(name);
        }
    };
    nameInput.addEventListener('keydown', ({ key }) => key === 'Enter' && nameAdd());

    function choose(name) {
        chosen = name;
        tab = 'event';
        lastChange = null;
        if (!isKind(name)) {
            names.add(name);
        }
        update();
    }

    function eventSelectUpdate() {
        Object.keys(design.events ?? {}).filter(name => !isKind(name)).forEach(name => names.add(name));
        const option = (value, label) => make('option', { value, textContent: `${label}${design.events?.[value] ? ' •' : ''}` });
        eventSelect.replaceChildren(
            make('optgroup', { label: 'One stat, skill or quest' }, ...[...names].map(name => option(name, labelGet(name)))),
            make('optgroup', { label: 'Every event of a kind' }, ...Object.entries(KINDS).map(([kind, label]) => option(kind, label))));
        eventSelect.value = chosen;
    }

    const parts = {
        block: { label: 'Whole block', content: [blockFields.element], update: blockFields.update },
        all: { label: 'All events', content: [allFields.element], update: allFields.update },
        event: {
            label: 'Each event', update: () => { eventSelectUpdate(); eventFields.update(); },
            content: [
                make('small', { className: 'ara-help', textContent: 'What is changed here wins over "All events". A click on an event of the preview chooses it.' }),
                eventSelect, make('div', { className: 'ara-number' }, nameInput, button('fa-plus', 'Add', 'Add this name to the list', nameAdd)), eventFields.element,
            ],
        },
    };
    const tabs = Object.entries(parts).map(([name, { label, content }]) => ({
        name,
        element: make('button', { type: 'button', textContent: label, attributes: { role: 'tab' }, on: { click: () => { tab = name; lastChange = null; update(); } } }),
        panel: make('div', { attributes: { role: 'tabpanel', 'aria-label': label } }, ...content),
    }));

    // ## Preview

    const examples = examplesCreate(stats);
    let isLast = false;
    const preview = make('div', { className: 'ara-design-preview mes_text' });
    const lastButton = last ? button('fa-comment', 'Last reply', 'Show the results of the last reply, instead of an example of each event', () => { isLast = !isLast; update(); }) : null;
    /** The name that `choose` needs of each event that is shown */
    const nameGet = ({ type, stat, skill, quest }) => stat && !(stat === 'monsters_defeated') ? stat : skill || quest ? type : stat ?? type;

    function previewUpdate() {
        const results = isLast ? last : examples;
        const element = resultsCreate(results, design);
        const complete = designComplete(design);
        // Only the ones that are shown have an element
        const shown = [...results.events.map(event => ({ name: nameGet(event), isHidden: complete.eventGet(event.type, event.stat ?? event.skill ?? event.quest).hidden })),
            ...results.corrections.map(() => ({ name: 'correction', isHidden: complete.eventGet('correction', '').hidden }))].filter(({ isHidden }) => !isHidden);
        element.querySelectorAll('.ara-event').forEach((item, i) => {
            const name = shown[i]?.name;
            if (name) {
                item.classList.add('ara-design-choose');
                item.classList.toggle('ara-design-chosen', tab === 'event' && name === chosen);
                item.title = 'Change this event';
                item.addEventListener('click', () => choose(name));
            }
        });
        preview.replaceChildren(element);
    }

    // ## Where it's saved, and the text of the design

    const undoButton = button('fa-reply', '', 'Undo', () => past.length && goBack(past, future));
    const redoButton = button('fa-share', '', 'Redo', () => future.length && goBack(future, past));
    const scopeSelect = make('select', { className: 'text_pole', attributes: { 'aria-label': 'Where it\'s used' }, on: { change: () => scopeSet(scopeSelect.value) } },
        ...Object.entries(SCOPES).filter(([name]) => canUse(name)).map(([value, textContent]) => make('option', { value, textContent: `Use it in: ${textContent}` })));
    /** A design that was started stays, to save it in another place. Otherwise the one of that place is shown */
    function scopeSet(name) {
        scope = name;
        if (JSON.stringify(design) === saved) {
            design = designClean(designGet(scope));
            saved = JSON.stringify(design);
            [past, future] = [[], []];
        }
        update();
    }
    const hidden = make('small', { className: 'ara-help' });
    const status = make('small', { className: 'ara-status', attributes: { 'aria-live': 'polite' } });
    const copy = async (text, message) => {
        await copyText(text);
        status.textContent = message;
    };
    const textArea = make('textarea', { className: 'text_pole ara-text', rows: 6, spellcheck: false, attributes: { 'aria-label': 'Design as JSON' } });
    const text = make('details', { className: 'ara-design-text' }, make('summary', { textContent: 'Share it, or put it in the code of a card' }),
        make('div', { className: 'ara-toolbar' },
            button('fa-code', 'Copy for a card', 'The part of the code of a card that has this design', () => copy(designGetCode(design), 'Copied. It goes in the { } of the game in your card')),
            button('fa-copy', 'Copy JSON', 'To send this design to someone', () => copy(JSON.stringify(design, null, 2), 'Copied')),
            button('fa-check', 'Use this JSON', 'Shows the design that is written below', () => {
                const read = designParse(textArea.value);
                status.textContent = read ? 'This is the design of the text. Save it to use it' : 'This isn\'t the JSON of a design';
                if (read) {
                    designSet(read);
                }
            })),
        textArea);

    function update() {
        for (const { style, element } of presetButtons) {
            pressedSet(element, style === (design.style ?? PRESET_DEFAULT));
        }
        for (const { name, element, panel } of tabs) {
            element.setAttribute('aria-selected', String(name === tab));
            panel.hidden = name !== tab;
        }
        parts[tab].update();
        previewUpdate();
        disabledSet(undoButton, past.length === 0);
        disabledSet(redoButton, future.length === 0);
        scopeSelect.value = scope;
        if (lastButton) {
            pressedSet(lastButton, isLast);
        }
        if (textArea !== document.activeElement) {
            textArea.value = JSON.stringify(design, null, 2);
        }
        removeButton.hidden = !hasOwn(scope);
        hidden.textContent = hiddenGetReason(scope);
    }
    let isRemoved = false;
    const removeButton = button('fa-trash-can', 'Remove', 'Takes out the design that is saved here, and uses the one of the card or of all the chats', async () => {
        isRemoved = true;
        await popup.complete(POPUP_RESULT.AFFIRMATIVE);
    });

    const root = make('div', { id: 'ara-designer' },
        make('h3', { textContent: 'Design of the results' }),
        make('small', { className: 'ara-help', textContent: 'How the events of each reply look when the results are in JSON. Start from a style and change what you want.' }),
        make('div', { className: 'ara-design-presets', attributes: { role: 'group', 'aria-label': 'Styles' } }, ...presetButtons.map(({ element }) => element)),
        make('div', { className: 'ara-design-main' },
            make('div', { className: 'ara-design-controls' },
                make('div', { className: 'ara-tabs', attributes: { role: 'tablist' } }, ...tabs.map(({ element }) => element)),
                ...tabs.map(({ panel }) => panel)),
            make('div', { className: 'ara-design-side' },
                make('div', { className: 'ara-toolbar' }, undoButton, redoButton, lastButton, scopeSelect, removeButton),
                hidden, preview, text, status)));
    // Enter would save and close it
    root.addEventListener('keydown', (event) => event.key === 'Enter' && event.stopPropagation());

    const popup = new Popup(root, POPUP_TYPE.CONFIRM, '', {
        okButton: 'Save', cancelButton: 'Cancel', wider: true, large: true, allowVerticalScrolling: true, leftAlign: true,
        onClosing: async ({ result }) => result === POPUP_RESULT.AFFIRMATIVE || JSON.stringify(design) === saved
            || await Popup.show.confirm('Close without saving?', 'The changes of this design will be lost.', { okButton: 'Close', cancelButton: 'Stay' }) === POPUP_RESULT.AFFIRMATIVE,
    });
    update();
    if (await popup.show() === POPUP_RESULT.AFFIRMATIVE) {
        // `style` is always written, so a plain one also replaces the design of the card
        save(scope, isRemoved ? null : { style: design.style ?? PRESET_DEFAULT, ...design });
    }
}
