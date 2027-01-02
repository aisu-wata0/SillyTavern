/** The settings as a form and as JSON, in the RPG panel. What they do is in `config-store.js` */
import { Popup } from '../popup.js';
import { copyText, download } from '../utils.js';
import { button, icon, make, disabledSet, pressedSet } from './dom.js';
import { SECTIONS, UNUSED } from './config-fields.js';
import { problemsFind, overridesGet, settingGet, isSame, settingsGetAll, configMerge, configTextParse } from './config-store.js';

function regexCheck(text) {
    try {
        new RegExp(text);
    } catch (error) {
        throw new Error(`This regex doesn't work. ${error.message}`);
    }
}

const textArea = (value = '') => make('textarea', { className: 'text_pole ara-text', rows: 1, spellcheck: false, value });

/** The ways to edit a value. `read` gives the value that is written, or fails with the reason */
const CONTROLS = {
    /** The value is a text, and `open` of it edits it in another place */
    design: (_field, _commit, { designerOpen }) => {
        let shown = '';
        const text = make('small', { className: 'ara-help' });
        const element = make('div', {}, button('fa-palette', 'Open the designer', 'Choose a style and change how each event looks', () => designerOpen()), text);
        return {
            element,
            show: (value) => {
                shown = value;
                text.textContent = value ? 'This has its own design.' : 'The one of the card, or the normal one.';
            },
            read: () => shown,
        };
    },
    boolean: () => {
        const input = make('input', { type: 'checkbox' });
        return { element: input, input, show: (value) => { input.checked = Boolean(value); }, read: () => input.checked };
    },
    number: ({ scale = 1, unit, min, max, step }) => {
        const input = make('input', { type: 'number', className: 'text_pole', step: step ?? 'any', min: min ?? '', max: max ?? '' });
        const round = (value) => Number(value.toPrecision(12));
        return {
            input,
            element: make('div', { className: 'ara-number' }, input, unit ? make('span', { textContent: unit }) : null),
            show: (value) => { input.value = typeof value === 'number' ? String(round(value / scale)) : ''; },
            read: () => {
                const value = input.valueAsNumber;
                if (!Number.isFinite(value)) {
                    throw new Error('Write a number');
                }
                if (value < min || value > max) {
                    throw new Error(value < min ? `The lowest is ${min}` : `The highest is ${max}`);
                }
                if (step === 1 && !Number.isInteger(value)) {
                    throw new Error('It has to be a whole number');
                }
                return round(value * scale);
            },
        };
    },
    string: ({ regex }) => {
        const input = textArea();
        return {
            element: input, input,
            show: (value) => { input.value = value ?? ''; },
            read: () => {
                if (regex) {
                    regexCheck(input.value);
                }
                return input.value;
            },
        };
    },
    line: () => {
        const input = make('input', { type: 'text', className: 'text_pole', spellcheck: false });
        return { element: input, input, show: (value) => { input.value = value ?? ''; }, read: () => input.value };
    },
    url: () => {
        const control = CONTROLS.line();
        const read = () => {
            const text = control.input.value.trim().replace(/\/+$/, '');
            if (!/^https?:\/\//i.test(text) || !URL.canParse(text)) {
                throw new Error('It has to start with http:// or https://');
            }
            return text;
        };
        return { ...control, read };
    },
    select: ({ options }) => {
        const names = Array.isArray(options) ? Object.fromEntries(options.map(option => [option, option])) : options;
        const input = make('select', { className: 'text_pole' });
        return {
            element: input, input,
            show: (value) => {
                input.replaceChildren(...[...new Set([...Object.keys(names), value])].map(option => make('option', { value: option, textContent: names[option] ?? option })));
                input.value = value;
            },
            read: () => input.value,
        };
    },
    /** A line for each text, or a box for each one if any of them has a line break */
    list: (field, commit) => {
        const { regex } = field;
        const input = textArea();
        const lines = make('div', {}, input, make('small', { className: 'ara-help', textContent: 'One in each line.' }));
        const boxes = CONTROLS.boxes(field, commit);
        const element = make('div', {}, lines, boxes.element);
        const getTexts = () => input.value.split('\n').filter(text => text.trim() !== '');
        return {
            element, input,
            show: (value) => {
                const isLong = value.some(text => text.includes('\n'));
                lines.hidden = isLong;
                boxes.element.hidden = !isLong;
                if (isLong) {
                    boxes.show(value);
                } else if (!isSame(getTexts(), value)) {
                    input.value = value.join('\n');
                }
            },
            read: () => {
                if (lines.hidden) {
                    return boxes.read();
                }
                if (regex) {
                    getTexts().forEach(regexCheck);
                }
                return getTexts();
            },
        };
    },
    /** Enter adds another box, and Shift+Enter is a line break */
    boxes: ({ regex }, commit) => {
        const rows = make('div', { className: 'ara-list-rows' });
        const element = make('div', { className: 'ara-list' }, rows);
        /** The empty boxes don't count, they're new or were emptied */
        const getTexts = () => [...rows.querySelectorAll('textarea')].map(area => area.value).filter(text => text !== '');
        const rowAdd = (text, after = null) => {
            const area = textArea(text);
            const row = make('div', { className: 'ara-list-row' }, area, button('fa-xmark', '', 'Remove', () => {
                row.remove();
                element.closest('.ara-setting').focus();
                commit();
            }));
            area.addEventListener('keydown', (event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
                    event.preventDefault();
                    rowAdd('', row).focus();
                }
            });
            if (after) {
                after.after(row);
            } else {
                rows.append(row);
            }
            return area;
        };
        element.append(button('fa-plus', 'Add', 'Add another', () => rowAdd('').focus()));
        const read = () => {
            const texts = getTexts();
            if (regex) {
                texts.forEach(regexCheck);
            }
            return texts;
        };
        return {
            element, read,
            // Without changes the boxes stay, so a click on one of their buttons isn't lost when another was being edited
            show: (value) => {
                if (!isSame(getTexts(), value)) {
                    rows.replaceChildren();
                    value.forEach(text => rowAdd(text));
                }
            },
        };
    },
    json: () => {
        const input = textArea();
        return {
            element: input, input,
            show: (value) => { input.value = JSON.stringify(value, null, 2); },
            read: () => JSON.parse(input.value),
        };
    },
};

function getType(field, value) {
    if (field.type) {
        return field.type;
    }
    if (Array.isArray(value)) {
        return value.every(item => typeof item === 'string') ? 'list' : 'json';
    }
    return typeof value in CONTROLS ? typeof value : 'json';
}

/** How a default is written in the title of its undo button */
function describe(value, { scale = 1, unit = '', options }) {
    if (options && !Array.isArray(options) && options[value]) {
        return options[value];
    }
    if (value === undefined) {
        return 'none, it will be removed';
    }
    if (typeof value === 'boolean') {
        return value ? 'on' : 'off';
    }
    const text = typeof value === 'number' ? `${Number((value / scale).toPrecision(12))} ${unit}`.trim() : typeof value === 'string' ? value : JSON.stringify(value);
    return text === '' ? 'empty' : text.length > 120 ? `${text.slice(0, 120)}…` : text;
}

const KNOWN = new Map(SECTIONS.flatMap(({ title, fields }) => Object.entries(fields).map(([name, field]) => [name, { ...field, section: title }])));
const isUnused = (name) => UNUSED.some(unused => name === unused || name.startsWith(`${unused}.`));
/** What a setting is called in messages */
const labelGet = (path) => {
    const field = KNOWN.get(path.join('.'));
    return field ? `${field.section}: ${field.label}` : path.join(' › ');
};

/** The settings that a card brings, as a list for the player. They can come from someone else, so they're only text */
export const settingsListCreate = (overrides) => make('ul', { className: 'ara-settings-list' }, ...settingsGetAll(overrides).map(([path, value]) => make('li', {},
    make('b', { textContent: labelGet(path) }), ': ', describe(value, KNOWN.get(path.join('.')) ?? {}))));

let lastId = 0;
const ADVANCED_KEY = 'ARA_local.show_advanced';

/**
 * Shows the settings in `root`. `designerOpen` opens the designer of the results. `getOldText` gives the config as it was before only the changes were saved, if there was one.
 * @returns {{ update: (change: object?) => void }} `update` has to be called after each change of the store
 */
export function configFormCreate(root, store, { getOldText = () => null, designerOpen = () => { } } = {}) {
    /** @type {Map<string, object>} By path, as JSON */
    const rows = new Map();
    let onlyChanged = false;
    let statusTimeout = null;

    const statusShow = (text) => {
        status.textContent = text;
        clearTimeout(statusTimeout);
        statusTimeout = setTimeout(() => { status.textContent = ''; }, 6000);
    };

    // # Form

    function rowCreate(path, field) {
        const label = labelGet(path);
        const type = getType(field, settingGet(store.defaults, path) ?? settingGet(store.shown, path));
        const error = make('small', { className: 'ara-error', attributes: { role: 'alert' } });
        const commit = () => {
            error.textContent = '';
            let value;
            try {
                value = control.read();
            } catch (problem) {
                error.textContent = problem.message;
                statusShow(`Not saved: ${label}`);
                return;
            }
            if (!store.set(path, value, label)) {
                control.show(settingGet(store.shown, path));
            }
        };
        const control = CONTROLS[type](field, commit, { designerOpen });
        const id = `ara-setting-${++lastId}`;
        (control.input ?? control.element).id = id;
        const reset = button('fa-rotate-left', '', 'Undo', () => {
            // The button is going to disappear. With the focus in the setting, Ctrl+Z still comes here
            element.focus({ preventScroll: true });
            error.textContent = '';
            store.reset(path, label);
        }, 'ara-reset');
        reset.setAttribute('aria-label', `Undo: ${label}`);
        const hidden = make('small', { className: 'ara-hidden-by' });
        const name = make('label', { textContent: field.label ?? path.join(' › '), title: path.join('.') });
        if (control.input) {
            name.htmlFor = id;
        }
        const isSwitch = type === 'boolean';
        const element = make('div', { className: 'ara-setting', tabIndex: -1, on: { change: commit } },
            make('div', { className: 'ara-setting-head' }, isSwitch ? control.element : null, name, reset),
            error,
            isSwitch ? null : control.element,
            hidden,
            field.help ? make('small', { className: 'ara-help', textContent: field.help }) : null);
        const row = {
            element, path, control,
            text: [label, field.help ?? '', path.join('.')].join(' ').toLowerCase(),
            /** If something was written here that isn't saved */
            isEdited: () => {
                try {
                    return !isSame(control.read(), settingGet(store.shown, path));
                } catch {
                    return true;
                }
            },
            update: () => {
                const isOverridden = store.isOverridden(path);
                element.classList.toggle('ara-changed', isOverridden);
                reset.hidden = !isOverridden;
                reset.title = `Back to what ${store.sourceGet(path)} has: ${describe(store.inheritedGet(path), field)}`;
                const layer = store.layerGetHiding(path);
                hidden.textContent = layer ? `Not used in the open chat, ${layer} has another value.` : '';
                // Something wrong that is still being corrected stays, unless this setting is the one that changed
                if (!error.textContent) {
                    control.show(settingGet(store.shown, path));
                }
            },
            clearError: () => { error.textContent = ''; },
        };
        rows.set(JSON.stringify(path), row);
        return row;
    }

    function sectionCreate({ title, icon: iconName, advanced = false }) {
        const count = make('span', { className: 'ara-count' });
        const body = make('div', { className: 'ara-section-body' });
        const element = make('details', { className: 'ara-section' }, make('summary', {}, icon(iconName), make('span', { textContent: title }), count), body);
        return { element, body, count, advanced, rows: [], wasOpen: null };
    }

    const sections = SECTIONS.map((definition) => {
        const section = sectionCreate(definition);
        section.rows = Object.entries(definition.fields).map(([name, field]) => rowCreate(name.split('.'), field));
        section.body.append(...section.rows.map(row => row.element));
        return section;
    });
    const others = sectionCreate({ title: 'Others', icon: 'fa-ellipsis', advanced: true });
    sections.push(others);

    /** Settings that the form doesn't know, like the ones of a single model */
    function othersUpdate() {
        const paths = settingsGetAll(store.shown).map(([path]) => path)
            .filter(path => !KNOWN.has(path.join('.')) && (!isUnused(path.join('.')) || store.isOverridden(path)));
        if (isSame(paths, others.rows.map(row => row.path))) {
            return;
        }
        others.rows.forEach(row => rows.delete(JSON.stringify(row.path)));
        others.rows = paths.map(path => rowCreate(path, isUnused(path.join('.')) ? { help: 'Nothing uses it.' } : {}));
        others.body.replaceChildren(...others.rows.map(row => row.element));
    }

    const search = make('input', { type: 'search', className: 'text_pole', placeholder: 'Search the settings', attributes: { 'aria-label': 'Search the settings' }, on: { input: () => filter() } });
    const changedCount = make('span');
    const changedButton = make('button', {
        type: 'button', className: 'menu_button ara-button', title: 'Show only what you changed', attributes: { 'aria-pressed': 'false' }, on: {
            click: () => {
                onlyChanged = !onlyChanged;
                filter();
            },
        },
    }, changedCount);
    const nothing = make('div', { className: 'ara-empty' });
    let isAdvanced = localStorage.getItem(ADVANCED_KEY) === 'true';
    const advancedButton = button('fa-sliders', 'Advanced', 'Also show the settings that are almost never needed', () => {
        isAdvanced = !isAdvanced;
        localStorage.setItem(ADVANCED_KEY, String(isAdvanced));
        filter();
    });
    const form = make('div', { className: 'ara-form' },
        make('div', { className: 'ara-toolbar' }, search, changedButton, advancedButton),
        ...sections.filter(({ advanced }) => !advanced).map(({ element }) => element),
        ...sections.filter(({ advanced }) => advanced).map(({ element }) => element),
        nothing);

    /** Shows what has all the words of the search, with its sections open. Without a filter, they go back to how they were */
    function filter() {
        const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
        const isFiltered = onlyChanged || words.length > 0;
        pressedSet(changedButton, onlyChanged);
        pressedSet(advancedButton, isAdvanced);
        for (const section of sections) {
            const visible = section.rows.filter((row) => {
                const isVisible = words.every(word => row.text.includes(word)) && (!onlyChanged || store.isOverridden(row.path)) && store.canSet(row.path);
                row.element.hidden = !isVisible;
                return isVisible;
            });
            // A search finds all of them
            section.element.hidden = visible.length === 0 || (section.advanced && !isAdvanced && !isFiltered);
            if (isFiltered) {
                section.wasOpen ??= section.element.open;
                section.element.open = true;
            } else if (section.wasOpen !== null) {
                section.element.open = section.wasOpen;
                section.wasOpen = null;
            }
        }
        const isEmpty = sections.every(({ element }) => element.hidden);
        nothing.hidden = !isEmpty;
        nothing.textContent = words.length ? 'No setting has these words.' : 'Nothing is changed here.';
    }

    /** Shows the setting that an undo changed, it can be in a closed section */
    function reveal(path) {
        const row = rows.get(JSON.stringify(path));
        if (!row || form.hidden || row.element.hidden) {
            return;
        }
        const section = sections.find(({ rows }) => rows.includes(row));
        if (section.advanced && !isAdvanced) {
            advancedButton.click();
        }
        section.element.open = true;
        row.element.scrollIntoView({ block: 'nearest' });
        row.element.classList.remove('ara-flash');
        void row.element.offsetWidth;
        row.element.classList.add('ara-flash');
    }

    // # JSON

    let isComplete = false;
    let shownText = '';
    const toText = (overrides) => JSON.stringify(isComplete ? configMerge(overrides, store.inherited) : overrides, null, 2);
    const area = make('textarea', { className: 'text_pole ara-json', spellcheck: false, attributes: { 'aria-label': 'Settings as JSON' }, on: { input: () => infoUpdate() } });
    const info = make('small', { className: 'ara-json-info', attributes: { 'aria-live': 'polite' } });
    const explanation = make('small', { className: 'ara-help' });
    const isTextEdited = () => area.value !== shownText;

    /** What is written, or why it can't be used */
    function readText() {
        const config = configTextParse(area.value);
        const problems = problemsFind(config, store.defaults);
        if (problems.length) {
            throw new Error(problems.slice(0, 3).join('. '));
        }
        return config;
    }

    function infoUpdate() {
        let text = '';
        let isWrong = false;
        let isReady = false;
        try {
            const config = readText();
            const changes = store.compare(config);
            isReady = changes.length > 0;
            if (isReady) {
                const names = changes.slice(0, 4).map(labelGet).join(', ');
                text = `Applying it changes ${changes.length === 1 ? '1 setting' : `${changes.length} settings`}: ${names}${changes.length > 4 ? '…' : '.'}`;
            } else {
                text = isTextEdited() ? 'It\'s the same as your settings.' : '';
            }
            const missing = isComplete ? settingsGetAll(store.defaults).filter(([path]) => settingGet(config, path) === undefined).length : 0;
            if (missing) {
                text += ` ${missing === 1 ? '1 setting isn\'t' : `${missing} settings aren't`} in the text, so it goes back to what it was before these changes.`;
            }
        } catch (error) {
            text = error.message;
            isWrong = true;
        }
        info.textContent = text;
        info.classList.toggle('ara-error', isWrong);
        disabledSet(applyButton, !isReady);
        disabledSet(discardButton, !isTextEdited());
    }

    function showText() {
        shownText = toText(store.overrides);
        area.value = shownText;
        infoUpdate();
    }

    /** What was written and not applied is kept, in the other form */
    function completeSet(value) {
        let edited = null;
        if (isTextEdited()) {
            try {
                edited = overridesGet(readText(), store.inherited);
            } catch {
                infoUpdate();
                return;
            }
        }
        isComplete = value;
        for (const [element, isPressed] of [[overridesButton, !isComplete], [completeButton, isComplete]]) {
            pressedSet(element, isPressed);
        }
        explanation.textContent = isComplete
            ? 'All the settings, also the ones you didn\'t change. To keep a copy of everything, or to see what exists.'
            : 'Only what you changed. To share it or to use it with a newer version, where the other settings get the new defaults.';
        showText();
        if (edited) {
            area.value = toText(edited);
            infoUpdate();
        }
    }

    const overridesButton = button('fa-pen', 'Overrides only', 'Only the settings that you changed', () => completeSet(false));
    const completeButton = button('fa-list', 'Complete', 'All the settings', () => completeSet(true));
    const applyButton = button('fa-check', 'Apply', 'Use these settings', () => {
        let config;
        try {
            config = readText();
        } catch {
            return;
        }
        if (store.replace(config, 'Settings from JSON')) {
            showText();
        }
    });
    const discardButton = button('fa-xmark', 'Discard', 'Show the current settings again', showText);
    const fileInput = make('input', {
        type: 'file', accept: '.json,.js,.txt', hidden: true, on: {
            change: async () => {
                const [file] = fileInput.files;
                fileInput.value = '';
                if (file) {
                    area.value = await file.text();
                    infoUpdate();
                    statusShow(`${file.name} was loaded. Nothing changes until you click Apply`);
                }
            },
        },
    });
    const json = make('div', { className: 'ara-json-view', hidden: true },
        make('div', { className: 'ara-toolbar' }, overridesButton, completeButton),
        explanation,
        make('div', { className: 'ara-toolbar' },
            button('fa-copy', 'Copy', 'Copy the text', async () => {
                await copyText(area.value);
                statusShow('Copied');
            }),
            button('fa-file-export', 'Export', 'Download the text as a file', () => download(area.value, `rpg-settings-${isComplete ? 'complete' : 'overrides'}.json`, 'application/json')),
            button('fa-file-import', 'Import', 'Load a file here, of either kind', () => fileInput.click()),
            fileInput,
            getOldText() ? button('fa-clock-rotate-left', 'Old config', 'Download your config as it was before this version, with its comments', () => download(getOldText(), 'rpg-settings-old.txt', 'text/plain')) : null),
        area,
        info,
        make('div', { className: 'ara-toolbar' }, applyButton, discardButton));

    // # Both

    const undoButton = button('fa-reply', 'Undo', '', () => store.undo());
    const redoButton = button('fa-share', 'Redo', '', () => store.redo());
    const resetAllButton = button('fa-eraser', 'Reset all', 'Removes all the changes of this scope. It can be undone', () => store.replace({}, 'Reset all'));
    const status = make('small', { className: 'ara-status', attributes: { 'aria-live': 'polite' } });
    const viewButton = button('fa-code', 'JSON', 'Edit, import and export the settings as JSON', () => {
        form.hidden = !form.hidden;
        json.hidden = !form.hidden;
        pressedSet(viewButton, form.hidden);
    });
    pressedSet(viewButton, false);

    // # Scopes and profiles

    const SCOPE_TEXTS = {
        all: 'All chats',
        card: 'This card',
        chat: 'This chat',
    };
    const scopeButtons = Object.entries(SCOPE_TEXTS).map(([name, label]) => {
        const element = button('', label, '', () => {
            if (isTextEdited()) {
                statusShow('Apply or discard the JSON first');
            } else {
                store.scopeSet(name);
            }
        });
        const count = make('span', { className: 'ara-count' });
        element.append(count);
        return { name, element, count };
    });
    const scopeHelp = make('small', { className: 'ara-help', attributes: { 'aria-live': 'polite' } });
    const INHERIT = ' inherit';
    const profileSelect = make('select', {
        className: 'text_pole', attributes: { 'aria-label': 'Profile' }, on: {
            change: () => store.profileSet(profileSelect.value === INHERIT ? undefined : profileSelect.value),
        },
    });
    const profileGetName = (id) => store.profiles.find(profile => profile.id === id)?.name;
    const nameAsk = async (title, value = '') => {
        const name = (await Popup.show.input(title, 'For example: Long story', value))?.trim();
        if (name && store.profiles.some(profile => profile.name === name && name !== value)) {
            statusShow('There\'s already a profile with this name');
            return null;
        }
        return name || null;
    };
    const profileAdd = async (isCopy) => {
        const name = await nameAsk(isCopy ? 'Name of the copy' : 'Name of the new profile');
        if (name) {
            store.profileAdd(name, isCopy);
        }
    };
    const renameButton = button('fa-pencil', '', 'Rename this profile', async () => {
        const id = store.profile;
        const name = await nameAsk('New name of the profile', profileGetName(id));
        if (name) {
            store.profileRename(id, name);
        }
    });
    const deleteButton = button('fa-trash-can', '', 'Delete this profile. It can be undone', () => store.profileDelete(store.profile));
    const scopes = make('div', { className: 'ara-scopes' },
        make('div', { className: 'ara-toolbar ara-scope-buttons', attributes: { role: 'group', 'aria-label': 'Where these settings are used' } }, ...scopeButtons.map(({ element }) => element)),
        make('div', { className: 'ara-toolbar' },
            make('span', { textContent: 'Profile' }), profileSelect,
            button('fa-plus', '', 'New profile. It starts with the settings of the Default one', () => profileAdd(false)),
            button('fa-clone', '', 'New profile, as a copy of this one', () => profileAdd(true)),
            renameButton, deleteButton),
        scopeHelp);

    function scopesUpdate() {
        const { scope, context } = store;
        for (const { name, element, count } of scopeButtons) {
            const canUse = store.canUse(name);
            const total = canUse && name !== 'all' ? store.overridesCount(name) : 0;
            pressedSet(element, name === scope);
            disabledSet(element, !canUse);
            element.title = canUse ? '' : 'Open a chat first';
            count.textContent = total ? String(total) : '';
        }
        const options = [
            ...(scope === 'all' ? [] : [[INHERIT, scope === 'card' ? 'Same as all chats' : 'Same as the card']]),
            ['', 'Default'],
            ...store.profiles.map(({ id, name }) => [id, name]),
        ];
        profileSelect.replaceChildren(...options.map(([value, textContent]) => make('option', { value, textContent })));
        profileSelect.value = store.profile ?? INHERIT;
        const name = profileGetName(store.profile);
        renameButton.hidden = !name;
        deleteButton.hidden = !name;
        scopeHelp.textContent = {
            all: name ? `You\'re changing the profile "${name}". It has what the Default one has, and its own changes.` : 'You\'re changing the Default profile. All the others start from it.',
            card: context.card?.key.startsWith('group:')
                ? `What you change here is only for ${context.card.name}, in all its chats.`
                : `What you change here is only for ${context.card?.name ?? 'this card'}, in all its chats. It's saved inside the card too, so whoever gets the card can use it. The profile isn't.`,
            chat: 'What you change here is only for this chat.',
        }[scope];
    }
    root.tabIndex = -1;
    root.replaceChildren(make('div', { className: 'ara-toolbar ara-toolbar-main' }, undoButton, redoButton, resetAllButton, viewButton), status, scopes, form, json);

    /** If Ctrl+Z belongs to what is being written, and not to the settings */
    function isWriting(target) {
        if (target === area) {
            return isTextEdited();
        }
        if (target === search) {
            return true;
        }
        if (!target.matches('textarea, input:not([type="checkbox"])')) {
            return false;
        }
        return [...rows.values()].find(({ element }) => element.contains(target))?.isEdited() ?? true;
    }

    root.addEventListener('keydown', (event) => {
        const key = event.key.toLowerCase();
        if (!(event.ctrlKey || event.metaKey) || event.altKey || !['z', 'y'].includes(key) || isWriting(event.target)) {
            return;
        }
        const isRedo = key === 'y' || event.shiftKey;
        if (isRedo ? store.redo() : store.undo()) {
            event.preventDefault();
        }
    });

    let shownScope = store.scope;

    function update(change = null) {
        const isOtherScope = shownScope !== store.scope;
        shownScope = store.scope;
        const hadFocus = root.contains(document.activeElement);
        // Before, or a JSON that is being written would look like the settings
        const wasTextEdited = isTextEdited();
        othersUpdate();
        scopesUpdate();
        if (change?.type !== 'change') {
            // An undo goes over what was wrong in that setting
            rows.get(JSON.stringify(change?.path))?.clearError();
        }
        if (!change?.path) {
            rows.forEach(row => row.clearError());
        }
        rows.forEach(row => row.update());
        for (const section of sections) {
            const count = section.rows.filter(({ path }) => store.isOverridden(path)).length;
            section.count.textContent = count ? String(count) : '';
            section.count.title = count ? `${count} changed` : '';
        }
        const total = settingsGetAll(store.overrides).length;
        changedCount.textContent = `Changed (${total})`;
        disabledSet(undoButton, !store.undoLabel);
        undoButton.title = store.undoLabel ? `Undo: ${store.undoLabel} (Ctrl+Z)` : 'Nothing to undo';
        disabledSet(redoButton, !store.redoLabel);
        redoButton.title = store.redoLabel ? `Redo: ${store.redoLabel} (Ctrl+Y)` : 'Nothing to redo';
        disabledSet(resetAllButton, total === 0);
        filter();
        if (wasTextEdited && !isOtherScope) {
            shownText = toText(store.overrides);
            infoUpdate();
        } else {
            showText();
        }
        if (change) {
            statusShow(`${{ undo: 'Undone', redo: 'Done again' }[change.type] ?? 'Saved'}: ${change.label}`);
            if (change.type !== 'change' && change.path) {
                reveal(change.path);
            }
        }
        if (hadFocus && !root.contains(document.activeElement)) {
            root.focus({ preventScroll: true });
        }
    }

    pressedSet(changedButton, false);
    completeSet(false);
    update();
    /** Shows a setting, whatever was being shown */
    function open(path) {
        if (form.hidden) {
            viewButton.click();
        }
        if (!store.canSet(path)) {
            store.scopeSet('all');
        }
        search.value = '';
        onlyChanged = false;
        filter();
        reveal(path);
        rows.get(JSON.stringify(path))?.element.focus({ preventScroll: true });
    }

    return { update, open };
}
