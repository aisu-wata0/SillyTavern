/** The settings as a form and as JSON, in the RPG panel. What they do is in `config-store.js` */
import { copyText, download } from '../utils.js';
import { SECTIONS, UNUSED } from './config-fields.js';
import { findProblems, getOverrides, getSetting, isSame, listSettings, mergeConfig, parseConfigText } from './config-store.js';

/** Makes an element. `props` are its properties, and `dataset`, `style` and `on` have more than one */
function make(tag, props = {}, ...children) {
    const { dataset = {}, on = {}, attributes = {}, ...others } = props;
    const element = Object.assign(document.createElement(tag), others);
    Object.assign(element.dataset, dataset);
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
    Object.entries(on).forEach(([name, listener]) => element.addEventListener(name, listener));
    element.append(...children.filter(child => child !== null));
    return element;
}
const icon = (name) => make('i', { className: `fa-solid ${name}` });
const button = (iconName, text, title, onclick, className = '') => make('button', { type: 'button', className: `menu_button ara-button ${className}`, title, on: { click: onclick } },
    icon(iconName), text ? make('span', { textContent: text }) : null);

/** A button that can't be used now stays focused, or else Ctrl+Z would stop working after the last undo */
function setDisabled(element, isDisabled) {
    element.setAttribute('aria-disabled', String(isDisabled));
    element.classList.toggle('ara-disabled', isDisabled);
}

function checkRegex(text) {
    try {
        new RegExp(text);
    } catch (error) {
        throw new Error(`This regex doesn't work. ${error.message}`);
    }
}

const textArea = (value = '') => make('textarea', { className: 'text_pole ara-text', rows: 1, spellcheck: false, value });

/** The ways to edit a value. `read` gives the value that is written, or fails with the reason */
const CONTROLS = {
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
                    checkRegex(input.value);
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
        const input = make('select', { className: 'text_pole' });
        return {
            element: input, input,
            show: (value) => {
                input.replaceChildren(...[...new Set([...options, value])].map(option => make('option', { value: option, textContent: option })));
                input.value = value;
            },
            read: () => input.value,
        };
    },
    /** A box for each text. Enter adds another, and Shift+Enter is a line break, because some have one */
    list: ({ regex }, commit) => {
        const rows = make('div', { className: 'ara-list-rows' });
        const element = make('div', { className: 'ara-list' }, rows);
        /** The empty boxes don't count, they're new or were emptied */
        const getTexts = () => [...rows.querySelectorAll('textarea')].map(area => area.value).filter(text => text !== '');
        const addRow = (text, after = null) => {
            const area = textArea(text);
            const row = make('div', { className: 'ara-list-row' }, area, button('fa-xmark', '', 'Remove', () => {
                row.remove();
                element.closest('.ara-setting').focus();
                commit();
            }));
            area.addEventListener('keydown', (event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
                    event.preventDefault();
                    addRow('', row).focus();
                }
            });
            if (after) {
                after.after(row);
            } else {
                rows.append(row);
            }
            return area;
        };
        element.append(button('fa-plus', 'Add', 'Add another', () => addRow('').focus()));
        const read = () => {
            const texts = getTexts();
            if (regex) {
                texts.forEach(checkRegex);
            }
            return texts;
        };
        return {
            element, read,
            // Without changes the boxes stay, so a click on one of their buttons isn't lost when another was being edited
            show: (value) => {
                if (!isSame(getTexts(), value)) {
                    rows.replaceChildren();
                    value.forEach(text => addRow(text));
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
function describe(value, { scale = 1, unit = '' }) {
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
const getLabel = (path) => {
    const field = KNOWN.get(path.join('.'));
    return field ? `${field.section}: ${field.label}` : path.join(' › ');
};

let lastId = 0;

/**
 * Shows the settings in `root`. `getOldText` gives the config as it was before only the changes were saved, if there was one.
 * @returns {{ update: (change: object?) => void }} `update` has to be called after each change of the store
 */
export function createConfigForm(root, store, { getOldText = () => null } = {}) {
    /** @type {Map<string, object>} By path, as JSON */
    const rows = new Map();
    let onlyChanged = false;
    let statusTimeout = null;

    const showStatus = (text) => {
        status.textContent = text;
        clearTimeout(statusTimeout);
        statusTimeout = setTimeout(() => { status.textContent = ''; }, 6000);
    };

    // # Form

    function createRow(path, field) {
        const fallback = getSetting(store.defaults, path);
        const label = getLabel(path);
        const type = getType(field, fallback ?? getSetting(store.config, path));
        const error = make('small', { className: 'ara-error', attributes: { role: 'alert' } });
        const commit = () => {
            error.textContent = '';
            let value;
            try {
                value = control.read();
            } catch (problem) {
                error.textContent = problem.message;
                showStatus(`Not saved: ${label}`);
                return;
            }
            if (!store.set(path, value, label)) {
                control.show(getSetting(store.config, path));
            }
        };
        const control = CONTROLS[type](field, commit);
        const id = `ara-setting-${++lastId}`;
        (control.input ?? control.element).id = id;
        const reset = button('fa-rotate-left', '', `Back to the default: ${describe(fallback, field)}`, () => {
            // The button is going to disappear. With the focus in the setting, Ctrl+Z still comes here
            element.focus({ preventScroll: true });
            error.textContent = '';
            store.reset(path, label);
        }, 'ara-reset');
        reset.setAttribute('aria-label', `Undo: ${label}`);
        const name = make('label', { textContent: field.label ?? path.join(' › '), title: path.join('.') });
        if (control.input) {
            name.htmlFor = id;
        }
        const isSwitch = type === 'boolean';
        const element = make('div', { className: 'ara-setting', tabIndex: -1, on: { change: commit } },
            make('div', { className: 'ara-setting-head' }, isSwitch ? control.element : null, name, reset),
            error,
            isSwitch ? null : control.element,
            field.help ? make('small', { className: 'ara-help', textContent: field.help }) : null);
        const row = {
            element, path, control,
            text: [label, field.help ?? '', path.join('.')].join(' ').toLowerCase(),
            /** If something was written here that isn't saved */
            isEdited: () => {
                try {
                    return !isSame(control.read(), getSetting(store.config, path));
                } catch {
                    return true;
                }
            },
            update: () => {
                const isOverridden = store.isOverridden(path);
                element.classList.toggle('ara-changed', isOverridden);
                reset.hidden = !isOverridden;
                // Something wrong that is still being corrected stays, unless this setting is the one that changed
                if (!error.textContent) {
                    control.show(getSetting(store.config, path));
                }
            },
            clearError: () => { error.textContent = ''; },
        };
        rows.set(JSON.stringify(path), row);
        return row;
    }

    function createSection({ title, icon: iconName, advanced = false }) {
        const count = make('span', { className: 'ara-count' });
        const body = make('div', { className: 'ara-section-body' });
        const element = make('details', { className: 'ara-section' }, make('summary', {}, icon(iconName), make('span', { textContent: title }), count), body);
        return { element, body, count, advanced, rows: [], wasOpen: null };
    }

    const sections = SECTIONS.map((definition) => {
        const section = createSection(definition);
        section.rows = Object.entries(definition.fields).map(([name, field]) => createRow(name.split('.'), field));
        section.body.append(...section.rows.map(row => row.element));
        return section;
    });
    const others = createSection({ title: 'Others', icon: 'fa-ellipsis', advanced: true });
    sections.push(others);

    /** Settings that the form doesn't know, like the ones of a single model */
    function updateOthers() {
        const paths = listSettings(store.config).map(([path]) => path)
            .filter(path => !KNOWN.has(path.join('.')) && (!isUnused(path.join('.')) || store.isOverridden(path)));
        if (isSame(paths, others.rows.map(row => row.path))) {
            return;
        }
        others.rows.forEach(row => rows.delete(JSON.stringify(row.path)));
        others.rows = paths.map(path => createRow(path, isUnused(path.join('.')) ? { help: 'Nothing uses it.' } : {}));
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
    const advancedTitle = make('h4', { textContent: 'Advanced' });
    const form = make('div', { className: 'ara-form' },
        make('div', { className: 'ara-toolbar' }, search, changedButton),
        ...sections.filter(({ advanced }) => !advanced).map(({ element }) => element),
        advancedTitle,
        ...sections.filter(({ advanced }) => advanced).map(({ element }) => element),
        nothing);

    /** Shows what has all the words of the search, with its sections open. Without a filter, they go back to how they were */
    function filter() {
        const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
        const isFiltered = onlyChanged || words.length > 0;
        changedButton.setAttribute('aria-pressed', String(onlyChanged));
        changedButton.classList.toggle('ara-pressed', onlyChanged);
        for (const section of sections) {
            const visible = section.rows.filter((row) => {
                const isVisible = words.every(word => row.text.includes(word)) && (!onlyChanged || store.isOverridden(row.path));
                row.element.hidden = !isVisible;
                return isVisible;
            });
            section.element.hidden = visible.length === 0;
            if (isFiltered) {
                section.wasOpen ??= section.element.open;
                section.element.open = true;
            } else if (section.wasOpen !== null) {
                section.element.open = section.wasOpen;
                section.wasOpen = null;
            }
        }
        advancedTitle.hidden = sections.every(({ advanced, element }) => !advanced || element.hidden);
        const isEmpty = sections.every(({ element }) => element.hidden);
        nothing.hidden = !isEmpty;
        nothing.textContent = words.length ? 'No setting has these words.' : 'You didn\'t change any setting.';
    }

    /** Shows the setting that an undo changed, it can be in a closed section */
    function reveal(path) {
        const row = rows.get(JSON.stringify(path));
        if (!row || form.hidden || row.element.hidden) {
            return;
        }
        row.element.closest('details').open = true;
        row.element.scrollIntoView({ block: 'nearest' });
        row.element.classList.remove('ara-flash');
        void row.element.offsetWidth;
        row.element.classList.add('ara-flash');
    }

    // # JSON

    let isComplete = false;
    let shownText = '';
    const toText = (overrides) => JSON.stringify(isComplete ? mergeConfig(overrides, store.defaults) : overrides, null, 2);
    const area = make('textarea', { className: 'text_pole ara-json', spellcheck: false, attributes: { 'aria-label': 'Settings as JSON' }, on: { input: () => updateInfo() } });
    const info = make('small', { className: 'ara-json-info', attributes: { 'aria-live': 'polite' } });
    const explanation = make('small', { className: 'ara-help' });
    const isTextEdited = () => area.value !== shownText;

    /** What is written, or why it can't be used */
    function readText() {
        const config = parseConfigText(area.value);
        const problems = findProblems(config, store.defaults);
        if (problems.length) {
            throw new Error(problems.slice(0, 3).join('. '));
        }
        return config;
    }

    function updateInfo() {
        let text = '';
        let isWrong = false;
        let isReady = false;
        try {
            const config = readText();
            const changes = store.compare(config);
            isReady = changes.length > 0;
            if (isReady) {
                const names = changes.slice(0, 4).map(getLabel).join(', ');
                text = `Applying it changes ${changes.length === 1 ? '1 setting' : `${changes.length} settings`}: ${names}${changes.length > 4 ? '…' : '.'}`;
            } else {
                text = isTextEdited() ? 'It\'s the same as your settings.' : '';
            }
            const missing = isComplete ? listSettings(store.defaults).filter(([path]) => getSetting(config, path) === undefined).length : 0;
            if (missing) {
                text += ` ${missing === 1 ? '1 setting isn\'t' : `${missing} settings aren't`} in the text, so the default is used.`;
            }
        } catch (error) {
            text = error.message;
            isWrong = true;
        }
        info.textContent = text;
        info.classList.toggle('ara-error', isWrong);
        setDisabled(applyButton, !isReady);
        setDisabled(discardButton, !isTextEdited());
    }

    function showText() {
        shownText = toText(store.overrides);
        area.value = shownText;
        updateInfo();
    }

    /** What was written and not applied is kept, in the other form */
    function setComplete(value) {
        let edited = null;
        if (isTextEdited()) {
            try {
                edited = getOverrides(readText(), store.defaults);
            } catch {
                updateInfo();
                return;
            }
        }
        isComplete = value;
        for (const [element, isPressed] of [[overridesButton, !isComplete], [completeButton, isComplete]]) {
            element.setAttribute('aria-pressed', String(isPressed));
            element.classList.toggle('ara-pressed', isPressed);
        }
        explanation.textContent = isComplete
            ? 'All the settings, also the ones you didn\'t change. To keep a copy of everything, or to see what exists.'
            : 'Only what you changed. To share it or to use it with a newer version, where the other settings get the new defaults.';
        showText();
        if (edited) {
            area.value = toText(edited);
            updateInfo();
        }
    }

    const overridesButton = button('fa-pen', 'Overrides only', 'Only the settings that you changed', () => setComplete(false));
    const completeButton = button('fa-list', 'Complete', 'All the settings', () => setComplete(true));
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
                    updateInfo();
                    showStatus(`${file.name} was loaded. Nothing changes until you click Apply`);
                }
            },
        },
    });
    const json = make('div', { className: 'ara-json-view', hidden: true },
        make('div', { className: 'ara-toolbar' }, overridesButton, completeButton),
        explanation,
        area,
        info,
        make('div', { className: 'ara-toolbar' },
            applyButton,
            discardButton,
            button('fa-copy', 'Copy', 'Copy the text', async () => {
                await copyText(area.value);
                showStatus('Copied');
            }),
            button('fa-file-export', 'Export', 'Download the text as a file', () => download(area.value, `rpg-settings-${isComplete ? 'complete' : 'overrides'}.json`, 'application/json')),
            button('fa-file-import', 'Import', 'Load a file here, of either kind', () => fileInput.click()),
            fileInput,
            getOldText() ? button('fa-clock-rotate-left', 'Old config', 'Download your config as it was before this version, with its comments', () => download(getOldText(), 'rpg-settings-old.txt', 'text/plain')) : null));

    // # Both

    const undoButton = button('fa-reply', '', '', () => store.undo());
    const redoButton = button('fa-share', '', '', () => store.redo());
    const resetAllButton = button('fa-rotate-left', 'Reset all', 'All the settings go back to the default. It can be undone', () => store.replace({}, 'Reset all'));
    const status = make('small', { className: 'ara-status', attributes: { 'aria-live': 'polite' } });
    const viewButton = button('fa-code', 'JSON', 'Edit, import and export the settings as JSON', () => {
        form.hidden = !form.hidden;
        json.hidden = !form.hidden;
        viewButton.classList.toggle('ara-pressed', form.hidden);
        viewButton.setAttribute('aria-pressed', String(form.hidden));
    });
    root.tabIndex = -1;
    root.replaceChildren(make('div', { className: 'ara-toolbar ara-toolbar-main' }, undoButton, redoButton, resetAllButton, viewButton, status), form, json);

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

    function update(change = null) {
        const hadFocus = root.contains(document.activeElement);
        // Before, or a JSON that is being written would look like the settings
        const wasTextEdited = isTextEdited();
        updateOthers();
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
        const total = listSettings(store.overrides).length;
        changedCount.textContent = `Changed (${total})`;
        setDisabled(undoButton, !store.undoLabel);
        undoButton.title = store.undoLabel ? `Undo: ${store.undoLabel} (Ctrl+Z)` : 'Nothing to undo';
        setDisabled(redoButton, !store.redoLabel);
        redoButton.title = store.redoLabel ? `Redo: ${store.redoLabel} (Ctrl+Y)` : 'Nothing to redo';
        setDisabled(resetAllButton, total === 0);
        filter();
        if (wasTextEdited) {
            shownText = toText(store.overrides);
            updateInfo();
        } else {
            showText();
        }
        if (change) {
            showStatus(`${{ undo: 'Undone', redo: 'Done again' }[change.type] ?? 'Saved'}: ${change.label}`);
            if (change.type !== 'change' && change.path) {
                reveal(change.path);
            }
        }
        if (hadFocus && !root.contains(document.activeElement)) {
            root.focus({ preventScroll: true });
        }
    }

    setComplete(false);
    update();
    return { update };
}
