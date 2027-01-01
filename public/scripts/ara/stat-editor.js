/**
 * Corrects stats by hand. The sheet is always made from the replies, so the game server writes a line of results in the last one, like
 * "Gold = 40". It checks that only what was asked for changes.
 */
import { button, make, setDisabled, setPressed } from './dom.js';

/**
 * @param {object} options
 * @param {() => { id: number, text: string }?} options.getReply The last reply of the AI
 * @param {(body: object) => Promise<object>} options.request Asks the game server
 * @param {(reply: object, text: string, game: object?) => Promise<void>} options.saveReply Changes the message. It fails if it isn't the same anymore
 */
export function createStatEditor({ getGame, getReply, request, saveReply }) {
    const element = make('div', { className: 'ara-tool' });
    const message = make('div', { className: 'ara-tool-message', attributes: { role: 'status' } });
    const fields = make('div', { className: 'ara-stats' });
    const saveButton = button('fa-check', 'Write it in the last reply', 'Adds a line of results to the last reply of the AI', () => save());
    const undoButton = button('fa-reply', 'Undo', 'Put the reply back as it was before the correction', () => undo());
    const others = make('details', { className: 'ara-time-table' });
    element.append(
        make('small', { className: 'ara-help', textContent: 'Correct what the AI got wrong. It becomes a line in the results of its last reply, so the AI knows it too.' }),
        message, fields, make('div', { className: 'ara-toolbar' }, saveButton, undoButton), others);
    let reply = null;
    let inputs = [];
    let isBusy = false;
    /** To undo the last correction */
    let previous = null;
    let lastOpen = 0;

    const say = (text, isError = false) => {
        message.textContent = text;
        message.classList.toggle('ara-error', isError);
    };
    const setBusy = (value) => {
        isBusy = value;
        setDisabled(saveButton, isBusy || inputs.every(({ isChanged }) => !isChanged()));
        undoButton.hidden = !previous;
    };

    const onEnter = (event) => {
        if (event.key === 'Enter' && !event.isComposing) {
            save();
        }
    };
    const createInput = (type, value, name, options = {}) => make('input', {
        type, value, className: 'text_pole', ...options,
        attributes: { 'aria-label': name }, on: { input: () => setBusy(false), keydown: onEnter },
    });

    /** What the player writes for each kind of stat: `{ elements, isChanged, isValid, read, className }` */
    const KINDS = {
        number: ({ label, value, max }) => {
            const input = createInput('number', value, label, { step: 'any' });
            const maxInput = max === undefined ? null : createInput('number', max, `${label}, maximum`, { step: 'any' });
            return {
                elements: [input, maxInput && '/', maxInput],
                isChanged: () => input.valueAsNumber !== value || (maxInput !== null && maxInput.valueAsNumber !== max),
                isValid: () => [input, maxInput].every(from => !from || Number.isFinite(from.valueAsNumber)),
                read: () => ({ value: input.valueAsNumber, ...(maxInput && { max: maxInput.valueAsNumber }) }),
            };
        },
        text: ({ label, value }) => {
            const input = createInput('text', value, label);
            return {
                className: 'ara-stat-text',
                elements: [input],
                isChanged: () => input.value.trim() !== value,
                isValid: () => input.value.trim() !== '',
                read: () => ({ value: input.value.trim() }),
            };
        },
        /** A text in each line */
        list: ({ label, value }) => {
            const area = make('textarea', {
                className: 'text_pole', rows: Math.min(8, Math.max(2, value.length + 1)), value: value.join('\n'), title: 'One in each line',
                attributes: { 'aria-label': `${label}, one in each line` }, on: { input: () => setBusy(false) },
            });
            const getTexts = () => area.value.split('\n').filter(text => text.trim());
            const before = JSON.stringify(getTexts());
            return {
                className: 'ara-stat-list',
                elements: [area],
                isChanged: () => JSON.stringify(getTexts()) !== before,
                isValid: () => true,
                read: () => ({ value: getTexts() }),
            };
        },
        step: ({ label }) => {
            const input = createInput('text', '', `New step of ${label}`, { placeholder: 'Add a step' });
            return {
                className: 'ara-stat-step',
                elements: [input],
                isChanged: () => input.value.trim() !== '',
                isValid: () => true,
                read: () => ({ value: input.value.trim() }),
            };
        },
        complete: ({ label }) => {
            let isComplete = false;
            const toggle = button('fa-check', 'Complete', `Complete ${label}`, () => {
                isComplete = !isComplete;
                setPressed(toggle, isComplete);
                setBusy(false);
            });
            setPressed(toggle, false);
            return { elements: [toggle], isChanged: () => isComplete, isValid: () => true, read: () => ({ value: true }) };
        },
    };
    KINDS.number_max = KINDS.number;

    /** The rows of these stats. What is of the same quest goes together: its name, progress and button, and then the new step */
    function createRows(stats) {
        const rows = [];
        const quests = new Map();
        for (const stat of stats) {
            const { id, label, kind } = stat;
            const create = KINDS[kind];
            if (!create) {
                // Of a newer game server
                continue;
            }
            const { elements, className = '', ...input } = create(stat);
            const questId = /^(quests\..*)\.\w+$/.exec(id)?.[1];
            let row = quests.get(questId);
            if (!row) {
                row = make('div', { className: 'ara-stat' }, make('span', { textContent: label }));
                rows.push(row);
                if (questId) {
                    quests.set(questId, row);
                }
            }
            if (kind === 'step') {
                row = make('div', { className: 'ara-stat' });
                rows.push(row);
            }
            if (className) {
                row.classList.add(className);
            }
            row.append(...elements.filter(Boolean));
            inputs.push({ ...input, id, row, read: () => ({ id, ...input.read() }) });
        }
        return rows;
    }

    function showStats({ stats = [], statsNotEditable = [] }) {
        inputs = [];
        const groups = Map.groupBy ? Map.groupBy(stats, ({ group }) => group ?? '') : stats.reduce((map, stat) => map.set(stat.group ?? '', [...(map.get(stat.group ?? '') ?? []), stat]), new Map());
        fields.replaceChildren(...[...groups].flatMap(([group, list]) => [group && make('h4', { textContent: group }), ...createRows(list)]).filter(Boolean));
        others.hidden = statsNotEditable.length === 0;
        others.replaceChildren(make('summary', { textContent: `Can't be corrected here (${statsNotEditable.length})` }), make('ul', {}, ...statsNotEditable.map(({ label, reason }) => make('li', {}, make('b', { textContent: label }), `: ${reason}`))));
        if (stats.length === 0) {
            say('This card has no stats that can be corrected here. You can edit the results of the reply.');
        }
        setBusy(false);
    }

    /** `keepMessage` after a correction, its result is there */
    async function open({ keepMessage = false } = {}) {
        const id = ++lastOpen;
        if (!keepMessage) {
            say('Loading…');
            fields.replaceChildren();
            others.hidden = true;
            inputs = [];
            previous = null;
            setBusy(true);
        }
        reply = getReply();
        if (!reply || !getGame()) {
            say('There\'s no reply with a sheet in this chat yet.');
            return;
        }
        try {
            const answer = await request({ replyLast: reply.text });
            if (id === lastOpen) {
                if (!keepMessage) {
                    say('');
                }
                showStats(answer);
            }
        } catch (error) {
            if (id === lastOpen) {
                say(error.message, true);
            }
        }
    }

    async function save() {
        const changed = inputs.filter(({ isChanged }) => isChanged());
        if (isBusy || changed.length === 0) {
            return;
        }
        inputs.forEach(({ row }) => row.classList.remove('ara-stat-wrong'));
        const wrong = changed.find(({ isValid }) => !isValid());
        if (wrong) {
            wrong.row.classList.add('ara-stat-wrong');
            say('Write a value', true);
            return;
        }
        const id = ++lastOpen;
        setBusy(true);
        say('Writing it…');
        try {
            const game = getGame();
            const answer = await request({ replyLast: reply.text, edits: changed.map(({ read }) => read()) });
            if (id !== lastOpen) {
                return;
            }
            await saveReply(reply, answer.reply, answer.game);
            previous = { text: reply.text, game };
            reply = { ...reply, text: answer.reply };
            showStats(answer);
            say(answer.lines.length ? `Written in the last reply: ${answer.lines.join(', ')}` : 'It already had these values.');
        } catch (error) {
            inputs.find(input => input.id === error.id)?.row.classList.add('ara-stat-wrong');
            say(error.message, true);
            setBusy(false);
        }
    }

    async function undo() {
        if (isBusy || !previous) {
            return;
        }
        setBusy(true);
        try {
            await saveReply(reply, previous.text, previous.game);
            previous = null;
            say('The reply is as it was before.');
            await open({ keepMessage: true });
        } catch (error) {
            say(error.message, true);
            setBusy(false);
        }
    }

    return { element, open, close: () => { lastOpen++; } };
}
