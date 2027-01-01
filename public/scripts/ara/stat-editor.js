/**
 * Corrects stats by hand. The sheet is always made from the replies, so the game server writes a line of results in the last one, like
 * "Gold = 40". It checks that only what was asked for changes.
 */
import { button, make, setDisabled } from './dom.js';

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

    function createField({ id, label, kind, value, max }) {
        const isText = kind === 'text';
        const createInput = (start, name) => make('input', {
            type: isText ? 'text' : 'number', step: 'any', value: start, className: 'text_pole', attributes: { 'aria-label': name }, on: {
                input: () => setBusy(false),
                keydown: (event) => {
                    if (event.key === 'Enter' && !event.isComposing) {
                        save();
                    }
                },
            },
        });
        const input = createInput(value, label);
        const maxInput = kind === 'number_max' ? createInput(max, `${label}, maximum`) : null;
        const read = (from) => isText ? from.value.trim() : from.valueAsNumber;
        const row = make('div', { className: `ara-stat${isText ? ' ara-stat-text' : ''}` }, make('span', { textContent: label }), input, maxInput && '/', maxInput);
        inputs.push({
            id, row, input,
            isChanged: () => read(input) !== value || (maxInput !== null && read(maxInput) !== max),
            isValid: () => [input, maxInput].filter(Boolean).every(from => isText ? read(from) !== '' : Number.isFinite(read(from))),
            read: () => ({ id, value: read(input), ...(maxInput && { max: read(maxInput) }) }),
        });
        return row;
    }

    function showStats({ stats = [], notEditable = [] }) {
        inputs = [];
        const groups = Map.groupBy ? Map.groupBy(stats, ({ group }) => group ?? '') : stats.reduce((map, stat) => map.set(stat.group ?? '', [...(map.get(stat.group ?? '') ?? []), stat]), new Map());
        fields.replaceChildren(...[...groups].flatMap(([group, list]) => [group && make('h4', { textContent: group }), ...list.map(createField)]).filter(Boolean));
        others.hidden = notEditable.length === 0;
        others.replaceChildren(make('summary', { textContent: `Can't be corrected here (${notEditable.length})` }), make('ul', {}, ...notEditable.map(({ label, reason }) => make('li', {}, make('b', { textContent: label }), `: ${reason}`))));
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
            const answer = await request({ lastReply: reply.text });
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
            const answer = await request({ lastReply: reply.text, edits: changed.map(({ read }) => read()) });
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
