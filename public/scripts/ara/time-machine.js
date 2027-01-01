/** The time machine: the sheet after any reply of the chat, and a graph of one of its stats */
import { icon, button, make } from './dom.js';
import { changeFormat, numbersGetMain, numbersGet, skillLevelsGet } from './sheet-data.js';

const SVG = 'http://www.w3.org/2000/svg';
const HEIGHT = 120;
const PADDING = { top: 12, right: 8, bottom: 8, left: 44 };

function svgCreate(tag, attributes, text = '') {
    const element = document.createElementNS(SVG, tag);
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, String(value)));
    element.textContent = text;
    return element;
}

/** Everything of a past sheet that can be in the graph */
const getAll = (sheet) => [...numbersGet(sheet), ...skillLevelsGet(sheet)];
const show = (number) => String(Number(number.toPrecision(6)));

/**
 * @param {object} options
 * @param {() => object?} options.getGame The sheet that the chat has now, see `gameGetShown`
 * @param {(body: object) => Promise<object>} options.request Asks the game server
 * @param {(sheet: object?) => void} options.onShow Shows a past sheet, or the current one again with null
 */
export function timeMachineCreate({ getGame, request, onShow }) {
    const element = make('div', { className: 'ara-tool' });
    /** @type {Array<object>} What the server has, and the current one */
    let history = [];
    let at = 0;
    let statId = null;
    let lastRequest = 0;
    let timeout = null;
    const sheets = new Map();

    const position = make('output', { className: 'ara-time-position' });
    const slider = make('input', { type: 'range', min: 0, step: 1, attributes: { 'aria-label': 'Reply' }, on: { input: () => goTo(slider.valueAsNumber) } });
    const before = button('fa-chevron-left', '', 'The reply before', () => goTo(at - 1));
    const after = button('fa-chevron-right', '', 'The reply after', () => goTo(at + 1));
    const nowButton = button('fa-forward-fast', 'Now', 'Back to the current sheet', () => goTo(history.length - 1));
    const select = make('select', { className: 'text_pole', attributes: { 'aria-label': 'Stat of the graph' }, on: { change: () => { statId = select.value; draw(); } } });
    const chart = make('div', { className: 'ara-chart' });
    const message = make('small', { className: 'ara-error', attributes: { role: 'status' } });
    const table = make('tbody');
    const content = make('div', {},
        make('div', { className: 'ara-toolbar ara-time-bar' }, before, slider, after, nowButton),
        position, message,
        make('div', { className: 'ara-toolbar' }, make('span', { textContent: 'Graph of' }), select),
        chart,
        make('details', { className: 'ara-time-table' }, make('summary', { textContent: 'All the changes of this stat' }), make('table', {}, make('thead', {}, make('tr', {}, ...['Reply', 'Value', 'Change'].map(textContent => make('th', { textContent })))), table)));
    const state = make('div', { className: 'ara-empty' });
    element.append(state, content);

    const getPoint = (i) => getAll(history[i]).find(({ id }) => id === statId)?.value;

    async function goTo(index) {
        at = Math.min(Math.max(0, index), history.length - 1);
        slider.value = at;
        position.textContent = at === history.length - 1 ? `Now, after ${history.length} replies with results` : `After reply ${at + 1} of ${history.length}. This is a past sheet, nothing changes in the chat.`;
        nowButton.hidden = at === history.length - 1;
        before.disabled = at === 0;
        after.disabled = at === history.length - 1;
        draw();
        message.textContent = '';
        clearTimeout(timeout);
        const id = ++lastRequest;
        const { source } = history[at];
        if (!source) {
            onShow(null);
            return;
        }
        if (sheets.has(source)) {
            onShow(sheets.get(source));
            return;
        }
        // While the slider moves, only the last one is needed
        timeout = setTimeout(async () => {
            try {
                const { sheet } = await request({ source });
                sheets.set(source, sheet);
                if (id === lastRequest) {
                    onShow(sheet);
                }
            } catch (error) {
                if (id === lastRequest) {
                    message.textContent = error.message;
                }
            }
        }, 150);
    }

    function draw() {
        const points = history.map((_, i) => ({ i, value: getPoint(i) })).filter(({ value }) => value !== undefined);
        const changes = points.filter(({ value }, k) => k === 0 || value !== points[k - 1].value);
        table.replaceChildren(...changes.map(({ i, value }, k) => make('tr', {},
            make('td', { textContent: i + 1 }), make('td', { textContent: show(value) }), make('td', { textContent: k ? changeFormat(value - changes[k - 1].value) : '' }))));
        const width = Math.max(200, chart.clientWidth || 280);
        const low = Math.min(...points.map(({ value }) => value));
        const high = Math.max(...points.map(({ value }) => value));
        const range = high - low || 1;
        const x = (i) => PADDING.left + (width - PADDING.left - PADDING.right) * (history.length > 1 ? i / (history.length - 1) : 0.5);
        const y = (value) => PADDING.top + (HEIGHT - PADDING.top - PADDING.bottom) * (high === low ? 0.5 : 1 - (value - low) / range);
        const label = select.selectedOptions[0]?.textContent ?? '';
        const svg = svgCreate('svg', { viewBox: `0 0 ${width} ${HEIGHT}`, height: HEIGHT, role: 'img', 'aria-label': `${label}: from ${show(low)} to ${show(high)}, in ${history.length} replies` });
        for (const value of high === low ? [high] : [high, low]) {
            svg.append(svgCreate('line', { class: 'ara-chart-grid', x1: PADDING.left, x2: width - PADDING.right, y1: y(value), y2: y(value) }),
                svgCreate('text', { x: PADDING.left - 6, y: y(value) + 4, 'text-anchor': 'end' }, show(value)));
        }
        // A reply where the stat didn't exist leaves a gap
        svg.append(svgCreate('path', { class: 'ara-chart-line', d: points.map(({ i, value }, k) => `${k && points[k - 1].i === i - 1 ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value).toFixed(1)}`).join('') }));
        const marker = svgCreate('g', { class: 'ara-chart-marker' });
        svg.append(marker);
        const tooltip = make('div', { className: 'ara-chart-tooltip' });
        const mark = (i) => {
            const value = getPoint(i);
            marker.replaceChildren(svgCreate('line', { x1: x(i), x2: x(i), y1: PADDING.top, y2: HEIGHT - PADDING.bottom }), ...(value === undefined ? [] : [svgCreate('circle', { cx: x(i), cy: y(value), r: 4 })]));
            const previous = i > 0 ? getPoint(i - 1) : undefined;
            const change = value !== undefined && previous !== undefined && value !== previous ? ` (${changeFormat(value - previous)})` : '';
            tooltip.textContent = `Reply ${i + 1}: ${value === undefined ? 'none' : show(value)}${change}`;
        };
        const getIndex = (event) => {
            const box = svg.getBoundingClientRect();
            const part = ((event.clientX - box.left) / box.width * width - PADDING.left) / (width - PADDING.left - PADDING.right);
            return Math.min(history.length - 1, Math.max(0, Math.round(part * (history.length - 1))));
        };
        svg.addEventListener('pointermove', (event) => mark(getIndex(event)));
        svg.addEventListener('pointerleave', () => mark(at));
        svg.addEventListener('click', (event) => goTo(getIndex(event)));
        mark(at);
        chart.replaceChildren(tooltip, svg);
    }

    function setState(text, iconName = null) {
        state.hidden = !text;
        content.hidden = Boolean(text);
        state.replaceChildren(...[iconName && icon(iconName), ` ${text}`].filter(Boolean));
    }

    async function open() {
        setState('Loading…', 'fa-hourglass');
        const id = ++lastRequest;
        let past;
        try {
            ({ history: past } = await request({}));
        } catch (error) {
            if (id === lastRequest) {
                setState(error.message, 'fa-triangle-exclamation');
            }
            return;
        }
        if (id !== lastRequest) {
            return;
        }
        const now = getGame()?.sheet;
        // The server doesn't have the last reply yet, it can still be swiped
        history = [...past.filter(({ rounds }) => now && rounds < now.rounds), ...(now ? [now] : [])];
        if (history.length < 2) {
            setState('There are no past sheets yet. They appear after the next messages.', 'fa-clock-rotate-left');
            return;
        }
        const stats = new Map(history.flatMap(getAll).map(({ id, label }) => [id, label]));
        if (!stats.has(statId)) {
            const changed = [...stats.keys()].filter(id => new Set(history.map(sheet => getAll(sheet).find(stat => stat.id === id)?.value)).size > 1);
            statId = numbersGetMain(now).map(({ id }) => id).find(id => changed.includes(id)) ?? changed[0] ?? [...stats.keys()][0];
        }
        select.replaceChildren(...[...stats].map(([value, textContent]) => make('option', { value, textContent })));
        select.value = statId;
        slider.max = history.length - 1;
        setState('');
        goTo(history.length - 1);
    }

    return {
        element, open,
        close: () => {
            lastRequest++;
            clearTimeout(timeout);
            onShow(null);
        },
    };
}
