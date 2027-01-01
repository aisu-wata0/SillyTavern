/** The small sheet over the message box: the main stats, and how full the context is */
import { createContextMeter } from './context-meter.js';
import { make } from './dom.js';
import { getMainNumbers } from './sheet-data.js';

/** `onClick` opens the whole sheet */
export function createMiniSheet({ onClick }) {
    const element = make('button', { id: 'ara-mini', type: 'button', hidden: true, title: 'Open the sheet', on: { click: onClick } });
    document.querySelector('#form_sheld').prepend(element);
    const createStat = ({ label, value, max }) => {
        const stat = make('span', { className: 'ara-mini-stat' }, `${label} `, make('b', { textContent: max === undefined ? value : `${value}/${max}` }));
        if (max > 0) {
            const bar = make('span', { className: 'ara-bar' }, make('span'));
            const part = Math.min(1, Math.max(0, value / max));
            bar.firstChild.style.width = `${part * 100}%`;
            stat.classList.toggle('ara-low', part <= 0.25);
            stat.append(bar);
        }
        return stat;
    };
    return {
        update: (game, { sheetMini, sheetMiniStats, contextMeter }) => {
            const parts = game && sheetMini ? [...getMainNumbers(game.sheet, sheetMiniStats).map(createStat), contextMeter && createContextMeter(game.context, { isSmall: true })].filter(Boolean) : [];
            element.hidden = parts.length === 0;
            element.replaceChildren(...parts);
        },
    };
}
