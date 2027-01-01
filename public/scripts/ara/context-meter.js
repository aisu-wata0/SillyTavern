/** How full the context is. The numbers are of the last message that was sent, see `contextInfo.js` of the game server */
import { make } from './dom.js';

const count = (number, name) => `${number.toLocaleString()} ${name}${number === 1 ? '' : 's'}`;

/** `{ percent, short, text }`, or null without numbers */
export function describeContext(context) {
    if (!context?.limit) {
        return null;
    }
    const { tokens, limit, messages, messagesSummarized, messagesLeftOut, hasSummaries, turns } = context;
    const next = hasSummaries ? 'the next summary' : 'old messages are left out';
    const until = turns === null ? '' : turns === 0
        ? (hasSummaries ? 'The next summary is almost needed.' : messagesLeftOut ? 'Each new message leaves an old one out.' : 'Old messages are almost left out.')
        : `About ${count(turns, 'turn')} until ${next}.`;
    const covered = messagesSummarized ? `${count(messagesSummarized, 'message')} of ${messages} ${messagesSummarized === 1 ? 'is' : 'are'} in the summary.` : messagesLeftOut ? `${count(messagesLeftOut, 'message')} of ${messages} ${messagesLeftOut === 1 ? 'is' : 'are'} left out, the AI doesn't know them.` : `All ${count(messages, 'message')} are in the prompt.`;
    return {
        percent: Math.min(100, Math.round(tokens / limit * 100)),
        short: turns === null ? '' : turns === 0 ? (hasSummaries ? 'summary soon' : 'full') : count(turns, 'turn'),
        text: [`The last prompt used ${tokens.toLocaleString()} of ${limit.toLocaleString()} tokens.`, covered, until].filter(Boolean).join(' '),
        isLow: turns !== null && turns < 2,
    };
}

export function createContextMeter(context, { isSmall = false } = {}) {
    const info = describeContext(context);
    if (!info) {
        return null;
    }
    const bar = make('span', { className: 'ara-bar', attributes: { role: 'meter', 'aria-label': 'Context', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': info.percent } }, make('span'));
    bar.firstChild.style.width = `${info.percent}%`;
    return isSmall
        ? make('span', { className: `ara-mini-stat ara-mini-context${info.isLow ? ' ara-low' : ''}`, title: info.text }, 'Context ', make('b', { textContent: info.short || `${info.percent}%` }), bar)
        : make('div', { className: 'ara-context' }, make('b', { textContent: `Context: ${info.percent}%` }), bar, make('small', { textContent: info.text }));
}
