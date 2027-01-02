/**
 * Shows the results in JSON of the replies as a list of events, in the place of their block of code. Only the elements that show the message
 * change, never the message. `results-style.js` has how they look.
 */
import { DOMPurify, hljs } from '../../lib.js';
import { icon, make } from './dom.js';
import { LANGUAGE, resultsRead } from './results-json.js';
import { correctionGetShown, designComplete, eventGetShown, templateFill } from './results-style.js';

/** The card can be of anyone, as in the sheets. Forms and styles of the whole page aren't accepted */
const htmlSanitize = (html) => DOMPurify.sanitize(html, { FORBID_TAGS: ['style', 'form'] });
const isIconName = (name) => /^fa-[\w-]+$/.test(name);

const iconCreate = (name, className) => {
    const element = make('span', { className, attributes: { 'aria-hidden': 'true' } });
    element.append(isIconName(name) ? icon(name) : name);
    return element;
};

function stylesSet(element, styles) {
    for (const [name, value] of Object.entries(styles)) {
        if (value !== '' && value !== undefined) {
            element.style.setProperty(name, value);
        }
    }
}

/** From HTML with values, where the ones of `html` are elements */
function templateSet(element, template, values, elements) {
    element.innerHTML = htmlSanitize(templateFill(template, values, Object.fromEntries(Object.entries(elements).map(([name, part]) => [name, part ? part.outerHTML : '']))));
}

function eventCreate(shown) {
    const { style, tone, color, label, value, total, reason, percent } = shown;
    const element = make('li', { className: `ara-event ara-event-${tone}`, dataset: { border: style.borderSide } });
    stylesSet(element, {
        '--ara-color': color, '--ara-event-background': style.background, '--ara-event-text': style.textColor,
        '--ara-event-border': `${style.borderWidth}px`, '--ara-event-radius': `${style.radius}px`, '--ara-event-padding': `${style.padding}px`,
    });
    const iconElement = shown.icon ? iconCreate(shown.icon, 'ara-event-icon') : null;
    if (style.html) {
        element.classList.add('ara-event-own');
        templateSet(element, style.html, { ...shown, color }, { icon: iconElement });
        return element;
    }
    element.append(...[
        iconElement,
        make('span', { className: 'ara-event-label', textContent: label }),
        make('span', { className: `ara-event-value${style.bold ? ' ara-bold' : ''}`, textContent: value }),
        style.showTotal && total ? make('span', { className: 'ara-event-total', textContent: total }) : null,
        style.showReason && reason ? make('span', { className: 'ara-event-reason', textContent: reason }) : null,
    ].filter(Boolean));
    if (style.showBar && percent !== '') {
        const bar = make('span', { className: 'ara-event-bar' }, make('span'));
        bar.firstChild.style.width = `${percent}%`;
        element.append(bar);
    }
    return element;
}

/**
 * The element of a block of results.
 * @param {{ events: object[], corrections: string[] }} results From `resultsRead`
 * @param {object} design See `results-style.js`
 */
export function resultsCreate({ events, corrections }, design) {
    const complete = designComplete(design);
    const { block } = complete;
    const shown = [...events.map(event => eventGetShown(event, complete)), ...corrections.map(line => correctionGetShown(line, complete))].filter(Boolean);
    const root = make('div', { className: 'ara-results-view', dataset: { layout: block.layout, effect: block.effect, font: block.font } });
    if (shown.length === 0 && (events.length + corrections.length > 0 || !block.textEmpty)) {
        root.hidden = true;
        return root;
    }
    stylesSet(root, {
        '--ara-size': `${block.size / 100}em`, '--ara-gap': `${block.gap}px`, '--ara-padding': `${block.padding}px`, '--ara-radius': `${block.radius}px`,
        '--ara-border': `${block.borderWidth}px`, '--ara-border-color': block.borderColor, '--ara-background': block.background, '--ara-text': block.textColor, '--ara-title': block.titleColor,
    });
    const list = shown.length > 0 ? make('ul', { className: 'ara-events' }, ...shown.map(eventCreate)) : make('div', { className: 'ara-events-empty', textContent: block.textEmpty });
    if (block.html) {
        root.classList.add('ara-results-own');
        templateSet(root, block.html, { title: block.title }, { events: list });
    } else if (block.collapse !== 'none') {
        root.append(make('details', { open: block.collapse === 'open' }, make('summary', { className: 'ara-results-title', textContent: block.title || `Results (${shown.length})` }), list));
    } else {
        root.append(...[block.title ? make('div', { className: 'ara-results-title', textContent: block.title }) : null, list].filter(Boolean));
    }
    return root;
}

/** What the player can do next. `choices.js` sends the one that's clicked, as the ones that a card writes in HTML */
const choicesCreate = (choices) => make('div', { className: 'custom-RPG-choices ara-choices' },
    ...choices.map(text => make('button', { type: 'button', className: 'custom-RPG-choice-option', textContent: text })));

/** After "continue" a message can have more than one group. The others were for the middle of it */
function choicesKeepLast(message) {
    const groups = [...message.querySelectorAll('.ara-choices')];
    groups.slice(0, -1).forEach(group => group.remove());
}

// # In the messages

/** The design of the open chat */
let designGet = () => ({});
/** The JSON of each block, and the elements that show it */
const drawn = new Map();

function draw(code) {
    const pre = code.closest('pre');
    if (!pre || !code.closest('.mes_text')) {
        return;
    }
    const text = drawn.get(code)?.text ?? code.textContent;
    const results = resultsRead(text);
    drawn.get(code)?.elements.forEach(element => element.remove());
    pre.classList.toggle('ara-drawn', Boolean(results));
    // What can't be read is shown as it is
    pre.classList.toggle('ara-unread', !results);
    const elements = results ? [resultsCreate(results, designGet()), ...(results.choices.length > 0 ? [choicesCreate(results.choices)] : [])] : [];
    pre.after(...elements);
    choicesKeepLast(code.closest('.mes_text'));
    drawn.set(code, { text, elements });
}

/** The design changed, or another chat has its own */
export function resultsViewUpdate() {
    for (const code of drawn.keys()) {
        if (code.isConnected) {
            draw(code);
        } else {
            drawn.delete(code);
        }
    }
}

export function resultsViewInit(options) {
    designGet = options.designGet;
    // The highlighter ignores a language that it doesn't know, with a warning each time
    hljs.registerLanguage(LANGUAGE, () => ({ name: 'Results', contains: [] }));
    hljs.addPlugin({
        'after:highlightElement': ({ el }) => {
            if (new RegExp(`(?:^|\\s)(?:custom-)?language-${LANGUAGE}(?:\\s|$)`).test(el.className)) {
                draw(el);
            }
        },
    });
}
