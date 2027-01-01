/**
 * Colors for the results in the replies, like "Gold: +5 (50 -> 55)". Only the elements that show the message change, never
 * the message. The text of the block stays the same too, so copying it gives what the AI wrote.
 */
import { hljs } from '../../lib.js';

const NUMBER = '\\d+(?:[.,]\\d+)*(?:\\s*/\\s*\\d+(?:[.,]\\d+)*)?%?';
/** The parts of a line that have their own color. The total that the game adds comes first, or its numbers would be found alone */
const PARTS = new RegExp([
    `(?<total>\\(\\s*-?${NUMBER}\\s*->\\s*-?${NUMBER}\\s*\\))`,
    `(?<plus>(?<![\\p{L}\\d)])\\+\\s*${NUMBER}(?:\\s*(?:XP|EXP)\\b)?)`,
    `(?<minus>(?<![\\p{L}\\d)])[-\\u2212]\\s*${NUMBER}(?:\\s*(?:XP|EXP)\\b)?)`,
    `(?<number>(?<![\\p{L}\\d-])${NUMBER})`,
].join('|'), 'giu');
const GOOD = /\b(?:quest|mission|challenge)s?\b.*\b(?:complete|completed|finished)\b|\blevel(?:l?ed)? up\b|\b(?:skill|ability|class)\b.*\b(?:unlocked|learned|gained)\b|\bnew skill\b/i;
const NEWS = /\b(?:quest|mission|challenge)s?\b.*\b(?:received|progress|started|new|available)\b/i;

/** Each line as `{ tone, parts: [{ type, text }] }`. All the texts together are the line again */
export function readLines(text) {
    return text.split('\n').map((line) => {
        const parts = [];
        const add = (type, part) => part && parts.push({ type, text: part });
        // The name goes until the first ":" or "=", if there isn't a number before it
        const end = line.search(/[:=\d+]/);
        const before = /[:=]/.test(line[end] ?? '') ? line.slice(0, end).trimEnd() : '';
        const name = /\p{L}/u.test(before) ? before : '';
        add('name', name);
        let at = name.length;
        for (const match of line.slice(name.length).matchAll(PARTS)) {
            const start = name.length + match.index;
            add('text', line.slice(at, start));
            add(Object.entries(match.groups).find(([, value]) => value !== undefined)[0], match[0]);
            at = start + match[0].length;
        }
        add('text', line.slice(at));
        return { tone: GOOD.test(line) ? 'good' : NEWS.test(line) ? 'news' : '', parts };
    });
}

/** Results are short, and something huge would only make the chat slow */
const TEXT_MAX = 20000;

/** A block of code isn't a result: the AI said its language, or it has lines that only code has */
export const isResult = (text, language) => (!language || /^(?:te?xt|plain(?:text)?|results?|game|rpg|stats?|yaml|diff|md|markdown)$/i.test(language))
    && text.length < TEXT_MAX
    && /\p{L}/u.test(text)
    && !/[;{}]\s*$|^\s*(?:<\/?\w+|#include\b|import\s|def\s|function\b)/m.test(text);

let isEnabled = () => true;
/** The language that the AI wrote, before the highlighter guesses one */
const languages = new WeakMap();

function decorate(element) {
    // The name that showdown adds. What is guessed isn't there yet
    const text = element.textContent;
    if (!element.closest('.mes:not([is_user="true"]) .mes_text') || !isEnabled() || !isResult(text, languages.get(element))) {
        return;
    }
    element.replaceChildren(...readLines(text).flatMap(({ tone, parts }, i) => {
        const line = document.createElement('span');
        line.className = `ara-line ${tone && `ara-line-${tone}`}`.trim();
        line.append(...parts.map(({ type, text: content }) => {
            if (type === 'text') {
                return content;
            }
            const part = document.createElement('span');
            part.className = `ara-part-${type}`;
            part.textContent = content;
            return part;
        }));
        return i ? ['\n', line] : [line];
    }));
    element.classList.add('ara-results');
}

/** The colors of the messages that are already shown, after the setting changes */
export function updateResultBlocks() {
    for (const element of document.querySelectorAll('#chat .mes_text pre code')) {
        if (element.classList.contains('ara-results') === isEnabled()) {
            continue;
        }
        const copyButton = element.querySelector('.code-copy');
        copyButton?.remove();
        const language = languages.get(element);
        element.className = language ? `language-${language}` : '';
        delete element.dataset.highlighted;
        hljs.highlightElement(element);
        if (copyButton) {
            element.append(copyButton);
        }
    }
}

export function initResultBlocks(options) {
    isEnabled = options.isEnabled;
    hljs.addPlugin({
        'before:highlightElement': ({ el }) => {
            languages.set(el, /(?:^|\s)(?:custom-)?language-([\w+#-]+)/.exec(el.className)?.[1]);
        },
        'after:highlightElement': ({ el }) => decorate(el),
    });
}
