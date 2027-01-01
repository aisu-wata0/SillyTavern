/** Draws the text of a sheet: Markdown with the HTML of the card, which can be of anyone */
import { DOMPurify, hljs, showdown } from '../../lib.js';
import { logError } from './log.js';
import { noticeShow } from './notices.js';

let converter = null;

const converterGet = () => converter ??= new showdown.Converter({
    emoji: true,
    underline: true,
    tables: true,
    parseImgDimensions: true,
    simpleLineBreaks: true,
    literalMidWordUnderscores: true,
    moreStyling: true,
    strikethrough: true,
});

/** Cards can put anything in the sheet. Colors and layout stay, but not what runs code, changes the rest of the page or sends forms */
const htmlSanitize = (html) => DOMPurify.sanitize(html, { FORBID_TAGS: ['style', 'form'] });

/**
 * The sheets have their own layout, so paragraphs would only leave holes in it, and cards have `<br>` that were never shown.
 * The line breaks of Markdown are written as `<br />`, and stay.
 */
export const sheetGetHtml = (text) => htmlSanitize(`<div>\n${converterGet().makeHtml(text).replace(/<\/?p>|<br>/gi, '')}\n</div>`);

function codeAddCopyButton(element) {
    const copyButton = document.createElement('i');
    copyButton.className = 'fa-solid fa-copy code-copy';
    copyButton.title = 'Copy code';
    const text = element.innerText;
    copyButton.addEventListener('pointerup', async () => {
        await navigator.clipboard.writeText(text);
        noticeShow('info', 'Copied!', { timeOut: 1000, isKept: false });
    });
    element.append(copyButton);
}

/** Shows the text of a sheet in an element */
export function sheetDraw(element, text) {
    try {
        element.innerHTML = sheetGetHtml(text);
        for (const code of element.querySelectorAll('code')) {
            hljs.highlightElement(code);
            if (navigator.clipboard) {
                codeAddCopyButton(code);
            }
        }
    } catch (error) {
        logError('The sheet can\'t be drawn, so it\'s shown as text', error);
        element.textContent = text;
    }
}
