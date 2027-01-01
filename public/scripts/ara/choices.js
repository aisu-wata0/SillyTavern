/** The choices that a reply gives to the player, as `<div class="RPG-choice-option">`. SillyTavern adds "custom-" to the classes of a message */
import { isGenerating, sendTextareaMessage } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { logWarn } from './log.js';
import { configGet, rpgIsOn } from './player-config.js';

const OPTION = '.custom-RPG-choice-option';
const CHOICES = '.custom-RPG-choices';
/** For the style of the card, if it has one */
const CLASS_SELECTED = 'custom-RPG-choice-selected';
/** Where the keys already do something */
const WRITING = 'input, textarea, select, [contenteditable="true"], dialog';

/** One is being sent. SillyTavern only says that it's generating some time after */
let isSending = false;

export const choicesAreBusy = () => isSending || isGenerating();

/** In brackets, so the AI knows that it isn't something that the player says */
const choiceGetMessage = (text) => text.startsWith('[') && text.endsWith(']') ? text : `[${text}]`;

/** Sends a choice as the message of the player. What they were writing comes back when SillyTavern took the choice */
export async function choiceSend(text) {
    if (choicesAreBusy()) {
        return;
    }
    isSending = true;
    const textarea = document.querySelector('#send_textarea');
    const draft = textarea.value;
    const message = choiceGetMessage(text.trim());
    const draftRestore = () => {
        eventSource.removeListener(event_types.MESSAGE_SENT, draftRestore);
        // Unless they wrote something else
        if (draft && ['', message].includes(textarea.value)) {
            textarea.value = draft;
            textarea.dispatchEvent(new Event('input', { bubbles: true }));
        }
    };
    eventSource.on(event_types.MESSAGE_SENT, draftRestore);
    textarea.value = message;
    try {
        await sendTextareaMessage();
    } catch (error) {
        logWarn('The choice failed', error);
    } finally {
        isSending = false;
        draftRestore();
    }
}

function onClick({ target }) {
    const option = target.closest?.(`#chat ${OPTION}`);
    if (!option || choicesAreBusy()) {
        return;
    }
    option.classList.add(CLASS_SELECTED);
    choiceSend(option.textContent);
}

/** The keys 1 to 9 click on a choice of the last message, if the player wants it and isn't writing */
function onKey(event) {
    const hasOtherUse = event.ctrlKey || event.altKey || event.metaKey || event.repeat || event.target.closest?.(WRITING) || document.querySelector('dialog[open]');
    if (!/^[1-9]$/.test(event.key) || hasOtherUse || !rpgIsOn() || !configGet().ui.choiceKeys) {
        return;
    }
    const option = document.querySelectorAll(`#chat .last_mes ${OPTION}`)[Number(event.key) - 1];
    if (option) {
        event.preventDefault();
        option.click();
    }
}

function optionsGetLast() {
    const groups = document.querySelectorAll(`#chat .last_mes ${CHOICES}`);
    return groups.length === 1 ? [...groups[0].querySelectorAll(OPTION)] : [];
}

/** Texts of the choices of the last message, if it has one group of them */
export const choicesGetLast = () => optionsGetLast().map(({ textContent }) => textContent);

/** The votes of each choice beside it, or none with null. They aren't text, so the choice that is sent doesn't have them */
export function choicesShowVotes(counts) {
    optionsGetLast().forEach((option, i) => {
        const votes = counts?.[i];
        if (votes === undefined) {
            delete option.dataset.araVotes;
        } else {
            option.dataset.araVotes = votes;
        }
    });
}

export function choicesInit() {
    document.addEventListener('click', onClick);
    document.addEventListener('keydown', onKey);
}
