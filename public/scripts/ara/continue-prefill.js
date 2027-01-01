/** If the prefill of the player is used in "continue". It's a setting, and the player can be asked each time */
import { stopGeneration, substituteParams } from '../../script.js';
import { oai_settings } from '../openai.js';
import { Popup, POPUP_RESULT, POPUP_TYPE } from '../popup.js';
import { make } from './dom.js';
import { configGet, configSet, settingOpen } from './player-config.js';

const PATH = ['ui', 'continuePrefill'];
const RESULT_WITHOUT = 2;
const SHOWN_MAX = 300;

/** What `continuePrefillTake` needs to know about the settings of SillyTavern */
export const continueGetOptions = (shown) => ({
    shown,
    hasNudge: !oai_settings.continue_prefill,
    // The messages don't say which prompt they were
    texts: (oai_settings.prompts ?? []).filter(({ role, content }) => role === 'assistant' && content).map(({ content }) => substituteParams(content)),
    ofClaude: substituteParams(oai_settings.assistant_prefill ?? ''),
});

/** The question. Returns if it's used, or null when the player stops */
async function prefillAsk(text, signal) {
    let isToSettings = false;
    const check = make('input', { type: 'checkbox' });
    const link = make('a', { href: '#', textContent: 'Open this setting', title: 'Stops this "continue", and opens the setting in the RPG panel' });
    const content = make('div', { className: 'ara-prefill-question' },
        make('h3', { textContent: 'Use the prefill to continue?' }),
        make('p', { textContent: 'The AI goes on after the last thing that it reads. With the prefill, that\'s this text and not the end of the message:' }),
        make('blockquote', { textContent: text.length > SHOWN_MAX ? `${text.slice(0, SHOWN_MAX)}…` : text }),
        make('label', { className: 'checkbox_label' }, check, make('span', { textContent: 'Do not ask again' })),
        link);
    const popup = new Popup(content, POPUP_TYPE.CONFIRM, '', {
        okButton: 'Use it', cancelButton: 'Stop', customButtons: [{ text: 'Continue without it', result: RESULT_WITHOUT }], defaultResult: RESULT_WITHOUT,
    });
    link.addEventListener('click', (event) => {
        event.preventDefault();
        isToSettings = true;
        popup.completeCancelled();
    });
    const close = () => popup.completeCancelled();
    signal.addEventListener('abort', close, { once: true });
    const result = await popup.show().finally(() => signal.removeEventListener('abort', close));
    if (isToSettings) {
        settingOpen(PATH);
    }
    if (result !== POPUP_RESULT.AFFIRMATIVE && result !== RESULT_WITHOUT) {
        return null;
    }
    const isUsed = result === POPUP_RESULT.AFFIRMATIVE;
    if (check.checked) {
        configSet(PATH, isUsed ? 'use' : 'skip', 'Use the prefill in "continue"');
    }
    return isUsed;
}

/** If this prefill is used now. When the player stops, it fails with the reason of the stop button */
export async function continuePrefillIsUsed(text, signal) {
    const setting = configGet().ui.continuePrefill;
    if (setting === 'use' || setting === 'skip') {
        return setting === 'use';
    }
    const answer = await prefillAsk(text, signal);
    if (answer === null) {
        if (!signal.aborted) {
            stopGeneration();
        }
        throw signal.reason ?? new Error('Stopped');
    }
    return answer;
}
