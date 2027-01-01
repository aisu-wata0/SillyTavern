/** The client of the Absolute RPG Adventure game server. This is what SillyTavern uses of it, with `turnStart` of `turn.js` */
import { hljs } from '../../lib.js';
import { captureInit } from './capture.js';
import { choicesInit } from './choices.js';
import { logError, toastShow } from './log.js';
import { loginInit } from './login.js';
import { ARA_initPanel } from './panel.js';
import { cardCheckOpen, configGet, configInit, configLoad, rpgIsOn } from './player-config.js';
import { replyGetLast, replySave } from './reply-save.js';
import { initResultBlocks } from './result-blocks.js';
import { serverRequest } from './server.js';
import { initSheetView, updateSettings } from './sheet-view.js';
import { sheetDraw } from './sheet-html.js';
import { summariesInit } from './summaries.js';
import { votingInit } from './voting.js';
import { getCurrentChatId } from '../../script.js';

export { cardImported, configGetSaved } from './player-config.js';

let isReady = false;

const chatRequest = (path) => (body) => serverRequest(path, body, { chat_id: getCurrentChatId() });

function init() {
    // The line breaks of a message are `<br>`, which the highlighter would lose
    hljs.addPlugin({ 'before:highlightElement': ({ el }) => { el.textContent = el.innerText; } });
    initResultBlocks({ isEnabled: () => rpgIsOn() && configGet().ui.resultsDecorate });
    configInit();
    ARA_initPanel({ getServerUrl: () => configGet().url });
    initSheetView({
        render: sheetDraw,
        getSettings: () => ({ ...configGet().ui, isOn: rpgIsOn() }),
        requestHistory: chatRequest('/sheetHistory'),
        requestEdit: chatRequest('/statEdit'),
        getReply: replyGetLast,
        saveReply: replySave,
    });
    summariesInit();
    captureInit();
    choicesInit();
    votingInit();
    // After SillyTavern saved it
    document.querySelector('#absoluteRPGAdventure').addEventListener('input', () => setTimeout(() => {
        updateSettings();
        cardCheckOpen();
    }));
    loginInit();
}

/** When SillyTavern loaded its settings, before it opens a chat. A problem here can't stop SillyTavern */
export function rpgLoad(settings) {
    try {
        configLoad(settings.AbsoluteRPGAdventure);
        if (!isReady) {
            isReady = true;
            init();
        }
    } catch (error) {
        logError('The RPG can\'t start', error);
        toastShow('error', 'The RPG can\'t start, see the console of the browser');
    }
}
