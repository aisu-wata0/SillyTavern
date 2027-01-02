/** The client of the Absolute RPG Adventure game server. This is what SillyTavern uses of it, with `turnStart` of `turn.js` */
import { hljs } from '../../lib.js';
import { aliceHit, aliceUpdate } from './alice.js';
import { captureDownload, captureInit } from './capture.js';
import { choicesInit } from './choices.js';
import { logError } from './log.js';
import { historyInit } from './notice-history.js';
import { noticeButtonsCreate, noticeShow, noticesInit } from './notices.js';
import { loginInit } from './login.js';
import { loginGetUrl, panelInit, panelOpenServer, panelOpenTab } from './panel.js';
import { chatIdInit } from './chat-id.js';
import { cardCheckOpen, configGet, configInit, configLoad, resultsDesignGet, rpgIsOn } from './player-config.js';
import { replyGetLast, replySave } from './reply-save.js';
import { resultBlocksInit } from './result-blocks.js';
import { resultsViewInit, resultsViewUpdate } from './results-view.js';
import { serverRequest } from './server.js';
import { sheetViewInit, sheetSettingsUpdate } from './sheet-view.js';
import { sheetDraw } from './sheet-html.js';
import { summariesInit } from './summaries.js';
import { votingInit } from './voting.js';
import { getCurrentChatId } from '../../script.js';

export { cardImported, configGetSaved } from './player-config.js';
/** SillyTavern showed a notice of toastr, of this type */
export const toastShown = (type) => aliceHit(type);

let isReady = false;

const chatRequest = (path) => (body) => serverRequest(path, body, { chat_id: getCurrentChatId() });

function init() {
    // The line breaks of a message are `<br>`, which the highlighter would lose
    hljs.addPlugin({ 'before:highlightElement': ({ el }) => { el.textContent = el.innerText; } });
    noticesInit({
        login: { text: 'Log in', iconName: 'fa-right-to-bracket', run: () => { window.location.href = loginGetUrl(); } },
        server: { text: 'Check the server', iconName: 'fa-rotate', run: panelOpenServer },
        sheet: { text: 'Open the sheet', iconName: 'fa-scroll', isOfChat: true, run: () => panelOpenTab('sheet') },
        summary: { text: 'Open the summary', iconName: 'fa-book', isOfChat: true, run: () => panelOpenTab('summary') },
        capture: { text: 'Save for debugging', iconName: 'fa-bug', isOfChat: true, run: ({ started }) => captureDownload(started) },
    }, { onAdd: aliceHit });
    historyInit({ buttonsCreate: noticeButtonsCreate });
    resultBlocksInit({ isEnabled: () => rpgIsOn() && configGet().ui.resultsDecorate });
    resultsViewInit({ designGet: resultsDesignGet });
    configInit();
    chatIdInit();
    panelInit({ getServerUrl: () => configGet().url });
    sheetViewInit({
        render: sheetDraw,
        onDesign: resultsViewUpdate,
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
        sheetSettingsUpdate();
        cardCheckOpen();
        aliceUpdate(rpgIsOn());
    }));
    loginInit();
    aliceUpdate(rpgIsOn());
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
        noticeShow('error', 'The RPG can\'t start, see the console of the browser');
    }
}
