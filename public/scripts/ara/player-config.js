/**
 * The settings of the player: where they're loaded and saved, and who is told when they change. The layers are in `config-store.js`,
 * the form in `config-form.js`, and what goes in the file of a card in `card-settings.js`.
 */
import { characters, chat_metadata, getCurrentChatId, getRequestHeaders, saveMetadata, saveSettingsDebounced, this_chid } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { UNSET_VALUE, writeExtensionField } from '../extensions.js';
import { groups, selected_group } from '../group-chats.js';
import { Popup, POPUP_RESULT } from '../popup.js';
import { power_user } from '../power-user.js';
import { cardSettingsCreate } from './card-settings.js';
import CONFIG_DEFAULT from './config-default.js';
import { configFormCreate, settingsListCreate } from './config-form.js';
import CONFIG_OLD_DEFAULTS from './config-old-defaults.js';
import { configStoreCreate, overridesGet, isSavedAsOverrides, namesUpdate, configTextParse, toSavedText, withoutOldDefaults } from './config-store.js';
import { make } from './dom.js';
import { errorGetText, logError } from './log.js';
import { noticeShow } from './notices.js';
import { panelOpenTab, serverCheck } from './panel.js';
import { resultBlocksUpdate } from './result-blocks.js';
import { designChoose, designParse } from './results-style.js';
import { designerOpen } from './results-designer.js';
import { resultsRead } from './results-json.js';
import { resultsViewUpdate } from './results-view.js';
import { replyGetLast } from './reply-save.js';
import { gameGetShown, sheetSettingsUpdate } from './sheet-view.js';

/** Address of the game server. A player can use another one with `url` in the settings, e.g. http://127.0.0.1:31210 */
const SERVER_URL = 'https://arpg-adventure.ngrok-free.dev';
/** Old addresses of the server, which don't work anymore. They're still in the saved settings of the players */
const SERVER_URLS_OLD = ['https://aisu-wata-ara.hf.space'];

/** In the storage of the browser. The names are the ones of the first version */
const KEY_COPY = 'ARA_local.config_text';
const KEY_OLD = 'ARA_local.config_text_old';
const KEY_BROKEN = 'ARA_local.config_text_broken';
/** Where the file of a card has its settings, in `data.extensions` */
const CARD_FIELD = 'ara_settings';

/** Exists after `configInit` */
let form = null;
/** What is saved in the settings of SillyTavern, or undefined before they're loaded */
let textSaved = undefined;

const store = configStoreCreate({
    defaults: { ...CONFIG_DEFAULT, url: SERVER_URL },
    onChange: (_store, change) => configOnChange(change),
});

/** If the switch is on */
export const rpgIsOn = () => power_user.absoluteRPGAdventure;
/** What is used now: the settings of the open chat, with all the layers */
export const configGet = () => store.config;
/** Changes a setting from outside of the form, where the open chat has it */
export const configSet = (path, value, label) => store.setUsed(path, value, label);
/** Opens the panel in a setting */
export function settingOpen(path) {
    panelOpenTab('settings');
    form.open(path);
}
/** What the settings of SillyTavern save */
export const configGetSaved = () => textSaved;
/** Only what is different from the defaults. The server doesn't use what is only shown here or the votes, and another config makes it build the sheet again */
export function configGetForServer() {
    const { ui, voting, ...overrides } = store.usedOverrides;
    return overrides;
}

/** @param {object?} change See `configStoreCreate`. Without one, they were loaded or another chat was opened */
function configOnChange(change) {
    textSaved = toSavedText(store.saved);
    localStorage.setItem(KEY_COPY, textSaved);
    if (change?.isChat) {
        chat_metadata.ara_settings = store.chat;
        // At once, because another chat can be opened
        saveMetadata();
    } else if (change) {
        saveSettingsDebounced();
    }
    if (change?.type === 'mark') {
        // Nothing that is shown
        return;
    }
    document.body.classList.toggle('ara-choice-keys', store.config.ui.choiceKeys);
    if (form) {
        form.update(change);
        resultBlocksUpdate();
        resultsViewUpdate();
        sheetSettingsUpdate();
    }
    if (change?.cards?.length) {
        cardSettings.save(change.cards);
    }
    if (change && (!change.path || change.path[0] === 'url')) {
        serverCheck(store.config.url);
    }
}

// # Design of the results in JSON

const DESIGN_PATH = ['ui', 'resultsDesign'];

/** The design that the open chat uses, see `results-style.js` */
export const resultsDesignGet = () => designChoose({ own: store.config.ui.resultsDesign, scope: store.scopeGetUsed(DESIGN_PATH), card: gameGetShown()?.resultsDesign });

/** Opens the designer, in the place that the form shows */
function resultsDesignerOpen() {
    const own = (scope) => designParse(store.ownGet(scope, DESIGN_PATH) || '{');
    const stats = gameGetShown()?.sheet?.stats ?? {};
    const namesGet = (...types) => types.flatMap(type => Object.keys(stats[type] ?? {})).filter(name => !name.endsWith('_leftovers'));
    const block = /^[ \t]*```ara-json\n([\s\S]*?)\n```/m.exec(replyGetLast()?.text ?? '')?.[1];
    designerOpen({
        scope: store.scope,
        canUse: store.canUse,
        hasOwn: (scope) => Boolean(own(scope)),
        hiddenGetReason: (scope) => {
            if (scope !== 'chat' && own('chat')) {
                return 'This chat has its own design, so it won\'t show this one.';
            }
            if (scope === 'all' && (own('card') || gameGetShown()?.resultsDesign)) {
                return 'This card has its own design, so its chats won\'t show this one.';
            }
            return '';
        },
        designGet: (scope) => own(scope) ?? resultsDesignGet(),
        save: (scope, design) => store.setIn(scope, DESIGN_PATH, design ? JSON.stringify(design) : undefined, 'Design of the results'),
        stats: { numbers: namesGet('value', 'value_max', 'event_count'), texts: namesGet('choice_text', 'text_list', 'cumulative_text', 'event_text') },
        last: block ? resultsRead(block) : null,
    }).catch(error => logError('The designer of the results', error));
}

// # Loading

/** Changes of the player in a saved config. Older versions saved all of it, with the defaults that they had */
function configReadSaved(text) {
    for (const url of SERVER_URLS_OLD) {
        text = text.replaceAll(url, SERVER_URL);
    }
    if (isSavedAsOverrides(text)) {
        return configTextParse(text);
    }
    let config;
    try {
        config = configTextParse(text);
    } catch {
        // It was code, so it could have anything. It's the text that this player wrote
        config = namesUpdate(new Function(`return ${text}`)());
    }
    return withoutOldDefaults(overridesGet(config, store.defaults), store.defaults, CONFIG_OLD_DEFAULTS);
}

/** Uses a saved config. Returns false if there isn't one, or it can't be read */
function configLoadText(text) {
    if (!text) {
        return false;
    }
    try {
        const overrides = configReadSaved(text);
        if (!isSavedAsOverrides(text)) {
            // Its comments and its old defaults are lost, so there's a copy
            localStorage.setItem(KEY_OLD, text);
        }
        store.load(overrides);
        return true;
    } catch (error) {
        logError('The saved settings can\'t be read', error);
        localStorage.setItem(KEY_BROKEN, text);
        return false;
    }
}

/** Loads what the settings of SillyTavern have, or the copy in this browser if they were lost */
export function configLoad(text) {
    if (!configLoadText(text) && !configLoadText(localStorage.getItem(KEY_COPY))) {
        store.load({});
    }
}

// # Cards

/** What a card has in its file. The list of characters doesn't have all of it, and is older than a file that was just imported */
async function cardRead(avatar, isNew) {
    let character = isNew ? null : characters.find(character => character.avatar === avatar);
    if (!character || character.shallow) {
        const response = await fetch('/api/characters/get', { method: 'POST', headers: getRequestHeaders(), body: JSON.stringify({ avatar_url: avatar }) });
        if (!response.ok) {
            return null;
        }
        character = await response.json();
    }
    return { name: character.name, value: character.data?.extensions?.[CARD_FIELD] };
}

async function cardWrite(avatar, text) {
    const id = characters.findIndex(character => character.avatar === avatar);
    if (id >= 0) {
        await writeExtensionField(id, CARD_FIELD, text || UNSET_VALUE);
    }
    const saved = await cardRead(avatar, true);
    if ((saved?.value ?? '') !== text) {
        throw new Error('The RPG settings of the card weren\'t saved in its file. They\'re still used here');
    }
}

async function cardAsk({ name, overrides, hasOwn }) {
    const question = make('div', { className: 'ara-card-question' },
        make('h3', { textContent: `Use the RPG settings of ${name}?` }),
        make('p', { textContent: `This card came with RPG settings. They're only used in its chats.${hasOwn ? ' They replace the ones that you have for this card.' : ''}` }),
        settingsListCreate(overrides));
    const answer = await Popup.show.confirm(null, question, { okButton: 'Use them', cancelButton: 'Don\'t use them' });
    return answer === POPUP_RESULT.AFFIRMATIVE;
}

/** The settings of a card are in its file too, to share them with it */
const cardSettings = cardSettingsCreate({
    store,
    read: cardRead,
    write: cardWrite,
    ask: cardAsk,
    onError: (error) => {
        logError('The settings of a card', error);
        noticeShow('error', errorGetText(error));
    },
});

/** A card was imported. With the RPG off, it asks when the card is opened with it on */
export function cardImported(avatar) {
    if (rpgIsOn()) {
        cardSettings.check(avatar, true);
    }
}

/** The open card could have settings in its file that weren't seen yet */
export function cardCheckOpen() {
    const { card } = store.context;
    if (rpgIsOn() && card) {
        cardSettings.check(card.key);
    }
}

/** Another chat was opened. Its card and itself can have their own settings */
function chatOnChange() {
    const group = selected_group && groups.find(({ id }) => id === selected_group);
    const character = characters[this_chid];
    let card = null;
    if (group) {
        card = { key: `group:${group.id}`, name: group.name };
    } else if (character) {
        card = { key: character.avatar, name: character.name };
    }
    store.contextSet({ card, chat: chat_metadata.ara_settings, hasChat: Boolean(getCurrentChatId()) });
    cardCheckOpen();
}

/** Shows the form, and follows the chats and the cards */
export function configInit() {
    form = configFormCreate(document.querySelector('#ARA-config'), store, { getOldText: () => localStorage.getItem(KEY_OLD), designerOpen: resultsDesignerOpen });
    eventSource.on(event_types.CHAT_CHANGED, chatOnChange);
    eventSource.on(event_types.CHARACTER_RENAMED, (from, to) => store.cardMove(from, to));
    eventSource.on(event_types.CHARACTER_DUPLICATED, ({ oldAvatar, newAvatar }) => store.cardCopy(oldAvatar, newAvatar));
    eventSource.on(event_types.CHARACTER_DELETED, ({ character }) => store.cardMove(character?.avatar, null));
}
