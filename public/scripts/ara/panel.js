/** The RPG panel: its tabs, the login, if the game server is online, and what is missing to play. The settings are in `config-form.js` */
import { accountStorage } from '../util/AccountStorage.js';
import { button, icon, make } from './dom.js';
import { loginStateGet } from './login-state.js';

/** With this in the address, the page goes to Discord as soon as it loads */
export const LOGIN_START = '#ara-login';
const SERVER_TIMEOUT_MS = 8000;
const SERVER_TEXTS = {
    unknown: 'The game server wasn\'t checked yet.',
    checking: 'Checking the game server…',
    online: 'The game server is online',
    offline: 'The game server doesn\'t answer. It might be off, or its address in Settings is wrong',
};

const find = (selector) => document.querySelector(selector);

/** Everything that the top of the panel shows */
const state = { isOn: false, isLoggedIn: false, name: null, expiresAt: null, isExpired: false, server: 'unknown', serverDetails: '', hasSheet: false };
let getServerUrl = () => '';
let lastCheck = 0;

/** The login goes back to this page. Discord only accepts the addresses that are in the settings of its app */
export function loginGetUrl({ protocol, hostname, port } = window.location) {
    const addressGet = (host) => `${protocol}//${host}${port ? `:${port}` : ''}`;
    if (['127.0.0.1', '[::1]'].includes(hostname)) {
        // It's the same computer, and only "localhost" is in the settings of the app. For the browser it's another page, so the login starts there
        return `${addressGet('localhost')}/${LOGIN_START}`;
    }
    const address = addressGet(hostname);
    return `https://discord.com/oauth2/authorize?client_id=1103136093001502780&redirect_uri=${encodeURIComponent(address)}&response_type=token&scope=identify&state=${loginStateGet()}`;
}

function loginGetText() {
    if (!state.isLoggedIn) {
        return state.isExpired ? 'The login expired.' : 'You aren\'t logged in. The game server needs to know that you\'re a member of its Discord server.';
    }
    const date = new Date(state.expiresAt ?? NaN);
    return `Logged in${state.name ? ` as ${state.name}` : ''}${Number.isNaN(date.getTime()) ? '' : ` until ${date.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}`}.`;
}

/** A login in another tab used the one that it had */
const loginLinkUpdate = ({ currentTarget }) => { currentTarget.href = loginGetUrl(); };
const loginLink = (text) => make('a', { className: 'menu_button ara-button', href: loginGetUrl(), textContent: text, on: { click: loginLinkUpdate } });
const checkButton = () => button('fa-rotate', 'Check again', 'Ask the game server if it\'s online', () => serverCheck(getServerUrl()));

/** The steps that are missing, in the place of the sheet. With a sheet, only what stops it from changing */
function startShow() {
    const turnOn = () => {
        const input = find('#absoluteRPGAdventure');
        input.checked = true;
        input.dispatchEvent(new Event('input', { bubbles: true }));
    };
    const steps = [
        { isDone: state.isOn, text: 'Turn on the RPG', problem: 'The RPG is off, so this sheet doesn\'t change.', action: () => button('fa-power-off', 'Turn on', 'Your messages go through the game server when it\'s on', turnOn) },
        { isDone: state.isLoggedIn, text: 'Log in with Discord', problem: state.isExpired ? 'The login expired.' : 'You aren\'t logged in.', action: () => loginLink('Log in') },
        { isDone: state.server === 'online', text: 'Game server online', problem: state.server === 'offline' && 'The game server doesn\'t answer.', action: state.server === 'checking' ? () => null : checkButton },
        { isDone: false, text: 'Send a message to a card with a game' },
    ];
    const root = find('#ARA-start');
    if (state.hasSheet) {
        const wrong = steps.find(({ isDone, problem }) => !isDone && problem);
        root.replaceChildren(...(wrong ? [make('div', { className: 'ara-warning' }, icon('fa-triangle-exclamation'), make('span', { textContent: wrong.problem }), wrong.action())] : []));
    } else {
        root.replaceChildren(make('div', { className: 'ara-start' },
            make('p', { textContent: 'The character sheet of this chat appears here.' }),
            make('ol', {}, ...steps.map(({ isDone, text, action }) => make('li', { className: isDone ? 'ara-done' : '' },
                icon(isDone ? 'fa-circle-check' : 'fa-circle'),
                make('span', { textContent: text }, isDone ? make('span', { className: 'ara-hidden-text', textContent: ' (done)' }) : null),
                !isDone && action ? action() : null)))));
    }
}

function show() {
    const login = find('#ARAauthURI');
    login.hidden = state.isLoggedIn;
    login.textContent = state.isExpired ? 'Log in again' : 'Log in with Discord';
    login.href = loginGetUrl();
    login.onclick = loginLinkUpdate;
    const server = find('#ARA-server');
    server.dataset.state = state.server;
    find('#ARA-server-text').textContent = { offline: 'Offline', checking: 'Checking…' }[state.server] ?? ((state.isLoggedIn && state.name) || (state.server === 'online' ? 'Online' : 'Server'));
    find('#ARA-details').replaceChildren(
        make('div', {}, make('span', { textContent: loginGetText() }), loginLink(state.isLoggedIn ? 'Log in again' : 'Log in')),
        make('div', {}, make('span', { textContent: `${SERVER_TEXTS[state.server]}${state.serverDetails}` }), state.server === 'checking' ? null : checkButton()),
        make('small', { className: 'ara-help', textContent: 'When the switch is on, your messages go through the game server before the AI gets them. It adds the sheet to them, and reads the results of each reply.' }));
    startShow();
}

const update = (changes) => {
    Object.assign(state, changes);
    show();
};

/** Shows if the game server answers. It only asks for `/health`, which has nothing of the player */
export async function serverCheck(url) {
    if (!find('#ARA-server')) {
        return;
    }
    const check = ++lastCheck;
    const serverShow = (server, serverDetails = '') => {
        // Another check might have started, for another address
        if (check === lastCheck) {
            update({ server, serverDetails });
        }
    };
    serverShow('checking');
    const start = performance.now();
    try {
        // Without the header, ngrok answers with a warning page even when the server is off
        const response = await fetch(`${url}/health`, { headers: { 'ngrok-skip-browser-warning': 'true' }, signal: AbortSignal.timeout(SERVER_TIMEOUT_MS) });
        serverShow(response.ok ? 'online' : 'offline', response.ok ? ` (${Math.round(performance.now() - start)} ms).` : ` (${response.status}).`);
    } catch {
        serverShow('offline', '.');
    }
}

/** Shows who is logged in and until when, or the button to log in */
export const panelShowLogin = ({ isLoggedIn, name = null, expiresAt = null, isExpired = false }) => update({ isLoggedIn, name, expiresAt, isExpired });

/** If this chat has a sheet, or the steps to have one are shown */
export const panelShowHasSheet = (hasSheet) => update({ hasSheet });

/** Position of each tab, they're hidden while another is open */
const positions = {};

function tabSelect(name) {
    for (const tab of document.querySelectorAll('#ara-panel [role="tab"]')) {
        const isSelected = tab.dataset.tab === name;
        const content = find(`#ARA-tab-${tab.dataset.tab}`);
        if (!content.hidden) {
            positions[tab.dataset.tab] = content.scrollTop;
        }
        tab.setAttribute('aria-selected', String(isSelected));
        tab.tabIndex = isSelected ? 0 : -1;
        content.hidden = !isSelected;
        if (isSelected) {
            content.scrollTop = positions[name] ?? 0;
        }
    }
}

function panelOpen() {
    if (!find('#ara-panel').classList.contains('openDrawer')) {
        find('#AraDrawerIcon').click();
    }
}

/** Opens the panel in what it says of the login and the game server, and asks if it's online */
export function panelOpenServer() {
    panelOpen();
    if (find('#ARA-details').hidden) {
        find('#ARA-server').click();
    } else {
        serverCheck(getServerUrl());
    }
}

/** Opens the panel in one of its tabs */
export function panelOpenTab(name) {
    panelOpen();
    find(`#ara-panel [role="tab"][data-tab="${name}"]`).click();
}

export function panelInit(options) {
    getServerUrl = options.getServerUrl;
    const tabs = [...document.querySelectorAll('#ara-panel [role="tab"]')];
    const open = (tab) => {
        tabSelect(tab.dataset.tab);
        accountStorage.setItem('ARATab', tab.dataset.tab);
    };
    tabs.forEach((tab, i) => {
        tab.addEventListener('click', () => open(tab));
        tab.addEventListener('keydown', (event) => {
            const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
            if (step) {
                // These keys also change the swipe
                event.stopPropagation();
                const next = tabs[(i + step + tabs.length) % tabs.length];
                open(next);
                next.focus();
            }
        });
    });
    find('#ARA-server').addEventListener('click', ({ currentTarget }) => {
        const details = find('#ARA-details');
        details.hidden = !details.hidden;
        currentTarget.setAttribute('aria-expanded', String(!details.hidden));
        if (!details.hidden && state.server !== 'online') {
            serverCheck(getServerUrl());
        }
    });

    const isOn = () => find('#absoluteRPGAdventure').checked;
    find('#absoluteRPGAdventure').addEventListener('input', () => {
        update({ isOn: isOn() });
        if (isOn()) {
            serverCheck(getServerUrl());
        }
    });

    let isPrepared = false;
    const onOpen = () => {
        if (!find('#ara-panel').classList.contains('openDrawer')) {
            return;
        }
        if (!isPrepared) {
            // The storage of the account is only ready after the settings of SillyTavern
            isPrepared = true;
            const saved = tabs.find(tab => tab.dataset.tab === accountStorage.getItem('ARATab'));
            tabSelect((saved ?? tabs[0]).dataset.tab);
        }
        update({ isOn: isOn() });
        if (isOn()) {
            serverCheck(getServerUrl());
        }
    };
    new MutationObserver(onOpen).observe(find('#ara-panel'), { attributeFilter: ['class'] });
    onOpen();
}
