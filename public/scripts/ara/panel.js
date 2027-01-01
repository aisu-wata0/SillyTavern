/** The RPG panel: its tabs, the login and if the game server is online. The settings are in `config-form.js` */
import { accountStorage } from '../util/AccountStorage.js';

const SERVER_TIMEOUT_MS = 8000;
const SERVER_STATES = {
    unknown: 'Click to check the game server',
    checking: 'Checking the game server…',
    online: 'The game server is online',
    offline: 'The game server doesn\'t answer. It might be off, or the address in Settings is wrong',
};

const find = (selector) => document.querySelector(selector);

let lastCheck = 0;

/** Shows if the game server answers. It only asks for `/health`, which has nothing of the player */
export async function ARA_checkServer(url) {
    const element = find('#ARA-server');
    if (!element) {
        return;
    }
    const check = ++lastCheck;
    const show = (state, details = '') => {
        // Another check might have started, for another address
        if (check === lastCheck) {
            element.dataset.state = state;
            element.title = SERVER_STATES[state] + details;
            find('#ARA-server-text').textContent = { online: 'Online', offline: 'Offline', checking: 'Checking…' }[state] ?? 'Server';
        }
    };
    show('checking');
    const start = performance.now();
    try {
        // Without the header, ngrok answers with a warning page even when the server is off
        const response = await fetch(`${url}/health`, { headers: { 'ngrok-skip-browser-warning': 'true' }, signal: AbortSignal.timeout(SERVER_TIMEOUT_MS) });
        show(response.ok ? 'online' : 'offline', response.ok ? ` (${Math.round(performance.now() - start)} ms)` : ` (${response.status})`);
    } catch {
        show('offline');
    }
}

/** Shows who is logged in and until when, or the button to log in */
export function ARA_showLogin({ isLoggedIn, name = null, expiresAt = null, isExpired = false }) {
    const element = find('#absoluteRPGAdventureLoggedIn');
    const date = new Date(expiresAt ?? NaN);
    const isDate = !Number.isNaN(date.getTime());
    element.classList.toggle('redWarningBG', !isLoggedIn);
    element.textContent = isLoggedIn ? name || 'Logged in' : isExpired ? 'Login expired, log in again' : 'Log in with Discord';
    element.title = isLoggedIn
        ? `Logged in with Discord${isDate ? ` until ${date.toLocaleString()}` : ''}. Click to log in again`
        : 'The game server needs to know that you\'re a member of its Discord server';
}

function selectTab(name) {
    for (const tab of document.querySelectorAll('#ara-panel [role="tab"]')) {
        const isSelected = tab.dataset.tab === name;
        tab.setAttribute('aria-selected', String(isSelected));
        tab.tabIndex = isSelected ? 0 : -1;
        find(`#ARA-tab-${tab.dataset.tab}`).hidden = !isSelected;
    }
}

export function ARA_initPanel({ getServerUrl }) {
    const tabs = [...document.querySelectorAll('#ara-panel [role="tab"]')];
    const open = (tab) => {
        selectTab(tab.dataset.tab);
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
    find('#ARA-server').addEventListener('click', () => ARA_checkServer(getServerUrl()));

    find('#absoluteRPGAdventure').addEventListener('input', ({ target }) => {
        if (target.checked) {
            ARA_checkServer(getServerUrl());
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
            selectTab((saved ?? tabs[0]).dataset.tab);
        }
        if (find('#absoluteRPGAdventure').checked) {
            ARA_checkServer(getServerUrl());
        }
    };
    new MutationObserver(onOpen).observe(find('#ara-panel'), { attributeFilter: ['class'] });
    onOpen();
}
