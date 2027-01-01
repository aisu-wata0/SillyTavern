/** The login with Discord, that the game server asks for. Discord returns it in the address of the page, and it's kept in the browser */
import { logDebug, logError } from './log.js';
import { loginStateUse } from './login-state.js';
import { noticeShow } from './notices.js';
import { LOGIN_START, loginGetUrl, panelShowLogin } from './panel.js';

const FIELDS = ['id', 'accessToken', 'tokenType', 'expiresIn', 'expiresAt'];
const NAME_KEY = 'ARA_local.userName';

/** What the game server gets in each request: `{ id, accessToken, tokenType, expiresIn, expiresAt }`, or null */
let login = null;
/** There was one, but it's too old */
let isExpired = false;

const loginIsOld = ({ expiresAt }) => Date.parse(expiresAt) <= Date.now();

/** Older versions could save "null" and "undefined" as texts */
const fieldRead = (name) => {
    const value = localStorage.getItem(`ARA.${name}`);
    return ['', 'null', 'undefined'].includes(value) ? null : value;
};

function loginRead() {
    const saved = Object.fromEntries(FIELDS.map(name => [name, fieldRead(name)]));
    return saved.accessToken ? saved : null;
}

function loginSave() {
    for (const name of FIELDS) {
        if (login?.[name]) {
            localStorage.setItem(`ARA.${name}`, login[name]);
        } else {
            localStorage.removeItem(`ARA.${name}`);
        }
    }
}

const loginShow = () => panelShowLogin({ isLoggedIn: Boolean(login), isExpired, name: localStorage.getItem(NAME_KEY), expiresAt: login?.expiresAt });

/** The login that Discord wrote in the address of the page, or null. It's removed from there, and from the history of the browser */
function loginTakeFromAddress() {
    const fragment = new URLSearchParams(window.location.hash.slice(1));
    const accessToken = fragment.get('access_token');
    const problem = fragment.has('error') && fragment.get('error_description');
    if (!accessToken && !problem) {
        return null;
    }
    const isMine = loginStateUse(fragment.get('state'));
    const expiresIn = fragment.get('expires_in');
    const taken = {
        id: null,
        accessToken,
        tokenType: fragment.get('token_type') ?? 'Bearer',
        expiresIn,
        expiresAt: Number(expiresIn) ? new Date(Date.now() + Number(expiresIn) * 1000).toUTCString() : null,
    };
    ['access_token', 'token_type', 'expires_in', 'scope', 'state', 'error', 'error_description'].forEach(name => fragment.delete(name));
    const rest = fragment.toString();
    window.history.replaceState(window.history.state, '', window.location.pathname + window.location.search + (rest && `#${rest}`));
    if (!isMine) {
        noticeShow('warning', 'You weren\'t logged in, because that login didn\'t start in this browser. Log in again', { actions: ['login'] });
        return null;
    }
    if (problem) {
        noticeShow('warning', `Discord didn't log you in: ${problem}`, { actions: ['login'] });
        return null;
    }
    return taken;
}

/** Asks Discord who it is, to show the name and so the game server has less to ask. It doesn't matter if it fails */
async function loginFindUser(ofLogin) {
    try {
        const response = await fetch('https://discord.com/api/users/@me', { headers: { authorization: `${ofLogin.tokenType} ${ofLogin.accessToken}` } });
        const user = response.ok ? await response.json() : null;
        if (!user?.id) {
            throw new Error(`Discord answered ${response.status}`);
        }
        ofLogin.id = user.id;
        // Only to show it, so it isn't in what the game server gets
        localStorage.setItem(NAME_KEY, user.global_name || user.username || '');
    } catch (error) {
        logError('Discord didn\'t say who logged in. An extension that blocks requests can cause it', error);
    }
}

/** The login that can be used now, or null. Another tab could have a newer one */
export function loginGet() {
    if (!login || loginIsOld(login)) {
        const hadLogin = Boolean(login);
        login = loginRead();
        if (login && loginIsOld(login)) {
            login = null;
            isExpired = true;
            loginSave();
        } else if (login) {
            isExpired = false;
        }
        if (hadLogin || login) {
            loginShow();
        }
    }
    return login;
}

/** As `loginGet`, but without one it fails with what the player has to do */
export function loginRequire() {
    const found = loginGet();
    if (!found) {
        const error = new Error(isExpired ? 'Your Discord login expired. Log in again' : 'You aren\'t logged in. Log in with Discord');
        throw Object.assign(error, { action: 'login' });
    }
    return found;
}

/** When the page is loaded: reads the login of the address or of the browser, and shows it */
export async function loginInit() {
    if (window.location.hash === LOGIN_START) {
        window.history.replaceState(window.history.state, '', window.location.pathname + window.location.search);
        window.location.href = loginGetUrl();
        return;
    }
    const taken = loginTakeFromAddress();
    if (taken) {
        login = taken;
        isExpired = false;
        localStorage.removeItem(NAME_KEY);
        loginSave();
        await loginFindUser(taken);
        if (login === taken) {
            loginSave();
        }
        logDebug('Logged in with Discord');
    }
    loginGet();
    loginShow();
    if (isExpired) {
        noticeShow('warning', 'Your Discord login expired', { actions: ['login'] });
    }
}
