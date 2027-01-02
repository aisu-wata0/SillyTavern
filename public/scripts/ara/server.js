/** Requests to the game server. Every one of them goes through `serverRequest` */
import { oai_settings } from '../openai.js';
import { controllerCreateFrom } from './abort.js';
import { chatIdentityGet } from './chat-id.js';
import { errorGetText } from './log.js';
import { loginRequire } from './login.js';
import { configGet, configGetForServer } from './player-config.js';

const HEADERS = {
    'Content-Type': 'application/json',
    // Without it, ngrok answers with a warning page instead of the server
    'ngrok-skip-browser-warning': 'true',
};
/** What the server can leave out of its answers: the prompts of the summaries, see `summaryBodyGet` of `summaries.js` */
const OMIT = ['summaryBodies'];
/** What has to be asked for. It's small, and the capture for debugging saves it */
const INCLUDE = ['debugInfo'];
/** Settings of SillyTavern that the server uses. The others stay here, some have passwords and keys */
const OAI_SETTINGS = ['chat_completion_source', 'openai_max_context', 'openai_max_tokens', 'new_chat_prompt', 'new_example_chat_prompt'];
const TIMEOUT_DEFAULT_MS = 60000;

/** The server refused the request, or can't be used. The message is for the player, `data` is its answer */
export class ServerError extends Error {
    constructor(message, { status = 0, data = {}, cause } = {}) {
        super(message, { cause });
        this.name = 'ServerError';
        this.status = status;
        this.data = data;
        /** The stat that is wrong, see `/statEdit` */
        this.id = data.id;
    }

    /** What the player can do about it, see `noticesInit` */
    get action() {
        return { 0: 'server', 401: 'login', 404: 'server' }[this.status];
    }
}

/** The settings of the player that the server needs, with the ones of SillyTavern */
export const serverConfigGet = () => ({ ...configGetForServer(), oai_settings: Object.fromEntries(OAI_SETTINGS.map(name => [name, oai_settings[name]])) });

function statusGetText(status, isJson) {
    if (status === 404 && !isJson) {
        return 'The game server is off, or it\'s an older version that can\'t do this yet';
    }
    return `The game server answered with an error (${status})`;
}

/**
 * Asks the game server something about a chat.
 * @param {string} path As "/prompt"
 * @param {object} body
 * @param {object} options
 * @param {string} options.chat_id The name of the chat
 * @param {AbortSignal?} [options.signal] When the player stops it, this fails with the reason of the signal
 * @param {number} [options.timeoutMs]
 * @returns {Promise<object>} Its answer. It can still have an error of the game, in `game.error`
 * @throws {ServerError} With a text for the player
 */
export async function serverRequest(path, body, { chat_id, signal = null, timeoutMs = configGet().request_timeout_ms }) {
    const login = loginRequire();
    const identity = await chatIdentityGet(chat_id);
    signal?.throwIfAborted();
    const limitMs = timeoutMs > 0 ? timeoutMs : TIMEOUT_DEFAULT_MS;
    const { controller, release } = controllerCreateFrom(signal);
    let isLate = false;
    // Until the whole answer is here, and not only its start
    const timeout = setTimeout(() => {
        isLate = true;
        controller.abort();
    }, limitMs);
    try {
        const response = await fetch(configGet().url + path, {
            method: 'POST',
            headers: HEADERS,
            // `canShowJson`: the results can be in JSON, this client shows them
            body: JSON.stringify({ ...body, canShowJson: true, omit: OMIT, include: INCLUDE, ARA: { ...login, config: serverConfigGet(), chat_id, ...identity } }),
            signal: controller.signal,
        });
        const data = await response.json().catch((error) => {
            if (controller.signal.aborted) {
                throw error;
            }
            // A page of a proxy, when the server behind it is off
            return null;
        });
        if (!response.ok || !data) {
            const reason = data?.error ?? data?.game?.error;
            throw new ServerError(reason ? errorGetText(reason) : statusGetText(response.status, Boolean(data)), { status: response.status, data: data ?? {} });
        }
        return data;
    } catch (error) {
        if (signal?.aborted || error instanceof ServerError) {
            throw error;
        }
        throw new ServerError(isLate ? `The game server didn't answer in ${Math.round(limitMs / 1000)} seconds` : 'The game server doesn\'t answer', { cause: error });
    } finally {
        clearTimeout(timeout);
        release();
    }
}
