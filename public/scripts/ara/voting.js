/**
 * Lets the chat of a stream vote for the choices of each reply. AisuBot counts the votes, in the computer of the player (`voting` of the settings),
 * and its Aisu Studio has the rules. It doesn't need the RPG to be on, only a message with choices.
 * - The bot sends its state each time that it changes: the rules, and the vote (`Round`) with its `Phase`: voting, reveal, ready, taken, mine or cancelled.
 * - This page sends the choices of the last reply, and says when they aren't the last ones anymore.
 * - When the winner is "ready" the page takes it, so only one page sends it, and sends it as the message of the player.
 */
import { chat, getCurrentChatId } from '../../script.js';
import { eventSource, event_types } from '../events.js';
import { choicesAreBusy, choicesGetLast, choicesShowVotes, choiceSend } from './choices.js';
import { settingGetHash } from './config-store.js';
import { errorGetText, logDebug, logWarn } from './log.js';
import { noticeShow } from './notices.js';
import { configGet, configSet } from './player-config.js';

const PERIOD_MS = 1000;
const RETRY_MIN_MS = 5000;
const RETRY_MAX_MS = 60000;
const REQUEST_MS = 10000;
/** In the storage of the browser: what both sides had the last time, to know which one changed */
const KEY_NO_VOTES = 'ARA_local.voting_no_votes';
const PATH_NO_VOTES = ['voting', 'noVotes'];
const NO_VOTES = ['random', 'wait', 'mine'];

/** The connection with the bot: `{ url, events }` */
let connection = null;
/** What the bot sent last, null without a connection */
let state = null;
/** The reply that this page asked to vote about */
let keyAsked = null;
/** ID of the last vote that the player was told about */
let idTold = null;
/** ID of the last "!scroll" that was done */
let scrollDone = null;
let retryMs = RETRY_MIN_MS;
let retryAt = 0;
/** The same problem is only told once */
let hasProblem = false;
let isUpdating = false;
let isAgain = false;

const urlGet = () => configGet().voting?.enabled ? String(configGet().voting.url ?? '').trim().replace(/\/+$/, '') : '';

async function voteRequest(path, body) {
    const response = await fetch(`${connection.url}/story/${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(REQUEST_MS),
    });
    if (!response.ok) {
        throw Object.assign(new Error(`The vote counter answered ${response.status}: ${(await response.text()).trim()}`), { status: response.status });
    }
}

/** The same reply has the same name after the page is loaded again. Another swipe is another reply */
const keyGet = (choices) => choices.length < 2 ? null : settingGetHash([getCurrentChatId() ?? '', chat.length, choices]);

// # Connection

function problemTell(error) {
    if (!hasProblem) {
        hasProblem = true;
        logWarn('The vote counter doesn\'t answer', error);
        noticeShow('warning', 'Voting isn\'t connected. Is AisuBot running?', { isHidden: true });
    }
}

function disconnect() {
    connection?.events.close();
    connection = null;
    state = null;
    choicesShowVotes(null);
}

function connect(url) {
    let events;
    try {
        events = new EventSource(`${url}/story/events`);
    } catch (error) {
        retryAt = Date.now() + RETRY_MAX_MS;
        problemTell(error);
        return;
    }
    connection = { url, events };
    events.onmessage = ({ data }) => {
        if (connection?.events !== events) {
            return;
        }
        state = JSON.parse(data);
        hasProblem = false;
        retryMs = RETRY_MIN_MS;
        scrollRun();
        update();
    };
    events.onerror = () => {
        // The browser would try again every few seconds, also for hours
        if (connection?.events === events) {
            disconnect();
            problemTell(`${url} can't be reached`);
            retryAt = Date.now() + retryMs;
            retryMs = Math.min(retryMs * 2, RETRY_MAX_MS);
        }
    };
}

/** Follows the settings: connects, or stops when voting was turned off */
async function check() {
    const url = urlGet();
    if (connection && connection.url !== url) {
        if (keyAsked) {
            voteRequest('close', { Key: keyAsked }).catch(error => logDebug('The vote wasn\'t closed', error));
        }
        keyAsked = null;
        retryAt = 0;
        disconnect();
    }
    if (!connection && url && Date.now() >= retryAt) {
        connect(url);
    }
    await update();
}

// # State

/** "!scroll name" in the chat of the stream shows that part of the sheet */
function scrollRun() {
    const { ID = 0, To = '' } = state.Scroll ?? {};
    // The first one that it gets can be old
    if (scrollDone !== null && ID && ID !== scrollDone) {
        document.getElementById(`sheet-${To}`)?.scrollIntoView(true);
    }
    scrollDone = ID;
}

/** What happens when nobody votes is a setting here and in Aisu Studio. The side that changed it wins, or Studio if both did */
async function noVotesSync() {
    const own = configGet().voting.noVotes;
    const theirs = state.Rules.NoVotes;
    const last = localStorage.getItem(KEY_NO_VOTES) ?? NO_VOTES[0];
    if (own !== theirs) {
        if (own !== last && theirs === last && NO_VOTES.includes(own)) {
            await voteRequest('settings', { NoVotes: own });
            if (state) {
                state.Rules.NoVotes = own;
            }
            localStorage.setItem(KEY_NO_VOTES, own);
            return;
        }
        configSet(PATH_NO_VOTES, theirs, 'When nobody votes');
    }
    if (last !== theirs) {
        localStorage.setItem(KEY_NO_VOTES, theirs);
    }
}

async function winnerSend({ Key, ID, Winner, Reason, Counts }, choices) {
    try {
        await voteRequest('take', { Key, ID });
    } catch (error) {
        if (error.status === 409) {
            logDebug('Another page sent the winner', error);
            return;
        }
        throw error;
    }
    const total = Counts.reduce((sum, count) => sum + count, 0);
    const why = {
        nobody: 'Nobody voted, so it was chosen by chance',
        tie: `A tie with ${Counts[Winner]} of ${total} votes, so it was chosen by chance`,
        streamer: 'Chosen in Aisu Studio',
    }[Reason] ?? `${Counts[Winner]} of ${total} votes`;
    noticeShow('info', `${choices[Winner]} (${why})`, { key: 'voting' });
    // Not awaited: it ends when the whole reply was written
    choiceSend(choices[Winner]);
}

async function updateOnce() {
    await noVotesSync();
    if (!state) {
        return;
    }
    const choices = choicesAreBusy() ? [] : choicesGetLast();
    const key = keyGet(choices);
    const round = state.Round;
    const isShown = Boolean(key && round?.Key === key);
    choicesShowVotes(isShown && ['voting', 'reveal'].includes(round.Phase) ? round.Counts : null);
    if (isShown) {
        keyAsked = key;
        if (round.Phase === 'ready') {
            await winnerSend(round, choices);
        } else if (round.Phase === 'mine' && idTold !== round.ID) {
            idTold = round.ID;
            noticeShow('info', 'Nobody voted, so the choice is yours', { key: 'voting' });
        }
        return;
    }
    if (keyAsked && keyAsked !== key) {
        // The player chose, or another chat is open
        const Key = keyAsked;
        keyAsked = null;
        await voteRequest('close', { Key });
    }
    // With the vote of another page there, this one doesn't take it back
    if (key && state?.Open && !(key === keyAsked && state.Round)) {
        keyAsked = key;
        await voteRequest('round', { Key: key, Choices: choices });
    }
}

/** One at a time. What changes in the meantime is seen after it */
async function update() {
    if (isUpdating) {
        isAgain = true;
        return;
    }
    isUpdating = true;
    try {
        do {
            isAgain = false;
            if (state && Date.now() >= retryAt) {
                await updateOnce();
            }
        } while (isAgain);
    } catch (error) {
        retryAt = Date.now() + RETRY_MIN_MS;
        logWarn(`A vote failed: ${errorGetText(error)}`);
    } finally {
        isUpdating = false;
    }
}

export function votingInit() {
    // The browser slows the timer down when the page is hidden, but not these
    for (const event of [event_types.CHARACTER_MESSAGE_RENDERED, event_types.MESSAGE_SWIPED, event_types.MESSAGE_UPDATED, event_types.MESSAGE_SENT,
        event_types.MESSAGE_DELETED, event_types.GENERATION_ENDED, event_types.CHAT_CHANGED]) {
        eventSource.on(event, () => { setTimeout(update); });
    }
    setInterval(check, PERIOD_MS);
}
