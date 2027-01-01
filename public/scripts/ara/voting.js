/**
 * Lets the chat of a stream vote for the choices, with a vote counter that runs in the computer of the player (`voting` of the settings).
 * It gets the choices of each reply, and when the time to vote ends the winner is sent as the message of the player.
 */
import { eventSource, event_types } from '../events.js';
import { choicesAreBusy, choicesGetLast, choiceSend } from './choices.js';
import { logDebug, logWarn } from './log.js';
import { configGet } from './player-config.js';

const CONSUMER = 'SillyTavern';
const TOPIC = 'choose';
const PERIOD_MS = 10000;
/** When it's off, or nothing answers */
const PERIOD_OFF_MS = 100000;

/** The last choices that were announced, as text */
let announced = '[]';
/** The last vote that the counter sent. It can forget it while a reply is written */
let topic = null;
/** End of the last vote that was used. The counter can keep sending an old one */
let expirationUsed = null;
/** The same problem is only written once */
let hasProblem = false;

const isOn = () => Boolean(configGet().voting?.enabled && configGet().voting.url);

async function voteRequest(path, body) {
    const response = await fetch(configGet().voting.url + path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(PERIOD_MS),
    });
    if (!response.ok) {
        throw new Error(`The vote counter answered ${response.status}`);
    }
    return response;
}

/**
 * The text of the choice with the most votes. One of them by chance when it's a tie, also if nobody voted.
 * @param {{ Choices: Record<string, string>, Votes?: Record<string, number> }} topic
 */
export function voteGetWinner({ Choices, Votes }, random = Math.random) {
    const counts = Object.keys(Choices).map(idx => ({ idx, count: Object.values(Votes ?? {}).filter(vote => String(vote) === idx).length }));
    const most = Math.max(...counts.map(({ count }) => count));
    const winners = counts.filter(({ count }) => count === most);
    return Choices[winners[Math.floor(random() * winners.length)]?.idx];
}

/** Sends the winner, if the time to vote ended */
function voteCheckEnd() {
    if (!topic?.Choices || topic.Expiration === expirationUsed || !(Date.now() > new Date(topic.Expiration).getTime())) {
        return;
    }
    expirationUsed = topic.Expiration;
    const winner = voteGetWinner(topic);
    if (winner) {
        logDebug('The vote ended', winner);
        choiceSend(winner);
    }
}

/** "!scroll name" of the stream shows that part of the sheet */
function commandsRun(commands) {
    for (const { Name, Content } of commands ?? []) {
        if (Name === '!scroll') {
            document.getElementById(`sheet-${Content}`)?.scrollIntoView(true);
        }
    }
}

/** Tells the counter the choices of the last reply, if they're new */
async function choicesAnnounce() {
    const choices = choicesGetLast();
    const text = JSON.stringify(choices);
    if (!isOn() || choices.length === 0 || text === announced) {
        return;
    }
    announced = text;
    try {
        await voteRequest('/topic-create', { Name: TOPIC, State: { ChoicesIdxs: Object.fromEntries(choices.map((choice, i) => [choice, i])) } });
    } catch (error) {
        logWarn('The choices couldn\'t be sent to the vote counter', error);
    }
}

async function votingUpdate() {
    const state = await (await voteRequest('/voteTracker', { Name: CONSUMER })).json();
    topic = state.Topics?.[TOPIC] ?? topic;
    const isActive = !choicesAreBusy();
    if (isActive) {
        voteCheckEnd();
    }
    commandsRun(state.CommandsPerConsumer?.[CONSUMER] ?? state.Commands);
    // Nobody can vote while the reply is written
    await voteRequest('/state-update', { Active: isActive });
}

async function votingLoop() {
    let period = PERIOD_OFF_MS;
    if (isOn()) {
        try {
            await votingUpdate();
            hasProblem = false;
            period = PERIOD_MS;
        } catch (error) {
            if (!hasProblem) {
                logWarn('The vote counter doesn\'t answer', error);
            }
            hasProblem = true;
        }
    }
    setTimeout(votingLoop, period);
}

export function votingInit() {
    for (const event of [event_types.CHARACTER_MESSAGE_RENDERED, event_types.MESSAGE_SWIPED, event_types.MESSAGE_UPDATED, event_types.CHAT_CHANGED]) {
        eventSource.on(event, () => setTimeout(choicesAnnounce));
    }
    setTimeout(votingLoop, PERIOD_MS);
}
