/** How the summaries are made, with a fake server and AI: `node --test tests/ara/summaries.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { eventTypes, eventsCreate, pageLoad } from './page.mjs';

class AiError extends Error {
    constructor(message, { canTryAgain = true } = {}) {
        super(message);
        this.canTryAgain = canTryAgain;
    }
}
class ServerError extends Error {
    constructor(message, status) {
        super(message);
        this.status = status;
    }
}
const requestCreate = (idxEndGlobal, body = { messages: [`until ${idxEndGlobal}`] }) => ({
    chat_id: 'chat', messagesPrepped: ['all'], generate_data: { model: 'm', messages: null }, sheet: 'old sheet',
    summary: { idxEndGlobal, messagesHash: 'hash', body, summaryBuffer: 300 },
});
const good = (idxEndGlobal, text) => ({ generate_data: { messages: [] }, game: { chat_id: 'chat', summaries: { [idxEndGlobal]: [{ idxEndGlobal, summary: text }] }, summary: { idxEndGlobal, summary: text, messagesHash: 'hash' } } });
const refused = (error, more = {}) => ({ game: { chat_id: 'chat', summaries: {}, error: `Error: Error: ${error}`, summaryAgain: true, ...more } });

/** `ai` and `server` have the answers in order: a value, or a function that can fail or wait */
async function start({ ai = [], server = [], config = {} } = {}) {
    const seen = { asked: [], sent: [], toasts: [], view: null, confirms: 0 };
    const answer = async (list, signal) => {
        const next = list.shift();
        const value = typeof next === 'function' ? await next(signal) : next;
        if (value instanceof Error) {
            throw value;
        }
        return value;
    };
    const events = eventsCreate();
    let controls = null;
    const page = await pageLoad('summaries.js', {
        'script.js': { getCurrentChatId: () => 'chat' },
        'events.js': { eventSource: events, event_types: eventTypes },
        'popup.js': { Popup: { show: { confirm: async () => { seen.confirms += 1; return true; } } } },
        'ara/ai-request.js': { AiError, aiAsk: async (body, signal) => { seen.asked.push(body); return await answer(ai, signal); } },
        'ara/server.js': { ServerError, serverRequest: async (path, body, { signal }) => { seen.sent.push({ path, ...body }); return await answer(server, signal); } },
        'ara/player-config.js': { configGet: () => ({ summary: { retryAttempts: 2, retryAttemptDelaySeconds: 0.001, preemptive: true, ...config } }) },
        'ara/log.js': { logDebug() { }, logWarn() { }, errorGetText: (error) => String(error?.message ?? error).split('\n')[0] },
        'ara/notices.js': { noticeShow: (type, text, { isHidden, actions }) => isHidden || seen.toasts.push(`${type}: ${text}${actions?.length ? ` (${actions})` : ''}`) },
        'ara/summary-view.js': { summaryShow: (view) => { seen.view = view; }, summaryViewInit: (on) => { controls = on; } },
    });
    page.summariesInit();
    await events.emit('CHAT_CHANGED');
    return { ...page, seen, controls, events };
}
/** Until what was started in the tab ends */
const settle = () => new Promise(resolve => setTimeout(resolve, 30));

test('the text of the AI is given to the server, and its answer has the prompt', async () => {
    const { summaryMakeForPrompt, seen } = await start({ ai: ['It happened'], server: [good(4, 'It happened')] });
    const data = await summaryMakeForPrompt(requestCreate(4));
    assert.ok(data.generate_data);
    assert.deepEqual(seen.asked, [{ messages: ['until 4'] }]);
    const { path, summary, ...sent } = seen.sent[0];
    assert.deepEqual([path, summary.idxEndGlobal, sent], ['/promptSummary', 4, { messagesPrepped: ['all'], generate_data: { model: 'm', messages: null }, sheet: 'old sheet', summary_text: 'It happened', summary_edit: false, summary_mock: false }]);
    assert.deepEqual([seen.view.shown.idx, seen.view.shown.summary.summary, seen.view.busy, seen.view.problem], [4, 'It happened', null, null]);
});

test('a text that the server did not get is sent again, without asking the AI for it', async () => {
    const offline = () => new ServerError('The game server doesn\'t answer', 0);
    const again = await start({ ai: ['It happened'], server: [offline(), good(4, 'It happened')] });
    await again.summaryMakeForPrompt(requestCreate(4));
    assert.deepEqual([again.seen.asked.length, again.seen.sent.map(({ summary_text }) => summary_text)], [1, ['It happened', 'It happened']]);

    // Also in the next message of the player
    const later = await start({ ai: ['It happened', 'Other'], server: [offline(), good(4, 'It happened'), good(8, 'Other')], config: { retryAttempts: 0 } });
    await assert.rejects(later.summaryMakeForPrompt(requestCreate(4)));
    await later.summaryMakeForPrompt(requestCreate(4));
    await later.summaryMakeForPrompt(requestCreate(8));
    assert.deepEqual([later.seen.asked.length, later.seen.sent.map(({ summary_text }) => summary_text)], [2, ['It happened', 'It happened', 'Other']]);
});

test('it tries again as many times as the setting says, after the first one', async () => {
    const shorter = requestCreate(4, { messages: ['shorter'] });
    const { summaryMakeForPrompt, seen } = await start({ ai: ['long', new AiError('overloaded'), 'ok'], server: [refused('too long', { summary_request: shorter }), good(4, 'ok')] });
    await summaryMakeForPrompt(requestCreate(4));
    assert.deepEqual(seen.asked.map(({ messages }) => messages[0]), ['until 4', 'shorter', 'shorter']);

    const fails = await start({ ai: ['', '', '', ''], server: [refused('empty'), refused('empty'), refused('empty'), refused('empty')] });
    await assert.rejects(fails.summaryMakeForPrompt(requestCreate(4)), { message: 'empty' });
    assert.equal(fails.seen.asked.length, 3);
    // It can still be written by hand
    assert.deepEqual([fails.seen.view.shown.idx, fails.seen.view.problem], [4, 'empty']);

    const never = await start({ ai: [''], server: [refused('empty')], config: { retryAttempts: 0 } });
    await assert.rejects(never.summaryMakeForPrompt(requestCreate(4)));
    assert.equal(never.seen.asked.length, 1);
});

test('it does not try again when it cannot work', async () => {
    for (const options of [
        { ai: [new AiError('no credits', { canTryAgain: false })] },
        { ai: ['text'], server: [new ServerError('Not a member', 403)] },
        { ai: ['text'], server: [refused('No summary parameters given', { summaryAgain: undefined })] },
    ]) {
        const { summaryMakeForPrompt, seen } = await start(options);
        await assert.rejects(summaryMakeForPrompt(requestCreate(4)));
        assert.equal(seen.asked.length, 1);
    }
    const tooBig = await start({ ai: ['text'], server: [refused('Summary failed to fit on context')], config: { retryAttempts: 0 } });
    await assert.rejects(tooBig.summaryMakeForPrompt(requestCreate(4)), /too big/);
});

test('a long story is made in parts, and each part has all of the attempts', async () => {
    const part = (idx) => refused('only a part', { summaryPart: true, summary_request: requestCreate(idx) });
    const { summaryMakeForPrompt, seen } = await start({
        ai: Array(7).fill('text'),
        server: [refused('bad'), refused('bad'), part(8), refused('bad'), refused('bad'), part(12), good(12, 'text')],
    });
    assert.ok((await summaryMakeForPrompt(requestCreate(4))).generate_data);
    assert.deepEqual(seen.sent.map(({ summary }) => summary.idxEndGlobal), [4, 4, 4, 8, 8, 8, 12]);
});

test('the stop button and Cancel end it at once, without another attempt', async () => {
    const wait = (signal) => new Promise((_resolve, reject) => signal.addEventListener('abort', () => reject(signal.reason)));
    const controller = new AbortController();
    const stopped = await start({ ai: [wait, 'text'] });
    setTimeout(() => controller.abort('Clicked stop button'), 5);
    await assert.rejects(stopped.summaryMakeForPrompt(requestCreate(4), controller.signal), error => error === 'Clicked stop button');
    assert.deepEqual([stopped.seen.asked.length, stopped.seen.view.problem], [1, 'it was stopped']);

    const cancelled = await start({ ai: [wait, 'text'] });
    setTimeout(() => cancelled.controls.cancel(), 5);
    await assert.rejects(cancelled.summaryMakeForPrompt(requestCreate(4)), /cancelled/);
    assert.deepEqual([cancelled.seen.asked.length, cancelled.seen.view.busy], [1, null]);
});

test('a message waits for the one that is made ahead of time, and the player can stop waiting', async () => {
    let finish;
    const { summaryMakeAhead, summariesWait, seen } = await start({ ai: [() => new Promise(resolve => { finish = resolve; })], server: [good(8, 'ahead')] });
    const ahead = summaryMakeAhead({ promptPreemptive: { game: { summary_request: requestCreate(8) } } });
    await settle();
    const controller = new AbortController();
    setTimeout(() => controller.abort('Clicked stop button'), 5);
    await assert.rejects(summariesWait(controller.signal), error => error === 'Clicked stop button');
    let isWaiting = true;
    const waiting = summariesWait().then(() => { isWaiting = false; });
    await settle();
    assert.equal(isWaiting, true);
    finish('ahead');
    await Promise.all([ahead, waiting]);
    assert.deepEqual([seen.sent[0].summary_mock, seen.view.shown.isAhead], [true, true]);
});

test('a problem ahead of time is only one warning', async () => {
    const { summaryMakeAhead, seen } = await start({ ai: [new AiError('no', { canTryAgain: false })], config: { toastsDisable: true } });
    await summaryMakeAhead({ promptPreemptive: { game: { summary_request: requestCreate(8) } } });
    await summaryMakeAhead({ promptPreemptive: { game: { error: 'x' } } });
    await summaryMakeAhead(undefined);
    assert.equal(seen.toasts.length, 1);
    assert.match(seen.toasts[0], /^warning: .*ahead of time\. no \(summary\)$/);
});

test('the player can change, delete and write again a saved one, whatever is shown meanwhile', async () => {
    const { summariesUpdate, controls, seen } = await start({
        ai: ['new text'],
        server: [good(4, 'mine'), { body: { messages: ['saved prompt'] } }, good(4, 'new text'), { game: { chat_id: 'chat', summaries: { 8: [{ idxEndGlobal: 8, summary: 'of 8' }] } } }],
    });
    summariesUpdate({ chat_id: 'chat', summaries: { 4: [{ idxEndGlobal: 4, summary: 'of 4', messagesHash: 'hash' }], 8: [{ idxEndGlobal: 8, summary: 'of 8' }] } });
    controls.summarySelect(4);
    controls.write('mine');
    assert.deepEqual([seen.view.shown.draft, seen.view.summaries], ['mine', [{ idx: 4, hasDraft: true }, { idx: 8, hasDraft: false }]]);
    controls.save();
    controls.summarySelect(8);
    await settle();
    // Only what the server doesn't have. Without `generate_data` it isn't for a prompt
    assert.deepEqual([seen.sent[0].summary.idxEndGlobal, seen.sent[0].summary_text, seen.sent[0].summary_edit, seen.sent[0].generate_data], [4, 'mine', true, undefined]);
    assert.equal(seen.view.shown.idx, 8);
    controls.summarySelect(4);
    assert.deepEqual([seen.view.shown.summary.summary, seen.view.shown.draft], ['mine', undefined]);

    controls.write('not saved');
    controls.again();
    await settle();
    assert.equal(seen.confirms, 1);
    assert.deepEqual([seen.sent[1].path, seen.sent[1].summary], ['/summaryBody', { idxEndGlobal: 4, messagesHash: 'hash' }]);
    assert.deepEqual([seen.asked[0].messages[0], seen.view.shown.summary.summary, seen.view.shown.draft], ['saved prompt', 'new text', undefined]);

    controls.write(' ');
    controls.save();
    await settle();
    assert.deepEqual(seen.view.summaries.map(({ idx }) => idx), [8]);
});

test('a change that the server refuses is not lost', async () => {
    const { summariesUpdate, controls, seen } = await start({ server: [new ServerError('The game server doesn\'t answer', 0)] });
    summariesUpdate({ chat_id: 'chat', summaries: { 4: [{ idxEndGlobal: 4, summary: 'of 4' }] } });
    controls.write('mine');
    controls.save();
    await settle();
    assert.equal(seen.view.shown.draft, 'mine');
    assert.deepEqual(seen.toasts, ['error: The summary wasn\'t saved. The game server doesn\'t answer (summary)']);
});

test('the tab follows the open chat', async () => {
    const { summariesUpdate, controls, events, seen } = await start();
    summariesUpdate({ chat_id: 'chat', summaries: { 4: [{ idxEndGlobal: 4, summary: 'of 4' }] } });
    summariesUpdate({ chat_id: 'another', summaries: { 2: [{ idxEndGlobal: 2, summary: 'of 2' }] } });
    controls.chatSelect('another');
    assert.equal(seen.view.shown.idx, 2);
    await events.emit('CHAT_CHANGED');
    assert.equal(seen.view.shown.chat_id, 'chat');
    await events.emit('CHAT_DELETED', 'chat.jsonl');
    assert.equal(seen.view.shown, null);
});
