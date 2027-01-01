/** The votes of the chat of a stream: `node --test tests/ara/voting.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { eventTypes, eventsCreate, localStorageCreate, pageLoad } from './page.mjs';

const wait = (ms = 5) => new Promise(resolve => setTimeout(resolve, ms));

/** A page with one reply with choices, and a bot that remembers what it was asked */
async function start({ options = ['Run', '[Fight]'], voting = {}, stored = {} } = {}) {
    const page = { options, isBusy: false, sent: [], notices: [], asked: [], status: {}, shown: null, sources: [], scrolled: [], chat: [{}, {}], chatId: 'a' };
    const config = { voting: { enabled: true, url: 'http://votes/', noVotes: 'random', ...voting } };
    const events = eventsCreate();
    let tick;
    const realInterval = globalThis.setInterval;
    globalThis.localStorage = localStorageCreate(stored);
    globalThis.document = { getElementById: (id) => ({ scrollIntoView: () => page.scrolled.push(id) }) };
    globalThis.EventSource = class {
        constructor(url) { this.url = url; page.sources.push(this); }
        close() { this.isClosed = true; }
    };
    globalThis.fetch = async (url, { body }) => {
        const path = url.replace('http://votes/story/', '');
        page.asked.push([path, JSON.parse(body)]);
        const status = page.status[path] ?? 204;
        return { ok: status < 400, status, text: async () => 'no' };
    };
    const { votingInit } = await pageLoad('voting.js', {
        'script.js': { chat: page.chat, getCurrentChatId: () => page.chatId },
        'events.js': { eventSource: events, event_types: eventTypes },
        'ara/choices.js': {
            choicesAreBusy: () => page.isBusy, choicesGetLast: () => page.options,
            choicesShowVotes: (counts) => { page.shown = counts; }, choiceSend: (text) => page.sent.push(text),
        },
        'ara/log.js': { logDebug() { }, logWarn() { }, errorGetText: String },
        'ara/notices.js': { noticeShow: (_type, text) => page.notices.push(text) },
        'ara/player-config.js': { configGet: () => config, configSet: ([, name], value) => { config.voting[name] = value; } },
    });
    globalThis.setInterval = (action) => { tick = action; };
    votingInit();
    globalThis.setInterval = realInterval;
    const rules = { NoVotes: 'random' };
    const send = async (Round = null, more = {}) => {
        page.sources.at(-1).onmessage({ data: JSON.stringify({ Rules: rules, Open: true, Round, ...more }) });
        await wait();
    };
    const key = () => page.asked.findLast(([path]) => path === 'round')[1].Key;
    const round = (more) => ({ Key: key(), ID: 1, Phase: 'voting', Counts: [0, 0], Winner: -1, Reason: '', ...more });
    await tick();
    return Object.assign(page, { config, events, tick, rules, send, key, round });
}

test('a reply is voted once, and its winner is sent once', async () => {
    const page = await start();
    assert.equal(page.sources[0].url, 'http://votes/story/events');
    await page.send();
    await page.tick();
    await page.events.emit('CHAT_CHANGED');
    await wait();
    // Until the bot says that it has it, asking again changes nothing there
    assert.ok(page.asked.every(([path, { Key, Choices }]) => path === 'round' && Key === page.key() && Choices.length === 2));
    page.asked.length = 1;
    await page.send(page.round({ Counts: [1, 2] }));
    assert.deepEqual(page.shown, [1, 2]);
    await page.send(page.round({ Phase: 'reveal', Counts: [1, 2], Winner: 1, Reason: 'votes' }));
    assert.deepEqual([page.sent, page.asked.length], [[], 1]);
    await page.send(page.round({ Phase: 'ready', Counts: [1, 2], Winner: 1, Reason: 'votes' }));
    assert.deepEqual(page.sent, ['[Fight]']);
    assert.deepEqual(page.asked.at(-1), ['take', { Key: page.key(), ID: 1 }]);
    assert.deepEqual(page.notices, ['[Fight] (2 of 3 votes)']);
    await page.send(page.round({ Phase: 'taken', Winner: 1 }));
    await page.tick();
    assert.equal(page.sent.length, 1);
});

test('another page can take the winner first', async () => {
    const page = await start();
    await page.send();
    page.status.take = 409;
    await page.send(page.round({ Phase: 'ready', Winner: 0, Reason: 'nobody' }));
    assert.deepEqual(page.sent, []);
});

test('when the player chooses, the vote is closed, and the next reply has its own', async () => {
    const page = await start();
    await page.send();
    const first = page.key();
    await page.send(page.round());
    page.isBusy = true;
    await page.tick();
    await page.tick();
    assert.deepEqual(page.asked.slice(1), [['close', { Key: first }]]);
    await page.send(null);
    page.isBusy = false;
    page.chat.push({}, {});
    await page.tick();
    assert.notEqual(page.key(), first);
    page.options = [];
    await page.tick();
    assert.equal(page.asked.at(-1)[0], 'close');
});

test('two pages do not take the vote from each other', async () => {
    const page = await start();
    await page.send();
    await page.send({ ...page.round(), Key: 'of another page' });
    await page.tick();
    assert.equal(page.asked.length, 1);
});

test('without votes it can wait for the player, and off or with one choice it asks nothing', async () => {
    const page = await start();
    await page.send();
    await page.send(page.round({ Phase: 'mine', Reason: 'nobody' }));
    await page.tick();
    assert.deepEqual([page.notices, page.sent], [['Nobody voted, so the choice is yours'], []]);
    const paused = await start();
    await paused.send(null, { Open: false });
    assert.deepEqual(paused.asked, []);
    await paused.send(null);
    assert.equal(paused.asked.length, 1);
    const single = await start({ options: ['Run'] });
    await single.send();
    assert.deepEqual(single.asked, []);
});

test('what happens when nobody votes is the same here and in Studio', async () => {
    const stored = {};
    const page = await start({ options: [], stored });
    page.rules.NoVotes = 'wait';
    await page.send();
    assert.deepEqual([page.config.voting.noVotes, page.asked], ['wait', []]);
    page.config.voting.noVotes = 'mine';
    await page.tick();
    assert.deepEqual(page.asked, [['settings', { NoVotes: 'mine' }]]);
    page.rules.NoVotes = 'mine';
    await page.send();
    assert.equal(page.asked.length, 1);
    // Changed here while the bot was off
    const later = await start({ options: [], stored, voting: { noVotes: 'random' } });
    later.rules.NoVotes = 'mine';
    await later.send();
    assert.deepEqual(later.asked, [['settings', { NoVotes: 'random' }]]);
    // Changed in both
    const both = await start({ options: [], stored: { 'ARA_local.voting_no_votes': 'random' }, voting: { noVotes: 'mine' } });
    both.rules.NoVotes = 'wait';
    await both.send();
    assert.deepEqual([both.config.voting.noVotes, both.asked], ['wait', []]);
});

test('it connects again after a while, and stops when voting is turned off', async () => {
    const page = await start();
    await page.send();
    page.sources[0].onerror();
    await page.tick();
    assert.deepEqual([page.sources.length, page.sources[0].isClosed, page.notices.length], [1, true, 1]);
    const realNow = Date.now;
    Date.now = () => realNow() + 6000;
    try {
        await page.tick();
        assert.equal(page.sources.length, 2);
        await page.send();
        page.config.voting.enabled = false;
        await page.tick();
        await page.tick();
        assert.deepEqual([page.sources.length, page.sources[1].isClosed, page.asked.at(-1)[0]], [2, true, 'close']);
    } finally {
        Date.now = realNow;
    }
});

test('a failed request is not repeated each second', async () => {
    const page = await start();
    page.status.round = 500;
    await page.send();
    await page.tick();
    await page.tick();
    assert.equal(page.asked.length, 1);
});

test('"!scroll" shows a part of the sheet, but not an old one', async () => {
    const page = await start({ options: [] });
    await page.send(null, { Scroll: { ID: 1, To: 'old' } });
    await page.send(null, { Scroll: { ID: 2, To: 'health' } });
    await page.send(null, { Scroll: { ID: 2, To: 'health' } });
    assert.deepEqual(page.scrolled, ['sheet-health']);
});
