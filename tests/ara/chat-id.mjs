/** Which chat each request is of, with branches, copies and new names: `node --test tests/ara/chat-id.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { eventTypes, eventsCreate, pageLoad } from './page.mjs';

/** `disk` has the names of the chats of each character. Opens one chat, and returns what it sends and what its file has */
async function open({ name, metadata = {}, avatar = 'Mary.png', group = null, disk = {}, groups = [], isOn = true }) {
    const events = eventsCreate();
    let asked = 0;
    globalThis.fetch = async (_url, { body }) => {
        asked += 1;
        const files = disk[JSON.parse(body).avatar_url];
        return { ok: true, json: async () => files ? files.map(file => ({ file_name: `${file}.jsonl`, file_id: file })) : { error: true } };
    };
    const script = { characters: [{ avatar }], this_chid: 0, chat_metadata: metadata, getCurrentChatId: () => name, getRequestHeaders: () => ({}) };
    const page = await pageLoad('chat-id.js', {
        'script.js': script,
        'events.js': { eventSource: events, event_types: eventTypes },
        'group-chats.js': { groups, selected_group: group },
        'utils.js': { getStringHash: (text, seed = 0) => [...text].reduce((hash, letter) => (hash * 31 + letter.charCodeAt(0)) >>> 0, seed + 7) },
        'ara/player-config.js': { rpgIsOn: () => isOn },
        'ara/log.js': { logError: (_where, error) => { throw error; } },
    });
    page.chatIdInit();
    await events.emit('CHAT_CHANGED');
    return { sent: await page.chatIdentityGet(name), other: await page.chatIdentityGet('Another'), metadata, asked };
}
/** What SillyTavern writes in a branch or a checkpoint */
const branchCreate = (metadata, main_chat) => ({ ...structuredClone(metadata), main_chat });

test('a chat gets an id that stays, also when it is not saved', async () => {
    const first = await open({ name: 'Story', metadata: { integrity: 'a' } });
    assert.match(first.sent.chat_uid, /^Story \w+$/);
    assert.equal(first.sent.chat_from, undefined);
    assert.deepEqual(first.other, {});
    assert.deepEqual((await open({ name: 'Story', metadata: first.metadata })).sent, first.sent);
    assert.deepEqual((await open({ name: 'Story', metadata: { integrity: 'a' } })).sent, first.sent);
    for (const other of [{ avatar: 'John.png', metadata: { integrity: 'a' } }, { metadata: { integrity: 'b' } }]) {
        assert.notEqual((await open({ name: 'Story', ...other })).sent.chat_uid, first.sent.chat_uid);
    }
    assert.ok((await open({ name: 'x'.repeat(200) })).sent.chat_uid.length <= 100);
});

test('with a new name it is the same chat', async () => {
    const { metadata, sent } = await open({ name: 'Story' });
    assert.deepEqual((await open({ name: 'Better', metadata, disk: { 'Mary.png': ['Better', 'Other'] } })).sent, sent);
    // The character got another name, its folder isn't there anymore
    assert.deepEqual((await open({ name: 'Better', avatar: 'Marie.png', metadata, disk: { 'Marie.png': ['Better'] } })).sent, sent);
});

test('a branch is another chat, that knows where it comes from', async () => {
    const main = await open({ name: 'Story' });
    const disk = { 'Mary.png': ['Story', 'Story - Branch #1', 'Branch of it'] };
    const branch = await open({ name: 'Story - Branch #1', metadata: branchCreate(main.metadata, 'Story'), disk });
    assert.notEqual(branch.sent.chat_uid, main.sent.chat_uid);
    assert.deepEqual(branch.sent.chat_from, [{ uid: main.sent.chat_uid, name: 'Story' }]);
    const second = await open({ name: 'Branch of it', metadata: branchCreate(branch.metadata, 'Story - Branch #1'), disk });
    assert.deepEqual(second.sent.chat_from, [{ uid: branch.sent.chat_uid, name: 'Story - Branch #1' }, { uid: main.sent.chat_uid, name: 'Story' }]);
    // The main chat was deleted or has another name now
    const alone = await open({ name: 'Story - Branch #1', metadata: branchCreate(main.metadata, 'Story'), disk: {} });
    assert.deepEqual(alone.sent, branch.sent);
    // The branch is renamed before and after it's opened
    assert.deepEqual((await open({ name: 'New', metadata: branch.metadata, disk: {} })).sent, branch.sent);
    assert.equal((await open({ name: 'New', metadata: branchCreate(main.metadata, 'Story'), disk })).sent.chat_from[0].uid, main.sent.chat_uid);
});

test('a copied file is another chat', async () => {
    const main = await open({ name: 'Story' });
    const from = [{ uid: main.sent.chat_uid, name: 'Story' }];
    const copy = (options) => open({ metadata: structuredClone(main.metadata), disk: { 'Mary.png': ['Story', 'Copy'] }, ...options });
    assert.deepEqual((await copy({ name: 'Copy' })).sent.chat_from, from);
    assert.deepEqual((await copy({ name: 'Mary - 2027-01-01 imported', disk: {} })).sent.chat_from, from);
    // The same name in a copy of the character
    assert.deepEqual((await copy({ name: 'Story', avatar: 'Mary1.png' })).sent.chat_from, from);
    // A group made from the chat
    assert.deepEqual((await copy({ name: 'Group chat', group: '5', groups: [{ id: '5', chats: ['Group chat'] }] })).sent.chat_from, from);
});

test('nothing is written in a chat with the RPG off', async () => {
    const events = await open({ name: null, isOn: false });
    assert.deepEqual([events.metadata, events.sent, events.asked], [{}, {}, 0]);
});
