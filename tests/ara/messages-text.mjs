/** What the RPG changes in the prompt and in the replies: `node --test tests/ara/messages-text.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { prefillFind, promptComplete, responseSetText, resultsRemove, reviewCreate, storyLineFind } from '../../public/scripts/ara/messages-text.js';

const system = (content) => ({ role: 'system', content });
const user = (content) => ({ role: 'user', content });
const assistant = (content) => ({ role: 'assistant', content });

test('the prefill is the short message of the AI in the end, and not a reply', () => {
    const prefill = assistant('Sure:');
    assert.equal(prefillFind([user('Hi'), prefill]), prefill);
    assert.equal(prefillFind([user('Hi'), system('Rules'), prefill], 'swipe'), prefill);
    for (const messages of [[], [prefill], [user('Hi')], [assistant('Hello'), system('Rules'), prefill], [user('Hi'), assistant('x'.repeat(80))], [user('Hi'), assistant([{ type: 'text' }])]]) {
        assert.equal(prefillFind(messages), null);
    }
    assert.equal(prefillFind([user('Hi'), prefill], 'continue'), null);
});

test('the prefill is the last message, also after what the game server adds', () => {
    const prefill = assistant('Sure:');
    const texts = (messages) => promptComplete(messages, { prefill }).map(({ content }) => content);
    assert.deepEqual(texts([user('Hi'), prefill, system('Rules of the game')]), ['Hi', 'Rules of the game', 'Sure:']);
    assert.deepEqual(texts([user('Hi'), prefill]), ['Hi', 'Sure:']);
    assert.deepEqual(texts([user('Hi'), system('Rules')]), ['Hi', 'Rules', 'Sure:']);
    // A reply of the story with the same words stays
    assert.deepEqual(texts([prefill, user('Hi'), system('Rules')]), ['Sure:', 'Hi', 'Rules', 'Sure:']);
});

test('the last line of the story is the one before the results', () => {
    assert.equal(storyLineFind([assistant('One.\nTwo.\n\n```\nHP: 1\n```')]), 'Two.');
    assert.equal(storyLineFind([assistant('One.\nTwo.\n\n'), user('Hi')]), 'Two.');
    assert.equal(storyLineFind([assistant('```\nHP: 1\n```\nThen this.')]), 'Then this.');
    assert.equal(storyLineFind([user('Hi')]), null);
    assert.equal(storyLineFind([assistant([{ type: 'image_url' }])]), null);
});

test('the story line is written in the instructions as it is, in all the places', () => {
    const messages = [system('{story_line_latest}'), assistant('He paid $& and $$.'), user('{story_line_latest}'), system([{ type: 'text', text: 'x' }]), system('After "{story_line_latest}", "{story_line_latest.slice}", "{story_line_latest}"')];
    const before = structuredClone(messages);
    const after = promptComplete(messages, { prefill: null });
    assert.equal(after.at(-1).content, 'After "He paid $& and $$.", "He paid $& and $$.", "He paid $& and $$."');
    // The card, and what the player wrote
    assert.deepEqual(after.slice(0, 4), before.slice(0, 4));
    assert.deepEqual(messages, before);
});

test('the plan of the card goes before each reply but the first message', () => {
    const after = promptComplete([assistant('Hello'), user('Hi'), assistant('Reply'), user('Ok')], { prefill: null, planningStr: 'Plan. ' });
    assert.deepEqual(after.map(({ content }) => content), ['Hello', 'Hi', 'Plan. Reply', 'Ok']);
    assert.deepEqual(promptComplete([user('Hi'), assistant(''), system('Rules')], {}).length, 2);
});

test('the review asks with the story of the reply, and the instructions of the player', () => {
    const reply = '<Thinking>Hm</Thinking>\nThe goblin $& falls.\nIt is dead.\n```\nHP: 1\n```';
    const { story, request } = reviewCreate(reply, {
        messages: [user('Hi'), system('Title\nBe nice.')], generate_data: { messages: [system('Card'), user('Hi'), assistant('Sure:')], n: 3, model: 'm' },
        reviewPrompt: 'After "{text_result_first_line}" and "{text_result_first_line.slice}"', prefill: assistant('Sure:'),
    });
    assert.equal(story, '<Thinking>Hm</Thinking>\nThe goblin $& falls.\nIt is dead.');
    assert.deepEqual(request.messages, [system('Card'), user('Hi'), assistant('The goblin $& falls.\nIt is dead.'), user('Be nice.\n\nAfter "The goblin $& falls." and "The goblin $& falls."')]);
    assert.deepEqual([request.n, request.model, request.reasoning_effort], [undefined, 'm', 'low']);
    assert.equal(reviewCreate(reply, { messages: [], generate_data: { messages: [] }, review: { prompt: 'Only if it is always' } }), null);
});

test('results can be removed, and a response without text can get one', () => {
    assert.equal(resultsRemove('One.\n\n```\nHP: 1\n```\nTwo `code`.'), 'One.\nTwo .');
    const data = { content: [{ type: 'thinking', thinking: 'Hm' }] };
    responseSetText(data, 'New');
    assert.deepEqual(data.content.at(-1), { type: 'text', text: 'New' });
});
