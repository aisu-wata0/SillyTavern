/** The notes that the AI writes before a reply: `node --test tests/ara/briefing.mjs`. How they're used in a whole turn is in `turn.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import defaults from '../../public/scripts/ara/config-default.js';
import { pageLoad } from './page.mjs';

const system = (content) => ({ role: 'system', content });
const user = (content) => ({ role: 'user', content });
const assistant = (content) => ({ role: 'assistant', content });
const { briefingGetPrompt, briefingRequestCreate, notesAdd, notesClean } = await pageLoad('briefing.js', {
    'script.js': { substituteParams: (text) => text.replaceAll('{{user}}', 'Mary') },
    'ara/ai-request.js': {}, 'ara/capture.js': {}, 'ara/notices.js': {}, 'ara/player-config.js': {},
});
const contents = (messages) => messages.map(({ content }) => content);

test('the default is off, and its texts have what is filled in', () => {
    assert.equal(defaults.briefing.enabled, false);
    assert.equal(defaults.briefing.presetExclude, false);
    assert.equal(defaults.review.presetExclude, false);
    assert.ok(defaults.briefing.prompt.includes('{words}') && defaults.briefing.format.includes('{notes}'));
});

test('the card can change what is asked, if the player lets it', () => {
    const game = { briefingPrompt: 'Of the card' };
    assert.equal(briefingGetPrompt({ prompt: 'Mine', cardCanOverride: true }, game), 'Of the card');
    assert.equal(briefingGetPrompt({ prompt: 'Mine', cardCanOverride: false }, game), 'Mine');
    for (const other of [undefined, {}, { briefingPrompt: '' }, { briefingPrompt: ' \n' }, { briefingPrompt: 5 }]) {
        assert.equal(briefingGetPrompt({ prompt: 'Mine', cardCanOverride: true }, other), 'Mine');
    }
});

test('the request has the prompt of the game and the question, without what is only for the reply', () => {
    const prefill = assistant('Sure:');
    const generate_data = {
        model: 'm', char_name: 'Sister RPG', stream: true, n: 3, tools: [{}], tool_choice: 'auto', assistant_prefill: 'Sure', reasoning_effort: 'high',
        messages: [system('You are Lily.\nCard'), assistant('Hello'), user('Hi'), prefill, system('Rules')],
    };
    const before = structuredClone(generate_data);
    const options = { briefing: { prompt: 'Notes for {{user}}, {words} words, {words}!', words: 100 }, game: { sheet: { charName: 'Lily' } }, presetTexts: [system('You are Sister RPG.')], prefill, isContinue: false };
    const request = briefingRequestCreate(generate_data, options);
    assert.deepEqual(contents(request.messages), ['You are Lily.\nCard', 'Hello', 'Hi', 'Rules', 'Notes for Mary, 100 words, 100!']);
    assert.equal(request.messages.at(-1).role, 'user');
    assert.deepEqual(JSON.parse(JSON.stringify({ ...request, messages: 0 })), { model: 'm', char_name: 'Sister RPG', stream: false, messages: 0, request_images: false, reasoning_effort: 'medium', verbosity: 'low' });
    assert.deepEqual(generate_data, before);
    const excluded = briefingRequestCreate(generate_data, { ...options, briefing: { ...options.briefing, presetExclude: true } });
    assert.equal(excluded.messages[0].content, 'Card');
    // In "continue", the last reply is a part of the story
    const going = briefingRequestCreate({ messages: [user('Hi'), system('Rules'), assistant('The goblin')] }, { ...options, prefill: null, isContinue: true });
    assert.deepEqual(contents(going.messages).slice(0, 3), ['Hi', 'Rules', 'The goblin']);
    assert.match(going.messages.at(-1).content, /isn't finished[\s\S]*Notes for Mary/);
});

test('the notes go before the last instructions, and never after what the AI continues', () => {
    const add = (messages, options) => contents(notesAdd(messages, 'NOTES', options));
    const prefill = assistant('Sure:');
    assert.deepEqual(add([system('Card'), user('Hi')]), ['Card', 'Hi', 'NOTES']);
    assert.deepEqual(add([system('Card'), user('Hi'), system('Rules')]), ['Card', 'Hi', 'NOTES', 'Rules']);
    assert.deepEqual(add([user('Hi'), system('Rules'), prefill], { prefill }), ['Hi', 'NOTES', 'Rules', 'Sure:']);
    assert.deepEqual(add([system('Card')]), ['Card', 'NOTES']);
    assert.deepEqual(add([user('Hi'), system('Rules'), assistant('The goblin')], { isContinue: true }), ['Hi', 'Rules', 'NOTES', 'The goblin']);
    assert.deepEqual(add([user('Hi'), assistant('The goblin'), system('Continue')], { isContinue: true }), ['Hi', 'NOTES', 'The goblin', 'Continue']);
    assert.deepEqual(add([assistant('Hello'), user('I atta')], { isContinue: true }), ['Hello', 'NOTES', 'I atta']);
});

test('the notes have no results, no thinking, and a limit', () => {
    assert.equal(notesClean('<Thinking>Hm</Thinking>\n<private_notes>\n- One\n```\nGold: 5\n```\n</private_notes>', 100), '- One\n\nGold: 5');
    assert.equal(notesClean('<think>Hm</think>- One\n```ara-json\n{"events":[]}\n```\n- Two\n```json\n{"events":[', 100), '- One\n\n- Two');
    const long = Array.from({ length: 500 }, (_, i) => `w${i}`).join(' ');
    assert.equal(notesClean(long, 100).split(' ').length, 150);
    assert.equal(notesClean('字'.repeat(5000), 100).length, 1350);
    assert.equal(notesClean('```\n```', 100), '');
});
