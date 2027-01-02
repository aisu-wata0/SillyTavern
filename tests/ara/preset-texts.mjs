/** Leaving the prompts of the player's preset out of a request: `node --test tests/ara/preset-texts.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { presetExclude, presetRemove, presetTextsGet, presetTextsKeep } from '../../public/scripts/ara/preset-texts.js';

const system = (content) => ({ role: 'system', content });
const user = (content) => ({ role: 'user', content });
const assistant = (content) => ({ role: 'assistant', content });
const MAIN = 'Write the next reply of {{char}}.\n\nBe creative.';
const contents = (messages) => messages.map(({ content }) => content);

test('the texts of the preset are kept, and not what only has its place in it', () => {
    const substitute = (text) => text.replaceAll('{{char}}', 'Lily');
    const ofPreset = [{ identifier: 'main', content: MAIN }, { identifier: 'charDescription', marker: true }, { identifier: 'jailbreak', content: 'Be nice.' }, { identifier: 'mine', content: 'Mine', role: 'user' }, { identifier: 'off', content: 'Off' }, { identifier: 'nsfw', content: '' }];
    const prompts = [
        { identifier: 'main', role: 'system', content: substitute(MAIN) }, { identifier: 'charDescription', role: 'system', content: 'Card' },
        // The card replaced it, its text stays
        { identifier: 'jailbreak', role: 'system', content: 'Rules of the card.\nBe nice.' },
        { identifier: 'mine', role: 'user', content: 'Mine' }, { identifier: 'nsfw', role: 'system', content: '' }, { identifier: 'authorsNote', role: 'system', content: 'Note' },
    ];
    presetTextsKeep(prompts, { ofPreset, overridden: ['jailbreak'], substitute });
    assert.deepEqual(presetTextsGet(), [system(substitute(MAIN)), system('Be nice.'), user('Mine')]);
    assert.deepEqual(contents(presetRemove([system('Card\nRules of the card.\nBe nice.\nMore')], presetTextsGet())), ['Card\nRules of the card.\nMore']);
});

test('they are taken out of the messages, mixed with the card or alone', () => {
    const texts = [system(MAIN), system('Be nice.')];
    const mixed = [system(`World\n${MAIN}\nCard`), assistant('Hello'), user('Be nice.'), system('Be nice.')];
    const before = structuredClone(mixed);
    assert.deepEqual(presetRemove(mixed, texts), [system('World\nCard'), assistant('Hello'), user('Be nice.')]);
    assert.deepEqual(mixed, before);
    assert.deepEqual(contents(presetRemove([system(MAIN), system('Card'), user('Hi')], texts)), ['Card', 'Hi']);
    // The game server cuts the spaces at the end of the lines, and has its own instructions around them or in the middle
    assert.deepEqual(contents(presetRemove([system('Card'), user('Hi'), system('Card rule\nBe nice.\n\nJSON')], [system('Be nice.  \r\n')])), ['Card', 'Hi', 'Card rule\n\nJSON']);
    assert.deepEqual(contents(presetRemove([system('<a>\nOne.\nTwo.\nCard rule</a>')], [system('<a>\nOne.\nTwo.\n</a>')])), ['Card rule</a>']);
    // Nothing that is only a part of a line, or that is alike
    const other = [system('Card: Be nice. Always'), user('Hi')];
    assert.deepEqual(presetRemove(other, texts), other);
    assert.deepEqual(presetRemove(other, []), other);
});

test('the name of the card can be another one after the game server', () => {
    const messages = [system('You are Lily.\nCard'), user('Hi')];
    const names = { cardName: 'Sister RPG', charName: 'Lily' };
    assert.deepEqual(contents(presetRemove(messages, [system('You are Sister RPG.')], names)), ['Card', 'Hi']);
    assert.deepEqual(contents(presetRemove(messages, [system('You are Sister RPG.')])), ['You are Lily.\nCard', 'Hi']);
});

test('messages of other roles are only taken whole, and never the last one of the player', () => {
    const texts = [user('Go on.'), assistant('Sure:')];
    assert.deepEqual(contents(presetRemove([system('Card'), user('Go on.'), assistant('Sure:'), user('Go on.')], texts)), ['Card', 'Go on.']);
    const story = [user('Go on. Now.'), assistant('Sure: yes'), user('Go on.')];
    assert.deepEqual(presetRemove(story, texts), story);
    const withFiles = [user([{ type: 'text', text: 'Go on.' }]), user('x')];
    assert.deepEqual(presetRemove(withFiles, texts), withFiles);
});

test('a request without them starts with the whole card', () => {
    const request = { model: 'm', assistant_prefill: 'Sure', messages: [system(MAIN), system('Card'), system('Scenario'), { role: 'system', name: 'example_user', content: 'Example' }, assistant('Hello'), user('Hi')] };
    const { messages, ...others } = presetExclude(request, [system(MAIN)]);
    assert.deepEqual(contents(messages), ['Card\nScenario', 'Example', 'Hello', 'Hi']);
    assert.deepEqual(others, { model: 'm', assistant_prefill: undefined });
    assert.equal(request.messages.length, 6);
});
