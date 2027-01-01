/** Clicking a choice. The votes are in `voting.mjs`: `node --test tests/ara/choices.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { eventTypes, eventsCreate, pageLoad } from './page.mjs';

/** A page with one message with choices. `send` is what SillyTavern does with the text of the message box */
async function start({ options = ['Run', '[Fight]'], send = async () => { }, config = {}, isGenerating = () => false } = {}) {
    const listeners = {};
    const textarea = { value: '', dispatchEvent() { } };
    const elements = options.map(textContent => ({ textContent, classes: [], classList: { add(name) { elements.find(one => one.classList === this).classes.push(name); } } }));
    elements.forEach((element) => {
        element.closest = (selector) => selector.includes('RPG-choice-option') ? element : null;
        element.click = () => listeners.click({ target: element });
    });
    globalThis.document = {
        addEventListener: (name, listener) => { listeners[name] = listener; },
        querySelector: (selector) => selector === '#send_textarea' ? textarea : null,
        querySelectorAll: (selector) => selector.includes('option') ? elements : elements.length ? [{ querySelectorAll: () => elements }] : [],
        getElementById: () => null,
    };
    const events = eventsCreate();
    const sent = [];
    const fakes = {
        'script.js': { isGenerating, sendTextareaMessage: async () => { sent.push(textarea.value); await send({ textarea, events }); } },
        'events.js': { eventSource: events, event_types: eventTypes },
        'ara/player-config.js': { rpgIsOn: () => true, configGet: () => ({ ui: { choiceKeys: true }, ...config }) },
    };
    const choices = await pageLoad('choices.js', fakes);
    choices.choicesInit();
    return { ...choices, fakes, events, textarea, elements, sent, listeners };
}
const wait = (ms = 5) => new Promise(resolve => setTimeout(resolve, ms));

test('a clicked choice is sent in brackets, and marked for the style of the card', async () => {
    const { elements, sent } = await start();
    elements[0].click();
    await wait();
    elements[1].click();
    await wait();
    assert.deepEqual(sent, ['[Run]', '[Fight]']);
    assert.deepEqual(elements[0].classes, ['custom-RPG-choice-selected']);
});

test('what the player was writing comes back, and only when the choice was taken', async () => {
    const { elements, sent, textarea } = await start({
        send: async ({ textarea, events }) => {
            // An extension can take its time
            await wait(10);
            assert.equal(textarea.value, '[Run]');
            textarea.value = '';
            await events.emit('MESSAGE_SENT');
            assert.equal(textarea.value, 'my text');
            textarea.value = 'my text, and more';
            await wait();
        },
    });
    textarea.value = 'my text';
    elements[0].click();
    await wait(40);
    assert.deepEqual([textarea.value, sent.length], ['my text, and more', 1]);
});

test('if SillyTavern does not send it, the text is as before', async () => {
    const { elements, textarea } = await start();
    textarea.value = 'my text';
    elements[0].click();
    await wait();
    assert.equal(textarea.value, 'my text');
});

test('a second click does nothing until the first one ends', async () => {
    const { elements, sent } = await start({ send: () => wait(20) });
    elements[0].click();
    elements[0].click();
    elements[1].click();
    await wait(40);
    assert.deepEqual(sent, ['[Run]']);
    const busy = await start({ isGenerating: () => true });
    busy.elements[0].click();
    assert.deepEqual(busy.sent, []);
});

test('the number keys pick a choice, but not while something is written', async () => {
    const { listeners, sent } = await start();
    const press = async (key, more = {}) => {
        listeners.keydown({ key, target: { closest: () => null }, preventDefault() { }, ...more });
        await wait();
    };
    await press('2');
    await press('3');
    await press('1', { ctrlKey: true });
    await press('1', { target: { closest: () => ({}) } });
    assert.deepEqual(sent, ['[Fight]']);
});
