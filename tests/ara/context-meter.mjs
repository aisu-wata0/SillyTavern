/** Tests of the text of the context meter: `node --test tests/ara/context-meter.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { contextDescribe } from '../../public/scripts/ara/context-meter.js';

const context = { tokens: 500, limit: 1000, messages: 20, messagesSummarized: 0, messagesLeftOut: 0, hasSummaries: true, turns: 7 };
const read = (changes) => contextDescribe({ ...context, ...changes });

test('what it says', () => {
    assert.deepEqual([read().percent, read().short, read().isLow], [50, '7 turns', false]);
    assert.match(read().text, /All 20 messages are in the prompt\. About 7 turns until the next summary\.$/);
    assert.match(read({ messagesSummarized: 12, turns: 1 }).text, /12 messages of 20 are in the summary\. About 1 turn until/);
    assert.match(read({ hasSummaries: false, messagesLeftOut: 1, turns: 0 }).text, /1 message of 20 is left out.*Each new message leaves an old one out/);
    assert.equal(read({ turns: 0 }).short, 'summary soon');
    assert.deepEqual([read({ turns: null }).short, read({ turns: null }).isLow], ['', false]);
    assert.equal(read({ tokens: 5000 }).percent, 100);
});

test('without numbers there is no meter', () => {
    for (const nothing of [undefined, null, {}, { limit: 0 }]) {
        assert.equal(contextDescribe(nothing), null);
    }
});
