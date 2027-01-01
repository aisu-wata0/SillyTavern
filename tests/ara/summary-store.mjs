/** Which summaries each chat has, and which one is shown: `node --test tests/ara/summary-store.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { summaryStoreCreate } from '../../public/scripts/ara/summary-store.js';

const summary = (idxEndGlobal, text) => ({ idxEndGlobal, summary: text });
const createWith = (...idxs) => {
    const store = summaryStoreCreate();
    store.select('chat');
    store.update('chat', Object.fromEntries(idxs.map(idx => [idx, [summary(idx, 'older'), summary(idx, `of ${idx}`)]])));
    return store;
};
const shownText = (store) => store.selectedGet()?.summary.summary;

test('the last version of the last summary of the open chat is shown', () => {
    const store = createWith(10, 9, 100);
    assert.deepEqual(store.idxsGet('chat'), [9, 10, 100]);
    assert.equal(shownText(store), 'of 100');
    store.select('chat', 9);
    assert.equal(shownText(store), 'of 9');
    store.select('another');
    assert.equal(store.selectedGet(), null);
    store.update('chat', undefined);
    store.update('chat', {});
    store.select('chat');
    assert.equal(shownText(store), 'of 100');
});

test('one that the server lost stays if it has a text', () => {
    const store = createWith(4);
    store.add({ chat_id: 'chat', summary: { idxEndGlobal: 8 }, generate_data: {} });
    assert.deepEqual([store.selectedGet().idx, shownText(store)], [8, undefined]);
    store.update('chat', { 2: [summary(2, 'of 2')] });
    assert.deepEqual(store.idxsGet('chat'), [2, 4]);
    assert.equal(store.selectedGet().idx, 4);
    store.remove('chat', 4);
    assert.deepEqual(store.idxsGet('chat'), [2]);
});

test('the one that is made ahead of time does not replace what the player reads', () => {
    const store = createWith(4);
    store.add({ chat_id: 'chat', summary: { idxEndGlobal: 8 } }, { isAhead: true });
    assert.equal(store.selectedGet().idx, 4);
    store.save('chat', summary(8, 'of 8'), { isAhead: true });
    store.select('chat', 8);
    assert.deepEqual([store.selectedGet().isAhead, store.selectedGet().request], [true, null]);
    // It's still the one made ahead after the next answer
    store.update('chat', { 4: [summary(4, 'of 4')], 8: [summary(8, 'of 8')] });
    assert.equal(store.selectedGet().isAhead, true);
});

test('what was written and not saved stays with its own summary', () => {
    const store = createWith(4, 8);
    store.draftSet('mine');
    store.select('chat', 4);
    assert.equal(store.selectedGet().draft, undefined);
    store.select('chat', 8);
    assert.equal(store.selectedGet().draft, 'mine');
    // Something else was written while it was being saved
    store.draftDelete('chat', 8, 'another text');
    assert.ok(store.hasDraft('chat', 8));
    store.draftDelete('chat', 8, 'mine');
    assert.ok(!store.hasDraft('chat', 8));
    store.draftSet('mine');
    store.draftSet('of 8');
    assert.ok(!store.hasDraft('chat', 8));
});

test('renaming and deleting a chat', () => {
    const store = createWith(4);
    store.draftSet('mine');
    store.chatRename('chat', 'new name');
    assert.deepEqual(store.chatsGet(), ['new name']);
    assert.deepEqual([store.selectedGet().chat_id, store.selectedGet().draft], ['new name', 'mine']);
    store.chatDelete('new name');
    assert.deepEqual([store.chatsGet(), store.selectedGet()], [[], null]);
});
