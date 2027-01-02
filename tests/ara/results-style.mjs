/** Tests of the designs of the results in JSON: `node --test tests/ara/results-style.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { BLOCK_FIELDS, correctionGetShown, designChoose, designClean, designComplete, designGetCode, designParse, EVENT_FIELDS, eventGetShown, KINDS, PRESETS, templateFill } from '../../public/scripts/ara/results-style.js';

const shown = (event, design = {}) => eventGetShown(event, designComplete(design));
const gold = { type: 'stat_change', stat: 'gold', amount: -5, reason: 'bread', shown: { before: 50, after: 45 } };

test('what each kind of event says', () => {
    const read = (event) => { const { label, value, total, reason, tone } = shown(event); return [label, value, total, reason, tone].join('|'); };
    assert.equal(read(gold), 'Gold|−5|50 → 45|bread|down');
    assert.equal(read({ type: 'stat_change', stat: 'healthMax', amount: 0.1 + 0.2 }), 'Health max|+0.3|||up');
    assert.equal(read({ type: 'stat_set', stat: 'mana', value: 30, reason: '', shown: { before: 80, after: 30, max: 120 } }), 'Mana|= 30|80 → 30 / 120||down');
    assert.equal(read({ type: 'text_set', stat: 'outfit', value: 'Cloak', description: 'gray' }), 'Outfit|Cloak||gray|news');
    assert.equal(read({ type: 'count_add', stat: 'kills', name: 'goblin', amount: 2 }), 'Kills|goblin +2|||up');
    assert.equal(read({ type: 'skill_level_up', skill: 'healing Magic', effect: '', shown: { level: 3 } }), 'healing Magic|level 3|||up');
    assert.equal(read({ type: 'quest_received', quest: 'The cat', description: 'find it' }), 'The cat|new quest||find it|news');
    assert.equal(read({ type: 'dance', stat: 'gold', how: 'well' }), 'Gold|well|||news');
    assert.equal(shown({ type: 'stat_change', stat: 'health', amount: 1, shown: { before: 1, after: 30, max: 40 } }).percent, 75);
    for (const wrong of [{}, { type: 'stat_change' }, { type: 'stat_change', stat: 5, amount: 'x' }, { type: 'skill_xp', skill: null, shown: 'a' }]) {
        assert.ok(shown(wrong));
    }
});

test('the name wins over the kind, the kind over all the events, and those over the preset', () => {
    const design = { style: 'terminal', event: { icon: 'A', color: 'red' }, events: { stat_change: { icon: 'B', label: 'Kind' }, Gold: { icon: 'C' }, health: { hidden: true } } };
    assert.deepEqual([shown(gold, design).icon, shown(gold, design).color, shown(gold, design).label], ['C', 'red', 'Kind']);
    assert.equal(shown({ ...gold, stat: 'mana' }, design).icon, 'B');
    assert.equal(shown({ type: 'quest_complete', quest: 'x' }, design).icon, 'A');
    assert.equal(shown({ type: 'quest_complete', quest: 'x' }, { style: 'terminal' }).icon, '✓');
    assert.equal(shown({ ...gold, stat: 'health' }, design), null);
    assert.equal(shown(gold).icon, 'fa-coins');
    assert.equal(shown(gold, { event: { icon: 'none' } }).icon, '');
    assert.equal(shown(gold, { events: { gold: { label: 'My {name}' } } }).label, 'My Gold');
    assert.deepEqual([shown(gold, { events: { gold: { upIsBad: true } } }).tone, correctionGetShown('Gold = 4', designComplete({})).value], ['up', 'Gold = 4']);
});

test('the presets are complete and have only what exists', () => {
    assert.equal(Object.keys(PRESETS).length, 5);
    for (const [style, { design }] of Object.entries(PRESETS)) {
        assert.deepEqual(designClean(design), design, style);
        const complete = designComplete({ style });
        assert.deepEqual(Object.keys(BLOCK_FIELDS).filter(name => !(name in complete.block)), [], style);
        for (const kind of Object.keys(KINDS)) {
            assert.deepEqual(Object.keys(EVENT_FIELDS).filter(name => !(name in complete.eventGet(kind, 'x'))), [], `${style} ${kind}`);
        }
    }
});

test('what is wrong in a design is left out', () => {
    const design = designClean({ style: 'nope', layout: 'x', size: 999, title: 5, background: 'url(http://a)', textColor: 'red; position: fixed', borderColor: '#fff', other: 1, event: { bold: 'yes', padding: -3 }, events: { gold: { nope: 1 }, health: { icon: '❤' }, mana: null } });
    assert.deepEqual(design, { size: 180, borderColor: '#fff', event: { padding: 0 }, events: { health: { icon: '❤' } } });
    for (const wrong of [null, undefined, 5, 'x', [], { events: [] }, { style: '__proto__' }, { style: {} }]) {
        assert.ok(designComplete(wrong).block.layout);
    }
    assert.equal(designParse('{'), null);
    assert.equal(designParse('[]'), null);
});

test('the design of the card wins over the one for all the chats, and the one that the player has for the card wins over it', () => {
    const own = '{"style":"neon"}';
    const card = { style: 'chips' };
    assert.equal(designChoose({ own, scope: 'all', card }).style, 'chips');
    assert.equal(designChoose({ own, scope: 'card', card }).style, 'neon');
    assert.equal(designChoose({ own, scope: 'all', card: null }).style, 'neon');
    assert.equal(designChoose({ own: '', scope: 'all', card }).style, 'chips');
    assert.deepEqual(designChoose({ own: 'broken', scope: 'chat', card: undefined }), {});
});

test('the HTML of a design gets the values as text, once', () => {
    const values = { label: '<img onerror="x">', value: '{reason}', reason: '', total: '5' };
    assert.equal(templateFill('{icon}{label} {value}{x}[[ ({total})]][[ "{reason}"]]', values, { icon: '<i></i>' }), '<i></i>&#60;img onerror=&#34;x&#34;&#62; {reason}{x} (5)');
    assert.equal(templateFill('[[no names]] $&', values), 'no names $&');
});

test('the code for a card gives the same design', () => {
    const design = { style: 'chips', title: 'A "b"\n', events: { gold: { icon: '💰' }, 'Healing Magic': { hidden: true } } };
    assert.deepEqual(new Function(`return {${designGetCode(design)}}`)(), { results: { json: { design } } });
});
