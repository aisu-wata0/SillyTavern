/** Tests of what the RPG panel reads from the sheet: `node --test tests/ara/sheet.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { getChanges, getLabel, getMainNumbers, getNumbers, getQuests, toSavedSheet } from '../../public/scripts/ara/sheet-data.js';

const sheet = {
    charName: 'Mary',
    stats: { value: { gold: 62 }, value_max: { health: 65, healthMax: 100 }, event_count: { exp: 3, expMax: 9, lvl: 2 } },
    skills: { 'healing magic': { lvl: 2, exp: 3, changes: { exp: 3, lvl: 1 } }, 'sword mastery': { lvl: 0, new: true }, cooking: { lvl: 1 } },
    quests: {
        received: { 'old mill': { description: 'Who lives there', progress_count: 0 }, 'lost cat': { progress_count: 1, comments: ['Paw prints'], changes: { progress_count: 1 } } },
        complete: { bread: { completion_msg: 'Thanks', new: true } },
    },
    changes: { gold: 50, health: -20, charClass: 'Healer', skills: {}, nothing: 0 },
    render: { text: 'Text', prompt: 'Prompt' },
    message_count: { all: 3 },
};

test('the names of the stats are readable', () => {
    assert.equal(getLabel('sword_mastery'), 'Sword mastery');
    assert.equal(getLabel('charClass'), 'Char class');
});

test('a maximum is part of its stat', () => {
    assert.deepEqual(getNumbers(sheet).map(({ id, value, max }) => [id, value, max]), [
        ['value.gold', 62, undefined], ['value_max.health', 65, 100], ['event_count.exp', 3, 9], ['event_count.lvl', 2, undefined],
    ]);
    assert.deepEqual(getNumbers(undefined), []);
});

test('the changes of the last reply have the new values', () => {
    assert.deepEqual(getChanges(sheet).map(({ label, text, tone }) => `${label}|${text}|${tone}`), [
        'Gold|+50 (62)|plus', 'Health|\u221220 (65/100)|minus', 'Char class|Healer|new',
        'Healing magic|level 2|plus', 'Healing magic|+3 XP|plus', 'Sword mastery|new skill|new',
        'Lost cat|quest progress|plus', 'Bread|quest complete|plus',
    ]);
    assert.deepEqual(getChanges({}), []);
    assert.deepEqual(getChanges({ changes: { gold: 0.1 + 0.2 } })[0].text, '+0.3');
});

test('the quests, the newest first', () => {
    const { open, complete } = getQuests(sheet);
    assert.deepEqual(open.map(({ name }) => name), ['Lost cat', 'Old mill']);
    assert.equal(complete[0].completion, 'Thanks');
    assert.deepEqual(getQuests({ quests: {} }), { open: [], complete: [] });
});

test('the small sheet has the main numbers, or the chosen ones', () => {
    assert.deepEqual(getMainNumbers(sheet).map(({ name }) => name), ['health', 'gold']);
    assert.deepEqual(getMainNumbers(sheet, ['Gold', 'LVL', 'missing']).map(({ name }) => name), ['gold', 'lvl']);
});

test('what the browser keeps has no prompt', () => {
    const saved = toSavedSheet(sheet);
    assert.deepEqual(saved.render, { text: 'Text' });
    assert.equal('message_count' in saved, false);
});
