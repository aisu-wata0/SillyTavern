/** Tests of the colors of the results: `node --test tests/ara/result-blocks.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

// Only the browser has the highlighter
const source = fs.readFileSync(new URL('../../public/scripts/ara/result-blocks.js', import.meta.url), 'utf8').replace(/^import .*$/m, '');
const { readLines, isResult } = await import(`data:text/javascript,${encodeURIComponent(source)}`);
const read = (line) => readLines(line)[0].parts.map(({ type, text }) => type === 'text' ? text : `[${type}:${text}]`).join('');

test('the parts of a line', () => {
    const lines = {
        'Gold: +5 (50 -> 55)': '[name:Gold]: [plus:+5] [total:(50 -> 55)]',
        'Stamina: -20 (80/100 -> 60/100)': '[name:Stamina]: [minus:-20] [total:(80/100 -> 60/100)]',
        'Gold - 3 (-5 -> -8)': 'Gold [minus:- 3] [total:(-5 -> -8)]',
        'Healing Magic +3 XP': 'Healing Magic [plus:+3 XP]',
        'Health = 40/100': '[name:Health] = [number:40/100]',
        'Gold: 1,250': '[name:Gold]: [number:1,250]',
        'Outfit: a well-worn cloak': '[name:Outfit]: a well-worn cloak',
        'Covid-19 stays': 'Covid-19 stays',
        'Healing Magic leveled up to 2!': 'Healing Magic leveled up to [number:2]!',
        '': '',
    };
    for (const [line, expected] of Object.entries(lines)) {
        assert.equal(read(line), expected);
    }
});

test('the text of the block stays the same', () => {
    const text = 'Gold: +5\n\n  Quest Complete: The lost cat: +3 (1 -> 4)\r\n🗡️ Sword — 50% :: = +\n\tEnd';
    assert.equal(readLines(text).map(({ parts }) => parts.map(part => part.text).join('')).join('\n'), text);
});

test('the tone of quests, skills and levels', () => {
    const tones = { 'Quest Complete: Cat': 'good', 'Healing Magic leveled up to 2!': 'good', 'Skill Unlocked: Sword': 'good', 'Quest Received: Cat': 'news', 'Gold: +5': '' };
    for (const [line, tone] of Object.entries(tones)) {
        assert.equal(readLines(line)[0].tone, tone, line);
    }
});

test('code stays as code', () => {
    assert.ok(isResult('Gold: +5', undefined));
    assert.ok(isResult('Gold: +5', 'text'));
    assert.equal(isResult('Gold: +5', 'js'), false);
    assert.equal(isResult('let gold = 5;\nreturn gold', undefined), false);
    assert.equal(isResult('<div>Gold</div>', undefined), false);
    assert.equal(isResult('---', undefined), false);
});

test('a very long line is fast', () => {
    const start = performance.now();
    for (const text of ['a ', '1,', '+ ', '(', '(1 -> ', 'quest ', '; ']) {
        const long = text.repeat(19999 / text.length);
        isResult(long);
        readLines(long);
    }
    assert.ok(performance.now() - start < 1500);
});
