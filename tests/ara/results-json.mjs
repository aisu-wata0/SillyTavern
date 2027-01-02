/** Tests of the text of the results in JSON: `node --test tests/ara/results-json.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { endsInJson, resultsRead, resultsRequestCreate, streamHide } from '../../public/scripts/ara/results-json.js';

test('a block is read, and what can still be read of one that was cut', () => {
    const event = { type: 'stat_change', stat: 'gold', amount: -5, reason: 'a "big" {loaf}', shown: { before: 50, after: 45 } };
    const text = `{"events":[\n${JSON.stringify(event)},\n{"type":"list_add","stat":"items","value":"Key"}\n],\n"corrections":["Gold = 40"],\n"choices":["Run",5]}`;
    assert.deepEqual(resultsRead(text), { events: [event, { type: 'list_add', stat: 'items', value: 'Key' }], corrections: ['Gold = 40'], choices: ['Run'], isCut: false });
    assert.deepEqual(resultsRead(text.slice(0, text.indexOf('"items"'))), { events: [event], corrections: [], choices: [], isCut: true });
    assert.deepEqual(resultsRead('{"events":[]}'), { events: [], corrections: [], choices: [], isCut: false });
    for (const wrong of ['', 'Gold: +5', '{"name":"a"}', '{"events":5}', 'null', '{"events":[{"type"']) {
        assert.equal(resultsRead(wrong), null, wrong);
    }
});

test('a huge block that was cut is read at once', () => {
    for (const text of ['{"a":"'.repeat(20000), '{'.repeat(50000), '{"events":[' + '{"a":{"b":1}'.repeat(20000)]) {
        const start = performance.now();
        resultsRead(text);
        assert.ok(performance.now() - start < 1000, `${text.slice(0, 20)}: ${performance.now() - start} ms`);
    }
});

test('the JSON is hidden while it is written, with any name or without a block', () => {
    const body = '{"events":[\n{"type"';
    for (const start of ['```json\n', '```ara-json\n', '```\n', '``` JSON\n', '']) {
        assert.equal(streamHide(`Story.\n\n${start}${body}`), `Story.\n\n\`\`\`ara-json\n${body}\n\`\`\``, start);
    }
    assert.equal(streamHide('Story.\n```json'), 'Story.\n```ara-json\n```');
    assert.equal(streamHide('Story.\n```json\n{"events":[]}\n```'), 'Story.\n```ara-json\n{"events":[]}\n```');
    assert.equal(streamHide('```js\nlet a = {};\n```\nHe said {"events"} yes'), '```js\nlet a = {};\n```\nHe said {"events"} yes');
});

test('if a text ends inside of the JSON', () => {
    assert.equal(endsInJson('Story.\n```ara-json\n{"events":['), true);
    assert.equal(endsInJson('Story.\n```json\n{"events":['), true);
    assert.equal(endsInJson('Story.\n```ara-json\n{"events":[]}\n```'), false);
    assert.equal(endsInJson('Story.\n```\nGold: 5'), false);
});

test('the request for the results has the card, the last messages, the reply without blocks and the question', () => {
    const messages = [{ role: 'system', content: 'card' }, ...['1', '2', '3', '4', '5', '6'].map((content, i) => ({ role: i % 2 ? 'assistant' : 'user', content })), { role: 'system', content: 'write JSON' }, { role: 'assistant', content: 'Sure:' }];
    const generate_data = { messages, model: 'm', stream: true, n: 3, stop: ['}'], tools: [{}], tool_choice: 'auto', assistant_prefill: 'Sure' };
    const request = resultsRequestCreate('<thinking>hm</thinking>\nStory.\n```\nGold: 5\n```\n```ara-json\n{"events":[', { prompt: 'After {text_result_first_line}', schema: { name: 's' }, generate_data, prefill: { content: 'Sure:' }, review: { reasoning_effort: 'high' } });
    assert.deepEqual(request.messages.map(({ content }) => content), ['card', '2', '3', '4', '5', '6', 'Story.', 'After Story.']);
    assert.deepEqual([request.stream, request.json_schema, request.reasoning_effort, request.verbosity], [false, { name: 's' }, 'high', 'low']);
    for (const name of ['n', 'stop', 'tools', 'tool_choice', 'assistant_prefill']) {
        assert.equal(name in request, false, name);
    }
    assert.equal(generate_data.stream, true);
    const continued = resultsRequestCreate('6 and more', { prompt: 'Ask', schema: {}, generate_data: { messages: messages.slice(0, -1) }, isContinued: true });
    assert.deepEqual(continued.messages.map(({ content }) => content), ['card', '1', '2', '3', '4', '5', '6 and more', 'Ask']);
});
