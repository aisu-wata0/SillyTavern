/**
 * Keys, passwords and addresses never go to the game server, nor to the file of the bug button.
 * Run with: node --test tests/ara/private-fields.mjs
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';
import { isPrivateField, privateFieldsRestore, privateFieldsTake, secretsFind } from '../../public/scripts/ara/private-fields.js';

/** The fields without keys, passwords or addresses of the AI provider. `..._endpoint` is a region, as "global" */
const KNOWN = [
    'allow_fallbacks', 'assistant_prefill', 'azure_api_version', 'char_name', 'chat_completion_source', 'chat_id',
    'custom_prompt_post_processing', 'enable_web_search', 'frequency_penalty', 'group_names', 'include_reasoning', 'json_schema',
    'logit_bias', 'logprobs', 'max_completion_tokens', 'max_tokens', 'messages', 'middleout', 'min_p', 'minimax_endpoint', 'model', 'n',
    'nanogpt_payg_override', 'nanogpt_provider', 'pollinations_endpoint', 'presence_penalty', 'provider', 'quantizations',
    'reasoning_effort', 'repetition_penalty', 'request_image_aspect_ratio', 'request_image_resolution', 'request_images', 'safe_prompt',
    'seed', 'siliconflow_endpoint', 'stop', 'stream', 'temperature', 'tool_choice', 'tools', 'top_a', 'top_k', 'top_logprobs', 'top_p',
    'type', 'use_fallback', 'use_sysprompt', 'user_name', 'verbosity', 'vertexai_auth_mode', 'vertexai_region', 'zai_endpoint',
];

const request = {
    messages: [], model: 'fake', max_tokens: 100,
    custom_url: 'http://127.0.0.1/v1?key=planted-url-1234567',
    custom_auth: { version: 1, auth: { mode: 'header', name: 'X-Key' }, credential: { mode: 'reference', id: 'planted-id-1234567890', endpoint: 'http://planted-1234567.test' } },
    additional_parameters: { include_headers: 'Authorization: Bearer planted-key-1234567890\nX-Other: planted-other-1234567890', include_body: 'user: planted-user-1234567890', exclude_body: '' },
};

test('the game server gets none of them, and the AI gets all of them', () => {
    const sent = privateFieldsTake(request, 'chat');
    assert.deepStrictEqual(Object.keys(sent), ['messages', 'model', 'max_tokens']);
    assert.ok(!JSON.stringify(sent).includes('planted'));
    // It can't choose them either
    assert.deepStrictEqual(privateFieldsRestore({ ...sent, custom_auth: 'other', additional_parameters: 'other' }, 'chat'), request);
});

test('keys inside of objects and of several lines are found', () => {
    const secrets = secretsFind(request);
    for (const key of ['planted-key-1234567890', 'planted-other-1234567890', 'planted-id-1234567890']) {
        assert.ok(secrets.includes(key), key);
    }
});

test('each field that SillyTavern puts in the request is known, so a new one with a key is seen when it is updated', () => {
    const openai = fs.readFileSync(new URL('../../public/scripts/openai.js', import.meta.url), 'utf8');
    const start = openai.indexOf('export async function createGenerationParameters(');
    const text = openai.slice(start, openai.indexOf('\n}\n', start));
    const names = new Set([...text.matchAll(/generate_data(?:\.|\[')(\w+)/g)].map(match => match[1]));
    const open = text.slice(text.indexOf('const generate_data = {'), text.indexOf('\n    };', text.indexOf('const generate_data = {')));
    [...open.matchAll(/^ {8}'?(\w+)'?:/gm)].forEach(match => names.add(match[1]));
    assert.deepStrictEqual([...names].filter(name => !isPrivateField(name)).sort(), KNOWN, 'If the new one has a key or an address, add it to FIELDS_PRIVATE. Then, if it isn\'t private, here');
});
