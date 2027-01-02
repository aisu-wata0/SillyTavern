/**
 * Keys, passwords and addresses of the AI provider. The game server never gets them: they're taken out of each request, and put back in
 * what the AI is asked. Nothing here uses the page, so `tests/ara/private-fields.mjs` can test it.
 */

/** Fields of `generate_data` with passwords and keys, or that say where the request to the AI goes. An address can have a key too */
const FIELDS_PRIVATE = [
    'reverse_proxy',
    'proxy_password',
    'custom_url',
    'custom_include_headers',
    'custom_include_body',
    'custom_exclude_body',
    // Since SillyTavern 1.20: which key to use and where, and the same three fields for the providers that aren't "custom"
    'custom_auth',
    'additional_parameters',
    'azure_base_url',
    'azure_deployment_name',
    'vertexai_express_project_id',
    'workers_ai_account_id',
];

/** By chat, the last ones. The summaries of the chat need them */
const fieldsByChat = new Map();

/** Also by its name, a new version of SillyTavern can have others */
export const isPrivateField = (name) => FIELDS_PRIVATE.includes(name) || /password|secret|api_?key|authorization|headers/i.test(name);

const fieldsPick = (generate_data, isPrivate) => Object.fromEntries(Object.entries(generate_data ?? {}).filter(([name]) => isPrivateField(name) === isPrivate));

/** Copy of `generate_data` that can be sent to the game server. What is private is remembered for this chat */
export function privateFieldsTake(generate_data, chat_id) {
    fieldsByChat.set(chat_id, fieldsPick(generate_data, true));
    return fieldsPick(generate_data, false);
}

/** Puts back what wasn't sent, to make the request to the AI. The game server can't choose these fields */
export const privateFieldsRestore = (generate_data, chat_id) => ({ ...fieldsPick(generate_data, false), ...fieldsByChat.get(chat_id) });

/** All the texts in a value, also inside of objects */
const textsGet = (value) => typeof value === 'string' ? [value] : value && typeof value === 'object' ? Object.values(value).flatMap(textsGet) : [];

/** Keys and passwords that are known here, and the long words inside of them, as in "Authorization: Bearer abc...". The longest first */
export function secretsFind(generate_data, others = []) {
    const values = textsGet(fieldsPick(generate_data, true)).filter(Boolean);
    const parts = values.flatMap(value => value.match(/[^\s"',;]{16,}/g) ?? []).filter(part => /\d/.test(part));
    return [...new Set([...others, ...values, ...parts])].filter(secret => secret?.length >= 8 && secret !== generate_data.model).sort((a, b) => b.length - a.length);
}
