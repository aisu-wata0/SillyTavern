/**
 * The results in JSON, when `results.format` isn't "text". The game server reads and corrects them, and writes them in the reply as a block
 * of code with the language `ara-json`. This is what is done with their text here, `results-view.js` shows them.
 * Nothing here uses the page, so `tests/ara/results-json.mjs` can test it.
 */

import { questionFill } from './messages-text.js';

export const LANGUAGE = 'ara-json';

const RECENT_MESSAGES = 5;
const isMap = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const isText = (content) => typeof content === 'string';

/** If this chat has its results in JSON. Older servers don't say it */
export const resultsAreJson = (game) => ['json', 'json_separate'].includes(game?.resultsJson?.format);

// # Reading

/** The events that can still be read in a block that isn't whole, as when the player stopped the AI */
function eventsSalvage(text) {
    const events = [];
    for (const [part] of text.matchAll(/\{(?:[^{}"]|"(?:[^"\\]|\\.)*"|\{[^{}]*\})*\}/g)) {
        try {
            const event = JSON.parse(part);
            if (isMap(event) && isText(event.type)) {
                events.push(event);
            }
        } catch { /* The others can be fine */ }
    }
    return events;
}

/**
 * Reads the text of a block. Returns null if nothing in it can be read, otherwise:
 * @returns {{ events: object[], corrections: string[], choices: string[], isCut: boolean }?}
 */
export function resultsRead(text) {
    let value;
    try {
        value = JSON.parse(text);
    } catch {
        const events = eventsSalvage(text);
        return events.length > 0 ? { events, corrections: [], choices: [], isCut: true } : null;
    }
    const events = Array.isArray(value) ? value : value?.events;
    if (!Array.isArray(events)) {
        return null;
    }
    const textsGet = (texts) => Array.isArray(texts) ? texts.filter(isText) : [];
    return { events: events.filter(isMap), corrections: textsGet(value.corrections), choices: textsGet(value.choices), isCut: false };
}

// # While the AI writes

/**
 * So the JSON isn't seen while it's written, also when the AI calls it "json" or forgets the block. The block is always closed, because this
 * text stays if the player stops the AI. The game server writes it well at the end.
 */
export function streamHide(text) {
    const named = streamName(text);
    return endsInJson(named) ? `${named.trimEnd()}\n\`\`\`` : named;
}

const streamName = (text) => text
    .replace(/(^|\n)[ \t]*```[ \t]*json5?[ \t]*(?=\n|$)/gi, `$1\`\`\`${LANGUAGE}`)
    .replace(/(^|\n)(?:[ \t]*```[ \t]*[\w-]*[ \t]*\n\s*)?[ \t]*(?=\{\s*"(?:events|choices)"\s*:)/, `$1\`\`\`${LANGUAGE}\n`);

/** If a text ends inside of a block in JSON, where "continue" goes on without anything between both parts */
export function endsInJson(text) {
    const fences = [...text.matchAll(/^[ \t]*(?:```|~~~)[ \t]*([\w-]*)/gm)];
    return fences.length % 2 === 1 && [LANGUAGE, 'json'].includes(fences.at(-1)[1].toLowerCase());
}

// # The second request

const blocksRemove = (text) => text.replace(/\n*```[\s\S]*?(?:```|$)/g, '');
const thinkingRemove = (text) => text.replace(/<Thinking>[\s\S]*?<\/Thinking>\n*/gi, '');

/**
 * The request that only asks for the results of a reply.
 * @param {string} reply The whole reply
 * @param {object} info
 * @param {string} info.prompt Of the game server, as `schema`
 * @param {object} info.schema
 * @param {object} info.generate_data Request of the reply
 * @param {boolean} [info.isContinued] The last message of the AI in it is the start of this reply
 * @param {object?} [info.prefill] Start of a reply of the preset, it isn't of the story
 * @param {object} [info.review] The settings of the review have the effort
 */
export function resultsRequestCreate(reply, { prompt, schema, generate_data, isContinued = false, prefill = null, review = {} }) {
    const [card, ...others] = generate_data.messages;
    const end = isContinued ? others.findLastIndex(({ role }) => role === 'assistant') : -1;
    const recent = (end >= 0 ? others.slice(0, end) : others)
        .filter(({ role, content }) => role !== 'system' && !(prefill && role === 'assistant' && content === prefill.content))
        .slice(-RECENT_MESSAGES);
    // What was only for the story: it could stop in the middle of the JSON, or use a tool
    const { tools, tool_choice, stop, n, assistant_prefill, ...request } = generate_data;
    const story = thinkingRemove(blocksRemove(reply)).trim();
    return {
        ...request,
        messages: [card, ...recent, { role: 'assistant', content: story }, { role: 'user', content: questionFill(prompt, story) }],
        stream: false,
        json_schema: schema,
        enable_web_search: false,
        request_images: false,
        reasoning_effort: review.reasoning_effort || 'low',
        verbosity: review.verbosity || 'low',
    };
}

/** For an AI or an address that doesn't accept a schema. The prompt says how the JSON is too */
export const schemaRemove = ({ json_schema, ...request }) => request;
