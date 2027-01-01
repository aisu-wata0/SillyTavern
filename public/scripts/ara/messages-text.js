/**
 * What the RPG does with the text of the messages: of the prompt before the AI gets it, and of the replies.
 * Nothing here uses the page, so `tests/ara/messages-text.mjs` can test it.
 */

/** A prefill is short. A longer message of the AI in the end is a reply of the story */
const PREFILL_LENGTH_MAX = 80;
/** Only the end of the chat can ask for the last line of the story */
const STORY_LINE_MESSAGES = 5;
/** The review of the results gets this many messages of the chat */
const REVIEW_MESSAGES = 5;

const isText = (content) => typeof content === 'string';

/** Replaces all of them. The text that replaces isn't a pattern, a story can have "$&" in it */
const textFill = (text, name, value) => text.replaceAll(`{${name}}`, () => value);

export const lineFirst = (text) => text.split('\n', 1)[0];
const linesAfterFirst = (text) => text.includes('\n') ? text.slice(text.indexOf('\n') + 1) : '';

// # Prompt

/**
 * The start of the reply that the player wrote in their preset, or null. It's the last message, from the assistant, after the ones of the
 * player. In "continue" the last one is the reply that continues.
 */
export function prefillFind(messages, type) {
    const [beforeThat, before, last] = [messages.at(-3), messages.at(-2), messages.at(-1)];
    if (type === 'continue' || last?.role !== 'assistant' || !isText(last.content) || last.content.length >= PREFILL_LENGTH_MAX) {
        return null;
    }
    const isAfterPlayer = before?.role === 'user' || (before?.role === 'system' && beforeThat?.role === 'user');
    return isAfterPlayer ? last : null;
}

/** The game server writes its instructions after the prefill, so it isn't the last one anymore. The AI would only read it, and not continue it */
function prefillMoveToEnd(messages, prefill) {
    if (!prefill || messages.at(-1)?.content === prefill.content) {
        return messages;
    }
    const at = messages.findLastIndex(({ role }) => role !== 'system');
    const isItself = at >= 0 && messages[at].role === 'assistant' && isText(messages[at].content) && messages[at].content.trim() === prefill.content.trim();
    return [...messages.filter((_, i) => !isItself || i !== at), prefill];
}

/** The last line of the story in the last reply, before its results */
export function storyLineFind(messages) {
    const reply = messages.findLast(({ role, content }) => role === 'assistant' && isText(content))?.content.trimEnd();
    if (!reply) {
        return null;
    }
    const start = reply.search(/^[ \t]*```/m);
    const story = start > 0 ? reply.slice(0, start) : reply;
    return story.split('\n').findLast(line => line.trim())?.trim() ?? null;
}

/** Writes the last line of the story where the instructions in the end of the prompt ask for it */
function storyLineFill(messages) {
    const line = storyLineFind(messages);
    if (!line) {
        return messages;
    }
    const first = Math.max(1, messages.length - STORY_LINE_MESSAGES);
    return messages.map((message, i) => i < first || message.role === 'user' || !isText(message.content) ? message : {
        ...message,
        content: textFill(textFill(message.content, 'story_line_latest', line), 'story_line_latest.slice', line.slice(-20)),
    });
}

/** Adds what the card wants before each reply, except the first message of the card */
function planningAdd(messages, planning) {
    const first = messages.findIndex(({ role }) => role === 'assistant');
    return messages.map((message, i) => i <= first || message.role !== 'assistant' || !isText(message.content) ? message : { ...message, content: planning + message.content });
}

/**
 * What is left to do in the prompt of the game server before the AI gets it.
 * @param {object[]} messages Of the game server
 * @param {object} info
 * @param {object?} info.prefill From `prefillFind`
 * @param {string} [info.planningStr] Of the card
 */
export function promptComplete(messages, { prefill, planningStr }) {
    const before = messages.at(-2);
    // Some APIs don't accept it
    const filled = before?.role === 'assistant' && before.content === '' ? messages.toSpliced(-2, 1) : messages;
    const withLine = storyLineFill(filled);
    return prefillMoveToEnd(planningStr ? planningAdd(withLine, planningStr) : withLine, prefill);
}

// # Reply

/** The AI refused to write it. While it's being written, this can already say it */
export const replyIsRefused = (text) => text.startsWith('你好') || (text.includes('can\'t continue this') && text.length < 70);

/** The AI refused, or wrote no block of results */
export const reviewIsRefused = (text) => replyIsRefused(text) || !text.includes('```');

const thinkingRemove = (text) => text.replace(/<Thinking>[\s\S]*?<\/Thinking>\n*/gi, '');

/** Without the blocks of results, and without what is between ` ` */
export const resultsRemove = (text) => text.replace(/\n*```[\s\S]*?```/g, '').replace(/\n*`[^`]*`/g, '');

/**
 * The second request to the AI, that only asks for the results of its reply. Null if neither the card nor the settings have a prompt for it.
 * @param {string} reply
 * @param {object} info
 * @param {object[]} info.messages Of SillyTavern, before the game server changed them
 * @param {object} info.generate_data Request of the reply
 * @param {string} [info.reviewPrompt] Of the card
 * @param {object} info.review The settings
 * @param {object?} info.prefill
 * @returns {{ story: string, request: object }?} `story` is the reply without its results, the new ones go after it
 */
export function reviewCreate(reply, { messages, generate_data, reviewPrompt, review = {}, prefill }) {
    const prompt = reviewPrompt || (review.always && review.prompt);
    if (!prompt) {
        return null;
    }
    const story = resultsRemove(reply);
    const storyRead = thinkingRemove(story);
    const line = lineFirst(storyRead);
    const question = textFill(textFill(prompt, 'text_result_first_line.slice', line.slice(0, 20).trim()), 'text_result_first_line', line);

    // Only the instructions of the player. The ones of the card are in the messages of the game server
    const last = messages.at(-1);
    const instructions = last?.role === 'system' && isText(last.content) ? linesAfterFirst(last.content).trim() : '';

    const [card, ...others] = generate_data.messages;
    const recent = others.filter(({ role }) => role !== 'system').slice(-REVIEW_MESSAGES)
        .filter((message, i, all) => !prefill || i < all.length - 3 || message.content !== prefill.content);
    return {
        story,
        request: {
            ...generate_data,
            messages: [card, ...recent, { role: 'assistant', content: storyRead }, { role: 'user', content: instructions ? `${instructions}\n\n${question}` : question }],
            // Only one, even when the reply has many swipes
            n: undefined,
            reasoning_effort: review.reasoning_effort || 'low',
            verbosity: review.verbosity || 'low',
        },
    };
}

/** Reasoning of the review, after the one of the reply */
export const reasoningJoin = (reasoning, ofReview) => `${reasoning}\n\n# Result Reasoning:\n\n${ofReview}`;

// # Continue

/**
 * "Continue" only asks for the end of the last reply, and SillyTavern adds it to the start.
 * Returns null for other types, or if it continues a message of the player.
 * @param {string} type
 * @param {object} generate_data Before the game server changed it
 * @param {string?} shown The text of the last message of the chat
 * @returns {{ start: string, isShown: boolean, generate_data_prev: object }?} `generate_data_prev` is the request without the first part
 */
export function continuedGet(type, generate_data, shown) {
    if (type !== 'continue') {
        return null;
    }
    const { messages } = generate_data;
    const at = messages.findLastIndex(({ role }) => role !== 'system');
    const start = messages[at]?.content;
    if (messages[at]?.role !== 'assistant' || !isText(start)) {
        return null;
    }
    return {
        start: start.trimEnd(),
        isShown: isText(shown) && shown.trim() === start.trim(),
        generate_data_prev: { ...generate_data, messages: messages.toSpliced(at, 1) },
    };
}

/**
 * How to join the first part and what "continue" added, when the setting of SillyTavern could break a result block.
 * In the middle of a line of results it isn't known here if there's a space (`Gold: 1` and `00`). `[cut?]` marks the position:
 * the game server replaces it when it's clear, and doesn't apply the line while it has it.
 * @returns {{join: string}|undefined}
 */
export function joinGet(continued, text) {
    if (!continued) {
        return undefined;
    }
    const { start } = continued;
    if (/(^|\n)```$/.test(start)) {
        // Text in the same line as the end of a block would break it, and the next block
        return { join: '\n' };
    }
    if (/(^|\n)[`~]{1,2}$/.test(start) && /^[`~]/.test(text)) {
        return { join: '' };
    }
    const isInBlock = (start.match(/^[ \t]*(```|~~~)/gm)?.length ?? 0) % 2 === 1;
    if (!isInBlock) {
        return undefined;
    }
    const isCutNumber = /\d$/.test(start) && /^[ \t]*\d/.test(text);
    return { join: /^\s/.test(text) && !isCutNumber ? '' : ' [cut?] ' };
}

// # Responses without streaming

/** Puts another text in a response, in the place where `extractMessageFromData` finds it */
export function responseSetText(data, text) {
    const choice = data.choices?.[0];
    if (Array.isArray(data.content)) {
        const first = data.content.find(({ type }) => type === 'text');
        data.content = data.content.filter(part => part.type !== 'text' || part === first);
        if (first) {
            first.text = text;
        } else {
            data.content.push({ type: 'text', text });
        }
    } else if (choice?.message?.content) {
        choice.message.content = text;
    } else if (choice?.text) {
        choice.text = text;
    } else if (data.text) {
        data.text = text;
    } else if (data.message?.content?.[0]?.text) {
        data.message.content[0].text = text;
    }
}

/** Adds the reasoning of the review to a response, if it has one already */
export function responseAddReasoning(data, reasoning) {
    const message = data.choices?.[0]?.message;
    const thinking = Array.isArray(data.content) ? data.content.findLast(({ type }) => type === 'thinking') : null;
    const key = ['reasoning_content', 'reasoning'].find(name => message?.[name]);
    if (thinking) {
        thinking.thinking = reasoningJoin(thinking.thinking, reasoning);
    } else if (key) {
        message[key] = reasoningJoin(message[key], reasoning);
    }
}
