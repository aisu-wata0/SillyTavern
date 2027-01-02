/**
 * The prompts that the player wrote in their preset (main prompt, jailbreak and others), to leave them out of some requests.
 * In the messages they're mixed with the card, so `openai.js` tells which ones they are each time that it makes a prompt.
 * Nothing here uses the page, so `tests/ara/preset-texts.mjs` can test it.
 */

const isText = (content) => typeof content === 'string';
/** As the game server writes them */
const linesGet = (text) => text.replace(/\r\n?/g, '\n').split('\n').map(line => line.trimEnd());
const textClean = (text) => linesGet(text).join('\n').trim();

let texts = [];

/**
 * Keeps the texts of the preset in a new prompt.
 * @param {object[]} prompts Of the new prompt, `{ identifier, role, content }`, with the macros replaced
 * @param {object} info
 * @param {object[]} info.ofPreset All the ones of the preset. The ones with `marker` are only the place of something else, as the card
 * @param {string[]} [info.overridden] Identifiers of the ones that the card replaced
 * @param {(text: string) => string} info.substitute Replaces the macros
 */
export function presetTextsKeep(prompts, { ofPreset, overridden = [], substitute }) {
    const byId = new Map(ofPreset.filter(({ marker }) => !marker).map(prompt => [prompt.identifier, prompt]));
    texts = prompts.filter(({ identifier }) => byId.has(identifier)).map(({ identifier, role, content }) => ({
        role: role || 'system',
        // The card can have the one of the player inside of its own, with {{original}}
        content: overridden.includes(identifier) ? substitute(byId.get(identifier).content ?? '') : content,
    })).filter(({ content }) => isText(content) && content.trim());
}

/** The ones of the last prompt, `[{ role, content }]` */
export const presetTextsGet = () => texts;

/** Takes out the lines of `text`, if they're there one after the other. Returns null if they aren't */
function linesTake(content, text) {
    const lines = linesGet(content);
    const wanted = linesGet(text.trim());
    const at = lines.findIndex((_, i) => wanted.every((line, j) => line.trim() === lines[i + j]?.trim()));
    return at < 0 ? null : lines.toSpliced(at, wanted.length).join('\n').trim();
}

/** Takes out each line of `text`. The game server can write the instructions of the card in the middle of it */
function linesTakeEach(content, text) {
    const wanted = new Set(linesGet(text).map(line => line.trim()).filter(Boolean));
    return linesGet(content).filter(line => !wanted.has(line.trim())).join('\n').trim();
}

/** How many of its lines are in `content`, from 0 to 1 */
function linesGetShare(content, text) {
    const lines = new Set(linesGet(content).map(line => line.trim()));
    const wanted = linesGet(text).map(line => line.trim()).filter(Boolean);
    return wanted.filter(line => lines.has(line)).length / wanted.length;
}

/** Without one text of the preset, only the first time that it's there */
function textTake(messages, { role, content }) {
    if (role !== 'system') {
        // Only the whole message, the player could have written the same line in the story. The last one of the player is never taken out
        const last = messages.findLastIndex(message => message.role === 'user');
        const at = messages.findIndex((message, i) => i !== last && message.role === role && isText(message.content) && textClean(message.content) === textClean(content));
        return at < 0 ? messages : messages.toSpliced(at, 1);
    }
    const isSystem = (message) => message.role === 'system' && isText(message.content);
    for (const [i, message] of messages.entries()) {
        const rest = isSystem(message) ? linesTake(message.content, content) : null;
        if (rest !== null) {
            return messages.with(i, { ...message, content: rest });
        }
    }
    const shares = messages.map(message => isSystem(message) ? linesGetShare(message.content, content) : 0);
    const share = Math.max(...shares);
    const at = shares.indexOf(share);
    return share > 0.5 ? messages.with(at, { ...messages[at], content: linesTakeEach(messages[at].content, content) }) : messages;
}

/**
 * The messages without the prompts of the preset. The card, the sheet, the lorebooks, the author's notes and the chat stay.
 * @param {object[]} messages Of SillyTavern or of the game server
 * @param {{ role: string, content: string }[]} presetTexts
 * @param {{ cardName?: string, charName?: string }} [names] The game server writes the second one instead of the first one
 */
export function presetRemove(messages, presetTexts, { cardName = '', charName = '' } = {}) {
    const isRenamed = cardName.length >= 2 && charName.length >= 2 && cardName !== charName;
    // The long ones first, a short one could be a part of them
    const sorted = [...presetTexts].sort((a, b) => b.content.length - a.content.length);
    return sorted.reduce((result, text) => {
        const without = textTake(result, text);
        return without === result && isRenamed ? textTake(result, { ...text, content: text.content.replaceAll(cardName, () => charName) }) : without;
    }, messages).filter(({ content }, i, all) => content !== '' || all[i].tool_calls);
}

/** All that is before the chat in one message: without the main prompt, the card could be in any of them */
function messagesJoinFirst(messages) {
    const isCard = ({ role, name, content }) => role === 'system' && isText(content) && !String(name ?? '').startsWith('example_');
    const end = messages.findIndex(message => !isCard(message));
    const first = end < 0 ? messages : messages.slice(0, end);
    return first.length < 2 ? messages : [{ role: 'system', content: first.map(({ content }) => content).join('\n') }, ...messages.slice(first.length)];
}

/** A request without the prompts of the preset, also without its prefill for Claude. The first message has the card */
export const presetExclude = (generate_data, presetTexts, names) => ({
    ...generate_data,
    messages: messagesJoinFirst(presetRemove(generate_data.messages, presetTexts, names)),
    assistant_prefill: undefined,
});
