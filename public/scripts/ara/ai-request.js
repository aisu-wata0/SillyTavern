/** Requests to the AI that SillyTavern didn't ask for: the summaries, and the review of the results. They go through its own backend */
import { extractMessageFromData, getRequestHeaders } from '../../script.js';
import { checkModerationError, checkQuotaError, getStreamingReply, parseChatCompletionLogprobs, tryParseStreamingError } from '../openai.js';
import { extractReasoningFromData } from '../reasoning.js';
import { getEventSourceStream } from '../sse-stream.js';

/** `canTryAgain` is false when asking again can't work, as without credits */
export class AiError extends Error {
    constructor(message, { canTryAgain = true } = {}) {
        super(message);
        this.name = 'AiError';
        this.canTryAgain = canTryAgain;
    }
}

/** What the AI says that is wrong, in the text of its answer */
function errorFind(text) {
    try {
        const { error, message } = JSON.parse(text);
        return error?.message ?? message ?? null;
    } catch {
        return null;
    }
}

/** With a schema, Claude can give the JSON as the input of a tool instead of as text */
function answerGetText(data, { json_schema }) {
    const input = json_schema && Array.isArray(data.content) ? data.content.find(({ type }) => type === 'tool_use')?.input : null;
    return input ? JSON.stringify(input) : extractMessageFromData(data, 'openai');
}

async function* streamRead(response) {
    const eventStream = getEventSourceStream();
    response.body.pipeThrough(eventStream);
    const reader = eventStream.readable.getReader();
    let text = '';
    const state = { reasoning: '', images: [], signature: '', toolSignatures: {} };
    while (true) {
        const { done, value } = await reader.read();
        if (done || value.data === '[DONE]') {
            return;
        }
        tryParseStreamingError(response, value.data);
        const parsed = JSON.parse(value.data);
        text += getStreamingReply(parsed, state);
        yield { text, reasoning: state.reasoning, logprobs: parseChatCompletionLogprobs(parsed) };
    }
}

/**
 * Asks the AI. Gives `{ text, reasoning, logprobs }`, each time with the whole text so far. Without `stream` it's only once.
 * @param {object} generate_data With the keys and addresses of the player
 * @param {{ signal: AbortSignal, stream?: boolean }} options
 */
export async function* aiRequest(generate_data, { signal, stream = false }) {
    const response = await fetch('/api/backends/chat-completions/generate', {
        method: 'POST',
        body: JSON.stringify(generate_data),
        headers: getRequestHeaders(),
        signal,
    });
    if (!response.ok) {
        const text = await response.text();
        tryParseStreamingError(response, text);
        throw new AiError(errorFind(text) ?? `The AI answered with an error (${response.status})`);
    }
    if (stream) {
        yield* streamRead(response);
        return;
    }
    const data = await response.json();
    if (data.quota_error) {
        try {
            // It shows what to do about it
            checkQuotaError(data);
        } catch { /* Its error has no text */ }
        throw new AiError('The AI has no credits left', { canTryAgain: false });
    }
    checkModerationError(data);
    if (data.error) {
        throw new AiError(data.error.message || response.statusText || 'The AI answered with an error');
    }
    yield { text: answerGetText(data, generate_data), reasoning: extractReasoningFromData(data), logprobs: undefined };
}

/** As `aiRequest`, for who only wants the whole text */
export async function aiAsk(generate_data, signal) {
    let text = '';
    for await (const chunk of aiRequest(generate_data, { signal })) {
        text = chunk.text;
    }
    return text;
}
