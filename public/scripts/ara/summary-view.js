/** The Summary tab of the panel. It only draws what `summaries.js` gives, and tells it what the player does */
import { make, setDisabled } from './dom.js';

const find = (selector) => document.querySelector(selector);

/** Changes the options only if they're different, because that closes an open list */
function optionsShow(select, options, selected) {
    const isSame = options.length === select.options.length && options.every(({ value, text }, i) => select.options[i].value === value && select.options[i].textContent === text);
    if (!isSame) {
        select.replaceChildren(...options.map(({ value, text }) => make('option', { value, textContent: text })));
    }
    select.value = selected;
}

function titleGet({ idx, summary, isAhead }) {
    const tokens = summary.tokenCount === undefined ? '' : `, ${summary.tokenCount}/${summary.summaryBuffer} tokens`;
    return `Summary of ${idx + 1} message${idx === 0 ? '' : 's'}${tokens}${isAhead ? ' (made ahead of time)' : ''}`;
}

/**
 * @param {object} state
 * @param {object?} state.shown From `selectedGet` of the store
 * @param {string[]} state.chats
 * @param {{ idx: number, hasDraft: boolean }[]} state.summaries Of the chat of `shown`
 * @param {{ kind: 'write'|'save', text: string }?} state.busy What is being done
 * @param {string?} state.problem Why the last one failed
 */
export function summaryShow({ shown, chats, summaries, busy, problem }) {
    find('#ara-panel').classList.toggle('ara-has-summary', Boolean(shown));
    find('#ARA-summary_title_button').style.display = busy?.kind === 'write' ? '' : 'none';
    find('#ARA_button_summary_regenerate_text').textContent = busy?.kind === 'write' ? 'Writing…' : 'Write again';
    find('#ARA_summary_waiting').style.display = busy?.kind === 'save' ? '' : 'none';
    setDisabled(find('#ARA_summary_send'), Boolean(busy));
    setDisabled(find('#ARA_button_summary_regenerate'), Boolean(busy));
    if (!shown) {
        return;
    }
    optionsShow(find('#ARA-summary-chat_id-select'), chats.map(chat_id => ({ value: chat_id, text: chat_id })), shown.chat_id);
    optionsShow(find('#ARA-summary-idxEndGlobal-select'), summaries.map(({ idx, hasDraft }) => ({ value: String(idx), text: `${idx + 1}${hasDraft ? ' (not saved)' : ''}` })), String(shown.idx));
    find('#ARA-summary-idxEndGlobal_last').textContent = `/${summaries.at(-1).idx + 1}`;
    find('#ARA-summary_title').textContent = busy?.text ?? (problem ? `${titleGet(shown)}. Error: ${problem}` : titleGet(shown));

    const isDraft = shown.draft !== undefined;
    find('#ARA-summary-draft').hidden = !isDraft;
    find('#ARA_summary_discard').hidden = !isDraft;
    const text = shown.draft ?? shown.summary.summary ?? '';
    const input = find('#ARA-summary_text');
    if (input.value !== text) {
        // Also when it's the same, this would move the cursor
        input.value = text;
    }
}

/** `on` has what happens with each control: `chatSelect`, `summarySelect`, `write`, `save`, `again`, `discard` and `cancel` */
export function summaryViewInit(on) {
    const onClick = (selector, action) => {
        const element = find(selector);
        element.addEventListener('click', () => {
            if (element.getAttribute('aria-disabled') !== 'true') {
                action();
            }
        });
    };
    find('#ARA-summary-chat_id-select').addEventListener('change', ({ target }) => on.chatSelect(target.value));
    find('#ARA-summary-idxEndGlobal-select').addEventListener('change', ({ target }) => on.summarySelect(Number(target.value)));
    find('#ARA-summary_text').addEventListener('input', ({ target }) => on.write(target.value));
    onClick('#ARA_summary_send', on.save);
    onClick('#ARA_button_summary_regenerate', on.again);
    onClick('#ARA_summary_discard', on.discard);
    onClick('#ARA-summary_title_button', on.cancel);
}
