/** The quest log: the open quests with their news, and the complete ones */
import { make } from './dom.js';
import { getQuests } from './sheet-data.js';

function createQuest({ name, description, progress, comments, completion, isNew, isChanged, isOld }) {
    const badge = isNew ? 'New' : isChanged ? 'News' : isOld ? 'Old' : '';
    return make('details', { className: `ara-quest${isOld ? ' ara-quest-old' : ''}`, open: isNew || isChanged },
        make('summary', {},
            make('span', { textContent: name }),
            badge && make('span', { className: 'ara-badge', textContent: badge, title: isOld ? 'It had no news for a long time, so the AI isn\'t reminded of it' : '' }),
            progress > 0 && make('small', { textContent: `${progress} ${progress === 1 ? 'step' : 'steps'}` })),
        description && make('p', { textContent: description }),
        comments.length > 0 && make('ol', {}, ...comments.map(textContent => make('li', { textContent }))),
        completion && make('p', { className: 'ara-plus', textContent: completion }),
        !description && !comments.length && !completion && make('p', { className: 'ara-help', textContent: 'The story didn\'t say more about it.' }));
}

export function createQuestLog({ getGame }) {
    const element = make('div', { className: 'ara-tool' });
    const open = () => {
        const { open: received, complete } = getQuests(getGame()?.sheet);
        const list = (title, quests, empty) => [make('h4', { textContent: `${title} (${quests.length})` }), ...(quests.length ? quests.map(createQuest) : [make('small', { className: 'ara-help', textContent: empty })])];
        element.replaceChildren(...list('Open', received, 'No open quests.'), ...list('Complete', complete, 'None yet.'));
    };
    return { element, open, close: () => { } };
}
