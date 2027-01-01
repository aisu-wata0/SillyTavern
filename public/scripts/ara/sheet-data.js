/** Reads the sheet that the game server sends. Nothing here uses the page, so `tests/ara/sheet.mjs` can test it */

const NUMBER_TYPES = ['value', 'value_max', 'event_count'];
const isMap = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);

/** "sexual_knowledge" => "Sexual knowledge", "healthMax" => "Health max" */
export function getLabel(name) {
    const text = String(name).replace(/_+/g, ' ').replace(/([a-z])([A-Z])/g, (_, a, b) => `${a} ${b.toLowerCase()}`).trim();
    return text.charAt(0).toUpperCase() + text.slice(1);
}

/** All the stats with a number, as `{ id, name, label, value, max }`. `max` is undefined when it has none */
export function getNumbers(sheet) {
    const stats = sheet?.stats ?? {};
    return NUMBER_TYPES.flatMap(type => {
        const all = isMap(stats[type]) ? stats[type] : {};
        return Object.entries(all)
            .filter(([name, value]) => typeof value === 'number' && !(name.endsWith('Max') && typeof all[name.slice(0, -3)] === 'number'))
            .map(([name, value]) => ({ id: `${type}.${name}`, name, label: getLabel(name), value, max: typeof all[`${name}Max`] === 'number' ? all[`${name}Max`] : undefined }));
    });
}

/** Like `getNumbers`, for the levels of the skills */
export const getSkillLevels = (sheet) => Object.entries(isMap(sheet?.skills) ? sheet.skills : {})
    .filter(([, skill]) => typeof skill?.lvl === 'number')
    .map(([name, { lvl }]) => ({ id: `skills.${name}`, name, label: `${getLabel(name)} (level)`, value: lvl }));

export const formatChange = (number) => `${number > 0 ? '+' : number < 0 ? '\u2212' : ''}${Math.abs(Number(number.toPrecision(12)))}`;

/** What the last reply changed, as `{ label, text, tone }`. The tone is "plus", "minus" or "new" */
export function getChanges(sheet) {
    const changes = isMap(sheet?.changes) ? sheet.changes : {};
    const numbers = new Map(getNumbers(sheet).map(number => [number.name, number]));
    const result = [];
    for (const [name, change] of Object.entries(changes)) {
        if (typeof change === 'number' && change !== 0) {
            const number = numbers.get(name);
            const now = number ? ` (${number.value}${number.max === undefined ? '' : `/${number.max}`})` : '';
            result.push({ label: number?.label ?? getLabel(name), text: `${formatChange(change)}${now}`, tone: change > 0 ? 'plus' : 'minus' });
        } else if (typeof change === 'string' && change) {
            result.push({ label: getLabel(name), text: change, tone: 'new' });
        }
    }
    for (const [name, skill] of Object.entries(isMap(sheet?.skills) ? sheet.skills : {})) {
        const label = getLabel(name);
        if (skill?.new) {
            result.push({ label, text: 'new skill', tone: 'new' });
            continue;
        }
        const { lvl, exp } = skill?.changes ?? {};
        if (lvl) {
            result.push({ label, text: `level ${skill.lvl}`, tone: lvl > 0 ? 'plus' : 'minus' });
        }
        if (exp) {
            result.push({ label, text: `${formatChange(exp)} XP`, tone: exp > 0 ? 'plus' : 'minus' });
        }
    }
    const { open, complete } = getQuests(sheet);
    for (const quest of open) {
        if (quest.isNew || quest.isChanged) {
            result.push({ label: quest.name, text: quest.isNew ? 'new quest' : 'quest progress', tone: quest.isNew ? 'new' : 'plus' });
        }
    }
    for (const quest of complete.filter(({ isNew }) => isNew)) {
        result.push({ label: quest.name, text: 'quest complete', tone: 'plus' });
    }
    return result;
}

/** The open and the complete quests, the newest first */
export function getQuests(sheet) {
    const read = (type) => Object.entries(isMap(sheet?.quests?.[type]) ? sheet.quests[type] : {}).map(([name, quest]) => ({
        name: getLabel(name),
        description: quest?.description || '',
        progress: quest?.progress_count || 0,
        comments: Array.isArray(quest?.comments) ? quest.comments : [],
        completion: quest?.completion_msg || '',
        isOld: Boolean(quest?.old),
        isNew: Boolean(quest?.new),
        isChanged: Boolean(quest?.changes?.progress_count),
    })).reverse();
    return { open: read('received'), complete: read('complete') };
}

/** The stats of the small sheet over the message box: the ones of `names`, or the main ones if it's empty */
export function getMainNumbers(sheet, names = []) {
    const numbers = getNumbers(sheet);
    if (names.length) {
        const clean = (text) => text.toLowerCase().replace(/[\s_]+/g, '');
        return names.flatMap(name => numbers.find(number => clean(number.name) === clean(name)) ?? []);
    }
    const isExperience = ({ name }) => /^(?:exp|xp|experience)/i.test(name);
    return [
        ...numbers.filter(number => number.max > 0 && !isExperience(number)).slice(0, 4),
        ...numbers.filter(({ name }) => /^(?:gold|money|coins?|credits?)$/i.test(name)).slice(0, 1),
    ];
}

/** What is kept of each chat in the browser. The rest is big, and only the server uses it */
export function toSavedSheet(sheet) {
    const { stats, skills, quests, changes, charName, rounds, render } = sheet;
    return { stats, skills, quests, changes, charName, rounds, render: { text: render?.text } };
}
