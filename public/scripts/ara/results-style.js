/**
 * How the results in JSON look: what a design can have, the presets, and how the design of a card or of the player becomes what each event
 * shows. A design is an object that can be written as JSON, so it can be in a card, in the settings, or sent to someone.
 * Nothing here uses the page, so `tests/ara/results-style.mjs` can test it. `docs/results-design.md` of the game server explains it to players.
 */
import { changeFormat, labelGet } from './sheet-data.js';

const isMap = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const isText = (value) => typeof value === 'string';
const simplify = (name) => String(name ?? '').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');

// # What a design can have

const FONTS = { inherit: 'Of SillyTavern', serif: 'Serif', mono: 'Monospace', sans: 'Sans serif', hand: 'Handwriting' };
const number = (label, min, max, step, unit = '') => ({ type: 'number', label, min, max, step, unit });
const toggle = (label, help) => ({ type: 'boolean', label, help });
const color = (label, help) => ({ type: 'color', label, help });

/** Of the whole block */
export const BLOCK_FIELDS = {
    title: { type: 'text', label: 'Title', help: 'Over the events. Empty hides it.' },
    layout: { type: 'select', label: 'Layout', options: { rows: 'Rows', chips: 'Chips, one beside the other', grid: 'Grid of cards', lines: 'Plain lines' } },
    collapse: { type: 'select', label: 'Can be closed', options: { none: 'No', open: 'Yes, starts open', closed: 'Yes, starts closed' }, help: 'With a click on the title.' },
    font: { type: 'select', label: 'Font', options: FONTS },
    size: number('Size of the text', 60, 180, 5, '%'),
    gap: number('Space between events', 0, 24, 1, 'px'),
    padding: number('Space inside the block', 0, 32, 1, 'px'),
    radius: number('Round corners', 0, 32, 1, 'px'),
    borderWidth: number('Border of the block', 0, 6, 1, 'px'),
    borderColor: color('Color of the border'),
    background: color('Background', 'A color or a gradient, as linear-gradient(#222, #444).'),
    textColor: color('Text'),
    titleColor: color('Title'),
    colorUp: color('Something good', 'Numbers that go up, complete quests, new skills.'),
    colorDown: color('Something bad', 'Numbers that go down.'),
    colorNews: color('The others', 'New quests, texts and lists.'),
    effect: { type: 'select', label: 'Effect', options: { none: 'None', shadow: 'Shadow', glow: 'Glow', paper: 'Old paper', scanlines: 'Lines of an old screen' } },
    textEmpty: { type: 'text', label: 'When nothing changed', help: 'Empty shows nothing.' },
    html: { type: 'html', label: 'Own HTML of the block', help: 'Replaces the block. {title} and {events} are the title and all the events.' },
};

/** Of each event, or of all of them in `event` */
export const EVENT_FIELDS = {
    hidden: toggle('Hide it', 'It still counts, it just isn\'t shown.'),
    label: { type: 'text', label: 'Name', help: '{name} is the one that it has. Empty uses it.' },
    icon: { type: 'icon', label: 'Icon', help: 'An emoji, or the name of an icon of Font Awesome, as fa-coins. "none" hides it.' },
    upIsBad: toggle('Going up is bad', 'As with hunger: the colors of good and bad change places.'),
    color: color('Color', 'Empty uses the one for good, bad or other news.'),
    background: color('Background'),
    textColor: color('Text'),
    borderWidth: number('Border', 0, 6, 1, 'px'),
    borderSide: { type: 'select', label: 'Side of the border', options: { left: 'Left', all: 'All', bottom: 'Below' } },
    radius: number('Round corners', 0, 32, 1, 'px'),
    padding: number('Space inside', 0, 24, 1, 'px'),
    bold: toggle('Bold value'),
    showTotal: toggle('Show the total', 'As "50 → 45".'),
    showReason: toggle('Show why', 'The reason or the description that the AI gave.'),
    showBar: toggle('Show a bar', 'Only for stats with a maximum.'),
    html: { type: 'html', label: 'Own HTML', help: 'Replaces the inside of the event. {icon} {label} {value} {total} {reason} {amount} {before} {after} {max} {percent} {level} {name}. What is between [[ and ]] is only shown if what it has isn\'t empty.' },
};

/** The kinds of events, as they're called in the designer */
export const KINDS = {
    stat_change: 'A number changes', stat_set: 'A number is set', text_set: 'A text changes', list_add: 'Added to a list', list_remove: 'Removed from a list', count_add: 'Something is counted',
    skill_unlock: 'New skill', skill_xp: 'Experience of a skill', skill_level_up: 'Level up', quest_received: 'New quest', quest_progress: 'Quest progress', quest_complete: 'Quest complete',
    correction: 'Correction of yours',
};

const KIND_ICONS = {
    stat_change: 'fa-chart-simple', stat_set: 'fa-chart-simple', text_set: 'fa-pen', list_add: 'fa-plus', list_remove: 'fa-minus', count_add: 'fa-hashtag',
    skill_unlock: 'fa-wand-magic-sparkles', skill_xp: 'fa-book-open', skill_level_up: 'fa-arrow-up', quest_received: 'fa-scroll', quest_progress: 'fa-list-check', quest_complete: 'fa-trophy',
    correction: 'fa-pen-to-square',
};
/** By the name of the stat, when the design doesn't say it. The first one that is in it */
const STAT_ICONS = [
    [/gold|money|coin|credit|cash/, 'fa-coins'], [/health|^hp|life/, 'fa-heart'], [/mana|^mp|magic/, 'fa-droplet'], [/stamina|energy/, 'fa-bolt'], [/^e?xp|experience/, 'fa-star'],
    [/^lvl|level/, 'fa-arrow-up'], [/outfit|cloth|armou?r/, 'fa-shirt'], [/location|place/, 'fa-location-dot'], [/item|inventory|bag/, 'fa-suitcase'], [/knowledge|learn/, 'fa-book'], [/class|job/, 'fa-user'],
];

// # Presets

const BASE = {
    title: '', layout: 'rows', collapse: 'none', font: 'inherit', size: 95, gap: 4, padding: 0, radius: 8, borderWidth: 0, borderColor: '', background: '', textColor: '', titleColor: '',
    colorUp: '#66bb6a', colorDown: '#ef7a73', colorNews: '#64b5f6', effect: 'none', textEmpty: 'Nothing changed', html: '',
    event: {
        hidden: false, label: '', upIsBad: false, color: '', background: '', textColor: '', borderWidth: 3, borderSide: 'left', radius: 6, padding: 6, bold: true, showTotal: true, showReason: true, showBar: true, html: '',
    },
    events: Object.fromEntries(Object.entries(KIND_ICONS).map(([kind, icon]) => [kind, { icon }])),
};

/** Complete designs. A design only has what is different from the one in its `style` */
export const PRESETS = {
    cards: {
        label: 'Cards', help: 'A row for each event, with its color at the side.',
        design: { event: { background: 'color-mix(in srgb, currentColor 7%, transparent)' } },
    },
    chips: {
        label: 'Chips', help: 'Small, all in as few lines as possible.',
        design: {
            layout: 'chips', size: 88, gap: 5,
            event: { borderWidth: 1, borderSide: 'all', radius: 16, padding: 3, showReason: false, showBar: false },
            events: { skill_level_up: { background: 'color-mix(in srgb, #66bb6a 20%, transparent)' }, quest_complete: { background: 'color-mix(in srgb, #66bb6a 20%, transparent)' } },
        },
    },
    terminal: {
        label: 'Terminal', help: 'An old green screen.',
        design: {
            title: '> STATUS LOG', layout: 'lines', font: 'mono', size: 90, gap: 1, padding: 10, radius: 4, borderWidth: 1, borderColor: '#1f6f3a', background: '#06140b', textColor: '#8df5a8', titleColor: '#c8ffd6',
            colorUp: '#4dff88', colorDown: '#ff7b6b', colorNews: '#ffe26b', effect: 'scanlines', textEmpty: '> no changes',
            event: { icon: '›', borderWidth: 0, padding: 0, radius: 0, showBar: false },
            events: { quest_received: { icon: '!' }, quest_complete: { icon: '✓' }, skill_level_up: { icon: '▲' }, skill_unlock: { icon: '+' } },
        },
    },
    parchment: {
        label: 'Parchment', help: 'The journal of an adventurer.',
        design: {
            title: 'Journal', layout: 'rows', font: 'serif', size: 102, gap: 2, padding: 16, radius: 4, borderWidth: 2, borderColor: '#8a6234', background: 'linear-gradient(135deg, #f1e0b8, #dfc48e)', textColor: '#3d2812', titleColor: '#6b3410',
            colorUp: '#2f6b2b', colorDown: '#a02b1d', colorNews: '#2d4f80', effect: 'paper', textEmpty: 'Nothing worth writing down.',
            event: { borderWidth: 1, borderSide: 'bottom', radius: 0, padding: 5 },
            events: { quest_received: { icon: '📜' }, quest_progress: { icon: '🖋️' }, quest_complete: { icon: '🏆' }, skill_unlock: { icon: '✨' }, skill_level_up: { icon: '⭐' } },
        },
    },
    neon: {
        label: 'Neon', help: 'Glowing tiles of a futuristic city.',
        design: {
            title: 'SYSTEM', layout: 'grid', font: 'sans', size: 94, gap: 8, padding: 12, radius: 12, borderWidth: 1, borderColor: '#8b5cf6', background: 'linear-gradient(160deg, #120a2a, #0a1630)', textColor: '#e6e9ff', titleColor: '#d7b6ff',
            colorUp: '#3dffc0', colorDown: '#ff6fae', colorNews: '#5cd0ff', effect: 'glow', textEmpty: 'No changes detected',
            event: { background: 'rgba(255, 255, 255, 0.05)', borderWidth: 1, borderSide: 'all', radius: 10, padding: 8 },
        },
    },
};
export const PRESET_DEFAULT = 'cards';

// # A design

/** A value of a design that can be used, or undefined. A color can't ask for an address */
export function valueClean(field, value) {
    switch (field.type) {
        case 'boolean': return typeof value === 'boolean' ? value : undefined;
        case 'number': return typeof value === 'number' && Number.isFinite(value) ? Math.min(field.max, Math.max(field.min, value)) : undefined;
        case 'select': return isText(value) && Object.hasOwn(field.options, value) ? value : undefined;
        case 'color': return isText(value) && value.length < 300 && !/url|image|[;{}\\<>@]/i.test(value) ? value.trim() : undefined;
        default: return isText(value) ? value : undefined;
    }
}

const fieldsClean = (fields, values) => Object.fromEntries(Object.entries(isMap(values) ? values : {})
    .filter(([name]) => Object.hasOwn(fields, name)).map(([name, value]) => [name, valueClean(fields[name], value)]).filter(([, value]) => value !== undefined));

/** Only what exists, without what is wrong. Designs come from cards of anyone */
export function designClean(design) {
    const source = isMap(design) ? design : {};
    const events = Object.entries(isMap(source.events) ? source.events : {}).map(([name, values]) => [name, fieldsClean(EVENT_FIELDS, values)]).filter(([, values]) => Object.keys(values).length > 0);
    const event = fieldsClean(EVENT_FIELDS, source.event);
    return {
        ...(Object.hasOwn(PRESETS, source.style ?? '') && { style: source.style }),
        ...fieldsClean(BLOCK_FIELDS, source),
        ...(Object.keys(event).length > 0 && { event }),
        ...(events.length > 0 && { events: Object.fromEntries(events) }),
    };
}

/** A design written as text, or null */
export function designParse(text) {
    try {
        const design = JSON.parse(text);
        return isMap(design) ? designClean(design) : null;
    } catch {
        return null;
    }
}

const eventsGetByName = (events = {}) => new Map(Object.entries(events).map(([name, values]) => [simplify(name), values]));

/**
 * The whole design, with what its preset has: `{ block, eventGet }`. `eventGet(kind, subject)` is the one of an event, where `subject` is the
 * name of the stat, skill or quest. What is more specific wins: all the events, then the kind, then the name.
 */
export function designComplete(design) {
    const own = designClean(design);
    const preset = PRESETS[own.style ?? PRESET_DEFAULT].design;
    const { event: _, events: __, ...block } = { ...BASE, ...preset, ...own };
    const [ofPreset, ofOwn] = [preset.events, own.events].map(eventsGetByName);
    const eventGet = (kind, subject) => {
        const [byKind, byName] = [simplify(kind), simplify(subject)];
        const icon = ['stat_change', 'stat_set', 'text_set', 'list_add', 'list_remove', 'count_add'].includes(kind) && STAT_ICONS.find(([regex]) => regex.test(byName))?.[1];
        return {
            ...BASE.event, ...BASE.events[kind], ...(icon && { icon }),
            ...preset.event, ...ofPreset.get(byKind),
            ...own.event, ...ofOwn.get(byKind), ...(byName && ofOwn.get(byName)),
        };
    };
    return { block, eventGet };
}

/** The design that is used. `own` is the one in the settings, and `scope` where it is: the one of the card wins over the one for all the chats */
export function designChoose({ own, scope, card }) {
    const ofPlayer = isText(own) && own.trim() ? designParse(own) : null;
    const ofCard = isMap(card) ? designClean(card) : null;
    return (scope === 'all' ? ofCard ?? ofPlayer : ofPlayer ?? ofCard) ?? {};
}

// # An event

const numberGet = (value) => typeof value === 'number' && Number.isFinite(value) ? Number(value.toPrecision(12)) : null;
const join = (...parts) => parts.filter(Boolean).join(' ');

/** What an event says: its name, its value, and if it's good (`up`), bad (`down`) or only news */
function eventRead(event) {
    const amount = numberGet(event.amount);
    const change = amount === null ? String(event.amount ?? '') : changeFormat(amount);
    const tone = amount > 0 ? 'up' : amount < 0 ? 'down' : 'news';
    const text = (value) => value === null || value === undefined ? '' : String(value);
    const level = text(event.shown?.level);
    switch (event.type) {
        case 'stat_change': return { subject: event.stat, value: change, reason: event.reason, tone };
        case 'stat_set': {
            const { before, after } = event.shown ?? {};
            return { subject: event.stat, value: `= ${text(event.value)}`, reason: event.reason, tone: after > before ? 'up' : after < before ? 'down' : 'news' };
        }
        case 'text_set': return { subject: event.stat, value: text(event.value), reason: event.description, tone: 'news' };
        case 'list_add': return { subject: event.stat, value: `+ ${text(event.value)}`, tone: 'up' };
        case 'list_remove': return { subject: event.stat, value: `\u2212 ${text(event.value)}`, tone: 'down' };
        case 'count_add': return { subject: event.stat, value: join(text(event.name), change), tone };
        case 'skill_unlock': return { subject: event.skill, value: 'new skill', reason: event.description, tone: 'up' };
        case 'skill_xp': return { subject: event.skill, value: `${change} XP`, reason: event.reason, tone };
        case 'skill_level_up': return { subject: event.skill, value: level ? `level ${level}` : 'level up', reason: event.effect, tone: 'up' };
        case 'quest_received': return { subject: event.quest, value: 'new quest', reason: event.description, tone: 'news' };
        case 'quest_progress': return { subject: event.quest, value: 'progress', reason: event.description, tone: 'news' };
        case 'quest_complete': return { subject: event.quest, value: 'complete', reason: event.description, tone: 'up' };
        default: {
            // One that the game didn't understand
            const { type, shown, stat, skill, quest, ...others } = event;
            return { subject: stat ?? skill ?? quest ?? type ?? 'event', value: Object.values(others).filter(value => typeof value !== 'object').join(', '), tone: 'news' };
        }
    }
}

/**
 * Everything that is shown of an event, or null if the design hides it.
 * @param {object} event Of the block of the reply
 * @param {ReturnType<designComplete>} design
 */
export function eventGetShown(event, { block, eventGet }) {
    const { subject, value, reason, tone: direction } = eventRead(event);
    const style = eventGet(event.type, subject);
    const tone = style.upIsBad ? { up: 'down', down: 'up' }[direction] ?? direction : direction;
    if (style.hidden) {
        return null;
    }
    const name = ['skill', 'quest'].some(field => field in event) ? String(subject) : labelGet(subject);
    const [before, after, max] = ['before', 'after', 'max'].map(key => numberGet(event.shown?.[key]));
    const hasTotal = before !== null && after !== null;
    return {
        style, tone,
        color: style.color || { up: block.colorUp, down: block.colorDown, news: block.colorNews }[tone],
        icon: style.icon === 'none' ? '' : style.icon ?? '',
        name,
        label: style.label ? style.label.replaceAll('{name}', () => name) : name,
        value,
        total: hasTotal ? `${before} \u2192 ${after}${max === null ? '' : ` / ${max}`}` : '',
        reason: isText(reason) ? reason.trim() : '',
        amount: numberGet(event.amount) ?? '', before: before ?? '', after: after ?? '', max: max ?? '', level: numberGet(event.shown?.level) ?? '',
        percent: hasTotal && max > 0 ? Math.round(Math.min(1, Math.max(0, after / max)) * 100) : '',
    };
}

/** A correction of the player, which is a line of text as "Gold = 40" */
export function correctionGetShown(line, design) {
    const style = design.eventGet('correction', '');
    return style.hidden ? null : {
        style, tone: 'news', color: style.color || design.block.colorNews, icon: style.icon === 'none' ? '' : style.icon, name: 'Corrected', label: style.label ? style.label.replaceAll('{name}', 'Corrected') : 'Corrected',
        value: line, total: '', reason: '', amount: '', before: '', after: '', max: '', level: '', percent: '',
    };
}

// # HTML of a design

const textEscape = (text) => String(text).replace(/[&<>"'`]/g, symbol => `&#${symbol.charCodeAt(0)};`);

/**
 * Writes the values in an HTML with names as `{value}`. They're text of the AI, so they're escaped, except what is in `html`, that is HTML
 * already. A part between `[[` and `]]` is left out if all its values are empty.
 */
export function templateFill(template, values, html = {}) {
    const isKnown = (name) => Object.hasOwn(values, name) || Object.hasOwn(html, name);
    const valueGet = (name) => Object.hasOwn(html, name) ? html[name] : textEscape(values[name]);
    const fill = (part) => part.replace(/\{(\w+)\}/g, (all, name) => isKnown(name) ? valueGet(name) : all);
    return template.split(/(\[\[[\s\S]*?\]\])/).map((part) => {
        if (!part.startsWith('[[') || !part.endsWith(']]')) {
            return fill(part);
        }
        const names = [...part.matchAll(/\{(\w+)\}/g)].map(([, name]) => name).filter(isKnown);
        return names.length > 0 && names.every(name => valueGet(name) === '') ? '' : fill(part.slice(2, -2));
    }).join('');
}

// # For the code of a card

const keyWrite = (key) => /^[a-z_$][\w$]*$/i.test(key) ? key : JSON.stringify(key);
function valueWrite(value, indent) {
    if (!isMap(value)) {
        return JSON.stringify(value);
    }
    const inside = `${indent}  `;
    return `{\n${Object.entries(value).map(([key, item]) => `${inside}${keyWrite(key)}: ${valueWrite(item, inside)},\n`).join('')}${indent}}`;
}

/** What the author of a card writes in its `game` */
export const designGetCode = (design) => `results: {\n  json: {\n    design: ${valueWrite(designClean(design), '    ')},\n  },\n},`;
