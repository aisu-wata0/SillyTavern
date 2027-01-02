/**
 * What this project needs of the official files of SillyTavern, to see at once what a merge of a new version lost.
 * Run with: node --test tests/ara/official.mjs
 */
import test from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';

const PUBLIC = new URL('../../public/', import.meta.url);
const ARA = new URL('scripts/ara/', PUBLIC);
const read = (path) => fs.readFileSync(new URL(path, PUBLIC), 'utf8').replaceAll('\r\n', '\n');
const count = (text, part) => text.split(part).length - 1;

test('everything that the RPG imports is exported', () => {
    for (const file of fs.readdirSync(ARA)) {
        for (const [, list, from] of fs.readFileSync(new URL(file, ARA), 'utf8').matchAll(/^(?:import|export) \{([^}]*)\} from '(\.[^']*)'/gm)) {
            const text = fs.readFileSync(new URL(from, new URL(file, ARA)), 'utf8');
            const lists = [...text.matchAll(/^export \{([^}]*)\}/gm)].flatMap(match => match[1].split(',')).map(name => name.trim().split(' as ').at(-1));
            for (const name of list.split(',').map(name => name.trim().split(' as ')[0]).filter(Boolean)) {
                assert.ok(lists.includes(name) || new RegExp(`^export (default )?(async )?(function\\*?|class|const|let|var) ${name}\\b`, 'm').test(text), `${name} of ${from}, in ${file}`);
            }
        }
    }
});

test('the events that the RPG waits for exist', () => {
    const events = read('scripts/events.js');
    for (const file of fs.readdirSync(ARA)) {
        for (const [, name] of fs.readFileSync(new URL(file, ARA), 'utf8').matchAll(/event_types\.(\w+)/g)) {
            assert.match(events, new RegExp(`^ {4}${name}: `, 'm'), `${name}, in ${file}`);
        }
    }
});

test('the parts of the RPG in the official files are there, once', () => {
    const parts = {
        'script.js': [
            'rpgLoad(settings);', 'AbsoluteRPGAdventure: configGetSaved(),', 'cardImported(avatarFileName);', 'toastShown(args.map.type);', 'export let generation_started',
            // "Continue", with streaming and without it
            'this.continueMessage = joinContinued(continueStart, continued);', '(streamingProcessor?.continueMessage ?? continue_mag) + getMessage',
            'continue_mag = joinContinued(continue_mag, data.continued);',
            // A second copy of it would count the time twice
            'generation_started = new Date(Date.now() - timePassed);', 'Number(new Date(prevFinished)) - Number(new Date(prevStarted))',
        ],
        'scripts/openai.js': [
            'await turnStart({', 'JSON.stringify(turn.generate_data)', 'signal: turn.signal,', 'return turn.streamWrap(async function* streamData() {', 'return await turn.dataFinish(data);',
            'power_user.absoluteRPGAdventure ? 0 : await countTokensOpenAIAsync(',
        ],
        'scripts/power-user.js': ['$(\'#absoluteRPGAdventure\').prop(\'checked\'', '$(\'#absoluteRPGAdventure\').on(\'input\''],
        'scripts/RossAscends-mods.js': ['$(ARAPin).on(\'click\'', '$(\'#AraDrawerIcon\').trigger(\'click\');'],
        'index.html': ['id="absoluteRPGAdventure"', 'id="ara-panel"', 'css/ara.css', 'id="ARA_button_capture"'],
    };
    for (const [file, list] of Object.entries(parts)) {
        const text = read(file);
        list.forEach(part => assert.strictEqual(count(text, part), 1, `${part} in ${file}`));
    }
});

test('"continue" adds to the text of the chat, not to the one of the prompt, which can have reasoning before it', () => {
    const script = read('script.js');
    assert.strictEqual(count(script, 'continue_mag = coreChat[j].original_mes ?? coreChat[j].mes;'), 2);
    assert.match(script, /let message = chatItem\.mes;[\s\S]{1,1600}original_mes: message,/);
});
