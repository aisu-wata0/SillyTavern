/**
 * How each setting is shown in the form. The paths are the ones of `config-default.js`, and the names in them have no dots.
 * A setting that isn't here still appears, in "Others", with the name that it has in the JSON.
 *
 * - `help`: short explanation, under the name
 * - `type`: only when the value doesn't say it. `line` is a text without line breaks, `select` has `options`, a list or `{ value: name }`
 * - `scale`, `unit`: the value is shown divided by `scale`, e.g. milliseconds as seconds
 * - `min`, `max`, `step`: of numbers, as they're shown. `step: 1` only accepts whole numbers
 * - `regex`: each text has to be a regex that works
 */

const SUMMARY = 'models.default.summary';
const PROMPT = `${SUMMARY}.prompt`;
const REVISION = `${PROMPT}.revision`;
const REGEXES = 'summary.msg_regexes';
const REMOVED = `${SUMMARY}.cardSections.summaryRemove`;
const INJECTION = 'game.injection';
const seconds = { scale: 1000, unit: 'seconds', min: 1 };
const tokens = { unit: 'tokens', min: 0, step: 1 };
const percent = { scale: 0.01, unit: '%', min: 0, max: 90 };
const efforts = ['low', 'medium', 'high'];
const modes = { overwrite: 'Mine', '': 'The one of the card', add: 'Both together' };

export const SECTIONS = [
    {
        title: 'What is shown', icon: 'fa-eye', fields: {
            'ui.resultsDecorate': { label: 'Colors in the results', help: 'In the blocks with the stats of each reply. Only how they look changes, not the message.' },
            'ui.resultsDesign': { label: 'Design of the results', type: 'design', help: 'How the events of each reply look when the results are in JSON.' },
            'ui.changesLast': { label: 'Changes of the last reply', help: 'A list over the sheet.' },
            'ui.sheetMini': { label: 'Small sheet over the message box', help: 'So the main stats are visible with the panel closed.' },
            'ui.sheetMiniStats': { label: 'Stats of the small sheet', help: 'Like Health or Gold. Empty chooses the main ones.' },
            'ui.contextMeter': { label: 'How full the context is', help: 'With about how many turns fit before the next summary. It\'s in the Summary tab, and in the small sheet.' },
            'ui.warningUnclear': { label: 'Warn about lines that couldn\'t be read', help: 'When a line of the results looks like a stat, but the game couldn\'t tell what it does.' },
            'ui.choiceKeys': { label: 'Keys 1 to 9 pick a choice', help: 'Only when you aren\'t writing anything.' },
        },
    },
    {
        title: 'Summaries', icon: 'fa-book', fields: {
            'summary.enabled': { label: 'Summarize what doesn\'t fit', help: 'When the chat is too long for the AI, the oldest messages are replaced by a summary. Without it they\'re only left out.' },
            'summary.preemptive': { label: 'Make it ahead of time', help: 'After a reply, the summary that your next message needs is made while you write.' },
            'summary.leeway': { label: 'Turns until the next one', unit: 'turns', min: 1, help: 'More turns mean fewer summaries, but fewer recent messages stay in the prompt.' },
            'summary.bufferInitial': { label: 'Longest first summary', ...tokens, help: 'A longer one is refused, and asked for again.' },
            'summary.bufferEstimatePad': { label: 'Growth of each summary', ...tokens, help: 'How much longer the next one can be.' },
            'summary.retryAttempts': { label: 'Attempts after a failure', min: 0, step: 1 },
            'summary.retryAttemptDelaySeconds': { label: 'Wait between attempts', unit: 'seconds', min: 0 },
            'summary.toastsDisable': { label: 'Hide the notices of summaries', help: 'They\'re still in the list of the bell.' },
            'summary.resultBlocksRemove': { label: 'Leave the results out', help: 'The blocks with stats aren\'t sent when a summary is made. The sheet already has them.' },
            'summary.authorsNoteRemove': { label: 'Leave the author\'s notes out' },
            [`${SUMMARY}.cardInclude`]: { label: 'Send the card too', help: 'Without it, the summary doesn\'t repeat what the card says.' },
            'summary.preemptiveUserMsgEstimateLookback': { label: 'Your messages used to guess the next one', unit: 'messages', min: 0, step: 1, help: '0 uses all of them.' },
        },
    },
    {
        title: 'Review of the results', icon: 'fa-list-check', fields: {
            'review.always': { label: 'For every card', help: 'After each reply, the AI is asked only for its results. Cards that have their own review, or choices, always do it. It isn\'t used with the results in JSON, they\'re asked for again when they\'re missing.' },
            'review.choices': { label: 'Choices for you', help: 'What each one is about, like "Something bold". The AI writes one for each line here after every reply, and a click sends it. With the results as text, it turns the review on. Empty has none. A card can have its own.' },
            'review.presetExclude': { label: 'Leave my SillyTavern prompts out', help: 'The main prompt, the jailbreak and the others of your preset aren\'t in this request. The card, the sheet and the chat still are.' },
            'review.attempts': { label: 'Attempts', min: 1, step: 1 },
            'review.reasoning_effort': { label: 'Reasoning effort', type: 'select', options: ['minimal', ...efforts] },
            'review.verbosity': { label: 'Verbosity', type: 'select', options: efforts },
        },
    },
    {
        title: 'Planning before each reply', icon: 'fa-lightbulb', fields: {
            'briefing.enabled': { label: 'Plan each reply', help: 'Before each reply, the AI reads the rules, the sheet and the story, and writes private notes that help it to follow the rules, remember things and use the mechanics. They\'re only for that reply, and aren\'t in the chat. It\'s one more request for each reply, that you wait and pay for.' },
            'briefing.presetExclude': { label: 'Leave my SillyTavern prompts out', help: 'The main prompt, the jailbreak and the others of your preset aren\'t in the request for the notes. The card, the sheet and the chat still are.' },
            'briefing.cardCanOverride': { label: 'Cards can change what is asked', help: 'A card can have its own prompt for this in its code. Without it, yours is always used.' },
            'briefing.prompt': { label: 'What is asked', help: '{words} is the number below.' },
            'briefing.words': { label: 'Longest notes', unit: 'words', min: 50, step: 1, help: 'The prompt has space for them, so longer notes leave less for the chat.' },
            'briefing.attempts': { label: 'Attempts', min: 1, step: 1, help: 'If all of them fail, the reply is written without notes.' },
            'briefing.reasoning_effort': { label: 'Reasoning effort', type: 'select', options: ['minimal', ...efforts] },
            'briefing.verbosity': { label: 'Verbosity', type: 'select', options: efforts },
            'briefing.format': { label: 'How the AI gets the notes', help: '{notes} are the notes.' },
        },
    },
    {
        title: 'Game and prompt', icon: 'fa-dice-d20', fields: {
            'results.format': { label: 'How the AI writes the results', type: 'select', options: { text: 'Lines of text, as the card asks', json: 'JSON at the end of the reply', json_separate: 'JSON in a second request' }, help: 'JSON has fewer mistakes, and is shown as a list of events. If it\'s missing or broken, the AI is asked for it again. The second request after each reply is the safest, but costs more. A card can choose its own.' },
            'results.jsonAttempts': { label: 'Attempts to get the JSON', min: 0, step: 1, help: 'How many times the AI is asked for the results when they\'re missing or broken.' },
            'results.assistantOnly': { label: 'Only read the results of the AI', help: 'Results in your own messages don\'t count.' },
            'results.blockLastOnly': { label: 'Only the last block of each reply', help: 'When a reply has more than one block of results.' },
            'results.resultBlocksRemove': { label: 'Remove old results from the prompt', help: 'Saves space, but the AI might forget how to write them.' },
            'results.resultBlocksKeepLast': { label: 'But keep the last one', help: 'Only matters when the old ones are removed.' },
            'game.substitutions.cardNameToCharNameOnCard': { label: 'Use the character\'s name in the card', help: 'Instead of the name of the card, like "Sister RPG".' },
            'game.substitutions.cardNameToCharNameOnChat': { label: 'Use the character\'s name in the chat' },
            'game.mechanics.stats.quests.questAgeThreshold': { label: 'Quests are old after', unit: 'replies', min: 0, step: 1, help: 'Without any news of them. The AI isn\'t reminded of old quests, but they stay in the sheet. 0 turns it off.' },
            'game.mechanics.stats.quests.questCountLimit': { label: 'Most open quests', unit: 'quests', min: 0, step: 1, help: 'With more than this, the ones without news for longer are old too. 0 turns it off.' },
            'userName': { label: 'Your name, if there\'s none', type: 'line' },
        },
    },
    {
        title: 'Continue', icon: 'fa-forward', fields: {
            'ui.continuePrefill': { label: 'Use the prefill in "continue"', type: 'select', options: { ask: 'Ask each time', use: 'Use it', skip: 'Don\'t use it' }, help: 'The prefill is the start of the reply that your preset has. In "continue", the message already has a start. It\'s the same in all your cards, chats and profiles.' },
        },
    },
    {
        title: 'Game server', icon: 'fa-server', fields: {
            'url': { label: 'Address', type: 'url', help: 'Only change it to use another game server.' },
            'request_timeout_ms': { label: 'Longest wait for a prompt', ...seconds },
            'request_result_timeout_ms': { label: 'Longest wait for the results of a reply', ...seconds },
            'debug': { label: 'Debug', help: 'The server sends everything that it knows, to read it in the console of the browser. The answers are much bigger.' },
        },
    },
    {
        title: 'Voting', icon: 'fa-check-to-slot', fields: {
            'voting.enabled': { label: 'Let others vote on the choices', help: 'The chat of your stream votes with AisuBot, and the winner is sent as your message. It also works with the RPG off. The time and the other rules are in the Story vote tab of Aisu Studio.' },
            'voting.noVotes': { label: 'When nobody votes', type: 'select', options: { random: 'Pick one by chance', wait: 'Wait for a vote', mine: 'Leave it to me' }, help: 'Aisu Studio has it too, and a change in one is seen in the other.' },
            'voting.url': { label: 'Address of AisuBot', type: 'url', help: 'Only change it if its server port is another one.' },
        },
    },
    {
        title: 'Review: what the AI is asked', icon: 'fa-list-check', advanced: true, fields: {
            'review.prompt': { label: 'What is asked', help: 'The names in { } are the parts below. {text_result_first_line} is the first line of the reply. A card can have its own.' },
            'review.parts.task': { label: 'Part: what to do', help: 'The {task} of the text over this. A card can have its own of each part.' },
            'review.parts.known': { label: 'Part: what you already had', help: '{known_list} are your skills and quests.' },
            'review.parts.results': { label: 'Part: how to write the results, as text', help: '{lines} are examples that this card can read.' },
            'review.parts.resultsJson': { label: 'Part: how to write the results, in JSON', help: '{events} are the types of events, with the stats of the card.' },
            'review.parts.rules': { label: 'Part: rules, as text' },
            'review.parts.rulesJson': { label: 'Part: rules, in JSON' },
            'review.parts.counted': { label: 'Part: what was already counted', help: 'Only in "continue" with JSON. {counted_list} are the events.' },
            'review.parts.choices': { label: 'Part: choices, as text', help: '{choices_count} is how many, and {choices_html} the HTML for them.' },
            'review.parts.choicesJson': { label: 'Part: choices, in JSON', help: '{choices_count} is how many, and {choices_list} what each one is about.' },
            'review.parts.ending': { label: 'Part: ending, as text' },
            'review.parts.endingJson': { label: 'Part: ending, in JSON', help: '{example} is a short example of the whole JSON.' },
        },
    },
    {
        title: 'Summaries: refused texts', icon: 'fa-ban', advanced: true, fields: {
            'models.default.auto_swipe_blacklist_threshold': { label: 'Words that refuse it', min: 0, step: 1, help: 'With this many words of the list, the summary is asked for again. 0 turns it off.' },
            'models.default.auto_swipe_blacklist': { label: 'Words', regex: true },
            'models.default.auto_swipe_minimum_length': { label: 'Shortest summary', unit: 'characters', min: 0, step: 1, help: '0 accepts any.' },
        },
    },
    {
        title: 'Summaries: what the AI is asked', icon: 'fa-comment-dots', advanced: true, fields: {
            [`${PROMPT}.introduction`]: { label: 'Introduction' },
            [`${PROMPT}.card_start`]: { label: 'Before the card' },
            [`${PROMPT}.card_end`]: { label: 'After the card' },
            [`${PROMPT}.chat_start`]: { label: 'Before the chat' },
            [`${PROMPT}.chat_end`]: { label: 'After the chat' },
            [`${PROMPT}.jailbreak`]: { label: 'Instructions' },
            [`${PROMPT}.shorter`]: { label: 'When the last one was too long', help: '{words} is the limit.' },
            [`${PROMPT}.assistant_prefill`]: { label: 'Start of the reply', help: 'The AI continues from it.' },
            [`${PROMPT}.response_prefix`]: { label: 'Put back before the summary', help: 'What the start of the reply already had of it.' },
            [`${REVISION}.introduction`]: { label: 'Update: introduction', help: 'An update is made from the last summary and the messages after it.' },
            [`${REVISION}.card_start`]: { label: 'Update: before the card' },
            [`${REVISION}.card_end`]: { label: 'Update: after the card' },
            [`${REVISION}.chat_start`]: { label: 'Update: before the chat' },
            [`${REVISION}.previous_summary_start`]: { label: 'Update: before the last summary' },
            [`${REVISION}.messages_continuation`]: { label: 'Update: after the last summary' },
            [`${REVISION}.chat_end`]: { label: 'Update: after the chat' },
            [`${REVISION}.jailbreak`]: { label: 'Update: instructions' },
        },
    },
    {
        title: 'Summaries: cleaning', icon: 'fa-broom', advanced: true, fields: {
            [`${SUMMARY}.summary_intro`]: { label: 'Before the summary, in the prompt' },
            [`${SUMMARY}.story_continuation`]: { label: 'After the summary, in the prompt' },
            [`${SUMMARY}.lineFirstFilterRegexes`]: { label: 'Removed from the first line', regex: true },
            [`${SUMMARY}.lineFirstFilter`]: { label: 'Titles removed from the first line', help: 'Like "Notes: ...".' },
            [`${SUMMARY}.lineLastFilter`]: { label: 'Comments removed from the last line' },
            [`${SUMMARY}.cropAfterTexts`]: { label: 'The summary ends before', help: 'Texts, not regexes. For an AI that goes on writing as you.' },
            [`${REGEXES}.roles.user.ooc_bracket.regex`]: { label: 'Your messages: [notes]', regex: true },
            [`${REGEXES}.roles.user.ooc_bracket.substitute`]: { label: '[notes] are replaced by' },
            [`${REGEXES}.roles.user.ooc_parentheses.regex`]: { label: 'Your messages: (OOC: notes)', regex: true },
            [`${REGEXES}.roles.user.ooc_parentheses.substitute`]: { label: '(OOC: notes) are replaced by' },
            [`${REGEXES}.roles.user.xml_instruct.regex`]: { label: 'Your messages: <instruct>', regex: true },
            [`${REGEXES}.roles.user.xml_instruct.substitute`]: { label: '<instruct> is replaced by' },
            [`${REGEXES}.roles.assistant.CoT.regex`]: { label: 'Replies: thinking and reviews', regex: true },
            [`${REGEXES}.roles.assistant.CoT.substitute`]: { label: 'Thinking is replaced by' },
            [`${REGEXES}.default.regex_flags`]: { label: 'Flags of these regexes', type: 'line' },
            [`${REGEXES}.default.squash_if_msg_empty`]: { label: 'Leave out messages that end up empty' },
            [`${REGEXES}.default.require_groups_start_and_end_to_match`]: { label: 'The groups "start" and "end" have to be the same' },
            [`${REMOVED}.paragraph_thinking.regexStart`]: { label: 'Card: start of the thinking rules', regex: true, help: 'This part of the card isn\'t sent when a summary is made.' },
            [`${REMOVED}.paragraph_thinking.regexEnd`]: { label: 'Card: end of the thinking rules', regex: true },
            [`${REMOVED}.context.regexStart`]: { label: 'Card: start of the circumstances', regex: true },
            [`${REMOVED}.context.regexEnd`]: { label: 'Card: end of the circumstances', regex: true },
        },
    },
    {
        title: 'Where the sheet goes', icon: 'fa-syringe', advanced: true, fields: {
            [`${INJECTION}.format_user`]: { label: 'Your last message', help: '{statJailbreak} is the sheet, {cardJailbreaks} the instructions of the card, and {original} the message.' },
            [`${INJECTION}.format_system`]: { label: 'The last system message' },
            [`${INJECTION}.user_skip`]: { label: 'Don\'t change your message' },
            [`${INJECTION}.system_skip`]: { label: 'Don\'t change the system message' },
            [`${INJECTION}.inject_before_if_exist`]: { label: 'Before this text, if it\'s there', regex: true, help: 'In the system message. It replaces the format above.' },
            [`${INJECTION}.inject_before_if_exist_regex_flags`]: { label: 'Flags of that text', type: 'line' },
            [`${INJECTION}.cardJailbreaksJoin`]: { label: 'Between the instructions of the card' },
            [`${INJECTION}.duplicatesRemoveFromTavern`]: { label: 'Skip instructions that SillyTavern already has' },
            [`${INJECTION}.duplicatesRemoveFromTavernByLine`]: { label: 'Compare them line by line', help: 'Not recommended with short lines.' },
        },
    },
    {
        title: 'Size of the prompt', icon: 'fa-ruler', advanced: true, fields: {
            'tokenCountMargin': { label: 'Margin', ...percent, help: 'Part of the context that is left empty, in case the count is wrong.' },
            'tokenCountMarginEstimated': { label: 'Extra margin for estimated counts', ...percent, help: 'For models that don\'t publish how they count.' },
            'attachmentTokens.image': { label: 'Space for each image', ...tokens },
            'attachmentTokens.audio': { label: 'Space for each audio', ...tokens },
            'attachmentTokens.video': { label: 'Space for each video', ...tokens },
            'attachmentTokens.other': { label: 'Space for other files', ...tokens },
            'models.default.message_overhead': { label: 'Counted with each message', type: 'line' },
        },
    },
    {
        title: 'Cards', icon: 'fa-code', advanced: true, fields: {
            'game_regex': { label: 'Where the game is in the card', regex: true },
            'game.mechanics_merge_modes.number': { label: 'Numbers that the card also has', type: 'select', options: modes, help: 'When you and the card have the same game setting.' },
            'game.mechanics_merge_modes.string': { label: 'Texts that the card also has', type: 'select', options: modes },
            'game.mechanics_merge_modes.boolean': { label: 'Switches that the card also has', type: 'select', options: { overwrite: modes.overwrite, '': modes[''] } },
            'game.mechanics_merge_modes.list': { label: 'Lists that the card also has', type: 'select', options: { concat_no_dupe: 'Both, without repeating', concat: 'Both', overwrite: modes.overwrite, '': modes[''] } },
            'game.mechanics.stats.quests.namesFiltered': { label: 'Names that aren\'t quests', regex: true },
        },
    },
];

/** Settings that nothing reads yet. They're only shown if the player changed them */
export const UNUSED = [
    'config_regex',
    'models.default.user',
    'models.default.assistant',
    'models.put_your_model_name_here',
    'game.sheet.style',
    'summary.msg_regexes.roles.system',
    'summary.msg_regexes.all',
];
