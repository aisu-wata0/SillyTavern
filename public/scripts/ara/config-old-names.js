/**
 * Names that the settings had in older versions, as `[old path, new name]`. `*` is any name, like the ones of the models.
 * They're changed when settings are read: the saved ones, the ones of a card or a chat, and JSON from someone. The game server knows them too.
 */
const MODEL_SUMMARY = 'models.*.summary';

export default [
    ['re_game_pattern', 'game_regex'],
    ['re_config_pattern', 'config_regex'],
    ['summary.removeResultBlocks', 'resultBlocksRemove'],
    ['summary.removeAuthorsNote', 'authorsNoteRemove'],
    ['summary.disable_notification_toast', 'toastsDisable'],
    [`${MODEL_SUMMARY}.include_card`, 'cardInclude'],
    [`${MODEL_SUMMARY}.firstLineFilter`, 'lineFirstFilter'],
    [`${MODEL_SUMMARY}.firstLineFilterRegexes`, 'lineFirstFilterRegexes'],
    [`${MODEL_SUMMARY}.lastLineFilter`, 'lineLastFilter'],
    [`${MODEL_SUMMARY}.lastLineFilterRegexes`, 'lineLastFilterRegexes'],
    [`${MODEL_SUMMARY}.cropAfterMatchRegex`, 'cropAfterTexts'],
    [`${MODEL_SUMMARY}.cardSections.remove_on_summary`, 'summaryRemove'],
    ['game.injection.skip_system', 'system_skip'],
    ['game.injection.skip_user', 'user_skip'],
    ['game.injection.removeDuplicatesFromTavern', 'duplicatesRemoveFromTavern'],
    ['game.injection.removeDuplicatesFromTavernByLine', 'duplicatesRemoveFromTavernByLine'],
    ['game.mechanics_config_overwrite', 'mechanics_merge_modes'],
    ['game.mechanics.stats.quests.filteredNames', 'namesFiltered'],
    ['results.onlyAssistant', 'assistantOnly'],
    ['results.onlyLast', 'blockLastOnly'],
    ['results.removeResultBlocks', 'resultBlocksRemove'],
    ['results.keepLastResultBlock', 'resultBlocksKeepLast'],
    ['ui.decorateResults', 'resultsDecorate'],
    ['ui.lastChanges', 'changesLast'],
    ['ui.unclearWarning', 'warningUnclear'],
    ['ui.miniSheet', 'sheetMini'],
    ['ui.miniSheetStats', 'sheetMiniStats'],
];
