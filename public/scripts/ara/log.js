/** What the RPG tells the player, and the console. Everything is shown as text, because it can come from the game server or a card */

const TITLE = 'Absolute RPG';

/** `type` is "info", "success", "warning" or "error" */
export const toastShow = (type, text, options = {}) => toastr[type](text, TITLE, { escapeHtml: true, ...options });

export const logDebug = (...parts) => console.debug(`${TITLE}:`, ...parts);
export const logWarn = (...parts) => console.warn(`${TITLE}:`, ...parts);
export const logError = (...parts) => console.error(`${TITLE}:`, ...parts);

/** What can be thrown isn't always an Error: SillyTavern stops a request with a text. The other lines are where in the code it happened */
export const errorGetText = (error) => String(error?.message ?? error).split('\n')[0];
