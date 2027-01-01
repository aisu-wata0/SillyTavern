/** What the RPG writes in the console of the browser. `notices.js` tells things to the player */

const TITLE = 'Absolute RPG';

export const logDebug = (...parts) => console.debug(`${TITLE}:`, ...parts);
export const logWarn = (...parts) => console.warn(`${TITLE}:`, ...parts);
export const logError = (...parts) => console.error(`${TITLE}:`, ...parts);

/** What can be thrown isn't always an Error: SillyTavern stops a request with a text. The other lines are where in the code it happened */
export const errorGetText = (error) => String(error?.message ?? error).split('\n')[0];
