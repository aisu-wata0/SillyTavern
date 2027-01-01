/**
 * Keeps the RPG settings of a card inside its file too, so they go with it when it's shared.
 *
 * The ones that are used are in the settings of SillyTavern (`config-store.js`), and the file has a copy. When they're different, the last
 * text that both had (`mark`) says which one changed: the player's goes to the file, and the one of a new file is only used if the player wants.
 */

/**
 * @param {object} options
 * @param {object} options.store See `createConfigStore`
 * @param {(key: string, isNew: boolean) => Promise<{ name: string, value: any }?>} options.read What the file of the card has. `isNew` if it was just imported
 * @param {(key: string, text: string) => Promise<void>} options.write Saves it in the file, '' removes it. Fails if it can't
 * @param {(question: { name: string, overrides: object, hasOwn: boolean }) => Promise<boolean>} options.ask
 * @param {(error: Error) => void} options.onError
 */
export function createCardSettings({ store, read, write, ask, onError }) {
    /** One thing at a time for each card */
    const queues = new Map();
    const isCard = (key) => Boolean(key) && !key.startsWith('group:');

    function enqueue(key, job) {
        const last = (queues.get(key) ?? Promise.resolve()).then(job).catch(onError);
        queues.set(key, last);
        last.then(() => queues.get(key) === last && queues.delete(key));
        return last;
    }

    async function save(key) {
        const text = store.getCardText(key);
        const card = await read(key, false);
        if (!card) {
            return;
        }
        if (store.toCardText(card.value) !== text) {
            await write(key, text);
        }
        store.setCardMark(key, text, false);
    }

    return {
        /** The player changed the settings of these cards */
        save: (keys) => Promise.all(keys.filter(isCard).map(key => enqueue(key, () => save(key)))),
        /** A card was opened, or imported */
        check: (key, isNew = false) => !isCard(key) ? Promise.resolve() : enqueue(key, async () => {
            const card = await read(key, isNew);
            if (!card) {
                return;
            }
            const inFile = store.toCardText(card.value);
            const own = store.getCardText(key);
            if (inFile === own) {
                if (inFile) {
                    store.setCardMark(key, inFile, false);
                }
                return;
            }
            if (inFile === '' || store.isCardMark(key, inFile)) {
                if (!store.isCardRefused(key, inFile)) {
                    await save(key);
                }
                return;
            }
            const isAccepted = await ask({ name: card.name, overrides: store.readCard(card.value), hasOwn: own !== '' });
            if (isAccepted) {
                store.importCard(key, card.value, card.name);
            }
            store.setCardMark(key, inFile, !isAccepted);
        }),
    };
}
