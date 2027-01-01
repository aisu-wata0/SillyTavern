/** Stopping requests. The stop button of SillyTavern aborts a signal with a text as the reason, so who waits has to look at the signal */

/** A controller that also aborts when `signal` does. Call `release` when it isn't needed anymore */
export function controllerCreateFrom(signal) {
    const controller = new AbortController();
    const onAbort = () => controller.abort(signal.reason);
    if (signal?.aborted) {
        onAbort();
    }
    signal?.addEventListener('abort', onAbort, { once: true });
    return { controller, release: () => signal?.removeEventListener('abort', onAbort) };
}

/** The same promise, but it fails at once when the player stops */
export function promiseStopWith(promise, signal) {
    if (!signal) {
        return promise;
    }
    return new Promise((resolve, reject) => {
        const onAbort = () => reject(signal.reason);
        if (signal.aborted) {
            onAbort();
        }
        signal.addEventListener('abort', onAbort, { once: true });
        promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort));
    });
}
