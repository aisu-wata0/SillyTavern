/**
 * Alice, on the left of the chat while the RPG is on. This tells her what happens in SillyTavern:
 * - text is being generated, and she dances a little
 * - a warning is shown, and she flinches, or an error, and it knocks her down
 * - where the mouse is, which she looks at most of the time. Near the switch that turns the RPG off, she gets sad
 *
 * She moves with the "Reduced Motion" of SillyTavern too: Windows without animations turns it on, and it stays on.
 * `alice-moves.js` has her movements, `alice-view.js` draws her, and the model and its license are in `public/ara`.
 */
import { make } from './dom.js';
import { errorGetText, logError } from './log.js';
import { noticeShow } from './notices.js';

/** In pixels. With less, as on a phone or with a wide chat, she isn't loaded */
const WIDTH_MIN = 120;

/** From the switch, in pixels: she starts to get sad, and she can't be more sad */
const SAD_FAR = 170;
const SAD_NEAR = 30;
/** Some errors come together, and are one hit */
const HIT_WAIT_MS = 400;

/** `{ stop, flinch, fall }`, or null when she isn't there */
let alice = null;
/** In the window, or null if it isn't known */
let mouse = null;
let lastHit = { time: 0, isError: false };

/** How close the mouse is to turn the RPG off, from 0 to 1 */
function sadGet() {
    if (!mouse || !document.querySelector('#ara-panel')?.classList.contains('openDrawer')) {
        return 0;
    }
    const { left, right, top, bottom } = document.querySelector('label[for="absoluteRPGAdventure"]').getBoundingClientRect();
    const distance = Math.hypot(Math.max(left - mouse.x, 0, mouse.x - right), Math.max(top - mouse.y, 0, mouse.y - bottom));
    return Math.min(1, Math.max(0, (SAD_FAR - distance) / (SAD_FAR - SAD_NEAR)));
}

const stateGet = () => ({
    // SillyTavern has it from the start to the end of any reply, also while the game server works on it
    isDancing: document.body.dataset.generating === 'true',
    sad: sadGet(),
    mouse,
});

function aliceShow() {
    const controller = new AbortController();
    const canvas = make('canvas', { id: 'ara-alice', attributes: { 'aria-hidden': 'true' } });
    const { signal } = controller;
    let view = null;
    let isLoading = false;

    const sizeUpdate = () => {
        const { clientWidth, clientHeight } = canvas;
        const isWide = clientWidth >= WIDTH_MIN;
        canvas.classList.toggle('ara-alice-ready', isWide && view !== null);
        if (view) {
            view.sizeSet(isWide ? clientWidth : 0, clientHeight);
        } else if (isWide && !isLoading) {
            isLoading = true;
            load();
        }
    };
    const load = async () => {
        try {
            const { aliceViewCreate } = await import('./alice-view.js');
            signal.throwIfAborted();
            view = await aliceViewCreate(canvas, { stateGet, signal });
            sizeUpdate();
        } catch (error) {
            if (!signal.aborted) {
                logError('Alice can\'t be shown', error);
                noticeShow('warning', `Alice can't be shown: ${errorGetText(error)}`);
            }
        }
    };

    document.body.append(canvas);
    const observer = new ResizeObserver(sizeUpdate);
    observer.observe(canvas);
    document.addEventListener('pointermove', ({ clientX, clientY }) => { mouse = { x: clientX, y: clientY }; }, { signal, passive: true, capture: true });
    document.documentElement.addEventListener('pointerleave', () => { mouse = null; }, { signal });
    return {
        stop() {
            controller.abort();
            observer.disconnect();
            canvas.remove();
        },
        flinch: () => view?.flinch(),
        fall: () => view?.fall(),
    };
}

/** Shows or removes her */
export function aliceUpdate(isOn) {
    if (isOn && !alice) {
        alice = aliceShow();
    } else if (!isOn && alice) {
        alice.stop();
        alice = null;
    }
}

/** SillyTavern or the RPG shows a notice. @param {string} type As in toastr: "warning", "error"... */
export function aliceHit(type) {
    const isError = type === 'error';
    if (!alice || (!isError && type !== 'warning')) {
        return;
    }
    const time = performance.now();
    if (time - lastHit.time < HIT_WAIT_MS && (lastHit.isError || !isError)) {
        return;
    }
    lastHit = { time, isError };
    if (isError) {
        alice.fall();
    } else {
        alice.flinch();
    }
}
