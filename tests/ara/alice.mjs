/** Tests of Alice: `node --test tests/ara/alice.mjs` */
import test from 'node:test';
import assert from 'node:assert/strict';
import { movesCreate } from '../../public/scripts/ara/alice-moves.js';
import { pageLoad } from './page.mjs';

/** Always the same numbers, so a test doesn't fail only sometimes */
const randomCreate = (seed) => () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
};
const FRAME = 1 / 60;
/** What she does in each frame of `seconds` */
const play = (moves, seconds, now) => Array.from({ length: Math.round(seconds / FRAME) }, () => moves.next(FRAME, typeof now === 'function' ? now() : now));
const heights = (frames) => frames.map(({ pose }) => pose.move[1]);
const SEATED = -0.55;
const STANDING = -0.1;

test('nothing jumps and every number is right, whatever happens', () => {
    const random = randomCreate(5);
    const moves = movesCreate(random);
    let before = null;
    let isDancing = false;
    for (let i = 0; i < 60 * 400; i++) {
        isDancing = random() < 0.004 ? !isDancing : isDancing;
        if (random() < 0.0012) {
            moves.fall();
        } else if (random() < 0.002) {
            moves.flinch();
        }
        const { pose, face, eyes } = moves.next(FRAME, { isDancing, sad: random() < 0.5 ? 0 : 1, look: { side: random() * 4 - 2, up: random() * 2 - 1 } });
        for (const value of [...Object.values(pose).flat(), ...Object.values(face), ...Object.values(eyes)]) {
            assert.ok(Number.isFinite(value));
        }
        for (const value of Object.values(face)) {
            assert.ok(value >= 0 && value <= 1);
        }
        // 0.05 m in a frame is 3 m each second, faster than any fall
        assert.ok(!before || Math.abs(pose.move[1] - before.move[1]) < 0.06, `the hips jump at ${i}`);
        before = pose;
    }
});

test('an error knocks her down, and she goes back to standing', () => {
    const moves = movesCreate(randomCreate(1));
    play(moves, 2);
    moves.fall();
    assert.ok(Math.min(...heights(play(moves, 2))) < -0.75);
    assert.ok(heights(play(moves, 10)).at(-1) > STANDING);
});

test('an error while she sits: she falls, and sits again', () => {
    const moves = movesCreate(randomCreate(1));
    let seconds = 0;
    while (heights(play(moves, 1)).at(-1) > SEATED) {
        assert.ok(++seconds < 125, 'she never sits');
    }
    play(moves, 4);
    moves.fall();
    assert.ok(Math.min(...heights(play(moves, 2))) < -0.75);
    const after = heights(play(moves, 7));
    assert.ok(after.at(-1) < SEATED && after.at(-1) > -0.75);
});

test('a warning only makes her flinch', () => {
    const moves = movesCreate(randomCreate(1));
    play(moves, 2);
    moves.flinch();
    const frames = play(moves, 1);
    assert.ok(Math.min(...heights(frames)) > STANDING);
    assert.ok(Math.max(...frames.map(({ face }) => face.blink)) > 0.9);
    assert.equal(play(moves, 3).at(-1).isLively, false);
});

test('she dances only while text is generated, and never sits down then', () => {
    const moves = movesCreate(randomCreate(1));
    const swayGet = (frames) => Math.max(...frames.map(({ pose }) => Math.abs(pose.hips[2])));
    play(moves, 2);
    const frames = play(moves, 200, { isDancing: true });
    assert.ok(swayGet(frames) > 0.06);
    assert.ok(Math.min(...heights(frames)) > STANDING);
    play(moves, 3);
    assert.ok(swayGet(play(moves, 5)) < 0.05);
});

test('she looks at the mouse most of the time', () => {
    const moves = movesCreate(randomCreate(1));
    const frames = play(moves, 600, { isDancing: true, look: { side: 0.6, up: 0 } });
    const part = frames.filter(({ eyes }) => Math.abs(eyes.side - 0.6) < 0.1).length / frames.length;
    assert.ok(part > 0.75 && part < 0.98, String(part));
});

test('a line added to a notice that is shown tells about it, and a new notice is told by SillyTavern', async () => {
    const added = [];
    globalThis.toastr = { error: () => undefined, warning: () => undefined, clear() { } };
    const { noticesInit, noticeShow } = await pageLoad('notices.js', { 'script.js': { getCurrentChatId: () => 'chat' }, 'ara/notice-history.js': { historyAdd: () => 1, historySetSeen() { } } });
    noticesInit({}, { onAdd: type => added.push(type) });
    noticeShow('warning', 'One', { slot: 'a', timeOut: 1 });
    noticeShow('error', 'Two', { slot: 'b', timeOut: 1 });
    assert.deepEqual(added, ['error']);
});
