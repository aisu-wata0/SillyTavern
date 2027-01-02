/**
 * How Alice moves. It's only math, without the page or the 3D library, and `alice-view.js` puts it in the model.
 *
 * A pose has the turn of each bone in radians, `[x, y, z]`, from a figure that looks at +Z with its arms open. Her left is +X,
 * which is the right of the screen, where the chat is. So +x leans or looks down, and +y turns to the chat.
 * - `move`: how far the hips are from where they are when she stands, in meters
 * - `turn`: of all of her, to the chat. On her knees she's always turned, because the skirt is too short to sit in front of the player
 * - `leftSole`, `rightSole`: the same for each ankle, `[y, z]`, and the turn of the foot. The view bends the legs to get there
 * - `free`: how much she moves by herself: the whole body, and the arms. `gaze`: how much the head follows what she looks at
 *
 * Nothing goes from one pose to another in a straight line. Each number is pulled to where it has to be, as with a spring, so
 * it starts and ends slowly, and something new in the middle of a movement continues from there.
 */

const { sin, cos, PI, min, max, exp } = Math;
const clamp = (value, low = 0, high = 1) => min(high, max(low, value));
/** From 0 to 1, without a sudden start or end */
const smooth = (part) => { const x = clamp(part); return x * x * (3 - 2 * x); };

/** Of one step of the dance, in seconds */
const BEAT = 0.62;
/** From and to, in seconds */
const STAND_TIME = [50, 120];
const SEAT_TIME = [40, 90];
/** How long she stays on the floor after an error */
const DOWN_TIME = [1.6, 2.4];
/** What she looks at isn't always the mouse: after the first time, she looks around for the second one */
const MOUSE_TIME = [9, 22];
const AROUND_TIME = [1.2, 2.6];
const BLINK_WAIT = [1.6, 6];
const BLINK_TIME = 0.17;
/** How far she can turn to look at something, in radians. The eyes do a part of it */
const LOOK_SIDE = 0.95;
const LOOK_UP = 0.5;

// # Numbers that move

/** @returns A number that goes to its target without passing it. `speed` is how fast: it's there after around 5 / speed seconds */
function springCreate(value = 0) {
    let velocity = 0;
    return {
        get value() { return value; },
        push(amount) { velocity += amount; },
        next(target, speed, seconds) {
            const away = value - target;
            const change = (velocity + speed * away) * seconds;
            const rest = exp(-speed * seconds);
            velocity = (velocity - speed * change) * rest;
            value = target + (away + change) * rest;
            return value;
        },
    };
}

/** The same for a whole pose */
function poseSpringCreate(start) {
    const springs = Object.fromEntries(Object.entries(start).map(([name, values]) => [name, values.map(value => springCreate(value))]));
    return {
        next: (target, speed, seconds) => Object.fromEntries(Object.entries(springs)
            .map(([name, list]) => [name, list.map((spring, i) => spring.next(target[name][i], speed, seconds))])),
    };
}

/** A number between -1 and 1 that stays somewhere for a while, and then goes somewhere else */
function wanderCreate(random, [waitMin, waitMax], speed) {
    const spring = springCreate();
    let target = 0;
    let wait = 0;
    return (seconds) => {
        wait -= seconds;
        if (wait <= 0) {
            wait = waitMin + random() * (waitMax - waitMin);
            target = random() * 2 - 1;
        }
        return spring.next(target, speed, seconds);
    };
}

// # Poses

/** The same for both sides of the body. `turn` is for the left one */
const sides = (name, [x, y, z]) => ({ [`left${name}`]: [x, y, z], [`right${name}`]: [x, -y, -z] });

/** `curl` is how closed they are */
function handsPose(curl) {
    const pose = sides('ThumbProximal', [0, 0.25, 0]);
    for (const [i, finger] of ['Index', 'Middle', 'Ring', 'Little'].entries()) {
        const turn = -curl * (1 + i * 0.18);
        Object.assign(pose, sides(`${finger}Proximal`, [0, 0, turn]), sides(`${finger}Intermediate`, [0, 0, turn * 1.2]), sides(`${finger}Distal`, [0, 0, turn * 0.7]));
    }
    return pose;
}

const STAND = {
    turn: [0],
    hips: [0, 0, 0],
    move: [0, 0, 0],
    spine: [0.015, 0, 0],
    chest: [-0.02, 0, 0],
    neck: [0.03, 0, 0],
    head: [0.02, 0, 0],
    ...sides('Shoulder', [0, 0, 0]),
    ...sides('UpperArm', [0.05, 0, -1.26]),
    ...sides('LowerArm', [0, -0.25, 0]),
    ...sides('Hand', [0, 0, 0.08]),
    ...handsPose(0.2),
    leftSole: [0, 0, 0],
    rightSole: [0, 0, 0],
    free: [1, 1],
    gaze: [1],
};
/** One foot behind, as the start of kneeling and the end of getting up */
const STEP = {
    ...STAND,
    turn: [0.55],
    hips: [0.12, -0.08, 0],
    move: [0, -0.07, -0.1],
    spine: [0.1, 0, 0],
    ...sides('UpperArm', [-0.1, 0, -1.2]),
    ...sides('LowerArm', [0, -0.45, 0]),
    rightSole: [0.06, -0.36, 0.7],
    free: [0.4, 0.3],
};
/** On one knee */
const HALF_KNEEL = {
    ...STEP,
    turn: [1.05],
    hips: [0.1, -0.06, 0],
    move: [0, -0.43, -0.08],
    spine: [0.16, 0, 0],
    ...sides('UpperArm', [-0.35, 0, -1.2]),
    ...sides('LowerArm', [0, -0.7, 0]),
    leftSole: [0, 0.05, 0],
    rightSole: [-0.03, -0.47, 1.9],
};
const KNEEL = {
    ...HALF_KNEEL,
    hips: [0.05, 0, 0],
    move: [0, -0.45, -0.07],
    leftSole: [-0.03, -0.47, 2.5],
    rightSole: [-0.03, -0.47, 2.5],
};
/** On her heels, with the hands on the legs */
const SEAT = {
    ...STAND,
    turn: [1.05],
    hips: [-0.03, 0, 0],
    move: [0, -0.66, -0.4],
    spine: [0.05, 0, 0],
    chest: [0, 0, 0],
    ...sides('UpperArm', [-0.14, 0, -1.3]),
    ...sides('LowerArm', [0, -0.62, -0.12]),
    ...sides('Hand', [0, 0, 0.25]),
    ...handsPose(0.1),
    leftSole: [-0.04, -0.47, 2.85],
    rightSole: [-0.04, -0.47, 2.85],
    free: [0.5, 0.35],
};
/** The knees give way, and the body still goes forward */
const BUCKLE = {
    ...KNEEL,
    turn: [0.15],
    hips: [0.35, 0.12, 0.06],
    move: [0.02, -0.47, -0.05],
    spine: [0.25, 0, 0.05],
    chest: [0.15, 0, 0],
    neck: [0.2, 0, 0],
    head: [0.25, 0, 0.1],
    ...sides('UpperArm', [-0.9, 0, -1.15]),
    ...sides('LowerArm', [0, -0.6, 0]),
    free: [0, 0],
    gaze: [0],
};
/** Flat on the floor, with the head to the front */
const DOWN = {
    ...BUCKLE,
    hips: [1.5, 0.05, 0],
    move: [0, -0.79, -0.5],
    spine: [0.06, 0, 0],
    chest: [-0.02, 0, 0],
    neck: [-0.05, 0.15, 0],
    head: [-0.1, 0.55, 0.05],
    leftUpperArm: [-2.6, 0.2, -1.4],
    rightUpperArm: [-2.4, -0.2, 1.3],
    leftLowerArm: [0, -0.35, 0],
    rightLowerArm: [0, 0.7, 0],
    leftSole: [-0.04, -1.23, 2.9],
    rightSole: [-0.04, -1.2, 2.9],
};
/** Pushes herself up with the hands */
const PUSH = {
    ...DOWN,
    turn: [0.7],
    hips: [1.05, 0, 0],
    move: [0, -0.52, -0.48],
    spine: [0.1, 0, 0],
    chest: [0.05, 0, 0],
    neck: [-0.05, 0, 0],
    head: [0.1, 0, 0.08],
    ...sides('UpperArm', [-1.15, 0, -1.3]),
    ...sides('LowerArm', [0, -0.3, 0]),
    leftSole: [-0.04, -0.82, 2.9],
    rightSole: [-0.04, -0.82, 2.9],
};
/** Still doesn't know what hit her */
const DAZED = { ...SEAT, spine: [0.16, 0, 0], chest: [0.08, 0, 0], head: [0.16, 0, 0], free: [0.2, 0.1], gaze: [0.1] };
/** The arms go up to protect her */
const GUARD = {
    ...sides('UpperArm', [-0.55, 0, -0.95]),
    ...sides('LowerArm', [0, -1.9, 0]),
    ...handsPose(0.6),
};

// # Series of poses: how long until the next one, in seconds, and how fast it goes there

const SIT_DOWN = [{ pose: STEP, time: 0.55, speed: 7 }, { pose: HALF_KNEEL, time: 0.75, speed: 6 }, { pose: KNEEL, time: 0.55, speed: 7 }, { pose: SEAT, time: 1.3, speed: 5 }];
const GET_UP = [{ pose: KNEEL, time: 0.6, speed: 6.5 }, { pose: HALF_KNEEL, time: 0.6, speed: 7 }, { pose: STEP, time: 0.75, speed: 6 }, { pose: STAND, time: 1.1, speed: 6 }];
const LIE = (time) => [{ pose: DOWN, time, speed: 11, isDown: true }];
const RECOVER = [{ pose: PUSH, time: 0.95, speed: 5, isDown: true }, { pose: DAZED, time: 1.9, speed: 4.5, isDazed: true }];

/** Sways with the hips and the shoulders, with the hands in front of her. `high` is how high the arms go */
function danceAdd(beat, high) {
    const sway = sin(beat * PI);
    // Each part is a bit later than the one under it, as a movement that goes up the body
    const spine = sin((beat - 0.15) * PI);
    const top = sin((beat - 0.3) * PI);
    const arms = sin((beat - 0.42) * PI);
    const bounce = 0.5 - 0.5 * cos((beat - 0.1) * 2 * PI);
    return {
        body: {
            hips: [0, 0.09 * sway, -0.07 * sway],
            move: [0.04 * sway, -0.012 - 0.018 * bounce, 0],
            spine: [0.02, -0.05 * spine, 0.055 * spine],
            chest: [0.02 * bounce, -0.08 * top, 0.05 * top],
            neck: [0, 0, -0.02 * top],
            head: [0.04 * bounce, 0.03 * top, -0.08 * arms],
            leftShoulder: [0, 0, 0.05 * top],
            rightShoulder: [0, 0, 0.05 * top],
        },
        arms: {
            leftUpperArm: [-0.25 - 0.2 * high - 0.12 * arms, 0, -1.17 + 0.1 * high + 0.04 * bounce],
            rightUpperArm: [-0.25 - 0.2 * high + 0.12 * arms, 0, 1.17 - 0.1 * high - 0.04 * bounce],
            leftLowerArm: [0, -1.2 - 0.45 * high - 0.2 * arms, 0],
            rightLowerArm: [0, 1.2 + 0.45 * high - 0.2 * arms, 0],
            leftHand: [0, 0, 0.14 * arms],
            rightHand: [0, 0, 0.14 * arms],
            ...handsPose(0.5),
        },
    };
}

const poseAdd = (pose, added, part = 1) => Object.entries(added).forEach(([name, values]) => values.forEach((value, i) => { pose[name][i] += value * part; }));
const poseMix = (pose, other, part) => Object.entries(other).forEach(([name, values]) => values.forEach((value, i) => { pose[name][i] += (value - pose[name][i]) * part; }));

/**
 * What she does, one moment after another.
 * @param {() => number} random As Math.random
 */
export function movesCreate(random = Math.random) {
    const pick = ([from, to]) => from + random() * (to - from);
    const body = poseSpringCreate(STAND);
    const weightGet = wanderCreate(random, [5, 13], 1.9);
    const drifts = [[2, 6, 1.6], [2, 7, 1.3], [1.5, 5, 1.8], [3, 8, 1.1]].map(([from, to, speed]) => wanderCreate(random, [from, to], speed));
    const springs = Object.fromEntries(['dance', 'high', 'sad', 'hitBody', 'hitHead', 'hitArms', 'eyesSide', 'eyesUp', 'headSide', 'headUp', 'pain', 'daze'].map(name => [name, springCreate()]));

    /** What is left of the series, the first is the one that she does now */
    let steps = [];
    let pose = STAND;
    let speed = 6;
    let isSeated = false;
    let changeWait = pick(STAND_TIME);
    let breath = 0;
    let beat = 0;
    let blinkWait = pick(BLINK_WAIT);
    let isAround = false;
    let lookWait = pick(MOUSE_TIME);
    let around = { side: 0, up: 0 };
    let hitSide = 1;
    let time = 0;

    const stepStart = () => { ({ pose, speed } = steps[0]); };
    function stepsStart(list) {
        steps = list.map(step => ({ ...step }));
        stepStart();
    }
    function stepsNext(seconds) {
        if (steps.length && (steps[0].time -= seconds) <= 0) {
            steps.shift();
            if (steps.length) {
                stepStart();
            }
        }
    }

    /** Sits and stands up sometimes, but never while she dances or is sad */
    function seatNext(seconds, isCalm) {
        if (steps.length || !isCalm) {
            return;
        }
        changeWait -= seconds;
        if (changeWait <= 0) {
            isSeated = !isSeated;
            changeWait = pick(isSeated ? SEAT_TIME : STAND_TIME);
            stepsStart(isSeated ? SIT_DOWN : GET_UP);
        }
    }

    /** Where she looks: the eyes go first, and the head follows */
    function lookNext(seconds, look, turn) {
        lookWait -= seconds;
        if (lookWait <= 0) {
            isAround = !isAround;
            lookWait = pick(isAround ? AROUND_TIME : MOUSE_TIME);
            // Sometimes at the player, who is in front of her
            around = random() < 0.4 ? { side: 0, up: 0 } : { side: pick([-0.7, 0.7]), up: pick([-0.25, 0.2]) };
        }
        const { side: sideOnScreen, up } = isAround || !look ? around : look;
        const side = sideOnScreen - turn;
        springs.eyesSide.next(clamp(side, -LOOK_SIDE, LOOK_SIDE), 16, seconds);
        springs.eyesUp.next(clamp(up, -LOOK_UP, LOOK_UP), 16, seconds);
        springs.headSide.next(clamp(side, -LOOK_SIDE, LOOK_SIDE), 5, seconds);
        springs.headUp.next(clamp(up, -LOOK_UP, LOOK_UP), 5, seconds);
    }

    function blinkNext(seconds) {
        blinkWait -= seconds;
        if (blinkWait < -BLINK_TIME) {
            // Two together are usual
            blinkWait = random() < 0.15 ? 0.12 : pick(BLINK_WAIT);
        }
        return blinkWait < 0 ? sin(-blinkWait / BLINK_TIME * PI) : 0;
    }

    /** Something hits her from one of the sides, as a part of a fall or alone */
    function hitStart(strength) {
        hitSide = random() < 0.7 ? 1 : -1;
        springs.hitBody.push(24 * strength);
        springs.hitHead.push(22 * strength);
        springs.hitArms.push(17 * strength);
        springs.pain.push(20);
    }

    return {
        /** For a warning */
        flinch() {
            if (!steps.some(step => step.isDown)) {
                hitStart(1);
            }
        },

        /** For an error: falls, gets up, and goes back to what she did. Another one while she's on the floor keeps her there */
        fall() {
            const isDown = steps.some(step => step.isDown);
            hitStart(isDown ? 0.3 : 1.5);
            const isHigh = !isDown && (!isSeated || steps.length > 0);
            stepsStart([
                ...(isHigh ? [{ pose: BUCKLE, time: 0.36, speed: 12, isDown: true }] : []),
                ...LIE(pick(DOWN_TIME)), ...RECOVER, ...(isSeated ? [{ pose: SEAT, time: 1, speed: 4 }] : GET_UP),
            ]);
        },

        /**
         * @param {number} seconds Since the last time
         * @param {object} [now]
         * @param {boolean} [now.isDancing]
         * @param {number} [now.sad] From 0 to 1
         * @param {{ side: number, up: number }?} [now.look] Where the mouse is from her head, in radians, or null if it isn't known
         * @returns {{ pose: object, face: { blink: number, sad: number, relaxed: number }, eyes: { side: number, up: number }, isLively: boolean }}
         */
        next(seconds, { isDancing = false, sad: sadTarget = 0, look = null } = {}) {
            time += seconds;
            const sad = springs.sad.next(sadTarget, 4, seconds);
            const dance = smooth(springs.dance.next(isDancing ? 1 : 0, 3.2, seconds) * (1 - 0.9 * sad));
            seatNext(seconds, !isDancing && sadTarget === 0);
            stepsNext(seconds);

            const now = body.next(pose, speed, seconds);
            lookNext(seconds, look, now.turn[0]);
            const [free, freeArms] = now.free;
            const [hitBody, hitHead, hitArms] = [['hitBody', 9], ['hitHead', 7], ['hitArms', 5.5]].map(([name, rate]) => springs[name].next(0, rate, seconds));
            const pain = springs.pain.next(steps[0]?.isDown ? 1 : 0, 3.5, seconds);
            const daze = springs.daze.next(steps[0]?.isDazed ? 1 : 0, 3, seconds);

            // Breathing, always
            breath += seconds * (1.55 + 0.5 * dance);
            const air = sin(breath);
            poseAdd(now, { chest: [-0.016, 0, 0], spine: [0.007, 0, 0], neck: [0.008, 0, 0], leftShoulder: [0, 0, 0.014], rightShoulder: [0, 0, -0.014] }, air);

            // At rest: on one leg and then on the other, and nothing is completely still
            const weight = weightGet(seconds);
            const [a, b, c, d] = drifts.map(get => get(seconds));
            const calm = free * (1 - dance) * (1 - 0.5 * sad);
            poseAdd(now, {
                hips: [0, 0.07 * weight, -0.045 * weight],
                move: [0.028 * weight, -0.005 * Math.abs(weight), 0.006 * a],
                spine: [0.012 * b, -0.03 * weight, 0.035 * weight],
                chest: [0, 0.03 * a, 0.025 * weight],
                neck: [0, 0, 0.03 * b],
                head: [0.025 * c, 0.03 * a, 0.06 * b - 0.01 * weight],
            }, calm);
            poseAdd(now, {
                leftUpperArm: [0.05 * c, 0, 0.025 * weight + 0.02 * d],
                rightUpperArm: [-0.05 * d, 0, 0.025 * weight - 0.02 * c],
                leftLowerArm: [0, -0.09 * (1 + c), 0],
                rightLowerArm: [0, 0.09 * (1 + d), 0],
            }, calm * freeArms);

            // The dance
            beat = dance > 0.001 ? beat + seconds / BEAT : 0;
            const high = springs.high.next(beat % 32 > 16 ? 1 : 0, 1.5, seconds);
            const moves = danceAdd(beat, high);
            poseAdd(now, moves.body, dance * free);
            poseMix(now, moves.arms, dance * smooth(free * 1.6) * (1 - clamp(hitArms)));

            // Sad: she gets smaller, and holds her hands
            poseAdd(now, {
                spine: [0.05, 0, 0], chest: [0.08, 0, 0], neck: [0.13, 0, 0], head: [0.17, 0, 0.12],
                leftShoulder: [0, 0, -0.05], rightShoulder: [0, 0, 0.05],
                ...sides('UpperArm', [-0.3, 0, -0.08]), ...sides('LowerArm', [0.95, -0.7, 0]),
            }, sad * freeArms);

            // Hit
            poseAdd(now, {
                hips: [-0.05, -0.1 * hitSide, 0.04 * hitSide], move: [-0.05 * hitSide, -0.035, -0.03],
                spine: [-0.1, -0.1 * hitSide, 0.1 * hitSide], chest: [-0.06, -0.12 * hitSide, 0.08 * hitSide],
            }, hitBody * max(0.2, free));
            poseAdd(now, { neck: [0.1, -0.15 * hitSide, 0.1 * hitSide], head: [0.14, -0.3 * hitSide, 0.16 * hitSide], leftShoulder: [0, 0, 0.12], rightShoulder: [0, 0, -0.12] }, hitHead);
            poseMix(now, GUARD, clamp(hitArms * 0.7) * smooth(free * 2));
            poseAdd(now, { neck: [0, 0.1 * sin(time * 8.5), 0], head: [0, 0.2 * sin(time * 8.5 - 0.4), 0.05 * sin(time * 4)] }, daze * daze);

            // The head and a part of the body turn to what she looks at
            const gaze = now.gaze[0] * (1 - clamp(hitHead));
            const side = springs.headSide.value * gaze;
            const up = springs.headUp.value * gaze;
            poseAdd(now, { spine: [0, 0.06 * side, 0], chest: [0, 0.12 * side, 0], neck: [-0.25 * up, 0.24 * side, 0], head: [-0.4 * up, 0.38 * side, -0.05 * side] });

            return {
                pose: now,
                face: { blink: max(blinkNext(seconds), clamp(pain * 1.3)), sad: clamp(1.2 * sad + 0.6 * max(pain, daze)), relaxed: clamp(0.2 + 0.4 * dance - sad - pain - daze) },
                eyes: { side: springs.eyesSide.value * gaze, up: springs.eyesUp.value * gaze },
                isLively: dance > 0.01 || steps.length > 0 || hitArms > 0.01,
            };
        },
    };
}
