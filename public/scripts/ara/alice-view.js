/** Draws Alice in a canvas. The model and the 3D library are big, so this file is only loaded when she's shown */
import * as lib from '../../ara/three-vrm.min.js';
import { movesCreate } from './alice-moves.js';

const { Box3, DirectionalLight, Euler, GLTFLoader, HemisphereLight, Object3D, PerspectiveCamera, Quaternion, Scene, Vector3, VRMLoaderPlugin, VRMUtils, WebGLRenderer } = lib;

const MODEL_URL = '/ara/alice.vrm';
/** At rest she barely moves, and this saves work. The dance and the rest need more to look smooth */
const FPS_IDLE = 30;
const FPS_LIVELY = 60;
/** In degrees. A small one makes her look less deformed */
const CAMERA_ANGLE = 18;
/** How big she is, from the biggest that fits, which is 1 */
const SIZE = 0.5;
/** What the canvas has to show with that one, in meters: her whole body, and space for the arms and the hair */
const WIDTH = 0.82;
const SPACE_TOP = 0.06;
const TURN_SPACE = 0.26;
/** The floor in front of her needs some too, for when she's on it */
const SPACE_BOTTOM = 0.1;
/** How far in front of her the mouse is, for her */
const MOUSE_DISTANCE = 1.1 / SIZE;
/** After a pause, as in a hidden tab, the hair would jump */
const SECONDS_MAX = 0.1;

const DOWN = new Vector3(0, -1, 0);

/** Model 0.x of VRM looks at -Z, and the poses are for one that looks at +Z */
const turnSet = (quaternion, [x, y, z]) => quaternion.setFromEuler(new Euler(-x, y, -z));

/** Bends the leg so the ankle is in its place, wherever the hips are. `sole` is from where it is when she stands, see `alice-moves.js` */
function legPlace(leg, hips, [up, front, turn]) {
    const hipsBack = hips.quaternion.clone().invert();
    const way = leg.foot.clone().add(new Vector3(0, up, -front)).sub(hips.position).applyQuaternion(hipsBack).sub(leg.start);
    const length = Math.min(way.length(), leg.upper + leg.lower - 1e-4);
    const angleGet = (a, b, opposite) => Math.acos(Math.min(1, Math.max(-1, (a * a + b * b - opposite * opposite) / (2 * a * b))));
    const bend = Math.PI - angleGet(leg.upper, leg.lower, length);
    // The knee goes to the front, which is -Z
    leg.bones[0].quaternion.setFromUnitVectors(DOWN, way.normalize()).multiply(new Quaternion().setFromEuler(new Euler(angleGet(leg.upper, length, leg.lower), 0, 0)));
    leg.bones[1].quaternion.setFromEuler(new Euler(-bend, 0, 0));
    leg.bones[2].quaternion.copy(hips.quaternion).multiply(leg.bones[0].quaternion).multiply(leg.bones[1].quaternion).invert().multiply(new Quaternion().setFromEuler(new Euler(-turn, 0, 0)));
}

/** The front of the skirt is on the leg, but its weight would pull it between the legs when she sits. Then it stays on them */
function skirtPlace({ bones: [leg], skirt }) {
    const raised = Math.min(1, Math.max(0, (2 * Math.acos(Math.min(1, Math.abs(leg.quaternion.w))) - 0.35) / 0.6));
    skirt.forEach(({ bone, rest }) => bone.quaternion.slerp(rest, raised));
}

function legCreate(boneGet, side, scene) {
    const bones = ['UpperLeg', 'LowerLeg', 'Foot'].map(name => boneGet(side + name));
    const [start, knee, ankle] = bones.map(bone => bone.position.clone());
    // The joints aren't exactly one under the other, only the length counts
    const skirt = [];
    scene.traverse((bone) => {
        if (new RegExp(`^J_Sec_${side === 'left' ? 'L' : 'R'}_SkirtFront_01$`).test(bone.name)) {
            skirt.push({ bone, rest: bone.quaternion.clone() });
        }
    });
    return { bones, skirt, start, upper: knee.length(), lower: ankle.length(), foot: boneGet('hips').position.clone().add(start).add(knee).add(ankle) };
}

/**
 * @param {HTMLCanvasElement} canvas
 * @param {object} options
 * @param {() => { isDancing: boolean, sad: number, mouse: { x: number, y: number }? }} options.stateGet What happens now, asked before each frame. `mouse` is in pixels of the window
 * @param {AbortSignal} options.signal Stops her, and frees the memory of the graphics card
 * @returns {Promise<{ sizeSet: (width: number, height: number) => void, flinch: () => void, fall: () => void }>} With a size of 0, nothing is drawn
 */
export async function aliceViewCreate(canvas, { stateGet, signal }) {
    const response = await fetch(MODEL_URL, { signal });
    if (!response.ok) {
        throw new Error(`Her model can't be loaded (${response.status})`);
    }
    const loader = new GLTFLoader();
    loader.register(parser => new VRMLoaderPlugin(parser));
    const { vrm } = (await loader.parseAsync(await response.arrayBuffer(), '')).userData;
    if (signal.aborted) {
        VRMUtils.deepDispose(vrm.scene);
        signal.throwIfAborted();
    }
    VRMUtils.removeUnnecessaryVertices(vrm.scene);
    VRMUtils.combineSkeletons(vrm.scene);
    VRMUtils.rotateVRM0(vrm);
    vrm.scene.traverse((object) => { object.frustumCulled = false; });

    const renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true });
    const scene = new Scene();
    const sun = new DirectionalLight(0xffffff, Math.PI * 0.85);
    sun.position.set(0.6, 1.5, 2);
    scene.add(vrm.scene, sun, new HemisphereLight(0xffffff, 0xd8d0e0, 0.5));
    const camera = new PerspectiveCamera(CAMERA_ANGLE, 1, 0.1, 50);
    const height = new Box3().setFromObject(vrm.scene).max.y + SPACE_TOP + SPACE_BOTTOM;

    const gaze = new Object3D();
    scene.add(gaze);
    vrm.lookAt.target = gaze;

    const boneGet = (name) => vrm.humanoid.getNormalizedBoneNode(name);
    const hips = boneGet('hips');
    const hipsRest = hips.position.clone();
    const legs = ['left', 'right'].map(side => legCreate(boneGet, side, vrm.scene));
    const head = vrm.humanoid.getRawBoneNode('head');
    const headPlace = new Vector3();
    const moves = movesCreate();
    const front = vrm.scene.rotation.y;
    /** How many meters a pixel is, where she stands */
    let scale = 0;

    /** From her head to the mouse, in radians */
    function lookGet(mouse) {
        if (!mouse || !scale) {
            return null;
        }
        const { left, width, bottom } = canvas.getBoundingClientRect();
        const x = (mouse.x - left - width / 2) * scale - headPlace.x;
        const y = (bottom - mouse.y) * scale - SPACE_BOTTOM - headPlace.y;
        return { side: Math.atan2(x, MOUSE_DISTANCE), up: Math.atan2(y, Math.hypot(x, MOUSE_DISTANCE)) };
    }

    function pose(seconds) {
        const { mouse, ...state } = stateGet();
        head.getWorldPosition(headPlace);
        const { pose: { move, turn, leftSole, rightSole, ...turns }, face, eyes, isLively } = moves.next(seconds, { ...state, look: lookGet(mouse) });
        vrm.scene.rotation.y = front + turn[0];
        // On her knees, what is behind her has to fit too
        vrm.scene.position.x = TURN_SPACE * Math.sin(turn[0]);
        for (const [name, angles] of Object.entries(turns)) {
            const bone = boneGet(name);
            if (bone) {
                turnSet(bone.quaternion, angles);
            }
        }
        hips.position.set(hipsRest.x - move[0], hipsRest.y + move[1], hipsRest.z - move[2]);
        legPlace(legs[0], hips, leftSole);
        legPlace(legs[1], hips, rightSole);
        for (const [name, value] of Object.entries(face)) {
            vrm.expressionManager.setValue(name, value);
        }
        const side = eyes.side + turn[0];
        gaze.position.set(Math.sin(side) * Math.cos(eyes.up), Math.sin(eyes.up), Math.cos(side) * Math.cos(eyes.up)).multiplyScalar(5).add(headPlace);
        vrm.update(seconds);
        legs.forEach(skirtPlace);
        return isLively;
    }

    let isVisible = false;
    let last = 0;
    let fps = FPS_IDLE;
    function frame(now) {
        // A bit less, or a screen of 60 Hz would skip frames
        if (!isVisible || now - last < 1000 / fps - 4) {
            return;
        }
        const seconds = Math.min(SECONDS_MAX, (now - last) / 1000);
        last = now;
        fps = pose(seconds) ? FPS_LIVELY : FPS_IDLE;
        renderer.render(scene, camera);
    }

    // The hair and the skirt start where the model has them, and need some time to fall
    pose(0);
    vrm.springBoneManager?.reset();
    for (let i = 0; i < 60; i++) {
        pose(1 / 60);
    }
    renderer.setAnimationLoop(frame);

    signal.addEventListener('abort', () => {
        renderer.setAnimationLoop(null);
        VRMUtils.deepDispose(vrm.scene);
        renderer.dispose();
        renderer.forceContextLoss();
    }, { once: true });

    return {
        flinch: moves.flinch,
        fall: moves.fall,
        sizeSet(width, heightPixels) {
            isVisible = width > 0 && heightPixels > 0;
            if (!isVisible) {
                return;
            }
            renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
            renderer.setSize(width, heightPixels, false);
            camera.aspect = width / heightPixels;
            // All of her, with the feet at the bottom
            const shown = Math.max(height, WIDTH / camera.aspect) / SIZE;
            scale = shown / heightPixels;
            camera.position.set(0, shown / 2 - SPACE_BOTTOM, shown / 2 / Math.tan(CAMERA_ANGLE / 2 * Math.PI / 180));
            camera.updateProjectionMatrix();
            last = 0;
            frame(performance.now());
        },
    };
}
