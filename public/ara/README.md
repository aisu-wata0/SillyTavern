# Alice, and what draws her

`scripts/ara/alice.js` shows her on the left of the chat while the RPG is on.

## `alice.vrm`

"Alice Chan (Uniform ver)", model 1.0.2 from the download 1.0.4, by [yuna0x0 (edisonlee55)](https://github.com/edisonlee55), from <https://yuna0x0.itch.io/alice-chan>. It's under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the whole text is in `alice-LICENSE.md`. The file wasn't changed. Only its name was.

Her movements are code of this project (`scripts/ara/alice-moves.js`), not files of others.

## `three-vrm.min.js`

[three.js](https://github.com/mrdoob/three.js) 0.180.0 and [@pixiv/three-vrm](https://github.com/pixiv/three-vrm) 3.7.0, in one file, so nothing is asked to another site. To make it again, in an empty folder:

```sh
npm install --ignore-scripts three@0.180.0 @pixiv/three-vrm@3.7.0 esbuild
npx esbuild entry.js --bundle --minify --format=esm --legal-comments=none --outfile=three-vrm.min.js
```

`entry.js`:

```js
export { Box3, DirectionalLight, Euler, HemisphereLight, Object3D, PerspectiveCamera, Quaternion, Scene, Vector3, WebGLRenderer } from 'three';
export { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
export { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
```

### License of three.js

```text
The MIT License

Copyright © 2010-2025 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### License of three-vrm

```text
Copyright (c) 2019-2026 pixiv Inc.

MIT License

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
