// Guard the browser perturb() against the levels one_pixel_off.perturb rejects.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(new URL('inference.js', import.meta.url), 'utf8'), ctx);
for (const [kind, level] of [['haze', 0], ['haze', 4], ['blur', -1], ['occlusion', 1.5], ['fog', 1]]) {
  assert.throws(
    () => vm.runInContext(`perturb(new Float32Array(3072), ${JSON.stringify(kind)}, ${level})`, ctx),
    /perturb: need/, `${kind} ${level} must be refused`);
}
assert.equal(vm.runInContext('perturb(new Float32Array(3072), "clean", 0)', ctx).length, 3072);
console.log('perturb refused every malformed level');
