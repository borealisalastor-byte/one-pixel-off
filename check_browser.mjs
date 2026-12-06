// Compare the browser math with logits saved directly from the PyTorch checkpoints.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const ctx=vm.createContext({atob, reference:JSON.parse(fs.readFileSync(new URL('reference.json',import.meta.url)))});
for (const file of ['trained.js','inference.js']) vm.runInContext(fs.readFileSync(new URL(file,import.meta.url),'utf8'),ctx);
const error=vm.runInContext(`(() => {
  let worst=0;
  for (const [name, model] of Object.entries(BENCH.models)) {
    const net=loadModel(model);
    for (const [tag, expected] of Object.entries(reference[name])) {
      const [kind, level]=tag.split(':');
      BENCH.examples.forEach((ex,i)=>{
        const image=rgbTensor(Uint8Array.from(atob(ex.rgb), c=>c.charCodeAt(0)));
        const {logits}=infer(net,perturb(image,kind,Number(level)));
        expected[i].forEach((v,k)=>{worst=Math.max(worst,Math.abs(v-logits[k]));});
        if (logits.indexOf(Math.max(...logits))!==expected[i].indexOf(Math.max(...expected[i])))
          throw Error(name+' diverged on '+tag+' / '+ex.label);
      });
    }
  }
  return worst;
})()`,ctx);
assert.ok(error<0.0002,'Browser/PyTorch logit drift: '+error);
console.log('80 predictions matched PyTorch. Maximum logit error:',error);
