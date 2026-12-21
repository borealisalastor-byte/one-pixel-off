// Channel-first tensors throughout, in the same order as PyTorch Conv2d weights.
function unpack(text) {
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}
function loadModel(model) {
  return {
    blocks: model.blocks.map(b => ({...b, weights: unpack(b.weights), bias: unpack(b.bias)})),
    head: unpack(model.head), bias: unpack(model.bias)
  };
}
function rgbTensor(bytes) {
  const x = new Float32Array(3072);
  for (let p=0; p<1024; p++) for (let c=0; c<3; c++) x[c*1024+p] = bytes[3*p+c]/255;
  return x;
}
function perturb(x, kind, level) {
  // Mirror one_pixel_off.perturb: only haze, blur and occlusion at level 1-3
  // are defined. Without this a bad level produced NaN pixels that rendered as
  // a blank tile instead of a visible error.
  if (kind === 'clean' && !level) return x;
  if (!['haze', 'blur', 'occlusion'].includes(kind) || !Number.isInteger(level) || level < 1 || level > 3)
    throw new RangeError('perturb: need haze, blur or occlusion at level 1-3');
  const out = x.slice();
  if (kind === 'haze') {
    const a = [0, .2, .4, .6][level];
    return out.map(v => v*(1-a)+a);
  }
  const side = Math.floor(32*level/5), start = Math.floor((32-side)/2);
  const clamp = n => Math.max(0, Math.min(31, n));
  for (let c=0; c<3; c++) {
    const base = c*1024;
    for (let y=0; y<32; y++) for (let col=0; col<32; col++) {
      if (kind === 'occlusion') {
        if (y>=start && y<start+side && col>=start && col<start+side) out[base+y*32+col]=.5;
      } else if (kind === 'blur') {
        let sum=0;
        for (let dy=-level; dy<=level; dy++) for (let dx=-level; dx<=level; dx++)
          sum += x[base+clamp(y+dy)*32+clamp(col+dx)];
        out[base+y*32+col]=sum/(2*level+1)**2;
      }
    }
  }
  return out;
}
function convolution(input, size, channels, block) {
  const {weights,bias,stride} = block, width=Math.ceil(size/stride);
  const out=new Float32Array(block.channels*width*width);
  for (let f=0; f<block.channels; f++) {
    for (let y=0; y<width; y++) for (let x=0; x<width; x++) {
      let sum=bias[f];
      for (let c=0; c<channels; c++) for (let ky=0; ky<3; ky++) {
        const iy=y*stride+ky-1;
        if (iy<0 || iy>=size) continue;
        for (let kx=0; kx<3; kx++) {
          const ix=x*stride+kx-1;
          if (ix>=0 && ix<size) sum+=input[(c*size+iy)*size+ix]*weights[((f*channels+c)*3+ky)*3+kx];
        }
      }
      out[(f*width+y)*width+x]=Math.max(0,sum);
    }
  }
  return out;
}
function infer(model, image) {
  let features=image.map(v => (v-.4)/.25), size=32, channels=3;
  for (const block of model.blocks) {
    features=convolution(features,size,channels,block);
    size=Math.ceil(size/block.stride);
    channels=block.channels;
  }
  const pixels=size*size;
  const means=new Float32Array(channels);
  for (let c=0; c<channels; c++) {
    let sum=0;
    for (let p=0; p<pixels; p++) sum+=features[c*pixels+p];
    means[c]=sum/pixels;
  }
  const logits=model.bias.slice();
  for (let k=0; k<logits.length; k++) for (let c=0; c<channels; c++) logits[k]+=model.head[k*channels+c]*means[c];
  const top=logits.indexOf(Math.max(...logits));
  const exps=logits.map(v => Math.exp(v-logits[top])), mass=exps.reduce((a,b)=>a+b,0);
  const cam=new Float32Array(pixels);
  for (let p=0; p<pixels; p++) for (let c=0; c<channels; c++) cam[p]+=model.head[top*channels+c]*features[c*pixels+p];
  return {logits, probs:exps.map(v => v/mass), top, cam};
}
