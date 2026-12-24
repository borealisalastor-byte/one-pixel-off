const el=id=>document.getElementById(id);
const models=Object.fromEntries(Object.entries(BENCH.models).map(([name,m])=>[name,loadModel(m)]));
const tiles=BENCH.examples.map(ex=>rgbTensor(Uint8Array.from(atob(ex.rgb), c=>c.charCodeAt(0))));
const className=s=>s.replace(/([a-z])([A-Z])/g,'$1 $2');
const pct=x=>(x*100).toFixed(1)+'%';
// 'Forest' is the shipped default tile; without it indexOf returns -1 and
// BENCH.examples[-1] is undefined, which blanked the whole workbench.
const forest=BENCH.classes.indexOf('Forest');
let selected=forest<0?0:forest;
let image=tiles[selected], label=BENCH.examples[selected].label, source=BENCH.examples[selected].filename;
let uploadVersion=0;

function paint(canvas,x,cam) {
  const small=document.createElement('canvas');
  small.width=small.height=32;
  const ctx=small.getContext('2d'), pixels=ctx.createImageData(32,32);
  const peak=cam ? Math.max(0,...cam) : 0;
  for (let i=0;i<1024;i++) {
    const row=Math.floor(i/32), col=i%32;
    const a=peak ? .78*Math.max(0,cam[Math.floor(row/4)*8+Math.floor(col/4)])/peak : 0;
    for(let c=0;c<3;c++) pixels.data[4*i+c]=255*x[c*1024+i]*(1-a)+[255,185,32][c]*a;
    pixels.data[4*i+3]=255;
  }
  ctx.putImageData(pixels,0,0);
  const target=canvas.getContext('2d');
  target.imageSmoothingEnabled=false;
  target.drawImage(small,0,0,canvas.width,canvas.height);
}

function benchmark(kind) {
  const chart=el('chart');
  chart.replaceChildren();
  for(let level=0;level<4;level++) {
    const row=document.createElement('div');
    row.className='chartrow';
    const name=document.createElement('span');
    name.textContent=level ? 'Level '+level : 'Clean';
    row.append(name);
    for(const model of Object.keys(models)) {
      const result=BENCH.metrics.find(r=>r.model===model && r.level===level && r.stress===(level ? kind : 'clean'));
      // A metrics row missing from the shipped data used to throw on
      // result.accuracy and blank the whole chart; skip that bar instead.
      if (!result) continue;
      const bar=document.createElement('div'), fill=document.createElement('i'), value=document.createElement('strong');
      bar.className='bar'+(model==='Augmented'?' other':'');
      fill.style.width=pct(result.accuracy);
      value.textContent=pct(result.accuracy);
      bar.setAttribute('aria-label',model+' '+name.textContent+' accuracy '+value.textContent);
      bar.append(fill,value); row.append(bar);
    }
    chart.append(row);
  }
}

function render() {
  const kind=el('kind').value, level=Number(el('level').value);
  const x=perturb(image,kind,level);
  el('level-out').textContent=level+'/3';
  el('source-name').textContent=label?className(label):'Your image';
  el('source-meta').textContent=source;
  paint(el('source'),x);
  for(const [name,net] of Object.entries(models)) {
    const result=infer(net,x), id=name.toLowerCase(), predicted=BENCH.classes[result.top];
    el(id+'-name').textContent=className(predicted);
    el(id+'-score').textContent=pct(result.probs[result.top])+
      (label ? (label===predicted?' · Matches label':' · Different label') : ' · Confidence');
    paint(el(id+'-map'),x,el('maps').checked?result.cam:null);
  }
  Array.from(el('gallery').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===selected)));
  benchmark(kind);
}

BENCH.examples.forEach((ex,i)=>{
  const button=document.createElement('button'), canvas=document.createElement('canvas'), pic=document.createElement('img');
  canvas.width=canvas.height=64;
  paint(canvas,tiles[i]);
  pic.src=canvas.toDataURL();
  pic.alt=className(ex.label);
  button.title=pic.alt;
  button.append(pic);
  button.onclick=()=>{
    uploadVersion++; selected=i; image=tiles[i]; label=ex.label; source=ex.filename;
    el('upload').value=''; el('file-status').textContent=''; render();
  };
  el('gallery').append(button);
});
for(const id of ['kind','level','maps']) el(id).addEventListener('input',render);
el('upload').addEventListener('change',async event=>{
  const file=event.target.files[0];
  if(!file) return;
  const version=++uploadVersion, url=URL.createObjectURL(file);
  try {
    const img=new Image();
    img.src=url;
    await img.decode();
    if(version!==uploadVersion) return;
    const canvas=document.createElement('canvas');
    canvas.width=canvas.height=32;
    const ctx=canvas.getContext('2d');
    const side=Math.min(img.naturalWidth,img.naturalHeight);
    ctx.fillStyle='#808080';ctx.fillRect(0,0,32,32);
    ctx.drawImage(img,(img.naturalWidth-side)/2,(img.naturalHeight-side)/2,side,side,0,0,32,32);
    const rgba=ctx.getImageData(0,0,32,32).data, bytes=new Uint8Array(3072);
    for(let i=0;i<1024;i++) for(let c=0;c<3;c++) bytes[3*i+c]=rgba[4*i+c];
    image=rgbTensor(bytes);selected=-1;label=null;source='Center crop · 32 × 32 RGB';
    el('file-status').textContent='The models assign every image to one of ten EuroSAT land-cover classes.';
    render();
  } catch {
    if(version===uploadVersion) el('file-status').textContent='Could not read that image. Try a JPEG or PNG.';
  } finally { URL.revokeObjectURL(url); }
});
render();
