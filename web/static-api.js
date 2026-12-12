/* The hosted site has no Python server, so /api/judge and /api/stress are answered here, inside the
   visitor's browser. Every step copies what app/server.py does; the scan never leaves the device. */
(()=>{
const CLASSES=['MildDemented','ModerateDemented','NonDemented','VeryMildDemented'];
const NAMES=['ResNet baseline','ConvNeXt V2','Hybrid'];
const UNSURE_BELOW=0.70,SIZE=128;
const LIMITS={noise:[0,0.25],brightness:[-0.35,0.35],rotation:[-60,60],blur:[0,6]};
const realFetch=window.fetch.bind(window);

/* ---- models: downloaded once, with a progress note ---- */
let runtime=null;
function note(text){
  let box=document.getElementById('model-note');
  if(!text){box&&box.remove();return}
  if(!box){
    box=document.createElement('div');box.id='model-note';box.setAttribute('role','status');
    box.style.cssText='position:fixed;right:18px;bottom:18px;z-index:40;max-width:320px;padding:12px 16px;border-radius:12px;background:#000055;color:#fff;font:600 .9rem Geist,system-ui,sans-serif';
    document.body.append(box);
  }
  box.textContent=text;
}
async function bytes(url,done){
  const r=await realFetch(url);
  if(!r.ok)throw new Error('A model file could not be downloaded.');
  const reader=r.body.getReader(),parts=[];let length=0;
  for(;;){const {done:end,value}=await reader.read();if(end)break;parts.push(value);length+=value.length;done(value.length)}
  const all=new Uint8Array(length);let at=0;for(const p of parts){all.set(p,at);at+=p.length}
  return all;
}
function load(){
  if(!runtime)runtime=(async()=>{
    ort.env.wasm.wasmPaths='/vendor/ort/';ort.env.wasm.numThreads=1;
    let got=0;const step=n=>{got+=n;note('Downloading the models: '+(got/1e6).toFixed(0)+' MB (first visit only)')};
    const noise=new Float32Array(await (await realFetch('/noise.bin')).arrayBuffer()),models=[];
    for(let n=0;n<NAMES.length;n++){
      const file=await bytes('/models/model'+n+'.onnx',step);
      note('Getting model '+(n+1)+' of '+NAMES.length+' ready');
      models.push(await ort.InferenceSession.create(file));
    }
    note('');return {models,noise};
  })().catch(e=>{runtime=null;note('');throw e});
  return runtime;
}

/* ---- images, the way Pillow treats them ---- */
async function gray(source){
  const blob=await (await realFetch(source)).blob();
  const bitmap=await createImageBitmap(blob,{colorSpaceConversion:'none',premultiplyAlpha:'none'});
  const canvas=document.createElement('canvas');canvas.width=bitmap.width;canvas.height=bitmap.height;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(bitmap,0,0);
  const rgba=ctx.getImageData(0,0,canvas.width,canvas.height).data,data=new Uint8ClampedArray(canvas.width*canvas.height);
  for(let i=0;i<data.length;i++)data[i]=(rgba[4*i]*19595+rgba[4*i+1]*38470+rgba[4*i+2]*7471+32768)>>>16;
  return {data,width:canvas.width,height:canvas.height};
}
/* Pillow's bilinear resize: a triangle filter that widens when shrinking, in 22-bit fixed point */
function weights(from,to){
  const scale=from/to,wide=Math.max(scale,1),out=[];
  for(let i=0;i<to;i++){
    const centre=(i+0.5)*scale,first=Math.max(0,Math.trunc(centre-wide+0.5)),last=Math.min(from,Math.trunc(centre+wide+0.5)),w=[];
    let total=0;
    for(let x=first;x<last;x++){const v=Math.max(0,1-Math.abs((x-centre+0.5)/wide));w.push(v);total+=v}
    out.push([first,w.map(v=>Math.round(v/total*4194304))]);
  }
  return out;
}
function resize(img,width,height){
  let {data}=img,w0=img.width,h0=img.height;
  if(width!==w0){
    const table=weights(w0,width),next=new Uint8ClampedArray(width*h0);
    for(let y=0;y<h0;y++)for(let x=0;x<width;x++){
      const [first,k]=table[x];let sum=2097152;
      for(let j=0;j<k.length;j++)sum+=data[y*w0+first+j]*k[j];
      next[y*width+x]=Math.floor(sum/4194304);
    }
    data=next;w0=width;
  }
  if(height!==h0){
    const table=weights(h0,height),next=new Uint8ClampedArray(w0*height);
    for(let y=0;y<height;y++){
      const [first,k]=table[y];
      for(let x=0;x<w0;x++){
        let sum=2097152;
        for(let j=0;j<k.length;j++)sum+=data[(first+j)*w0+x]*k[j];
        next[y*w0+x]=Math.floor(sum/4194304);
      }
    }
    data=next;
  }
  return {data,width,height};
}
const input=img=>Float32Array.from(resize(img,SIZE,SIZE).data,v=>v/255);
function url(width,height,pixel){
  const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
  const ctx=canvas.getContext('2d'),out=ctx.createImageData(width,height);
  for(let i=0;i<width*height;i++){const [r,g,b]=pixel(i);out.data.set([r,g,b,255],4*i)}
  ctx.putImageData(out,0,0);return canvas.toDataURL('image/png');
}
const picture=img=>url(img.width,img.height,i=>[img.data[i],img.data[i],img.data[i]]);

/* the head of the scan, holes included: everything the background cannot reach from the border */
function head({data,width,height}){
  const outside=new Uint8Array(width*height),stack=[];
  const visit=i=>{if(!outside[i]&&data[i]<=20){outside[i]=1;stack.push(i)}};
  for(let x=0;x<width;x++){visit(x);visit((height-1)*width+x)}
  for(let y=0;y<height;y++){visit(y*width);visit(y*width+width-1)}
  while(stack.length){
    const i=stack.pop(),x=i%width,y=(i-x)/width;
    if(x)visit(i-1);if(x<width-1)visit(i+1);if(y)visit(i-width);if(y<height-1)visit(i+width);
  }
  return outside.map(v=>1-v);
}
function heatmap(scan,cam,side){
  const {width,height}=scan,big=new Float32Array(width*height);
  const at=(i,size)=>{const s=Math.max(0,(i+0.5)*side/size-0.5),a=Math.min(Math.floor(s),side-1);return [a,Math.min(a+1,side-1),s-a]};
  let top=1e-9;
  for(let y=0;y<height;y++){
    const [y0,y1,fy]=at(y,height);
    for(let x=0;x<width;x++){
      const [x0,x1,fx]=at(x,width);
      const v=(cam[y0*side+x0]*(1-fx)+cam[y0*side+x1]*fx)*(1-fy)+(cam[y1*side+x0]*(1-fx)+cam[y1*side+x1]*fx)*fy;
      big[y*width+x]=v;if(v>top)top=v;
    }
  }
  const inside=head(scan),colour=[75,85,184];
  return url(width,height,i=>{const a=0.75*(big[i]/top)*inside[i];return colour.map(c=>Math.floor(scan.data[i]*(1-a)+c*a))});
}

/* ---- the same damage as app/server.py ---- */
function damage(x,v,noise){
  const turn=v.rotation*Math.PI/180,cos=Math.cos(turn),sin=Math.sin(turn);
  let out=new Float32Array(SIZE*SIZE);
  const get=(px,py)=>px<0||py<0||px>=SIZE||py>=SIZE?0:x[py*SIZE+px];
  for(let i=0;i<SIZE;i++)for(let j=0;j<SIZE;j++){
    const xn=(2*j+1)/SIZE-1,yn=(2*i+1)/SIZE-1;
    const px=((cos*xn-sin*yn+1)*SIZE-1)/2,py=((sin*xn+cos*yn+1)*SIZE-1)/2;
    const x0=Math.floor(px),y0=Math.floor(py),fx=px-x0,fy=py-y0;
    out[i*SIZE+j]=(get(x0,y0)*(1-fx)+get(x0+1,y0)*fx)*(1-fy)+(get(x0,y0+1)*(1-fx)+get(x0+1,y0+1)*fx)*fy;
  }
  for(let pass=0;pass<Math.floor(v.blur);pass++){
    const next=new Float32Array(SIZE*SIZE);
    for(let i=0;i<SIZE;i++)for(let j=0;j<SIZE;j++){
      let sum=0;
      for(let a=-1;a<2;a++)for(let b=-1;b<2;b++){const r=i+a,c=j+b;if(r>=0&&c>=0&&r<SIZE&&c<SIZE)sum+=out[r*SIZE+c]}
      next[i*SIZE+j]=sum/9;
    }
    out=next;
  }
  return out.map((p,i)=>Math.min(1,Math.max(0,p+v.brightness+v.noise*noise[i])));
}

/* ---- answers ---- */
async function read(session,x){
  const out=await session.run({scan:new ort.Tensor('float32',x,[1,1,SIZE,SIZE])});
  const p=out.probabilities.data,cams=out.cams.data,side=out.cams.dims[2];
  const index=p.indexOf(Math.max(...p));
  return {p,index,side,cam:cams.slice(index*side*side,(index+1)*side*side)};
}
async function judge(body){
  const {models}=await load();
  let source=body.image,truth=null;
  if(body.sample!=null){
    source='/samples/'+Number(body.sample)+'.png';
    truth=(await (await realFetch('/info.json')).json()).samples[body.sample].truth;
  }else if(!source.startsWith('data:'))source='data:image/png;base64,'+source;
  const scan=await gray(source),x=input(scan),answers=[];
  for(let n=0;n<models.length;n++){
    const start=performance.now(),r=await read(models[n],x);
    const answer={model:NAMES[n],label:CLASSES[r.index],ms:Math.round(performance.now()-start),confidence:r.p[r.index],
      probabilities:Object.fromEntries(CLASSES.map((c,i)=>[c,r.p[i]]))};
    if(body.heatmaps!==false)answer.heatmap=heatmap(scan,r.cam,r.side);
    answers.push(answer);
  }
  const unsure=[];
  if(new Set(answers.map(a=>a.label)).size>1)unsure.push('the models disagree');
  if(answers.some(a=>a.confidence<UNSURE_BELOW))unsure.push('a model is less than '+Math.round(UNSURE_BELOW*100)+'% confident');
  return {scan:picture(scan),answers,unsure,truth};
}
async function stress(body){
  const {models,noise}=await load();
  const source=body.sample!=null?'/samples/'+Number(body.sample)+'.png':body.image;
  const scan=await gray(source),values={};
  for(const [k,[low,high]] of Object.entries(LIMITS))values[k]=Math.min(high,Math.max(low,Number(body[k])||0));
  const x=damage(input(scan),values,noise),answers=[];
  for(let n=0;n<models.length;n++){const r=await read(models[n],x);answers.push({model:NAMES[n],label:CLASSES[r.index],confidence:r.p[r.index]})}
  const shown={data:Uint8ClampedArray.from(x,v=>Math.round(v*255)),width:SIZE,height:SIZE};
  return {scan:picture(resize(shown,scan.width,scan.height)),answers,truth:null};
}

/* one scan at a time: the runtime cannot run two at once */
let queue=Promise.resolve();
const reply=(body,status=200)=>new Response(JSON.stringify(body),{status,headers:{'Content-Type':'application/json'}});
window.fetch=(target,options)=>{
  const work={'/api/judge':judge,'/api/stress':stress}[target];
  if(!work)return realFetch(target,options);
  const turn=queue.then(async()=>{
    try{return reply(await work(JSON.parse(options.body)))}
    catch(e){console.error(e);return reply({error:'Could not read that image.'},400)}
  });
  queue=turn;return turn;
};
})();
