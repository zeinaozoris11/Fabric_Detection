/* GitHub Pages version: answers the page's /api/... calls inside the browser (no server). */
(()=>{
const CDN="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/",base="models/";
const realFetch=window.fetch.bind(window),sessions={},results={};
let metaP,ortP;
const meta=()=>metaP||(metaP=realFetch(base+"meta.json").then(r=>{if(!r.ok)throw new Error("models folder is missing");return r.json()}));
const ortReady=()=>ortP||(ortP=new Promise((ok,bad)=>{const s=document.createElement("script");s.src=CDN+"ort.min.js";
  s.onload=()=>{ort.env.wasm.wasmPaths=CDN;ort.env.wasm.numThreads=1;ok()};s.onerror=()=>bad(new Error("could not load onnxruntime"));document.head.append(s)}));
function model(name){
  return sessions[name]||(sessions[name]=(async()=>{
    await ortReady();const m=await meta();
    const parts=await Promise.all(m.files[name].map(f=>realFetch(base+f).then(r=>{if(!r.ok)throw new Error("missing "+f);return r.arrayBuffer()})));
    const all=new Uint8Array(parts.reduce((n,p)=>n+p.byteLength,0));let at=0;
    for(const p of parts){all.set(new Uint8Array(p),at);at+=p.byteLength}
    return ort.InferenceSession.create(all);
  })().catch(e=>{delete sessions[name];throw e}));
}
/* resize to 224x224 by area averaging (like cv2.INTER_AREA) */
async function pixels(file){
  const bmp=await createImageBitmap(file),W=bmp.width,H=bmp.height,c=document.createElement("canvas");
  c.width=W;c.height=H;const g=c.getContext("2d",{willReadFrequently:true});g.drawImage(bmp,0,0);
  const S=224,out=new Uint8ClampedArray(S*S*3);
  if(W<S||H<S){c.width=S;c.height=S;g.imageSmoothingQuality="high";g.drawImage(bmp,0,0,S,S);
    const d=g.getImageData(0,0,S,S).data;for(let i=0;i<S*S;i++)for(let k=0;k<3;k++)out[i*3+k]=d[i*4+k];return out}
  const d=g.getImageData(0,0,W,H).data,sx=W/S,sy=H/S;
  for(let y=0;y<S;y++)for(let x=0;x<S;x++){
    const x0=x*sx,x1=x0+sx,y0=y*sy,y1=y0+sy;let r=0,gr=0,b=0,area=0;
    for(let j=Math.floor(y0);j<Math.min(H,Math.ceil(y1));j++){const wy=Math.min(y1,j+1)-Math.max(y0,j);
      for(let i=Math.floor(x0);i<Math.min(W,Math.ceil(x1));i++){const w=wy*(Math.min(x1,i+1)-Math.max(x0,i)),p=(j*W+i)*4;
        r+=d[p]*w;gr+=d[p+1]*w;b+=d[p+2]*w;area+=w}}
    const q=(y*S+x)*3;out[q]=r/area;out[q+1]=gr/area;out[q+2]=b/area;
  }
  return out;
}
function tensor(px){
  const mean=[.485,.456,.406],std=[.229,.224,.225],t=new Float32Array(3*224*224);
  for(let i=0;i<224*224;i++)for(let k=0;k<3;k++)t[k*224*224+i]=(px[i*3+k]/255-mean[k])/std[k];
  return new ort.Tensor("float32",t,[1,3,224,224]);
}
const sig=x=>1/(1+Math.exp(-Math.max(-50,Math.min(50,x))));
function dropSmall(mask,min){
  const seen=new Uint8Array(mask.length);
  for(let s=0;s<mask.length;s++){
    if(!mask[s]||seen[s])continue;const group=[s];seen[s]=1;
    for(let n=0;n<group.length;n++){const p=group[n],x=p%224,y=p/224|0;
      for(let dy=-1;dy<2;dy++)for(let dx=-1;dx<2;dx++){const a=x+dx,b=y+dy,q=b*224+a;
        if(a>=0&&b>=0&&a<224&&b<224&&mask[q]&&!seen[q]){seen[q]=1;group.push(q)}}}
    if(group.length<min)for(const p of group)mask[p]=0;
  }
}
function overlay(px,mask){
  const c=document.createElement("canvas");c.width=c.height=224;const g=c.getContext("2d"),im=g.createImageData(224,224);
  for(let i=0;i<224*224;i++){
    const x=i%224,y=i/224|0,edge=mask[i]&&(x<1||y<1||x>222||y>222||!mask[i-1]||!mask[i+1]||!mask[i-224]||!mask[i+224]);
    im.data.set(edge?[255,40,40,255]:[px[i*3],px[i*3+1],px[i*3+2],255],i*4);
  }
  g.putImageData(im,0,0);const big=document.createElement("canvas");big.width=big.height=448;
  const b=big.getContext("2d");b.imageSmoothingEnabled=false;b.drawImage(c,0,0,448,448);return big.toDataURL("image/png");
}
function locate(mask){
  let n=0,sx=0,sy=0;for(let i=0;i<mask.length;i++)if(mask[i]){n++;sx+=i%224;sy+=i/224|0}
  if(!n)return{en:"No exact region could be marked.",ar:"مقدرتش أحدد مكان العيب بالظبط."};
  const v=Math.min(3*sy/n/224|0,2),h=Math.min(3*sx/n/224|0,2);
  return{en:`It is in the ${["top","middle","bottom"][v]} ${["left","centre","right"][h]} of the picture.`,
         ar:`مكانه في ${["الجزء العلوي","النص","الجزء السفلي"][v]} ${["على الشمال","في الوسط","على اليمين"][h]} من الصورة.`};
}
async function identify(px){
  const m=await meta(),s=await model("embed"),v=(await s.run({x:tensor(px)})).v.data;
  const norm=Math.hypot(...v)+1e-8;
  const near=m.bank.vectors.map((row,i)=>[row.reduce((a,x,k)=>a+x*v[k]/norm,0),m.bank.names[i]]).sort((a,b)=>b[0]-a[0]).slice(0,5);
  const count={};near.forEach(([,n])=>count[n]=(count[n]||0)+1);
  const [name,c]=Object.entries(count).sort((a,b)=>b[1]-a[1])[0];return[name,c/near.length];
}
async function analyze(fd){
  const m=await meta(),lang=fd.get("lang");let fabric=fd.get("fabric"),conf=null;
  await ortReady();
  const px=await pixels(fd.get("file")),auto=fabric==="auto";
  if(auto){
    if(!m.files.embed)return{needs_fabric:true};
    [fabric,conf]=await identify(px);
    if(!m.fabrics[fabric])return{needs_fabric:true,fabric_confidence:conf,note:lang==="ar"?`يبدو إنه ${fabric}، بس مفيش موديل متدرب عليه.`:`It looks like ${fabric}, but there is no trained model for it.`};
  }
  const c=m.fabrics[fabric],out=await(await model(fabric)).run({x:tensor(px)});
  const map=out.map.data;let top=0;for(const v of map)if(v>top)top=v;
  const p=sig((top-c.img_thr)/c.img_scale),defect=p>=.5,confidence=Math.max(p,1-p);
  const types=Array.from(out.types.data),hi=Math.max(...types),ex=types.map(t=>Math.exp(t-hi)),sum=ex.reduce((a,b)=>a+b);
  const ti=types.indexOf(hi),tconf=1/sum,reasons=[];
  if(confidence<m.review)reasons.push("low_confidence");
  if((sig(out.logit.data[0])>=c.base_thr)!==defect)reasons.push("models_disagree");
  if(defect&&tconf<m.type_review)reasons.push("low_type_confidence");
  const mask=new Uint8Array(224*224),t=c.tune||{k:1,beta:0,min_area:0};
  const cut=Math.max(t.k,t.beta*top/c.pix_thr);
  if(defect){for(let i=0;i<mask.length;i++)mask[i]=map[i]/c.pix_thr>cut?1:0;if(t.min_area)dropSmall(mask,t.min_area)}
  let severity=null,location=null;
  if(defect){const ratio=mask.reduce((a,b)=>a+b,0)/mask.length;
    severity={level:ratio<=0?"none":ratio<.01?"low":ratio<.021?"medium":"high",ratio};location=locate(mask)}
  const id=String(Date.now());
  const r={session_id:id,fabric,fabric_auto:auto,fabric_confidence:conf,filter:"none",filter_used_for_detection:false,
    is_defect:defect,defect_type:defect?m.types[ti]:"normal",confidence,needs_human_review:reasons.length>0,review_reasons:reasons,severity,location,overlay:overlay(px,mask)};
  results[id]=r;return r;
}
function answer({session_id,message}){
  const ar=/[\u0600-\u06FF]/.test(message),r=results[session_id];let text;
  const names={skipped_stitch:"غرزة مفقودة",broken_stitch:"غرزة مقطوعة",pinched_fabric:"قماش مضغوط",crooked_seam:"خياطة معوجة",thread_sagging:"خيط مرتخي",stain_and_damage:"بقعة أو تلف",overlapped_stitch:"غرز متراكبة"};
  const lv={low:"بسيطة",medium:"متوسطة",high:"عالية",none:"غير محددة"};
  if(!r)text=ar?"ارفع صورة القماش واعمل تحليل الأول.":"Upload a fabric photo and analyse it first.";
  else if(!r.is_defect)text=ar?"القماش سليم، ملقتش عيب.":"The fabric looks fine. I found no defect.";
  else text=ar?`العيب ${names[r.defect_type]}، والشدة ${lv[r.severity.level]}. ${r.location.ar}`:`The defect is ${r.defect_type.replace(/_/g," ")} with severity ${r.severity.level}. ${r.location.en}`;
  return{text,lang:ar?"ar":"en",source:"basic"};
}
const json=(d,status=200)=>new Response(JSON.stringify(d),{status,headers:{"Content-Type":"application/json"}});
window.fetch=async(url,o={})=>{
  const u=String(url);if(!u.startsWith("/api/"))return realFetch(url,o);
  try{
    if(u==="/api/fabrics")return json(Object.keys((await meta()).fabrics));
    if(u==="/api/analyze")return json(await analyze(o.body));
    if(u==="/api/chat")return json(answer(JSON.parse(o.body)));
    if(u.endsWith("/status"))return json({ok:false});
    return json({detail:"not available in the web version"},404);
  }catch(e){console.error(e);return json({detail:e.message},500)}
};
})();
