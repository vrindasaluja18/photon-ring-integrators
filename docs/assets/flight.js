import { tracePhi } from './lens.js?v=guide';

const $ = selector => document.querySelector(selector);
const hero = $('.opening');
const tau = Math.PI * 2;
const blue = '#2456d5', pink = '#ce4837', white = '#142441';
const clamp = x => Math.max(0, Math.min(1,x));

// Sample both sides of a fan of rays at r=24 M, using the same
// Schwarzschild equation as the interactive camera.
const view=$('#paths');
const ink=view.getContext('2d');
ink.scale(2,2);
const trajectories=[];
for(let j=-28;j<=28;j++){
  if(!j) continue;
  const path=[];
  const b=Math.abs(j)*.45;
  const result=tracePhi(24,Math.asin(b*Math.sqrt(1-2/24)/24),(phi,r)=>{
    if(r<=30)path.push([500-19*r*Math.cos(phi),180+Math.sign(j)*19*r*Math.sin(phi)]);
  });
  // Interpolate in screen distance for smooth motion even on sparse paths.
  let length=0;
  const distances=path.map(([x,y],i)=>{
    if(i)length+=Math.hypot(x-path[i-1][0],y-path[i-1][1]);
    return length;
  });
  trajectories.push({path,distances,length,color:result.captured?pink:blue});
}
function drawPaths(){
  for(const {path,color} of trajectories){
    ink.beginPath();
    for(const [x,y] of path) ink.lineTo(x,y);
    ink.lineWidth=1.2;
    ink.strokeStyle=color+'80';
    ink.stroke();
  }
  ink.beginPath();
  ink.fillStyle='#101d34';
  ink.arc(500,180,38,0,tau);
  ink.fill();
}
drawPaths();
const still=view.cloneNode();
still.getContext('2d').drawImage(view,0,0);
function overview(time){
  ink.clearRect(0,0,1000,360);
  ink.drawImage(still,0,0,1000,360);
  for(const {path,distances,length,color} of trajectories){
    const d=length*((time/6+.33)%1);
    const i=Math.max(1,distances.findIndex(v=>v>=d));
    const fraction=(d-distances[i-1])/(distances[i]-distances[i-1]);
    const point=path[i-1].map((v,k)=>v+(path[i][k]-v)*fraction);
    ink.beginPath();
    ink.fillStyle=color;
    ink.arc(...point,2.7,0,tau);
    ink.fill();
  }
}
overview(0);

const scopes = [...document.querySelectorAll('.scope')];
const contexts = scopes.map(el=>{
  const c=el.querySelector('canvas').getContext('2d');
  c.scale(2,2);
  return c;
});
let ctx;
const captions = ['Schwarzschild ray paths  /  camera at 12 M','Local footprint  /  schematic','Lab 04  /  sign changes in log distance','Lab 07  /  D = 800 M   ·   1080 px'];
const rays = [2,3.4,4.3,4.9,5.15,5.19,5.197,5.21,5.27,5.4,5.7,6.2,7,8,9,10,11].map(b=>{
  const path = [];
  const result = tracePhi(12, Math.asin(b*Math.sqrt(1-2/12)/12), (phi,r)=>{
    if(r<20) path.push([300-20*r*Math.cos(phi),250-20*r*Math.sin(phi)]);
  });
  return {path,color:result.captured?pink:blue};
});
function line(points,color,width=1) {
  ctx.strokeStyle=color;
  ctx.lineWidth=width;
  ctx.beginPath();
  for(const [x,y] of points) ctx.lineTo(x,y);
  ctx.stroke();
}
function dot(x,y,r,color) {
  ctx.fillStyle=color;
  ctx.beginPath();
  ctx.arc(x,y,r,0,tau);
  ctx.fill();
}
function label(text,x,y,color=white,size=16) {
  ctx.fillStyle=color;
  ctx.font=size+'px monospace';
  ctx.fillText(text,x,y);
}
function trace(p) {
  for(let r=220;r>=40;r-=20) {
    dot(300,250,r,'#dce5f7');
    dot(300,250,r-1,'#f6f8fc');
  }
  dot(300,250,40,'#01010a');
  for(const {path,color} of rays) {
    const count=Math.max(1,Math.ceil(path.length*p));
    line(path,color+'a0',1.5);
    line(path.slice(0,count),color,2);
    dot(...path[count-1],3,white);
  }
  dot(60,250,6,white);
  label('CAMERA',26,282);
  label('CAPTURE',35,470,pink);
  label('ESCAPE',490,470,blue);
}
function fold(p) {
  const scale=Math.cos(Math.PI*p);
  const xy=(i,j)=>[300+i*34+j*9,242+j*32*scale-i*6*scale];
  const color=scale>0?blue:pink;
  for(let i=-5;i<=5;i++) {
    line([xy(i,-5),xy(i,5)],color,1.4);
    line([xy(-5,i),xy(5,i)],color,1.4);
  }
  for (const j of [-5,5]) {
    const [x,y]=xy(-5,j);
    dot(x,y,7,white);
    label(j<0?'A':'B',x-25,y+5);
  }
  label("det J = "+scale.toFixed(3),62,471,color,18);
  const density=Math.abs(scale)<.001?"over 1000×":(1/Math.abs(scale)).toFixed(2)+"×";
  label("Density "+density,313,471,white,18);
}
// Interpolate between screen-uniform and log-uniform sampling, showing
// sign changes reconstructed from the three Lab 04 roots inside this window.
function sampling(){
  const mix=Number($('#spacing').value)/100;
  const roots=[-9.834,-6.686,-3.483];
  const X=u=>48+504*(u+12)/13.047;
  let previous=-12, count=0;
  label('64 RAYS',48,100,white,22);
  for(let i=0;i<64;i++){
    const t=i/63;
    const u=(1-mix)*Math.log((1-t)*Math.exp(-12)+t*Math.exp(1.047))+mix*(-12+t*13.047);
    if(roots.filter(r=>r>previous && r<=u).length%2){
      ctx.fillStyle='#4772ef35';
      ctx.fillRect(X(previous),167,X(u)-X(previous),165);
      count++;
    }
    line([[X(u),167],[X(u),332]],blue,1.5);
    previous=u;
  }
  for(const r of roots){
    line([[X(r),135],[X(r),355]],pink,3);
    label(r.toFixed(2),X(r)-23,385,pink);
  }
  label('LOG DISTANCE FROM SHADOW',48,443);
  $('#found').textContent=count+' sign-change interval'+(count===1?'':'s')+' with 64 rays';
}
$('#spacing').addEventListener('input',wake);

// Lab 07 fold_lattice(n_max=6), rounded in M. Match prt.certify.resolvable.
const b=[5.35695863,5.20268040,5.19643350,5.19616508,5.19615295];
const field=$('#field');
let seen;
function detector() {
  const angle=Number(field.value);
  seen=b.map((v,i)=>i===0 || b[i-1]-v >= angle*Math.PI/180*800*Math.sqrt(1-(v/800)**2)/1080);
  $('#angle').textContent=angle.toFixed(2)+'°';
  $('#verdict').textContent=seen.filter(Boolean).length+' of 5 folds resolved';
}
detector();
function certificate(p) {
  b.forEach((v,i)=>{
    const color=seen[i]?blue:'#65738b';
    ctx.beginPath();
    ctx.arc(227,246,181-i*28,-Math.PI/2,tau*clamp(p*2-i*.18)-Math.PI/2);
    ctx.strokeStyle=color;
    ctx.lineWidth=seen[i]?5:1;
    ctx.stroke();
    label('n'+(i+2)+'  '+(seen[i]?'PASS':'BLIND'),443,160+i*44,color);
  });
  label('RING SPACING EXAGGERATED',109,474);
}
scopes.forEach((scope,i)=>scope.querySelector('figcaption').textContent=captions[i]);
let elapsed=0, previous=0, dirty=true, frame=0;
field.addEventListener('input', detector);
function tick(now){
  frame=0;
  const paused=hero.classList.contains('paused');
  const animate=!paused && hero.getBoundingClientRect().top>-innerHeight*.8;
  if(animate && now-previous>=16){
    elapsed+=Math.min(now-previous,70);
    previous=now;
    overview(elapsed/1000);
  }
  if(dirty){
    scopes.forEach((scope,i)=>{
      const rect=scope.getBoundingClientRect();
      if(rect.bottom<0 || rect.top>innerHeight)return;
      const p=paused || i>=2 ? 1 : clamp((innerHeight-rect.top)/(rect.height*.85+innerHeight*.32));
      ctx=contexts[i];
      ctx.clearRect(0,0,600,500);
      [trace,fold,sampling,certificate][i](p);
    });
    dirty=false;
  }
  if(animate && !frame)frame=requestAnimationFrame(tick);
}
function wake(){
  dirty=true;
  if(!frame)frame=requestAnimationFrame(tick);
}
for(const event of ['scroll','resize','pageshow']) addEventListener(event,wake,{passive:true});
field.addEventListener('input',wake);
$('#motion').addEventListener('click',wake);
wake();
