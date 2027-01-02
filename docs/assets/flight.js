import { tracePhi } from './lens.js?v=orbit2';

const $ = selector => document.querySelector(selector);
const hero = $('.opening');
const gas = $('#plasma').getContext('2d');
const tau = Math.PI * 2;
const blue = '#ffc074', pink = '#ff8dc7', white = '#fff4db';
const clamp = x => Math.max(0, Math.min(1,x));

// Thin disk in projection. The upper arc is an artistic approximation
// of the lensed far side. Inner filaments orbit faster than outer ones.
const stream = Array.from({length: 2300}, () => {
  const radius = 1.24 + Math.random() ** 2 * 2.25;
  return {radius, phase: Math.random()*tau, speed: 1.6/radius**1.5,
    width: Math.random()**3*2+.25, length: .018+Math.random()*.21};
});
gas.translate(700,400);
gas.rotate(-.245);
gas.globalCompositeOperation = 'lighter';
function disk(time) {
  gas.clearRect(-850,-650,1700,1300);
  for (const f of stream) {
    const r = f.radius;
    const a = f.phase + time*f.speed;
    gas.beginPath();
    for (let i=0; i<=5; i++) {
      const p = a - i*f.length/5;
      const x = r*Math.cos(p);
      const y = Math.sin(p) * (Math.sin(p)>0 ? r*.16 : 1+(r-1.24)*.38);
      if (Math.hypot(x,y)<.99 && y<0) gas.moveTo(x*170,y*170);
      else gas.lineTo(x*170,y*170);
    }
    gas.lineWidth = f.width;
    gas.globalAlpha = (.34+.21*Math.cos(a)) * clamp((3.45-r)/2) / r;
    gas.strokeStyle = f.width>1 ? '#ffa977' : '#ffebcb';
    gas.stroke();
  }
}

const scope = $('.scope');
const ctx = $('.scope canvas').getContext('2d');
ctx.scale(2,2);
const chapters = [...document.querySelectorAll('.chapters article')];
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
    dot(300,250,r,'#ffaa641a');
    dot(300,250,r-1,'#181714');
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
      ctx.fillStyle='#ffba6050';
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
    const color=seen[i]?blue:'#918777';
    ctx.beginPath();
    ctx.arc(227,246,181-i*28,-Math.PI/2,tau*clamp(p*2-i*.18)-Math.PI/2);
    ctx.strokeStyle=color;
    ctx.lineWidth=seen[i]?5:1;
    ctx.stroke();
    label('n'+(i+2)+'  '+(seen[i]?'PASS':'BLIND'),443,160+i*44,color);
  });
  label('RING SPACING EXAGGERATED',109,474);
}
let last=-1, elapsed=0, previous, dirty=true;
field.addEventListener('input', detector);
function render(now) {
  const paused=hero.classList.contains('paused');
  if(!paused && previous) elapsed+=Math.min(now-previous,80);
  previous=now;
  if(hero.getBoundingClientRect().bottom>0 && (!paused || dirty)) disk(elapsed/1000);
  const box=scope.getBoundingClientRect();
  if(box.bottom>0 && box.top<innerHeight && dirty){
    const anchor=innerWidth<=780 ? box.bottom+90 : innerHeight*.55;
    let index=0;
    chapters.forEach((el,i)=>{if(el.getBoundingClientRect().top<=anchor)index=i});
    const rect=chapters[index].getBoundingClientRect();
    const p=paused || index===3 ? 1 : clamp(.12+(anchor-rect.top)/rect.height*1.55);
    if(index!==last) $('.scope figcaption').textContent=captions[index];
    last=index;
    ctx.clearRect(0,0,600,500);
    [trace,fold,sampling,certificate][index](p);
  }
  dirty=false;
}
let frame=0;
function tick(now) {
  frame=0;
  if(dirty || now-(previous||0)>33) render(now);
  if(!hero.classList.contains('paused') && hero.getBoundingClientRect().bottom>0) wake(false);
}
function wake(change=true) {
  if(change) dirty=true;
  if(!frame) frame=requestAnimationFrame(tick);
}
for(const event of ['scroll','resize','pageshow']) addEventListener(event,wake,{passive:true});
field.addEventListener('input',wake);
$('#motion').addEventListener('click',wake);
wake();
