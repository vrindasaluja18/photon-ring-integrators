import {tracePhi} from './lens.js?v=voyage';

const el = id => document.getElementById(id);
const camera = el('camera'), sky = el('sky');
const W = camera.width, H = camera.height, pi = Math.PI;
const clamp = (v,end) => Math.max(0, Math.min(v,end-1));
const cameraRadius = 30, focal = 690;
const critical = Math.asin(Math.sqrt(27*(1-2/cameraRadius))/cameraRadius);
const horizon = focal*Math.tan(critical);

// A repeatable equirectangular sky texture with a band of stellar dust.
let seed=618;
function random() {
  seed = seed*16807 % 2147483647;
  return seed/2147483647;
}
function makeSky() {
  const c = sky.getContext('2d');
  c.fillStyle='#121618';
  c.fillRect(0,0,W,H);
  c.globalCompositeOperation='lighter';
  for(let i=0;i<29000;i++) {
    const x=random()*W, wave=Math.sin(x/W*2*pi+.7);
    const y=i<8500 ? random()*H : H/2+wave*104+(random()+random()-1)*102;
    const r=i%9 ? random()**5*1.8 : random()*11;
    c.globalAlpha=r>2 ? .018 : .22+random()*.72;
    c.fillStyle=random()<.55?'#ffc08a':'#b6dcff';
    c.beginPath(); c.arc(x,y,r,0,2*pi); c.fill();
  }
  c.globalAlpha=1;
  c.fillStyle='#89775861';
  for(let x=W/24;x<W;x+=W/12) c.fillRect(x,0,1,W);
  for(let y=H/12;y<H;y+=H/6) c.fillRect(0,y,W,1);
  c.globalCompositeOperation='source-over';
  return c.getImageData(0,0,W,H);
}
const texture=makeSky();
// Radial symmetry lets all pixels at a given radius share an integration.
const angles=new Float64Array(5201);
function project(x,y) {
  const dx=x-W/2, dy=y-H/2, r=Math.hypot(dx,dy);
  const theta=Math.atan(r/focal);
  if (r<=horizon) return {theta};
  const k=Math.round(r*10);
  let beta=angles[k];
  if (!beta) {
    const angle=Math.atan(Math.max(horizon+.001,k/10)/focal);
    beta=angles[k]=tracePhi(cameraRadius,angle).phi-pi;
  }
  const scale=-Math.sin(beta)/r;
  const lon=Math.atan2(dx*scale,Math.cos(beta));
  const lat=Math.asin(Math.max(-1,Math.min(1,-dy*scale)));
  return {theta:Math.atan(Math.max(horizon+.001,k/10)/focal),beta,lon,lat,u:clamp(W*(.5+lon/(2*pi)),W),v:clamp(H*(.5-lat/pi),H)};
}
const lens=camera.getContext('2d');
const image=lens.createImageData(W,H);
function buildImage() {
  const src=new Uint32Array(texture.data.buffer), dst=new Uint32Array(image.data.buffer);
  for(let y=0;y<H;y++) for(let x=0;x<W;x++) {
    const {u,v}=project(x,y);
    dst[y*W+x]=u===undefined ? 0xff060606 : src[Math.floor(v)*W+Math.floor(u)];
  }
}
function marker(ctx,x,y) {
  ctx.save(); ctx.translate(x,y);
  ctx.strokeStyle='#ffb45c'; ctx.lineWidth=3;
  ctx.shadowColor='black'; ctx.shadowBlur=5;
  ctx.beginPath(); ctx.arc(0,0,18,0,2*pi); ctx.stroke();
  for(let i=0;i<4;i++) {
    ctx.rotate(pi/2); ctx.fillStyle='white'; ctx.fillRect(10,-1,20,2);
  }
  ctx.restore();
}
let x=W/2+192,y=H/2-65,scan=0;
const buttons=[...document.querySelectorAll('#presets button')];
const degrees=a=>(a*180/pi).toFixed(1)+'°';
function pick(px,py,mode=-1) {
  x=clamp(px,W); y=clamp(py,H);
  const {theta,beta,u,v,lon,lat}=project(x,y);
  lens.putImageData(image,0,0);
  const chart=sky.getContext('2d');
  chart.putImageData(texture,0,0);
  marker(lens,x,y);
  if(u!==undefined) marker(chart,u,v);
  el('direction').textContent='θ '+degrees(theta);
  el('location').textContent=u===undefined?'No source':degrees(lon)+' / '+degrees(lat);
  el('origin').textContent=u===undefined?'Captured. This direction leads into the black hole.':
    'Sheet '+Math.floor((beta+pi)/pi)+'  ·  '+degrees(beta+pi)+' swept around the hole';
  buttons.forEach((b,i)=>b.setAttribute('aria-pressed',i===mode));
}
function stop() {
  cancelAnimationFrame(scan); scan=0;
  buttons[3].textContent='Scan the rim';
}
function select(i) {
  const running=scan;
  stop();
  if(i===0) pick(811,108,i);
  if(i===1) pick(W/2+horizon+1,H/2,i);
  if(i===2) pick(W/2,H/2,i);
  if(i!==3) return;
  if(running) {pick(x,y);return;}
  buttons[3].textContent='Stop scan';
  const start=performance.now();
  function advance(now) {
    const t=Math.min(1,(now-start)/8000);
    pick(W/2+horizon+.15+90*(1-t)**3,H/2,3);
    if(t<1) scan=requestAnimationFrame(advance);
    else {stop();pick(x,y);}
  }
  scan=requestAnimationFrame(advance);
}
buttons.forEach((b,i)=>b.onclick=()=>select(i));
function point(e) {
  stop();
  const box=camera.getBoundingClientRect();
  pick((e.clientX-box.left)*W/box.width,(e.clientY-box.top)*H/box.height);
}
camera.onpointerdown=point;
camera.onpointermove=e=>{if(e.buttons)point(e)};
camera.onkeydown=e=>{
  const move={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
  if(move) {e.preventDefault();stop();pick(x+move[0],y+move[1]);}
};
// Prepare the projected image before the first scroll rather than during the flight.
buildImage();
select(1);

// Count actual RK4 iterations, then compare two ideal lockstep schedules.
const steps=[5.197,9,4,7,5.22,8,3,10,5.26,6,4.8,11].map(b=>{
  let count=0;
  tracePhi(12,Math.asin(b*Math.sqrt(1-2/12)/12),()=>count++);
  return count;
});
const batch=el('batch').getContext('2d');
batch.scale(2,2);
const total=rows=>[0,4,8].reduce((sum,i)=>sum+Math.max(...rows.slice(i,i+4)),0);
let animation;
function run(grouped) {
  cancelAnimationFrame(animation);
  const rows=grouped?[...steps].sort((a,b)=>a-b):steps;
  el('mixed').setAttribute('aria-pressed',!grouped);
  el('grouped').setAttribute('aria-pressed',grouped);
  el('saving').textContent=total(rows)+' batch steps · '+Math.round(100*(1-total(rows)/total(steps)))+'% saved vs mixed';
  const start=performance.now();
  const paused=el('objects').classList.contains('paused');
  function draw(now){
    const p=paused?1:Math.min(1,(now-start)/1800);
    batch.clearRect(0,0,490,320);
    batch.font='13px monospace';
    rows.forEach((n,i)=>{
      const group=Math.floor(i/4);
      const end=Math.max(...rows.slice(group*4,group*4+4));
      const y=25+i*22+group*18;
      const scale=345/Math.max(...steps);
      batch.fillStyle='#ece1cf';
      if(i%4===0)batch.fillText('0'+(group+1),12,y+6);
      batch.fillText(n,437,y+6);
      batch.fillStyle='#816e54';
      for(let j=0;j<end*scale;j+=6)batch.fillRect(60+j,y,3,2);
      batch.fillStyle=n===end?'#ffb765':'#b1c9bc';
      batch.fillRect(60,y-3,Math.min(n,p*Math.max(...steps))*scale,8);
    });
    if(p<1)animation=requestAnimationFrame(draw);
  }
  animation=requestAnimationFrame(draw);
}
el('mixed').onclick=()=>run(false);
el('grouped').onclick=()=>run(true);
new IntersectionObserver(([entry],observer)=>{
  if(entry.isIntersecting){run(false);observer.disconnect();}
}).observe(el('batch'));

// Use the exact same near-rim sample for the approach and atlas crosshairs.
export const arrival=project(W/2+horizon+1,H/2);
export const backdrop=document.createElement('canvas');
backdrop.width=W;
backdrop.height=H;
backdrop.getContext('2d').putImageData(texture,0,0);
