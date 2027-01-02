import {arrival,backdrop} from './atlas.js?v=voyage';
import {tracePhi} from './lens.js?v=voyage';

const $=selector=>document.querySelector(selector);
const opening=$('#objects'), scene=$('.scene'), map=$('#map');
const ring=$('.cosmos'), intro=$('.intro'), caption=$('.narration');
const canvas=$('#trajectory'), ctx=canvas.getContext('2d');
const sky=$('#sky');
const mix=(a,b,t)=>a+(b-a)*t;
function ease(x){
  const t=Math.max(0,Math.min(1,x));
  return t*t*(3-2*t);
}
// Integrate in the orbital plane, clipping only the long outgoing leg.
const points=[];
tracePhi(30,arrival.theta,(phi,r)=>{
  if(r<=30.01)points.push([-r*Math.cos(phi),-r*Math.sin(phi)]);
});
const a=points.at(-1);
let frame;
function draw(){
  frame=0;
  const rect=scene.getBoundingClientRect(), w=rect.width,h=rect.height;
  if(rect.bottom<=0)return;
  const paused=opening.classList.contains('paused') || innerHeight<=570;
  const gap=map.getBoundingClientRect().top-rect.top;
  const p=paused?0:Math.max(0,Math.min(1,1-gap/($('.distance').offsetHeight+h)));
  const zoom=ease(p/.37), orbit=ease((p-.2)/.21);
  const travel=ease((p-.28)/.37), land=ease((p-.68)/.23);
  const reveal=ease((p-.79)/.18);
  const compact=w<=780;
  intro.style.opacity=1-ease(p/.17);
  intro.inert=p>.17;
  caption.style.opacity=orbit*(1-ease((p-.59)/.09));
  ring.style.transform='translate(-50%,-50%) scale('+(1+zoom*1.65)+')';
  ring.style.opacity=1-orbit;
  scene.style.opacity=1-ease((p-.94)/.06);
  map.style.opacity=paused?1:reveal;
  map.style.pointerEvents=paused || reveal>.5?'auto':'none';
  $('.strip').style.opacity=1-ease((p-.54)/.15);
  $('.strip').inert=p>.69;
  sky.style.opacity=paused?1:ease((p-.91)/.065);

  if(p===0 || p===1){ctx.clearRect(0,0,w,h);return;}
  const dpr=Math.min(devicePixelRatio,1.25);
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  const cx=compact?w*.5:w*.69,cy=compact?h*.39:h*.5;
  const scale=Math.min(w*(compact?.015:.0097),h*.015);
  const box=sky.getBoundingClientRect();
  // Keep the selected longitude on-screen as the full sky resolves.
  const initialWidth=Math.max(w,h*1.6)*1.6;
  const width=mix(initialWidth,box.width,land);
  const height=width/1.6;
  const x=mix(cx+a[0]*scale,box.left+box.width*arrival.u/864,land);
  const y=mix(cy+a[1]*scale,box.top-rect.top+box.height*arrival.v/540,land);
  ctx.globalAlpha=(.18*orbit+.82*ease((p-.54)/.21))*(1-ease((p-.91)/.065));
  const left=x-width*arrival.u/864, top=y-height*arrival.v/540;
  ctx.drawImage(backdrop,left,top,width,height);
  if(left+width<w && land<1){
    ctx.globalAlpha*=1-ease(land*2);
    ctx.drawImage(backdrop,left+width,top,width,height);
  }
  ctx.globalAlpha=orbit*(1-ease((p-.66)/.115));
  const disk=ctx.createRadialGradient(cx,cy,scale*2,cx,cy,scale*8);
  disk.addColorStop(0,'#030405');disk.addColorStop(.15,'#030405');
  disk.addColorStop(.17,'#fff3d2');disk.addColorStop(.2,'#ff9f50');
  disk.addColorStop(.37,'#f76b2035');disk.addColorStop(1,'transparent');
  ctx.fillStyle=disk;
  ctx.fillRect(cx-8*scale,cy-8*scale,16*scale,16*scale);
  const end=Math.floor((points.length-1)*travel);
  ctx.beginPath();
  for(let i=0;i<points.length;i++){
    const [dx,dy]=points[i];
    ctx.lineTo(cx+dx*scale,cy+dy*scale);
    if(i===end){
      ctx.strokeStyle='#ffbd71';ctx.lineWidth=2;ctx.stroke();
      ctx.beginPath();ctx.moveTo(cx+dx*scale,cy+dy*scale);
    }
  }
  ctx.strokeStyle='#ffbc7559';ctx.lineWidth=1;ctx.stroke();
  const [dx,dy]=points[end];
  const px=travel===1?x:cx+dx*scale, py=travel===1?y:cy+dy*scale;
  ctx.globalAlpha=orbit*(1-ease((p-.91)/.065));
  ctx.beginPath();ctx.arc(px,py,5,0,Math.PI*2);
  ctx.shadowColor='#ff992b';ctx.shadowBlur=16;ctx.fillStyle='#fff6cf';ctx.fill();
  ctx.shadowBlur=0;
  ctx.beginPath();ctx.arc(px,py,13,0,Math.PI*2);
  ctx.strokeStyle='#ffbd71';ctx.stroke();
}
function schedule(){if(!frame)frame=requestAnimationFrame(draw)}
for(const event of ['scroll','resize','pageshow'])addEventListener(event,schedule,{passive:true});
$('#motion').addEventListener('click',schedule);
new ResizeObserver(schedule).observe(map);
schedule();
