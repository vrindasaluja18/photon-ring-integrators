const byId=id=>document.getElementById(id);
const slider=byId('crossing'), play=byId('replay');
function show(value){
  slider.value=value;
  const scale=-Number(slider.value)/100;
  byId('patch').setAttribute('transform','scale('+scale+' 1)');
  byId('patch').style.color=scale>=0?'#2456d5':'#ce4837';
  byId('crease').style.opacity=Number(scale===0);
  byId('edgeA').setAttribute('transform','translate('+(-60*scale)+' -18)');
  byId('edgeB').setAttribute('transform','translate('+(60*scale)+' 18)');
  const state=scale>0?'Original order':scale<0?'Reversed order':'Fold · zero area';
  byId('orientation').textContent=state+'   ·   det J = '+scale.toFixed(2);
}
let frame;
function pause(){
  cancelAnimationFrame(frame);
  frame=0;
  play.textContent=slider.value==='100'?'Replay':'Play';
}
function start(){
  if(slider.value==='100')show(-100);
  // Hold the singular frame long enough to see the collapsed footprint.
  const value=Number(slider.value);
  const offset=(value+100)*27+(value>=0?1400:0);
  const begin=performance.now()-offset;
  play.textContent='Pause';
  function advance(now){
    const t=now-begin;
    show(t<2700?t/27-100:t<4100?0:(t-4100)/27);
    if(t>=6800)pause();
    else frame=requestAnimationFrame(advance);
  }
  frame=requestAnimationFrame(advance);
}
show(-100);
const observer=new IntersectionObserver(([entry])=>{
  if(entry.isIntersecting){
    if(!byId('objects').classList.contains('paused'))start();
    observer.disconnect();
  }
},{threshold:.55});
observer.observe(document.querySelector('.comparison'));
function manual(){observer.disconnect();pause()}
play.onclick=()=>{observer.disconnect();frame?pause():start()};
slider.oninput=()=>{show(slider.value);manual()};
byId('freeze').onclick=()=>{show(0);manual()};
byId('motion').addEventListener('click',()=>{
  if(byId('objects').classList.contains('paused'))pause();
});

// Precomputed with limence.certify.count_images and crosses_fold for M=1.
const examples=[
  [5.25,5.35,'Keep two layers','Both edges have two images. No fold lies between them, so keep both layers across the strip.'],
  [5.30,5.40,'Split the strip','The inner edge has two images and the outer edge has one. Split near the fold before interpolating across pixels.'],
  [5.40,5.50,'Use one layer','Both edges have one image. You can skip the extra layer throughout this strip.']
];
const choices=[...document.querySelectorAll('#regions button')];
function choose(index){
  const [lo,hi,title,detail]=examples[index];
  choices.forEach((btn,i)=>btn.setAttribute('aria-pressed',i===index));
  document.querySelector('.band').style.left=((lo-5.25)*400)+'%';
  byId('answer').textContent=title;
  byId('decision').textContent='b = '+lo.toFixed(2)+' to '+hi.toFixed(2)+'. '+detail;
}
choices.forEach((button,index)=>button.onclick=()=>choose(index));
choose(1);
