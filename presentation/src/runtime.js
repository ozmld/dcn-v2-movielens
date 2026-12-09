/* === FIXED STAGE AND INPUT CONTROLS === */
class SlidePresentation {
  constructor() {
    this.stage = document.querySelector('.deck-stage');
    this.slides = [...document.querySelectorAll('.slide')];
    this.current = 0;
    this.editing = false;
    this.editsKey = 'recsys-c-edits-v1';
    this.editable = [...document.querySelectorAll('[data-edit]')];
    this.restoreEdits();
    this.fit();
    this.show(0);
    addEventListener('resize', () => this.fit());
    addEventListener('keydown', e => this.key(e));
    let touchX = null;
    addEventListener('touchstart', e => { touchX = e.changedTouches[0].clientX; }, {passive:true});
    addEventListener('touchend', e => {
      if (touchX !== null && !this.editing) {
        const distance = e.changedTouches[0].clientX - touchX;
        if (Math.abs(distance)>60) this.show(this.current + (distance<0 ? 1 : -1));
      }
      touchX = null;
    }, {passive:true});
    let lastWheel = 0;
    addEventListener('wheel', e => {
      if (!this.editing && Math.abs(e.deltaY)>25 && Date.now()-lastWheel>700) {
        this.show(this.current+(e.deltaY>0 ? 1 : -1)); lastWheel=Date.now();
      }
    }, {passive:true});
    this.setupEditor();
  }
  fit() {
    const scale=Math.min(innerWidth/1920,innerHeight/1080);
    this.stage.style.transform=`translate(${(innerWidth-1920*scale)/2}px,${(innerHeight-1080*scale)/2}px) scale(${scale})`;
  }
  show(index) {
    this.current=Math.max(0,Math.min(index,this.slides.length-1));
    this.slides.forEach((s,i)=>{ s.classList.toggle('active',i===this.current); s.classList.toggle('visible',i===this.current); });
    document.querySelector('.deck-controls').textContent=`${this.current+1} / ${this.slides.length}`;
    document.querySelector('.notes-panel').textContent=this.slides[this.current].querySelector('.notes')?.textContent || '';
  }
  key(e) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase()==='s' && this.editing) { e.preventDefault(); this.saveFile(); return; }
    if (e.target.isContentEditable) return;
    if (['ArrowRight','ArrowDown','PageDown',' '].includes(e.key)) { e.preventDefault(); this.show(this.current+1); }
    if (['ArrowLeft','ArrowUp','PageUp'].includes(e.key)) { e.preventDefault(); this.show(this.current-1); }
    if (e.key==='Home') this.show(0);
    if (e.key==='End') this.show(this.slides.length-1);
    if (e.key.toLowerCase()==='e') this.toggleEditing();
    if (e.key.toLowerCase()==='n') document.querySelector('.notes-panel').classList.toggle('open');
  }
  setupEditor() {
    const zone=document.querySelector('.edit-hotzone'),button=document.querySelector('.edit-toggle');
    let timer;
    const enter=()=>{clearTimeout(timer);button.classList.add('show');};
    const leave=()=>{timer=setTimeout(()=>{if(!this.editing)button.classList.remove('show');},400);};
    [zone,button].forEach(el=>{el.addEventListener('mouseenter',enter);el.addEventListener('mouseleave',leave);});
    zone.addEventListener('click',()=>this.toggleEditing()); button.addEventListener('click',()=>this.toggleEditing());
    this.editable.forEach(el=>el.addEventListener('input',()=>{try{localStorage.setItem(this.editsKey,JSON.stringify(this.editable.map(n=>n.innerHTML)));}catch{}}));
  }
  toggleEditing() {
    this.editing=!this.editing;
    this.editable.forEach(el=>el.contentEditable=String(this.editing));
    const button=document.querySelector('.edit-toggle');button.classList.toggle('active',this.editing);button.textContent=this.editing?'Готово':'Править';
  }
  restoreEdits() {
    try{const values=JSON.parse(localStorage.getItem(this.editsKey)||'null');if(Array.isArray(values))this.editable.forEach((el,i)=>{if(typeof values[i]==='string')el.innerHTML=values[i];});}catch{}
  }
  saveFile() {
    const blob=new Blob(['<!doctype html>\n'+document.documentElement.outerHTML],{type:'text/html;charset=utf-8'});
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='DCN_V2.html';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
}
new SlidePresentation();
