const $=id=>document.getElementById(id);
let pages=[],cur=-1,fonts=[],fontId=null,mode='res',viewMode='scroll',renderN=0,timer=null,scrollTimer=null,zoom=0,ignoreScroll=false;
let batchAbort=false,batchRunning=false;
let trAbort=false,trRunning=false,trCtl=null,trPageRunning=false;        // translation batch state
let trProgress=0;                          // translation progress
function neighborsOf(idx){
  return {
    prev_id: idx>0 ? pages[idx-1].id : null,
    next_id: idx>=0 && idx+1<pages.length ? pages[idx+1].id : null,
  };
}
function markOthersStale(){pages.forEach((p,i)=>{if(i!==cur)p.stale=true})}
let nextManualId=-1,addBubble=false,selectN=0,lastFocus=null,openModalId=null;
let fontFavs=new Set(),favOnly=false;
const fontFaceCache={};
const fontKey=f=>f.name+'|'+f.style;
const MOON='<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
const SUN='<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';

function toast(t,ms=3500){const e=$('toast');e.textContent=t;e.style.display='block';clearTimeout(e._t);e._t=setTimeout(()=>e.style.display='none',ms)}
function status(t,busy=false){const e=$('status');if(!t){e.textContent='';return}e.innerHTML=busy?'<span class="spin"></span>':'';e.appendChild(document.createTextNode(t))}
function setProgress(pct){const w=$('prog'),f=$('progFill');if(!w)return;if(pct==null){w.style.display='none';w.classList.remove('indet');f.style.width='0'}else{w.style.display='block';w.classList.remove('indet');f.style.marginLeft='0';f.style.width=Math.max(0,Math.min(100,pct))+'%'}}
function setProgressIndet(on){const w=$('prog');if(!w)return;w.style.display=on?'block':'none';w.classList.toggle('indet',!!on)}
async function api(path,opt){const r=await fetch(path,opt);if(!r.ok){let m='Request failed';try{m=(await r.json()).error||m}catch(e){}throw new Error(m)}return r}

// ---- remembered preferences (font, look, format, theme) in this browser
let workMode='scanlation';   // 'scanlation' | 'font' (Font Changer has no translate step)
function loadPrefs(){try{return JSON.parse(localStorage.getItem('glyph-prefs')||'{}')||{}}catch(e){return{}}}
function savePrefs(){
  try{
    const f=fonts.find(x=>x.id===fontId);
    localStorage.setItem('glyph-prefs',JSON.stringify({
      fontKey:f?f.name+'|'+f.style:null,
      size:$('size').value,spacing:$('spacing').value,bold:$('bold').value,
      colorMode:$('colorMode').value,color:$('color').value,upper:$('upper').checked,
      fmt:$('fmt').value,theme:document.documentElement.dataset.theme||null,
      workMode:workMode,favs:[...fontFavs],favOnly:favOnly,showOrig:$('sTrShowOrig')?$('sTrShowOrig').checked:true}));
  }catch(e){}
}
function applyPrefs(){
  const p=loadPrefs();
  if(p.size)$('size').value=p.size; if(p.spacing)$('spacing').value=p.spacing;
  if(p.bold)$('bold').value=p.bold;
  if(p.colorMode)$('colorMode').value=p.colorMode; if(p.color)$('color').value=p.color;
  if('upper' in p)$('upper').checked=!!p.upper;
  if(p.fmt)$('fmt').value=p.fmt;
  workMode=p.workMode==='font'?'font':'scanlation';
  if(p.theme)document.documentElement.dataset.theme=p.theme;
  fontFavs=new Set(Array.isArray(p.favs)?p.favs:[]);
  favOnly=!!p.favOnly;
  const showOrig=p.showOrig!==false;
  document.body.classList.toggle('hide-orig',!showOrig);
  if($('sTrShowOrig'))$('sTrShowOrig').checked=showOrig;
  const fb=$('favOnlyBtn');if(fb){fb.classList.toggle('primary',favOnly);fb.setAttribute('aria-pressed',favOnly?'true':'false')}
  $('vSize').textContent=$('size').value+'%';
  $('vSpacing').textContent=$('spacing').value+'%';
  $('vBold').textContent=$('bold').value;
  updateThemeBtn();
}
function updateThemeBtn(){
  const dark=document.documentElement.dataset.theme==='dark' ||
    (!document.documentElement.dataset.theme&&matchMedia('(prefers-color-scheme: dark)').matches);
  $('themeBtn').innerHTML=dark?SUN:MOON;
  $('themeBtn').title=dark?'Switch to light theme':'Switch to dark theme';
}
function cycleTheme(){
  const cur=document.documentElement.dataset.theme;
  const darkNow=cur==='dark'||(!cur&&matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.dataset.theme=darkNow?'light':'dark';
  updateThemeBtn();savePrefs();
}

// ---- slide-over panels on narrow windows
function togglePanel(which){
  const b=document.body, other=which==='left'?'right':'left';
  b.classList.toggle('show-'+which,!b.classList.contains('show-'+which));
  b.classList.remove('show-'+other);
  syncScrim();
}
function closePanels(){document.body.classList.remove('show-left','show-right');syncScrim()}
function syncScrim(){$('scrim').classList.toggle('on',document.body.classList.contains('show-left')||document.body.classList.contains('show-right'))}

// ---- help dialog (settings dialog shares the same focus handling)
function openHelp(){lastFocus=document.activeElement;openModalId='helpModal';$('helpModal').classList.add('open');$('helpModal').querySelector('button')?.focus()}
function closeHelp(){$('helpModal').classList.remove('open');if(openModalId==='helpModal'){openModalId=null;lastFocus?.focus?.()}}

// ---- fonts (with real typeface previews via /api/fontfile/<id>)
function ensureFontFace(f){
  if(!f)return Promise.resolve(false);
  if(fontFaceCache[f.id])return fontFaceCache[f.id];
  if(!window.FontFace)return Promise.resolve(false);
  const fam='glyph'+f.id;
  const p=new FontFace(fam,`url(/api/fontfile/${f.id})`).load()
    .then(face=>{document.fonts.add(face);return true})
    .catch(()=>false);
  fontFaceCache[f.id]=p;return p;
}
async function applyFontPreview(f){
  const sample=$('fontSpecSample'),name=$('fontSpecName');
  if(!f){sample.style.fontFamily='';name.textContent='No font picked';return}
  name.textContent=f.name+(f.style&&f.style!=='Regular'?' · '+f.style:'');
  sample.style.fontFamily='';
  if(await ensureFontFace(f))sample.style.fontFamily=`glyph${f.id}, sans-serif`;
}
async function loadFonts(selectId,refresh=false){
  fonts=await (await api('/api/fonts'+(refresh?'?refresh=1':''))).json();
  if(selectId!=null)fontId=selectId;
  else if(fontId==null&&fonts.length){
    const saved=loadPrefs().fontKey;
    const byKey=saved?fonts.find(f=>(f.name+'|'+f.style)===saved):null;
    const pref=byKey||fonts.find(f=>/bold/i.test(f.style)&&/(comic|bangers|anime|wild|cc|sans)/i.test(f.name))||fonts[0];
    fontId=pref.id;
  }
  drawFonts(true);
}
async function refreshFonts(){
  try{await loadFonts(fontId,true);markOthersStale();queue(0);toast('Font list refreshed — any fonts or zip packs in the fonts folder are now included.')}catch(err){toast(err.message)}
}
function toggleFavOnly(){
  favOnly=!favOnly;
  const b=$('favOnlyBtn');b.classList.toggle('primary',favOnly);b.setAttribute('aria-pressed',favOnly?'true':'false');
  savePrefs();drawFonts();
}
function drawFonts(scrollSel){
  const q=$('fontFilter').value.trim().toLowerCase(), box=$('fontList');
  const keepScroll=box.scrollTop;
  box.innerHTML='';
  const list=fonts.filter(f=>(!favOnly||fontFavs.has(fontKey(f)))&&(!q||(f.name+' '+f.style).toLowerCase().includes(q))).slice(0,300);
  if(!list.length){box.innerHTML='<small style="padding:8px">'+(favOnly?'No favourite fonts yet — star a font in the list to pin it here.':'No matching fonts.')+'</small>';applyFontPreview(null);return}
  list.forEach(f=>{
    const d=document.createElement('div');
    d.className='font-item'+(f.id===fontId?' on':'');
    d.setAttribute('role','option');d.setAttribute('aria-selected',f.id===fontId?'true':'false');
    d.tabIndex=0;
    const meta=(f.style&&f.style!=='Regular'?f.style:'')+(f.mine?' · yours':'');
    const isFav=fontFavs.has(fontKey(f));
    d.innerHTML=`<span class="f-name"></span>${meta?`<span class="f-meta"></span>`:''}<button class="f-star${isFav?' on':''}" title="${isFav?'Remove from favourites':'Add to favourites'}" aria-label="Favourite font">${isFav?'★':'☆'}</button>`;
    const star=d.querySelector('.f-star');
    star.onclick=e=>{e.stopPropagation();const k=fontKey(f);if(fontFavs.has(k))fontFavs.delete(k);else fontFavs.add(k);savePrefs();drawFonts()};
    const nameEl=d.querySelector('.f-name');nameEl.textContent=f.name;
    if(meta)d.querySelector('.f-meta').textContent=meta.trim();
    const pick=()=>{fontId=f.id;markOthersStale();drawFonts();savePrefs();queue(0)};
    d.onclick=pick;
    d.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick()}};
    d.onmouseenter=async()=>{if(await ensureFontFace(f))nameEl.style.fontFamily=`glyph${f.id}, sans-serif`};
    d.onmouseleave=()=>{nameEl.style.fontFamily=''};
    if(f.id===fontId)ensureFontFace(f).then(ok=>{if(ok&&f.id===fontId)nameEl.style.fontFamily=`glyph${f.id}, sans-serif`});
    box.appendChild(d);
  });
  const sel=box.querySelector('.font-item.on');
  if(sel&&scrollSel){
    requestAnimationFrame(()=>{
      const br=box.getBoundingClientRect(),er=sel.getBoundingClientRect();
      box.scrollTop+=(er.top-br.top)-(box.clientHeight-er.height)/2;
    });
  }else if(!scrollSel)box.scrollTop=keepScroll;
  applyFontPreview(fonts.find(f=>f.id===fontId));
}
$('fontFilter').oninput=()=>drawFonts();
$('fontUp').onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  try{const r=await (await api('/api/upload_font',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f})).json();
    $('fontFilter').value='';await loadFonts(r.id);markOthersStale();queue(0);toast(/\.zip$/i.test(f.name)?'Font pack added and unpacked.':'Font added.')}catch(err){toast(err.message)}
  e.target.value='';
};

// ---- zoom, scroll mode & stage stack
function applyZoom(){
  const st=$('stack'), p=pages[cur]||pages[0];
  if(!p){return}
  if(zoom<=0){
    st.style.width=viewMode==='scroll'?'min(100%, 820px)':'';
    st.style.maxWidth='100%';
    $('btnZoom').textContent='Fit';
  }else{
    st.style.maxWidth='none'; st.style.width=Math.round(p.w*zoom/100)+'px';
    $('btnZoom').textContent=zoom+'%';
  }
}
function setViewMode(vm){
  viewMode=vm;
  $('vScroll').classList.toggle('on',vm==='scroll');$('vScroll').setAttribute('aria-pressed',vm==='scroll');
  $('vSingle').classList.toggle('on',vm==='single');$('vSingle').setAttribute('aria-pressed',vm==='single');
  const st=$('stack');
  st.classList.toggle('scroll',vm==='scroll');
  st.classList.toggle('single',vm==='single');
  applyZoom();
  if(vm==='scroll'&&cur>=0)scrollToSlot(cur,false);
  drawBoxesAll();
}
let slotObserver=null;
function initSlotObserver(){
  if(slotObserver)slotObserver.disconnect();
  if(!('IntersectionObserver' in window))return;
  slotObserver=new IntersectionObserver(entries=>{
    entries.forEach(en=>{
      if(!en.isIntersecting)return;
      const idx=parseInt(en.target.dataset.idx,10);
      if(Number.isFinite(idx))ensureSlotLoaded(idx);
    });
  },{root:$('view'),rootMargin:'2500px 0px'});
}
function ensureSlotLoaded(i){
  const p=pages[i], im=$('pimg-'+i);
  if(!p||!im)return;
  p._loaded=true;
  updateSlotVisual(i);
}
function rebuildStack(){
  const st=$('stack');
  st.innerHTML='';
  if(!pages.length){
    if(slotObserver)slotObserver.disconnect();
    $('empty').style.display='';
    st.style.display='none';
    return;
  }
  $('empty').style.display='none';
  st.style.display='inline-flex';
  initSlotObserver();
  pages.forEach((p,i)=>{
    const slot=document.createElement('div');
    slot.className='page-slot'+(i===cur?' cur':'')+(mode==='cmp'&&i===cur?' cmp':'')+(addBubble&&i===cur?' drawing':'');
    slot.id='slot-'+i;
    slot.dataset.idx=String(i);
    slot.style.aspectRatio=`${p.w} / ${p.h}`;
    slot.innerHTML=`<span class="pg-badge">${i+1} · ${escapeHtml(p.name.split('/').pop())}</span><img class="slot-img" id="pimg-${i}" decoding="async" draggable="false" alt="Comic page"><img class="slot-top" id="ptop-${i}" decoding="async" draggable="false" alt=""><div class="cmp-handle" id="phandle-${i}"></div>`;
    const im=slot.querySelector('.slot-img');
    im.onerror=()=>{if(im.dataset.retried)return;im.dataset.retried='1';setTimeout(()=>{const s=im.getAttribute('src');if(s){im.removeAttribute('src');im.src=s}},250)};
    slot.onclick=e=>{
      if(e.target.classList.contains('bx')||addBubble||mode==='cmp')return;
      if(cur!==i)select(i,{scroll:false});
    };
    st.appendChild(slot);
    if(slotObserver)slotObserver.observe(slot);
    if(p._loaded||Math.abs(i-Math.max(0,cur))<=2)ensureSlotLoaded(i);
  });
  applyZoom();
  drawBoxesAll();
}
function updateSlotVisual(i){
  const p=pages[i], im=$('pimg-'+i), top=$('ptop-'+i), h=$('phandle-'+i), slot=$('slot-'+i);
  if(!p||!im||!slot)return;
  slot.classList.toggle('cur',i===cur);
  slot.classList.toggle('cmp',mode==='cmp'&&i===cur);
  slot.classList.toggle('drawing',addBubble&&i===cur);
  if(!p._loaded&&Math.abs(i-Math.max(0,cur))>2&&!p.preview)return;
  p._loaded=true;
  const origUrl='/api/original/'+p.id;
  if(mode==='res'){
    const want=p.preview||origUrl;
    if(im.getAttribute('src')!==want)im.src=want;
    top.style.display='none';h.style.display='none';
  }else if(mode==='cmp'){
    if(im.getAttribute('src')!==origUrl)im.src=origUrl;
    if(i===cur&&p.preview){
      if(top.getAttribute('src')!==p.preview)top.src=p.preview;
      top.style.display='block';h.style.display='block';
      const v=+$('cmpRange').value;
      top.style.clipPath=`inset(0 0 0 ${v}%)`;
      h.style.left=v+'%';
    }else if(p.preview){
      if(im.getAttribute('src')!==p.preview)im.src=p.preview;
      top.style.display='none';h.style.display='none';
    }else{
      top.style.display='none';h.style.display='none';
    }
  }else if(mode==='clean'){
    const want=p.cleanUrl||origUrl;
    if(im.getAttribute('src')!==want)im.src=want;
    top.style.display='none';h.style.display='none';
  }else{
    if(im.getAttribute('src')!==origUrl)im.src=origUrl;
    top.style.display='none';h.style.display='none';
  }
}
function scrollToSlot(i,smooth=true){
  const slot=$('slot-'+i), v=$('view');
  if(!slot||!v)return;
  ignoreScroll=true;
  v.scrollTo({top:Math.max(0,slot.offsetTop-8),behavior:smooth?'smooth':'auto'});
  clearTimeout(v._ig);
  v._ig=setTimeout(()=>{ignoreScroll=false},smooth?450:80);
}
let rafScroll=0;
$('view').addEventListener('scroll',()=>{
  if(viewMode!=='scroll'||ignoreScroll||!pages.length)return;
  if(rafScroll)return;
  rafScroll=requestAnimationFrame(()=>{
    rafScroll=0;
    const v=$('view'), probe=v.scrollTop+Math.min(260,v.clientHeight*0.35);
    let found=cur<0?0:cur;
    for(let i=0;i<pages.length;i++){
      const el=$('slot-'+i);
      if(!el)continue;
      if(el.offsetTop+el.offsetHeight>probe){found=i;break}
      found=i;
    }
    if(found!==cur){
      const old=cur;
      cur=found;
      if(old>=0)updateSlotVisual(old);
      for(let k=Math.max(0,cur-2);k<=Math.min(pages.length-1,cur+2);k++)ensureSlotLoaded(k);
      drawPages();updateNav();drawBlocks();
      const row=$('pages').children[cur];
      if(row)row.scrollIntoView({block:'nearest'});
      clearTimeout(scrollTimer);
      scrollTimer=setTimeout(()=>ensureActiveReady(found),260);
    }
  });
});
async function ensureActiveReady(i){
  const p=pages[i];
  if(!p||!p.scanned||batchRunning||trRunning)return;
  try{
    if((mode==='res'||mode==='cmp')&&p.preview&&p.stale&&fontId!=null){
      status('Rendering…',true);
      await renderToPreview(p,i);
      status('');
    }
  }catch(err){status('');toast(err.message)}
}
function setZoom(z){ // absolute percent; 0 means Fit width
  zoom=z<=0?0:Math.max(30,Math.min(300,z));
  applyZoom();
}
function zoomStep(d){ // +/- buttons: from Fit, + goes to 115%, − shrinks to 70%
  if(zoom===0)zoom=d>0?115:70;
  else zoom=Math.max(30,Math.min(300,zoom+d));
  applyZoom();
}
function updateNav(){
  $('btnPrev').disabled=cur<=0;
  $('btnNext').disabled=cur<0||cur>=pages.length-1;
  $('navIdx').textContent=pages.length?`of ${pages.length}`:'pages';
  const pn=$('pageNum');
  pn.disabled=!pages.length;pn.max=pages.length;
  if(document.activeElement!==pn)pn.value=pages.length?cur+1:'';
  const pc=$('pageCount');
  pc.style.display=pages.length?'inline-block':'none';
  pc.textContent=pages.length+(pages.length===1?' page':' pages');
}
function stepPage(d){const n=cur+d;if(n>=0&&n<pages.length)select(n)}
function gotoPage(n){
  n=parseInt(n,10);if(!Number.isFinite(n)||!pages.length)return;
  select(Math.max(0,Math.min(pages.length-1,n-1)));
}
$('pageNum').addEventListener('keydown',e=>{if(e.key==='Enter')gotoPage(e.target.value)});
$('pageNum').addEventListener('blur',e=>gotoPage(e.target.value));
// Ctrl+wheel zooms the page instead of scrolling it
$('view').addEventListener('wheel',e=>{
  if(!e.ctrlKey)return;e.preventDefault();zoomStep(e.deltaY<0?15:-15);
},{passive:false});

// ---- pages
const natural=(a,b)=>a.name.localeCompare(b.name,undefined,{numeric:true});
async function addFiles(list){
  const files=[...list].filter(f=>/\.(png|jpe?g|webp|bmp|cbz|zip)$/i.test(f.name)).sort(natural);
  if(!files.length){toast('No supported images or .cbz files found.');return}
  const first=pages.length;
  for(let i=0;i<files.length;i++){
    status(`Loading ${i+1}/${files.length}…`,true);setProgress((i+1)/files.length*100);
    if(/\.(cbz|zip)$/i.test(files[i].name)){
      try{const r=await (await api('/api/open_cbz',{method:'POST',headers:{'X-Filename':encodeURIComponent(files[i].name)},body:files[i]})).json();
        r.pages.forEach(pg=>pages.push({...pg,bookName:r.name,blocks:null,scanned:false,manuals:[],deletedIds:[],translated:false}));
        if(r.skipped)toast(`${r.skipped} unreadable image(s) skipped in ${files[i].name}`)}catch(err){toast(files[i].name+': '+err.message)}
      continue;
    }
    try{const r=await (await api('/api/open',{method:'POST',headers:{'X-Filename':encodeURIComponent(files[i].name)},body:files[i]})).json();
      pages.push({...r,blocks:null,scanned:false,manuals:[],deletedIds:[],translated:false})}catch(err){toast(files[i].name+': '+err.message)}
  }
  status('');setProgress(null);rebuildStack();drawPages();updateNav();if(pages.length>first)select(first,{scroll:true});
}
$('pick').onchange=e=>{addFiles(e.target.files);e.target.value=''};
$('pickDir').onchange=e=>{addFiles(e.target.files);e.target.value=''};

// Drag & drop files anywhere (ignore internal DOM drags like sliders/images)
let dragN=0;
const hasFiles=e=>Array.from(e.dataTransfer?.types||[]).includes('Files');
window.addEventListener('dragenter',e=>{if(!hasFiles(e))return;e.preventDefault();if(++dragN===1)$('dropOv').classList.add('on')});
window.addEventListener('dragover',e=>{if(!hasFiles(e))return;e.preventDefault()});
window.addEventListener('dragleave',e=>{if(!hasFiles(e))return;e.preventDefault();if(--dragN<=0){dragN=0;$('dropOv').classList.remove('on')}});
window.addEventListener('drop',e=>{dragN=0;$('dropOv').classList.remove('on');if(!hasFiles(e))return;e.preventDefault();if(e.dataTransfer?.files?.length)addFiles(e.dataTransfer.files)});

// Keyboard shortcuts (page keys work when not typing in a field)
window.addEventListener('keydown',e=>{
  if(e.altKey&&e.key.toLowerCase()==='n'){e.preventDefault();nextUnreviewed();return}
  if(e.key==='Escape'){
    closeSettings();closeHelp();closeCleanCompare();closePanels();
    if(maskEd){closeMaskEditor();return}
    if(addBubble)toggleAddBubble(false);
    document.querySelector('.draw-box')?.remove();
    return;
  }
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();saveCurrent();return}
  if((e.ctrlKey||e.metaKey)&&['z','y'].includes(e.key.toLowerCase())){
    const ae=document.activeElement;
    const bubbleTa=ae?.tagName==='TEXTAREA'&&ae.closest&&ae.closest('#blocks');
    if(bubbleTa||!/INPUT|TEXTAREA|SELECT/.test(ae?.tagName||'')){
      e.preventDefault();
      if(e.key.toLowerCase()==='z'&&!e.shiftKey)undoPage();else redoPage();
      return;
    }
  }
  if(/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName||''))return;
  if(e.key==='ArrowLeft'||e.key==='PageUp')stepPage(-1);
  else if(e.key==='ArrowRight'||e.key==='PageDown')stepPage(1);
  else if(e.key==='Home'&&pages.length)select(0);
  else if(e.key==='End'&&pages.length)select(pages.length-1);
  else if(e.key==='+'||e.key==='=')zoomStep(15);
  else if(e.key==='-')zoomStep(-15);
  else if(e.key==='0')setZoom(0);
  else if(e.key==='?')openHelp();
});

function drawPages(){
  const box=$('pages');box.innerHTML='';
  pages.forEach((p,i)=>{
    const d=document.createElement('div');
    d.className='pg'+(i===cur?' on':'')+(p.scanned?' scanned':'');
    d.title=p.name;
    d.innerHTML=`<img class="thumb" loading="lazy" alt="" src="/api/thumb/${p.id}?w=52"><span class="pg-idx">${i+1}</span><span class="pg-name"></span><span class="pg-dot"></span><button class="pg-x" title="Close this page" aria-label="Close page">×</button>`;
    d.querySelector('.pg-name').textContent=p.name.split('/').pop();
    d.onclick=()=>select(i);
    d.querySelector('.pg-x').onclick=e=>{e.stopPropagation();removePage(i)};
    box.appendChild(d);
  });
}
function normalizePage(p){p.manuals=p.manuals||[];p.deletedIds=p.deletedIds||[];p.deletedBoxes=p.deletedBoxes||[];p.translated=p.translated||false;return p}
function removePage(i){
  const wasCur=i===cur;
  const gone=pages[i];
  closeMaskEditor();   // it remembers a page index
  dropPreviews(gone);
  [pages[i-1],pages[i+1]].forEach(n=>{if(n){n.stale=true;n.cleanStale=true}});   // their neighbour changed
  pages.splice(i,1);
  if(i<cur)cur--;
  if(gone)api('/api/close_page',{method:'POST',body:JSON.stringify({id:gone.id})}).catch(()=>{});
  if(cur>=pages.length)cur=pages.length-1;
  if(!pages.length){
    cur=-1;renderN++;rebuildStack();
    drawBlocks();drawPages();updateNav();return;
  }
  rebuildStack();
  if(wasCur)select(Math.max(0,cur),{scroll:true});else{drawPages();updateNav()}
}
async function clearAll(){
  if(!pages.length)return;
  if(!confirm('Close all pages? Your unsaved text edits will be lost (use Backup edits first to keep them).'))return;
  try{await api('/api/clear_pages',{method:'POST',body:'{}'})}catch(e){}
  closeMaskEditor();
  pages.forEach(dropPreviews);
  pages=[];cur=-1;renderN++;
  rebuildStack();
  drawBlocks();drawPages();updateNav();status('');toast('All pages closed.');
}
let scanAbort=false, scanRunning=false;
async function scanAll(){
  if(scanRunning){scanAbort=true;return}
  if(!pages.length){toast('Open some pages first.');return}
  scanRunning=true;scanAbort=false;
  const btn=$('scanAllBtn'), origTxt=btn.textContent;
  btn.classList.add('danger');btn.textContent='Stop scan';
  let scannedN=0;
  try{
    for(let i=0;i<pages.length;i++){
      if(scanAbort)break;
      setProgress((i+1)/pages.length*100);
      if(pages[i].scanned)continue;
      status(`Scanning ${i+1}/${pages.length}: ${pages[i].name.split('/').pop()}…`,true);
      await ensureScanned(pages[i],i);
      scannedN++;
      drawPages();
      drawBoxesFor(i);
      if(i===cur)drawBlocks();
    }
    status('');
    toast(scanAbort?`Scan stopped (${scannedN} new page(s) scanned).`:`Scan complete (OCR only — click Process Page or Process All to render).`,4500);
  }catch(err){
    status('');toast(err.message);
  }finally{
    scanRunning=false;scanAbort=false;
    btn.classList.remove('danger');btn.textContent=origTxt;
    setTimeout(()=>setProgress(null),300);
  }
}
// ---- split bubbles: both halves must carry the same words
function seamPartners(p,b){
  if(!b.seam_key)return [];
  const out=[];
  pages.forEach(op=>{
    if(op===p||!op.blocks)return;
    const m=op.blocks.find(x=>x.seam_key===b.seam_key);
    if(m)out.push({page:op,block:m});
  });
  return out;
}
function copyTranslation(from,to){
  if(to.orig_text===undefined)to.orig_text=to.text;
  to.text=from.text;to.translated=true;to.seamCopy=true;to.reviewed=false;
}
async function ensureScanned(p,idx,force=false){
  normalizePage(p);
  if(p.scanned&&!force)return;
  const i=idx!=null?idx:pages.indexOf(p);
  status('Scanning text…',true);
  const body=JSON.stringify({...neighborsOf(i),force});
  const r=await (await api('/api/scan/'+p.id,{method:'POST',body})).json();
  p.blocks=r.blocks.map(b=>({...b,enabled:b.auto!==undefined?b.auto:b.flat}));p.scanned=true;
  p.translated=false;   // fresh scan: translation state reset
  p.origTextById={};     // {blockId: korean text} captured from scan
  p.blocks.forEach(b=>{p.origTextById[b.id]=b.text});
  p.blocks.forEach(b=>{   // the other half may be translated already
    const m=seamPartners(p,b).find(x=>x.block.translated);
    if(m)copyTranslation(m.block,b);
  });
}
async function select(i,{scroll=true}={}){
  if(maskEd&&maskEd.i!==i)closeMaskEditor();
  if(i<0||i>=pages.length)return;
  ++selectN;
  const old=cur;
  cur=i;
  if(old>=0&&old<pages.length)updateSlotVisual(old);
  for(let k=Math.max(0,i-2);k<=Math.min(pages.length-1,i+2);k++)ensureSlotLoaded(k);
  drawPages();updateNav();
  if(viewMode==='scroll'&&scroll)scrollToSlot(i,true);
  const p=normalizePage(pages[i]);
  drawBlocks();drawBoxesFor(i);
  if(p.scanned&&(mode==='res'||mode==='cmp')&&p.preview&&p.stale)queue(0);
  else status('');
}
async function rescan(){
  if(cur<0)return;
  const i=cur, p=pages[i];
  pushUndo(p);p.scanned=false;dropPreviews(p);updateSlotVisual(i);p.stale=true;p.manuals=[];p.deletedIds=[];p.deletedBoxes=[];p.translated=false;p.origTextById={};
  try{await ensureScanned(p,i,true)}catch(err){status('');toast(err.message);return}
  drawPages();drawBlocks();drawBoxesFor(i);queue(0);
}
// Preview images are blob URLs: they stay in browser memory until revoked.
function dropPreviews(p){
  if(!p)return;
  if(p.preview)URL.revokeObjectURL(p.preview);
  if(p.cleanUrl)URL.revokeObjectURL(p.cleanUrl);
  p.preview=p.cleanUrl=null;
}
async function renderToPreview(p,idx){
  if(fontId==null)throw new Error('Pick a font first.');
  const i=idx!=null?idx:pages.indexOf(p);
  const blob=await (await api('/api/render/'+p.id+'?fmt=jpg',{method:'POST',body:payload(p,i)})).blob();
  if(!pages.includes(p))return;   // closed while rendering
  const old=p.preview;
  p.preview=URL.createObjectURL(blob);p.stale=false;
  if(old)URL.revokeObjectURL(old);
  updateSlotVisual(pages.indexOf(p));
}
// One page through every stage of the current work mode. Translation trouble never blocks the render.
async function runPipeline(p,i){
  await ensureScanned(p,i);
  if(workMode==='scanlation'&&!p.translated&&reviewable(p).length){
    try{await translateSingle(p,i)}
    catch(err){
      if(trAbort||batchAbort)throw err;
      toast('Translation skipped: '+err.message,6000);   // keep going with the original text
    }
  }
  await renderToPreview(p,i);
}
async function processCurrentPage(){
  if(cur<0){toast('Open a page first.');return}
  if(fontId==null){toast('Pick a font first.');return}
  const i=cur, p=pages[i];
  try{
    status('Processing page…',true);
    await runPipeline(p,i);
    drawPages();drawBlocks();updateStageUI();
    setMode('res',true);
    status('');toast(`Processed ${p.name.split('/').pop()}`);
  }catch(err){status('');if(!/stopped/i.test(err.message))toast(err.message)}
}
async function processAllPages(){
  if(batchRunning){batchAbort=true;if(trRunning||trPageRunning||trCtl)stopTranslating();return}
  if(!pages.length){toast('Open some pages first.');return}
  if(fontId==null){toast('Pick a font first.');return}
  batchRunning=true;batchAbort=false;trAbort=false;
  const btn=$('btnProcAll'), origHtml=btn.innerHTML;
  btn.classList.add('danger');btn.textContent='Stop';
  setProgress(0);
  let done=0;
  try{
    for(let i=0;i<pages.length;i++){
      if(batchAbort)break;
      const p=pages[i];
      status(`Processing ${i+1}/${pages.length}: ${p.name.split('/').pop()}…`,true);
      await runPipeline(p,i);
      done++;
      setProgress(done/pages.length*100);
      drawPages();drawBoxesFor(i);
      if(i===cur){drawBlocks();updateStageUI()}
    }
    status('');
    toast(batchAbort?`Stopped after ${done}/${pages.length} pages.`:`Processed all ${done} page(s).`,5000);
  }catch(err){
    status('');if(!batchAbort&&!/stopped/i.test(err.message))toast(err.message);
    else toast(`Stopped after ${done}/${pages.length} pages.`,5000);
  }finally{
    batchRunning=false;batchAbort=false;trAbort=false;
    btn.classList.remove('danger');btn.innerHTML=origHtml;
    setTimeout(()=>setProgress(null),350);
  }
}
function syncSeamEdit(b){
  if(!b||!b.seam_key)return;
  pages.forEach((op,oi)=>{
    if(oi===cur||!op.scanned||!op.blocks)return;
    const match=op.blocks.find(x=>x.seam_key===b.seam_key);
    if(match){
      match.text=b.text;match.enabled=b.enabled;op.stale=true;
      if((mode==='res'||mode==='cmp')&&fontId!=null)renderToPreview(op,oi).catch(()=>{});
    }
  });
}

// ---- undo / redo (per page, bubble text + on/off + drawn/deleted bubbles)
function snapPage(p){
  return JSON.stringify({
    blocks:p.blocks||[],
    manuals:p.manuals||[],deletedIds:p.deletedIds||[],deletedBoxes:p.deletedBoxes||[],translated:p.translated});
}
function pushUndo(p){
  if(!p)return;
  p.undoStack=p.undoStack||[];p.redoStack=p.redoStack||[];
  const s=snapPage(p);
  if(p.undoStack[p.undoStack.length-1]!==s){
    p.undoStack.push(s);if(p.undoStack.length>40)p.undoStack.shift();p.redoStack=[];
  }
  updateUndoBtns();
}
function applySnap(p,s){
  const d=JSON.parse(s);
  // mask strokes live on the server and are not part of page undo: keep the current counts
  const strokes={};(p.blocks||[]).forEach(b=>{strokes[b.id]=b.strokes});
  d.blocks.forEach(b=>{if(b.id in strokes)b.strokes=strokes[b.id]});
  p.blocks=d.blocks;p.manuals=d.manuals||[];p.deletedIds=d.deletedIds||[];p.deletedBoxes=d.deletedBoxes||[];
  p.translated=!!d.translated;p.scanned=true;
}
function undoPage(){
  const p=pages[cur];if(!p||!(p.undoStack||[]).length){toast('Nothing to undo on this page.');return}
  p.redoStack=p.redoStack||[];p.redoStack.push(snapPage(p));
  applySnap(p,p.undoStack.pop());drawBlocks();updateUndoBtns();queue(0);toast('Undone.');
}
function redoPage(){
  const p=pages[cur];if(!p||!(p.redoStack||[]).length){toast('Nothing to redo on this page.');return}
  p.undoStack=p.undoStack||[];p.undoStack.push(snapPage(p));
  applySnap(p,p.redoStack.pop());drawBlocks();updateUndoBtns();queue(0);toast('Redone.');
}
function updateUndoBtns(){
  const p=pages[cur];
  const u=$('undoBtn'),r=$('redoBtn');if(!u||!r)return;
  u.disabled=!p||!(p.undoStack||[]).length;
  r.disabled=!p||!(p.redoStack||[]).length;
}

// ---- find & replace bubble text (this page or every open page)
function findReplace(){
  const find=$('frFind').value,repl=$('frRepl').value;
  if(!find){toast('Type the text to find first.');return}
  const scope=$('frScope').value,matchCase=$('frCase').checked;
  const esc=find.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
  const re=new RegExp(esc,matchCase?'g':'gi');
  let total=0,changedPages=0,skipped=0;
  const targets=scope==='all'?pages.slice():(cur>=0?[pages[cur]]:[]);
  for(const p of targets){
    if(!p||!p.scanned){skipped++;continue}
    normalizePage(p);
    const planned=[];
    [...(p.blocks||[]),...p.manuals].forEach(b=>{const m=(b.text||'').match(re);if(m)planned.push({b,n:m.length})});
    if(!planned.length)continue;
    pushUndo(p);
    planned.forEach(({b,n})=>{
      b.text=(b.text||'').replace(re,m=>{
        const alpha=m.replace(/[^A-Za-z]/g,'');
        return (!matchCase&&alpha.length>1&&m===m.toUpperCase()&&repl!==repl.toUpperCase())?repl.toUpperCase():repl;
      });
      total+=n;
    });
    changedPages++;
  }
  if(cur>=0){drawBlocks();queue(0)}
  toast(total?`Replaced ${total} occurrence(s) on ${changedPages} page(s). Undo with Ctrl+Z.`
    :'Nothing matched that text.'+(skipped&&scope==='all'?` (${skipped} unscanned page(s) skipped — scan them first.)`:''));
}

// ---- blocks (detected + hand-drawn)
function autoResize(ta){ta.style.height='auto';ta.style.height=Math.max(36,ta.scrollHeight)+'px'}
function allBlocks(p){
  if(!p)return[];
  normalizePage(p);
  p.manuals.forEach(m=>{m.manual=true;m.flat=true});
  return [...(p.blocks||[]),...p.manuals];
}
function wordMeta(t){
  const words=(t||'').trim()? (t||'').trim().split(/\s+/).length:0;
  return `${words} word${words===1?'':'s'} · ${(t||'').length} chars`;
}
function updateBlkCount(){
  const p=pages[cur],bc=$('blkCount');if(!p)return;
  const all=allBlocks(p);
  bc.style.display='inline-block';
  bc.textContent=`${all.filter(b=>b.enabled).length}/${all.length}`;
}
function drawBlocks(){
  updateUndoBtns();
  const box=$('blocks');box.innerHTML='';
  const p=pages[cur], bc=$('blkCount');
  if(!p||!p.blocks){bc.style.display='none';box.innerHTML=p?'<small>Not processed yet. Click <b>Process Page</b> or <b>Process All</b> in the toolbar to scan and retype.</small>':'<small>Open a page to detect and edit speech-bubble text here.</small>';drawBoxes();return}
  normalizePage(p);
  const all=allBlocks(p);
  updateBlkCount();
  if(!all.length){box.innerHTML='<small>No text found on this page. Missed one? Switch to Original + boxes, press Add bubble, and drag a box around it.</small>';drawBoxes();return}
  all.forEach(b=>{
    const d=document.createElement('div');d.className='blk'+(b.enabled?'':' off');d.id='blk'+b.id;
    const tags=[];
    if(b.manual)tags.push('<span class="tag ok">drawn by you</span>');
    else{
      if(b.seam)tags.push('<span class="tag seam">split bubble</span>');
      if(!b.flat)tags.push('<span class="tag">over artwork</span>');
    }
    if(b.sfx_cat&&b.sfx_cat!=='dialogue')tags.push('<span class="tag" title="Sound effect, redrawn with its own style">SFX · '+escapeHtml(b.sfx_cat)+'</span>');
    if(b.enabled&&!(b.text||'').trim())tags.push('<span class="tag bad">empty — will erase the bubble</span>');
    if(b.overflow)tags.push('<span class="tag bad" title="This text is squeezed too small / too tall for its bubble at the current size. Shorten it or reduce Size.">may overflow</span>');
    // Translation tag
    const trTag = b.translated ? '<span class="tag ok">translated</span>' : '';
    // orig_text (Korean) display
    const origHtml = (b.orig_text && b.orig_text !== b.text) ?
      `<div class="orig-text">${escapeHtml(b.orig_text)}</div>` : '';
    // Per-bubble clean mode override (auto follows the global cleaning setting)
    const cleanMode = b.clean_mode||'auto';
    const cleanHtml = `<label class="clean-label" title="How this bubble is cleaned before retyping">Clean:</label><select class="clean-select" aria-label="Clean mode for this bubble">
      <option value="auto" ${cleanMode==='auto'?'selected':''}>Auto</option>
      <option value="flat" ${cleanMode==='flat'?'selected':''}>Flat fill</option>
      <option value="neural" ${cleanMode==='neural'?'selected':''}>Neural</option>
      <option value="floating" ${cleanMode==='floating'?'selected':''}>Floating</option>
    </select>`;
    const cmpHtml = `<button class="ghost sm" onclick="compareCleaning(${b.id})" title="Preview flat fill vs neural inpainting on this bubble">Compare</button>`;
    const sfxMode=b.sfx_style||'auto';
    const sfxHtml=`<label class="clean-label" title="How this sound effect is redrawn (action / soft use fixed styles)">SFX:</label><select class="clean-select sfx" aria-label="SFX style for this bubble">
      <option value="auto" ${sfxMode==='auto'?'selected':''}>Auto</option>
      <option value="action" ${sfxMode==='action'?'selected':''}>Action</option>
      <option value="soft" ${sfxMode==='soft'?'selected':''}>Soft</option>
    </select>`;
    d.innerHTML=`<header><input type="checkbox" ${b.enabled?'checked':''} aria-label="Retype this bubble"><span class="blk-num">#${b.manual?'✎':b.id+1}</span>${tags.join('')}${trTag}${cleanHtml}${sfxHtml}${cmpHtml}<span style="margin-left:auto"></span></header>${origHtml}<textarea rows="1" aria-label="Bubble text"></textarea><div class="blk-meta"></div><button class="ghost sm" onclick="revertToOCR(${b.id})" title="Revert this bubble to the original OCR text">Revert to OCR</button>`;
    const head=d.querySelector('header'),cb=d.querySelector('input'),ta=d.querySelector('textarea'),meta=d.querySelector('.blk-meta'),cs=d.querySelector('.clean-select'),ssx=d.querySelector('.clean-select.sfx');
    ta.value=b.text;meta.textContent=wordMeta(b.text);
    cs.onclick=e=>e.stopPropagation();
    cs.onchange=e=>{e.stopPropagation();b.clean_mode=cs.value;p.stale=true;drawBoxesFor(cur);queue();};
    ssx.onclick=e=>e.stopPropagation();
    ssx.onchange=e=>{e.stopPropagation();b.sfx_style=ssx.value;p.stale=true;drawBoxesFor(cur);queue();};
    const ocrBtn=document.createElement('button');ocrBtn.className='ghost sm';ocrBtn.textContent='OCR';
    ocrBtn.title='Run OCR on this bubble box';
    ocrBtn.onclick=e=>{e.stopPropagation();ocrBlock(b)};
    const copyBtn=document.createElement('button');copyBtn.className='ghost sm';copyBtn.textContent='Copy';copyBtn.title='Copy this text';
    copyBtn.onclick=e=>{e.stopPropagation();copyTextToClipboard(b.text,ta).then(()=>toast('Copied.'))};
    const delBtn=document.createElement('button');delBtn.className='ghost sm';delBtn.textContent='Delete';
    delBtn.title=b.manual?'Remove this drawn bubble':'Restore the original lettering here (bubble will not be retyped)';
    delBtn.onclick=e=>{e.stopPropagation();deleteBlock(b)};
    const rvBtn=document.createElement('button');rvBtn.className='ghost sm rv'+(b.reviewed?' on':'');
    rvBtn.textContent='OK';rvBtn.title='Mark this bubble as proofread';rvBtn.setAttribute('aria-pressed',!!b.reviewed);
    rvBtn.onclick=e=>{e.stopPropagation();setReviewed(b,!b.reviewed)};
    head.appendChild(rvBtn);d.classList.toggle('reviewed',!!b.reviewed);
    if(b.mask_editable&&!b.manual){
      const maskBtn=document.createElement('button');maskBtn.className='ghost sm';
      maskBtn.textContent=b.strokes?`Mask (${b.strokes})`:'Mask';
      maskBtn.title='Paint or erase the area that gets cleaned for this bubble';
      maskBtn.onclick=e=>{e.stopPropagation();openMaskEditor(b)};
      head.appendChild(maskBtn);
    }
    head.appendChild(ocrBtn);head.appendChild(copyBtn);head.appendChild(delBtn);
    cb.onchange=()=>{pushUndo(pages[cur]);b.enabled=cb.checked;d.classList.toggle('off',!b.enabled);updateBlkCount();syncSeamEdit(b);drawBoxesFor(cur);queue()};
    ta.addEventListener('focus',()=>pushUndo(pages[cur]));
    ta.oninput=()=>{if(b.reviewed)setReviewed(b,false,{silent:true});b.text=ta.value;d.dataset.search=ta.value.toLowerCase();meta.textContent=wordMeta(b.text);autoResize(ta,b);syncSeamEdit(b);queue()};
    ta.onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();focusNextBlock(ta)}};
    head.onclick=e=>{if(e.target.tagName==='BUTTON'||e.target===cb)return;jump(b)};
    d.dataset.search=(b.text||'').toLowerCase();
    box.appendChild(d);
    autoResize(ta);
  });
  applyBlkFilter();
  updateReviewUI();
  updateStageUI();
  drawBoxes();
}
function escapeHtml(t){
  const div=document.createElement('div');div.textContent=t;return div.innerHTML;
}
function focusNextBlock(fromTa){
  const tas=[...document.querySelectorAll('#blocks textarea')];
  const i=tas.indexOf(fromTa),next=tas[i+1]||tas[0];
  if(next){next.focus();next.select()}
}
function deleteBlock(b){
  const p=pages[cur];if(!p)return;
  if(b.manual){
    pushUndo(p);
    p.manuals=p.manuals.filter(m=>m.id!==b.id);
  }else{
    if(!confirm('Restore the original lettering in this bubble? It will no longer be retyped.'))return;
    pushUndo(p);
    p.deletedIds=[...new Set([...p.deletedIds,b.id])];
    p.deletedBoxes=[...p.deletedBoxes,b.box.slice()];
    p.blocks=p.blocks.filter(x=>x.id!==b.id);
  }
  drawBlocks();queue(0);toast(b.manual?'Drawn bubble removed.':'Original lettering restored there.');
}
let reviewOnly=false;
function applyBlkFilter(){
  const q=($('blkFilter').value||'').trim().toLowerCase();
  document.querySelectorAll('#blocks .blk').forEach(d=>{
    const hide=(q&&!(d.dataset.search||'').includes(q))||(reviewOnly&&d.classList.contains('reviewed'));
    d.style.display=hide?'none':'';
  });
}
// ---- proofreading: mark bubbles as checked, jump to the next one that is not
function reviewable(p){return allBlocks(p).filter(b=>b.enabled&&(b.text||'').trim())}
function updateReviewUI(){
  const p=pages[cur],el=$('reviewCount');if(!el)return;
  const all=p?reviewable(p):[];
  el.textContent=`Reviewed ${all.filter(b=>b.reviewed).length}/${all.length}`;
}
function setReviewed(b,v,{silent=false}={}){
  b.reviewed=!!v;
  const d=$('blk'+b.id);
  if(d){
    d.classList.toggle('reviewed',b.reviewed);
    const btn=d.querySelector('button.rv');if(btn){btn.classList.toggle('on',b.reviewed);btn.setAttribute('aria-pressed',b.reviewed)}
  }
  updateReviewUI();
  if(!silent)applyBlkFilter();
}
function toggleReviewOnly(force){
  reviewOnly=force===undefined?!reviewOnly:!!force;
  $('reviewOnly').classList.toggle('primary',reviewOnly);$('reviewOnly').setAttribute('aria-pressed',reviewOnly);
  applyBlkFilter();
}
function markAllReviewed(v){
  const p=pages[cur];if(!p)return;
  reviewable(p).forEach(b=>setReviewed(b,v,{silent:true}));
  applyBlkFilter();
}
function nextUnreviewed(){
  const p=pages[cur];if(!p){return}
  const todo=reviewable(p).filter(b=>!b.reviewed);
  if(!todo.length){toast('Every bubble on this page is proofread.');return}
  const focused=document.activeElement&&document.activeElement.closest?document.activeElement.closest('.blk'):null;
  const ids=reviewable(p).map(b=>'blk'+b.id);
  const from=focused?ids.indexOf(focused.id):-1;
  const b=todo.find(x=>ids.indexOf('blk'+x.id)>from)||todo[0];
  const card=$('blk'+b.id);
  card?.scrollIntoView({block:'center'});
  card?.querySelector('textarea')?.focus();
  jump(b);
}
$('blkFilter').addEventListener('input',applyBlkFilter);
async function checkBubbles(){
  const p=pages[cur];
  if(!p||!p.scanned){toast('Open and scan a page first.');return}
  try{
    status('Checking bubbles…',true);
    const r=await (await api('/api/inspect/'+p.id,{method:'POST',body:payload(p)})).json();
    const byId={};r.blocks.forEach(x=>{byId[x.id]=x});
    allBlocks(p).forEach(b=>{const x=byId[b.id];if(x){b.overflow=x.overflow;b.empty=x.empty}});
    status('');drawBlocks();
    const bad=r.blocks.filter(x=>x.overflow).length,empty=r.blocks.filter(x=>x.empty&&x.enabled).length;
    toast(bad||empty?`${bad} bubble(s) may overflow, ${empty} empty enabled bubble(s).`:'All bubbles fit nicely.');
  }catch(err){status('');toast(err.message)}
}
async function copyTextToClipboard(text,fallbackEl){
  if(navigator.clipboard?.writeText){
    try{await navigator.clipboard.writeText(text);return}catch(e){/* fall through to the older method */}
  }
  if(fallbackEl){fallbackEl.select();document.execCommand('copy');return}
  const ta2=document.createElement('textarea');
  ta2.value=text;ta2.style.position='fixed';ta2.style.opacity='0';
  document.body.appendChild(ta2);ta2.select();document.execCommand('copy');ta2.remove();
}
// Copy every enabled bubble's text on the current page, in reading order —
// handy for checking translations or pasting a script out of the chapter.
async function copyPageText(){
  const p=pages[cur];
  if(!p||!p.scanned){toast('Open and scan a page first.');return}
  const texts=allBlocks(p).filter(b=>b.enabled&&(b.text||'').trim()).map(b=>b.text.trim());
  if(!texts.length){toast('No enabled bubble text to copy on this page.');return}
  try{
    await copyTextToClipboard(texts.join('\n\n'));
    toast(`Copied ${texts.length} bubble(s) from this page.`);
  }catch(err){toast('Could not copy: '+err.message)}
}

// ---- side-by-side "neural vs flat" cleaning preview on a single bubble
let compareBlockId=null;

async function compareCleaning(bid){
  const p=pages[cur];if(!p||!p.scanned){toast('Scan the page first.');return}
  compareBlockId=bid;
  $('cleanCompareModal').classList.add('open');
  $('cmpPreviewImg').src='';
  try{
    status('Rendering cleaning preview…',true);
    const blob=await (await api('/api/preview_clean/'+p.id,{method:'POST',body:JSON.stringify({block_id:bid})})).blob();
    if(compareBlockId!==bid){status('');return}   // dialog closed meanwhile
    if(window._cmpUrl)URL.revokeObjectURL(window._cmpUrl);
    window._cmpUrl=URL.createObjectURL(blob);
    $('cmpPreviewImg').src=window._cmpUrl;
    status('');
  }catch(err){status('');toast('Preview failed: '+err.message);compareBlockId=null;}
}
function applyCleanMode(mode){
  const bid=compareBlockId;
  const p=pages[cur];if(!p)return;
  const b=(p.blocks||[]).find(x=>x.id===bid);
  if(b){b.clean_mode=mode;p.stale=true;drawBlocks();queue();toast('Cleaning set to '+mode+' for this bubble.');}
  closeCleanCompare();
}
function closeCleanCompare(){
  if(window._cmpUrl){URL.revokeObjectURL(window._cmpUrl);window._cmpUrl=null;}
  compareBlockId=null;
  $('cleanCompareModal').classList.remove('open');
  $('cmpPreviewImg').src='';
}
function toggleAllBlocks(how){
  const p=pages[cur];if(!p||!p.blocks)return;
  normalizePage(p);pushUndo(p);
  [...p.blocks,...p.manuals].forEach(b=>{
    b.enabled=how==='all'?true:how==='flat'?(b.manual?true:b.flat):false;
  });
  drawBlocks();queue(0);
}
function jump(b){
  const p=pages[cur],slot=$('slot-'+cur),im=$('pimg-'+cur),v=$('view');
  if(!p||!slot||!im)return;
  const k=im.clientWidth/p.w;
  ignoreScroll=true;
  v.scrollTo({top:Math.max(0,slot.offsetTop+Math.max(0,b.box[1])*k-120),behavior:'smooth'});
  clearTimeout(v._ig);v._ig=setTimeout(()=>{ignoreScroll=false},450);
  document.querySelectorAll('.blk,.bx').forEach(x=>x.classList.remove('hl'));
  $('blk'+b.id)?.classList.add('hl');
  $(`bx-${cur}-${b.id}`)?.classList.add('hl');
}
function drawBoxesFor(i){
  const slot=$('slot-'+i), p=pages[i];
  if(!slot)return;
  slot.querySelectorAll('.bx').forEach(x=>x.remove());
  if(!p||mode!=='orig')return;
  if(!p.scanned&&p.detBoxes){   // stage 1 done, stage 2 not yet: show the raw detections
    p.detBoxes.forEach((bx,k)=>{
      const d=document.createElement('div');d.className='bx det';d.title='Detected text box '+(k+1);
      const [x0,y0,x1,y1]=bx;
      d.style.cssText=`left:${x0/p.w*100}%;top:${y0/p.h*100}%;width:${(x1-x0)/p.w*100}%;height:${Math.max(1,y1-y0)/p.h*100}%`;
      slot.appendChild(d);
    });
    return;
  }
  if(!p.blocks)return;
  allBlocks(p).forEach(b=>{
    const d=document.createElement('div');d.id=`bx-${i}-${b.id}`;
    d.className='bx'+(b.enabled?'':' off')+(b.manual?' manual':'');
    const [x0,y0,x1,y1]=b.box;
    const cy0=Math.max(0,y0), cy1=Math.min(p.h,y1);
    d.style.cssText=`left:${x0/p.w*100}%;top:${cy0/p.h*100}%;width:${(x1-x0)/p.w*100}%;height:${Math.max(1,cy1-cy0)/p.h*100}%`;
    d.title=(b.manual?'Drawn bubble':'#'+(b.id+1))+' – click to toggle';
    d.onclick=e=>{e.stopPropagation();if(addBubble)return;if(cur!==i)select(i,{scroll:false});pushUndo(pages[i]);b.enabled=!b.enabled;syncSeamEdit(b);drawBlocks();queue()};
    slot.appendChild(d);
  });
}
function drawBoxesAll(){pages.forEach((_,i)=>drawBoxesFor(i))}
function drawBoxes(){drawBoxesAll()}

// ---- rendering
function settings(){return{size:+$('size').value,spacing:+$('spacing').value,bold:+$('bold').value,upper:$('upper').checked,color_mode:$('colorMode').value,color:$('color').value,clean_mode:$('sCleanMode')?$('sCleanMode').value:'auto',clean_engine:$('sCleanEngine')?$('sCleanEngine').value:'auto_hybrid'}}
function payloadObj(p,idx){
  normalizePage(p);
  const i=idx!=null?idx:pages.indexOf(p);
  return {font_id:fontId,settings:settings(),...neighborsOf(i),
    blocks:(p.blocks||[]).map(b=>({id:b.id,text:b.text,enabled:b.enabled,clean_mode:b.clean_mode||'',sfx_cat:b.sfx_cat,sfx_style:b.sfx_style||'auto',sfx_tilt:b.sfx_tilt,sfx_outline:b.sfx_outline,sfx_shadow:b.sfx_shadow})),
    extra_blocks:p.manuals.map(m=>({id:m.id,box:m.box,text:m.text,enabled:m.enabled,sfx_cat:m.sfx_cat,sfx_style:m.sfx_style||'auto',sfx_tilt:m.sfx_tilt,sfx_outline:m.sfx_outline,sfx_shadow:m.sfx_shadow})),
    deleted:p.deletedIds};
}
function payload(p,idx){return JSON.stringify(payloadObj(p,idx))}
function queue(ms=220){if(cur>=0&&pages[cur])pages[cur].cleanStale=true;clearTimeout(timer);timer=setTimeout(render,ms)}
async function render(){
  const i=cur, p=pages[i];if(!p||!p.scanned||fontId==null)return;
  const n=++renderN;status('Rendering…',true);
  try{
    const blob=await (await api('/api/render/'+p.id+'?fmt=jpg',{method:'POST',body:payload(p,i)})).blob();
    if(n!==renderN||pages[cur]!==p)return;
    const old=p.preview;
    p.preview=URL.createObjectURL(blob);p.stale=false;status('');
    if(old)URL.revokeObjectURL(old);
    updateSlotVisual(i);
  }catch(err){status('');toast(err.message)}
}
function applyCompare(){
  if(cur<0)return;
  const v=+$('cmpRange').value,top=$('ptop-'+cur),h=$('phandle-'+cur);
  if(top)top.style.clipPath=`inset(0 0 0 ${v}%)`;
  if(h)h.style.left=v+'%';
}
function setMode(m,keep=false){
  if(maskEd&&m!=='orig')closeMaskEditor();
  mode=m;
  $('mRes').classList.toggle('on',m==='res');$('mRes').setAttribute('aria-pressed',m==='res');
  $('mCmp').classList.toggle('on',m==='cmp');$('mCmp').setAttribute('aria-pressed',m==='cmp');
  $('mOrig').classList.toggle('on',m==='orig');$('mOrig').setAttribute('aria-pressed',m==='orig');
  $('mClean').classList.toggle('on',m==='clean');$('mClean').setAttribute('aria-pressed',m==='clean');
  $('cmpCtl').classList.toggle('on',m==='cmp');
  if(m!=='orig'&&addBubble)toggleAddBubble(false);
  pages.forEach((_,i)=>updateSlotVisual(i));
  drawBoxesAll();
  if(m==='clean'&&cur>=0&&pages[cur]&&pages[cur].scanned&&(!pages[cur].cleanUrl||pages[cur].cleanStale))stageInpaint({stay:true});
  if(!keep&&(m==='res'||m==='cmp')&&cur>=0&&pages[cur]&&pages[cur].preview&&pages[cur].stale)queue(0);
}
$('cmpRange').addEventListener('input',applyCompare);
// Dragging on the active page moves the compare divider (Compare mode only, pure GPU mask wipe)
(function(){
  let draggingCmp=false, cmpRaf=0, lastX=0;
  const stack=$('stack');
  stack.addEventListener('pointerdown',e=>{
    if(mode!=='cmp'||addBubble||cur<0||e.button!==0)return;
    const slot=$('slot-'+cur);
    if(!slot||!slot.contains(e.target))return;
    e.preventDefault();
    draggingCmp=true;lastX=e.clientX;
    try{stack.setPointerCapture(e.pointerId)}catch(_){}
    scheduleCmp();
  });
  stack.addEventListener('pointermove',e=>{
    if(!draggingCmp)return;
    e.preventDefault();lastX=e.clientX;scheduleCmp();
  });
  const stopCmp=()=>{draggingCmp=false};
  stack.addEventListener('pointerup',stopCmp);
  stack.addEventListener('pointercancel',stopCmp);
  function scheduleCmp(){
    if(cmpRaf)return;
    cmpRaf=requestAnimationFrame(()=>{
      cmpRaf=0;
      const slot=$('slot-'+cur);if(!slot)return;
      const r=slot.getBoundingClientRect();if(!r.width)return;
      const v=Math.max(2,Math.min(98,(lastX-r.left)/r.width*100));
      $('cmpRange').value=v;applyCompare();
    });
  }
})();
function resetLook(){
  $('size').value=100;$('spacing').value=100;$('bold').value=0;
  $('colorMode').value='auto';$('upper').checked=false;
  $('vSize').textContent='100%';$('vSpacing').textContent='100%';$('vBold').textContent='0';
  markOthersStale();savePrefs();queue(0);
}
['size','spacing','bold'].forEach(k=>$(k).oninput=()=>{
  $('vSize').textContent=$('size').value+'%';$('vSpacing').textContent=$('spacing').value+'%';$('vBold').textContent=$('bold').value;markOthersStale();queue();savePrefs()});
['upper','colorMode','color'].forEach(k=>$(k).oninput=()=>{if(k==='color')$('colorMode').value='custom';markOthersStale();queue();savePrefs()});
$('fmt').onchange=savePrefs;

// ---- drawing a bubble by hand where OCR missed the text
function toggleAddBubble(force){
  addBubble=force===undefined?!addBubble:!!force;
  $('btnAddBubble').setAttribute('aria-pressed',addBubble);
  $('btnAddBubble').classList.toggle('primary',addBubble);
  if(cur>=0)updateSlotVisual(cur);
  if(addBubble){
    if(mode!=='orig')setMode('orig');
    status('Drag a box around the missed bubble on the page (Esc cancels).');
  }else status('');
}
(function(){
  let start=null,boxEl=null,activeSlot=null,activeIdx=-1;
  const stack=$('stack');
  function toImage(e,idx){
    const im=$('pimg-'+idx),p=pages[idx];if(!im||!p)return null;
    const r=im.getBoundingClientRect();if(!r.width)return null;
    return {
      x:Math.max(0,Math.min(p.w,(e.clientX-r.left)/r.width*p.w)),
      y:Math.max(0,Math.min(p.h,(e.clientY-r.top)/r.height*p.h))};
  }
  stack.addEventListener('pointerdown',e=>{
    if(!addBubble||mode!=='orig'||cur<0)return;
    const slot=e.target.closest('.page-slot');
    if(!slot)return;
    const idx=parseInt(slot.id.replace('slot-',''),10);
    if(!Number.isFinite(idx)||!pages[idx])return;
    if(idx!==cur)select(idx,{scroll:false});
    const pt=toImage(e,idx);if(!pt)return;
    e.preventDefault();activeSlot=slot;activeIdx=idx;start={x:e.clientX,y:e.clientY};
    boxEl=document.createElement('div');boxEl.className='draw-box';slot.appendChild(boxEl);
    try{stack.setPointerCapture(e.pointerId)}catch(_){}
  });
  stack.addEventListener('pointermove',e=>{
    if(!start||!boxEl||!activeSlot)return;
    const r=activeSlot.getBoundingClientRect();
    const x=Math.min(start.x,e.clientX)-r.left,y=Math.min(start.y,e.clientY)-r.top;
    const w=Math.abs(e.clientX-start.x),h=Math.abs(e.clientY-start.y);
    boxEl.style.cssText=`left:${x/activeSlot.clientWidth*100}%;top:${y/activeSlot.clientHeight*100}%;width:${w/activeSlot.clientWidth*100}%;height:${h/activeSlot.clientHeight*100}%`;
  });
  stack.addEventListener('pointerup',e=>{
    if(!start||activeIdx<0)return;
    const idx=activeIdx;
    const a=toImage({clientX:start.x,clientY:start.y},idx),b=toImage(e,idx);
    start=null;activeSlot=null;activeIdx=-1;boxEl?.remove();boxEl=null;
    if(!a||!b)return;
    const x0=Math.round(Math.min(a.x,b.x)),x1=Math.round(Math.max(a.x,b.x));
    const y0=Math.round(Math.min(a.y,b.y)),y1=Math.round(Math.max(a.y,b.y));
    if(x1-x0<16||y1-y0<10){toast('That box is too small — drag a bigger box around the whole bubble.');return}
    const p=normalizePage(pages[idx]);
    pushUndo(p);
    const m={id:nextManualId--,box:[x0,y0,x1,y1],text:'',enabled:true,manual:true,flat:true};
    p.manuals.push(m);
    toggleAddBubble(false);
    drawBlocks();queue(0);
    const card=$('blk'+m.id);
    card?.scrollIntoView({block:'center'});
    card?.querySelector('textarea')?.focus();
    toast('Bubble added — running OCR…');
    ocrBlock(m,{silentEmpty:true});
  });
})();

async function ocrBlock(b,opts={}){
  const p=pages[cur];if(!p||!b||!b.box)return;
  try{
    status('Running OCR on bubble…',true);
    const r=await api('/api/ocr_box/'+p.id,{method:'POST',body:JSON.stringify({box:b.box})});
    const res=await r.json();
    status('');
    const txt=(res.text||'').trim();
    if(!txt){
      if(!opts.silentEmpty)toast('No text recognized in that box — type it manually.');
      return;
    }
    pushUndo(p);
    b.text=txt;
    b.orig_text=txt;
    b.translated=false;
    if(res.sfx_cat)b.sfx_cat=res.sfx_cat;
    p.origTextById=p.origTextById||{};
    p.origTextById[b.id]=txt;
    drawBlocks();queue(0);
    toast('OCR: '+txt.slice(0,50)+(txt.length>50?'…':''));
  }catch(err){
    status('');
    toast('OCR failed: '+err.message);
  }
}

// ---- reverting a bubble to its OCR text
function revertToOCR(id){
  const p=pages[cur];if(!p)return;
  normalizePage(p);
  const b=allBlocks(p).find(x=>x.id===id);
  if(!b)return;
  const korean=p.origTextById&&p.origTextById[id];
  const original=korean!==undefined?korean:b.orig_text;
  if(original===undefined){
    toast('No OCR text recorded for this bubble.');
    return;
  }
  pushUndo(p);  // snapshot BEFORE changing the text, so undo really reverts
  b.text=original;
  b.translated=false;drawBlocks();queue(0);toast('Reverted to OCR text.');
}

// ---- saving & downloading
function downloadBlob(blob,name){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=name;
  document.body.appendChild(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),4000);
}
function cbzPayload(){
  return JSON.stringify({font_id:fontId,settings:settings(),fmt:$('fmt').value,
    pages:pages.map(p=>{
      const o=payloadObj(p);
      return {id:p.id,blocks:p.scanned?o.blocks:[],extra_blocks:o.extra_blocks,deleted:o.deleted};
    })});
}
let saveBusy=false; // one save/download at a time, however impatient the clicking
async function saveOne(p){
  await ensureScanned(p);
  const r=await (await api('/api/save/'+p.id+'?fmt='+$('fmt').value,{method:'POST',body:payload(p)})).json();
  return r.path;
}
async function saveCurrent(){
  if(saveBusy)return;
  if(cur<0){toast('Open a page first.');return}
  saveBusy=true;
  try{status('Saving…',true);const path=await saveOne(pages[cur]);status('');toast('Saved: '+path,6000)}
  catch(err){status('');toast(err.message)}
  finally{saveBusy=false}
}
async function downloadCurrent(){
  if(saveBusy)return;
  if(cur<0){toast('Open a page first.');return}
  saveBusy=true;
  const p=pages[cur];
  try{
    status('Preparing download…',true);await ensureScanned(p);
    const fmt=$('fmt').value;
    const blob=await (await api('/api/render/'+p.id+'?fmt='+fmt,{method:'POST',body:payload(p)})).blob();
    status('');downloadBlob(blob,safeDownloadStem(p.name)+'_retyped.'+(fmt==='jpg'?'jpg':fmt==='webp'?'webp':fmt==='psd'?'psd':'png'));
    toast('Download started.');
  }catch(err){status('');toast(err.message)}
  finally{saveBusy=false}
}
function safeDownloadStem(name){
  return (name.split('/').pop().replace(/\.[^.]+$/,'')||'page').replace(/[^\w.\- ]/g,'_');
}
async function downloadCbz(){
  if(saveBusy)return;
  if(!pages.length){toast('Open some pages first.');return}
  saveBusy=true;
  try{
    status(`Building .cbz (${pages.length} pages)…`,true);setProgressIndet(true);
    const blob=await (await api('/api/save_cbz?download=1',{method:'POST',body:cbzPayload()})).blob();
    setProgressIndet(false);status('');
    const bookPage=pages.find(p=>p.bookName);
    downloadBlob(blob,safeDownloadStem(bookPage?bookPage.bookName:'glyphtoon')+'_retyped.cbz');toast('Download started.');
  }catch(err){setProgressIndet(false);status('');toast(err.message)}
  finally{saveBusy=false}
}
async function saveCbz(){
  if(saveBusy)return;
  if(!pages.length){toast('Open some pages first.');return}
  saveBusy=true;
  try{
    status(`Building .cbz (${pages.length} pages)…`,true);setProgressIndet(true);
    const r=await (await api('/api/save_cbz',{method:'POST',body:cbzPayload()})).json();
    setProgressIndet(false);status('');toast('Saved: '+r.path,8000)
  }catch(err){setProgressIndet(false);status('');toast(err.message)}
  finally{saveBusy=false}
}

// ---- backup / restore of all text edits (small JSON, no images inside)
function exportProject(){
  if(!pages.length){toast('Open some pages first.');return}
  const f=fonts.find(x=>x.id===fontId);
  const data={app:'GlyphToon',version:1,exportedAt:new Date().toISOString(),
    font:f?{name:f.name,style:f.style}:null,settings:settings(),fmt:$('fmt').value,
    pages:pages.map(p=>{
      normalizePage(p);
      return {name:p.name,
        blocks:(p.blocks||[]).map(b=>({box:b.box,text:b.text,enabled:b.enabled,reviewed:!!b.reviewed,orig_text:b.orig_text,sfx_cat:b.sfx_cat,sfx_style:b.sfx_style||'auto',sfx_tilt:b.sfx_tilt,sfx_outline:b.sfx_outline,sfx_shadow:b.sfx_shadow})),
        translated:p.translated,
        deletedBoxes:(p.deletedBoxes||[]).map(b=>b.slice()),
        manuals:p.manuals.map(m=>({box:m.box,text:m.text,enabled:m.enabled}))};
    })};
  downloadBlob(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),'glyphtoon-edits-backup.json');
  toast('Backup downloaded. Keep it with your comic folder.');
}
function boxMatch(a,b){
  if(!a||!b)return 0;
  const x0=Math.max(a[0],b[0]),y0=Math.max(a[1],b[1]),x1=Math.min(a[2],b[2]),y1=Math.min(a[3],b[3]);
  const inter=Math.max(0,x1-x0)*Math.max(0,y1-y0);
  const areaA=(a[2]-a[0])*(a[3]-a[1]),areaB=(b[2]-b[0])*(b[3]-b[1]);
  return inter/Math.max(1,Math.min(areaA,areaB));
}
// Which open page each backup entry belongs to: full name first, then file name, then position.
// A page is used once, and "same position" wins among equal names.
function matchBackupPages(saved){
  const base=n=>(n||'').split('/').pop(), used=new Set(), out=saved.map(()=>-1);
  [(p,sp)=>p.name===sp.name, (p,sp)=>base(p.name)===base(sp.name), null].forEach(same=>{
    saved.forEach((sp,i)=>{
      if(out[i]>=0)return;
      const ok=k=>!!pages[k]&&!used.has(k)&&(!same||same(pages[k],sp));
      const k=ok(i)?i:(same?pages.findIndex((_,k)=>ok(k)):-1);
      if(k>=0){out[i]=k;used.add(k)}
    });
  });
  return out;
}
async function restoreProject(data){
  if(!data||data.app!=='GlyphToon'||!Array.isArray(data.pages))throw new Error('That is not a GlyphToon edits backup.');
  let matched=0;
  if(data.font){
    const f=fonts.find(x=>x.name===data.font.name&&x.style===data.font.style);
    if(f){fontId=f.id;drawFonts()}
  }
  if(data.settings){
    const s=data.settings;
    if(s.size!=null)$('size').value=s.size; if(s.spacing!=null)$('spacing').value=s.spacing;
    if(s.bold!=null)$('bold').value=s.bold;
    if(s.color_mode)$('colorMode').value=s.color_mode; if(s.color)$('color').value=s.color;
    if('upper' in s)$('upper').checked=!!s.upper;
    $('vSize').textContent=$('size').value+'%';$('vSpacing').textContent=$('spacing').value+'%';$('vBold').textContent=$('bold').value;
  }
  if(data.fmt)$('fmt').value=data.fmt;
  const targets=matchBackupPages(data.pages);
  for(let i=0;i<data.pages.length;i++){
    const sp=data.pages[i], idx=targets[i];
    if(idx<0)continue;
    const p=normalizePage(pages[idx]);
    status(`Restoring ${idx+1}/${pages.length}…`,true);
    await ensureScanned(p);pushUndo(p);
    p.deletedBoxes=[];
    p.translated=!!sp.translated;
    (sp.blocks||[]).forEach(sb=>{
      let best=null,bestScore=0;
      (p.blocks||[]).forEach(b=>{const sc=boxMatch(sb.box,b.box);if(sc>bestScore){bestScore=sc;best=b}});
      if(best&&bestScore>0.4){
        best.text=sb.text;best.enabled=sb.enabled!==false;best.orig_text=sb.orig_text;
        if('sfx_cat' in sb)best.sfx_cat=sb.sfx_cat;
        if('sfx_style' in sb)best.sfx_style=sb.sfx_style||'auto';
        if('sfx_tilt' in sb)best.sfx_tilt=sb.sfx_tilt;
        if('sfx_outline' in sb)best.sfx_outline=sb.sfx_outline;
        if('sfx_shadow' in sb)best.sfx_shadow=sb.sfx_shadow;
        if('reviewed' in sb)best.reviewed=!!sb.reviewed;
      }
    });
    (sp.deletedBoxes||[]).forEach(box=>{
      let best=null,bestScore=0;
      (p.blocks||[]).forEach(b=>{const sc=boxMatch(box,b.box);if(sc>bestScore){bestScore=sc;best=b}});
      if(best&&bestScore>0.4&&!p.deletedIds.includes(best.id)){
        p.deletedIds.push(best.id);p.deletedBoxes.push(best.box.slice());
        p.blocks=p.blocks.filter(b=>b.id!==best.id);
      }
    });
    p.manuals=(sp.manuals||[]).map(m=>({id:nextManualId--,box:m.box,text:m.text||'',enabled:m.enabled!==false,manual:true,flat:true}));
    matched++;
  }
  status('');
  if(cur>=0){drawBlocks();queue(0)}
  savePrefs();
  toast(matched?`Restored edits on ${matched} page(s).`:'No matching pages found — open the same pages first, then restore.');
}
$('projUp').onchange=async e=>{
  const f=e.target.files[0];e.target.value='';if(!f)return;
  try{await restoreProject(JSON.parse(await f.text()))}
  catch(err){status('');toast('Restore failed: '+err.message)}
};
async function saveAll(){
  if(saveBusy)return;
  if(!pages.length){toast('Open some pages first.');return}
  saveBusy=true;
  let last='';
  try{
    for(let i=0;i<pages.length;i++){status(`Saving ${i+1}/${pages.length}…`,true);setProgress((i+1)/pages.length*100);last=await saveOne(pages[i]);drawPages()}
    setProgress(null);status('');toast(`Saved ${pages.length} pages. Last: ${last}`,7000)
  }catch(err){setProgress(null);status('');toast(err.message)}
  finally{saveBusy=false}
}

// ---- translation (Phase 1)
function trSettings(){
  return {
    provider:$('sTrProvider').value,
    base_url:$('sTrBaseUrl').value,
    model:$('sTrModel').value,
    api_key:$('sTrKey').value,
    source_lang:$('sTrSrc').value,
    target_lang:$('sTrTgt').value,
    style:$('sTrStyle').value,
    glossary:$('sTrGlossary').value,
    context_lines:$('sTrCtx').value===''?6:+$('sTrCtx').value,
    rpm_limit:$('sTrRpm').value===''?10:+$('sTrRpm').value,
  };
}
// Known services: picking one only fills the provider + base URL (the key still comes from you / an env var).
const TR_PRESETS=[
  {id:'gemini',label:'Google Gemini',provider:'gemini',url:'',hint:'Free key from Google AI Studio. Use the model id shown there.'},
  {id:'openai',label:'OpenAI',provider:'openai_compat',url:'https://api.openai.com/v1',hint:'Needs an OpenAI API key.'},
  {id:'anthropic',label:'Anthropic (Claude)',provider:'openai_compat',url:'https://api.anthropic.com/v1',hint:'Uses Anthropic\'s OpenAI-compatible endpoint; needs an Anthropic API key.'},
  {id:'openrouter',label:'OpenRouter',provider:'openai_compat',url:'https://openrouter.ai/api/v1',hint:'One key, many models; model ids look like vendor/model.'},
  {id:'groq',label:'Groq',provider:'openai_compat',url:'https://api.groq.com/openai/v1',hint:'Fast hosted open models; free tier is rate limited.'},
  {id:'deepseek',label:'DeepSeek',provider:'openai_compat',url:'https://api.deepseek.com/v1',hint:'Needs a DeepSeek API key.'},
  {id:'mistral',label:'Mistral',provider:'openai_compat',url:'https://api.mistral.ai/v1',hint:'Needs a Mistral API key.'},
  {id:'xai',label:'xAI (Grok)',provider:'openai_compat',url:'https://api.x.ai/v1',hint:'Needs an xAI API key.'},
  {id:'together',label:'Together AI',provider:'openai_compat',url:'https://api.together.xyz/v1',hint:'Needs a Together API key.'},
  {id:'ollama',label:'Ollama (this computer)',provider:'openai_compat',url:'http://127.0.0.1:11434/v1',hint:'Local and private. No key needed; model is the name from "ollama list".'},
  {id:'lmstudio',label:'LM Studio (this computer)',provider:'openai_compat',url:'http://127.0.0.1:1234/v1',hint:'Local and private. Start its local server first. No key needed.'},
  {id:'custom',label:'Custom OpenAI-compatible URL…',provider:'openai_compat',url:null,hint:'Any server that speaks /chat/completions. Enter its base URL below.'},
];
function trPresetFor(provider,url){
  if(provider==='gemini')return 'gemini';
  const u=(url||'').replace(/\/+$/,'');
  const m=TR_PRESETS.find(p=>p.url&&p.url.replace(/\/+$/,'')===u);
  return m?m.id:'custom';
}
function initTrPresets(){
  const sel=$('sTrPreset');if(!sel||sel.options.length)return;
  TR_PRESETS.forEach(p=>{const o=document.createElement('option');o.value=p.id;o.textContent=p.label;sel.appendChild(o)});
  sel.onchange=()=>{
    const p=TR_PRESETS.find(x=>x.id===sel.value);if(!p)return;
    $('sTrProvider').value=p.provider;
    if(p.url!==null&&p.provider!=='gemini')$('sTrBaseUrl').value=p.url;
    updateTrProviderUI();
  };
}
async function trLoadSettings(){
  try{
    const r=await (await api('/api/settings')).json();
    const s=r.settings||{};
    $('sTrProvider').value=s.translate_provider||'gemini';
    $('sTrModel').value=s.translate_model||'';
    $('sTrBaseUrl').value=s.translate_base_url||'http://127.0.0.1:11434/v1';
    trKeyCleared=false;
    $('sTrKey').value='';
    $('sTrKey').placeholder=s.translate_api_key_set?'Saved (leave blank to keep)':(s.translate_api_key_env?'Using env var':'Leave empty for local servers');
    $('btnClearTrKey').style.display=s.translate_api_key_set?'':'none';
    $('sTrSrc').value=s.translate_source_lang||'ko';
    $('sTrTgt').value=s.translate_target_lang||'en';
    $('sTrStyle').value=s.translate_style||'all_caps_comic';
    $('sTrGlossary').value=s.translate_glossary||'';
    $('sTrCtx').value=s.translate_context_lines!=null?s.translate_context_lines:6;
    $('sTrRpm').value=s.translate_rpm_limit!=null?s.translate_rpm_limit:10;
    updateTrProviderUI();
  }catch(e){}
}
function updateTrProviderUI(){
  initTrPresets();
  const pid=trPresetFor($('sTrProvider').value,$('sTrBaseUrl').value);
  if($('sTrPreset')){$('sTrPreset').value=pid;$('sTrPresetHint').textContent=(TR_PRESETS.find(x=>x.id===pid)||{}).hint||''}
  const isGemini=$('sTrProvider').value==='gemini';
  $('sTrBaseUrl').disabled=isGemini;
  if(isGemini)$('sTrBaseUrl').placeholder='(used by local provider only)';
}
$('sTrProvider').onchange=updateTrProviderUI;
$('sTrBaseUrl').oninput=updateTrProviderUI;
$('sTrShowOrig').onchange=e=>{document.body.classList.toggle('hide-orig',!e.target.checked);savePrefs()};
let trKeyCleared=false;
function clearTrKey(){
  trKeyCleared=true;
  $('sTrKey').value='';
  $('sTrKey').placeholder='Will be cleared on Save';
  $('btnClearTrKey').style.display='none';
}
async function testTrConnection(btnEl){
  const s=trSettings();
  const btn=btnEl||$('btnTrTest');
  const origTxt=btn.textContent;
  btn.textContent='Testing…';btn.disabled=true;
  try{
    const r=await (await api('/api/translate/test',{method:'POST',body:JSON.stringify({
      provider:s.provider,base_url:s.base_url,model:s.model,api_key:s.api_key
    })}));
    const res=await r.json();
    if(res.ok)toast(`Connection OK — ${res.model} (${res.latency_ms}ms)`,4000);
    else toast('Connection failed: '+(res.error||'unknown error'),6000);
  }catch(err){toast('Test failed: '+err.message,6000);}
  finally{btn.textContent=origTxt;btn.disabled=false;}
}
async function translatePage(){
  if(trPageRunning||trRunning){stopTranslating();return}   // the button doubles as Stop
  if(cur<0){toast('Open a page first.');return}
  const p=pages[cur];
  const btn=$('btnTrPage'),orig=btn.innerHTML;
  trPageRunning=true;trAbort=false;
  btn.classList.add('danger');btn.textContent='Stop translating';
  try{await ensureScanned(p,cur);drawBlocks();await translateSingle(p,cur)}
  catch(err){if(trAbort)toast('Translation stopped.')}
  finally{trPageRunning=false;trAbort=false;btn.classList.remove('danger');btn.innerHTML=orig}
}
async function translateSingle(p,i){
  if(trAbort)return;
  const enabled=allBlocks(p).filter(b=>b.enabled&&b.text&&b.text.trim());
  if(!enabled.length){toast('No enabled bubbles with text on this page.');return}
  // a half already filled in from the neighbouring page is not sent a second time
  const blocks=enabled.filter(b=>!(b.seamCopy&&b.translated));
  if(!blocks.length){p.translated=true;drawBlocks();return {applied:0,total:0}}
  const s=trSettings();
  const glossaryLines=(s.glossary||'').split('\n').map(l=>l.trim()).filter(l=>l);
  const glossaryParts=glossaryLines.map(l=>{
    const eq=l.indexOf('=');
    return eq>0?l.slice(0,eq).trim()+' = '+l.slice(eq+1).trim():l;
  });
  const glossaryText=glossaryParts.join('\n');
  try{
    status(`Translating ${p.name.split('/').pop()}…`,true);
    const prevContext=[];
    const ctxLimit=Math.max(0,s.context_lines|0);
    if(ctxLimit>0&&i>0){
      const prev=pages[i-1];
      if(prev&&prev.translated&&prev.blocks){
        for(const pb of prev.blocks){
          if(pb.enabled&&pb.orig_text&&pb.text&&pb.orig_text!==pb.text){
            prevContext.push([pb.orig_text,pb.text]);
          }
        }
      }
    }
    const body=JSON.stringify({blocks,prev_context:prevContext.slice(-ctxLimit),glossary:glossaryText});
    trCtl=new AbortController();
    const r=await api('/api/translate/'+p.id,{method:'POST',body,signal:trCtl.signal});
    const res=await r.json();
    const trans=res.translations||{};
    const sfxTags=res.sfx_tags||{};
    let applied=0;
    normalizePage(p);
    allBlocks(p).forEach(b=>{
      if(sfxTags[b.id]!==undefined)b.sfx_cat=sfxTags[b.id];
      if(trans[b.id]!==undefined){
        if(b.orig_text===undefined)b.orig_text=(p.origTextById&&p.origTextById[b.id])||b.text;
        b.text=trans[b.id];b.translated=true;b.seamCopy=false;b.reviewed=false;applied++;
        seamPartners(p,b).forEach(x=>{copyTranslation(b,x.block);x.page.stale=true;x.page.cleanStale=true});
      }
    });
    const missing=(res.missing||[]).length;
    p.translated=applied>0||blocks.length===0;  // a page with nothing translated stays retryable
    drawBlocks();queue(0);
    status('');
    toast(`Translated ${applied} bubble(s) on ${p.name.split('/').pop()}`+(missing?` — ${missing} bubble(s) came back untranslated and kept their original text`:''),missing?7000:4000);
    return {applied,total:blocks.length,usage:res.usage};
  }catch(err){
    status('');
    if(trAbort||err.name==='AbortError'||/stopped/i.test(err.message))throw err;  // Stop pressed: no error toast
    toast('Translation failed: '+err.message);throw err;
  }
}
function stopTranslating(){
  trAbort=true;
  try{trCtl&&trCtl.abort()}catch(e){}
  // also wake the server if it is sleeping between retries
  fetch('/api/translate/cancel',{method:'POST',body:'{}'}).catch(()=>{});
}
async function translateAllPages(){
  if(trRunning){stopTranslating();return}
  if(!pages.length){toast('Open some pages first.');return}
  const untr=pages.filter((p,idx)=>p.scanned&&!p.translated && allBlocks(p).some(b=>b.enabled&&b.text&&b.text.trim()));
  if(!untr.length){toast('No untranslated scanned pages.');return}
  trRunning=true;trAbort=false;
  const btn=$('btnTrAll');
  const origHtml=btn.innerHTML;
  btn.classList.add('danger');btn.textContent='Stop translating';
  setProgress(0);
  let done=0,failed=0,totalApplied=0;
  try{
    for(let i=0;i<pages.length;i++){
      if(trAbort)break;
      const p=pages[i];
      if(!p.scanned||p.translated)continue;
      if(!allBlocks(p).some(b=>b.enabled&&b.text&&b.text.trim()))continue;
      trProgress=done/untr.length*100;
      setProgress(trProgress);
      status(`Translating ${i+1}/${pages.length}: ${p.name.split('/').pop()}…`,true);
      try{
        const r=await translateSingle(p,i);
        done++;totalApplied+=(r&&r.applied)||0;
        if(i===cur)drawBlocks();
      }catch(err){
        if(!trAbort)failed++;   // one page failed: keep going
      }
    }
    status('');
    toast(trAbort?`Translation stopped (${done}/${untr.length} pages, ${totalApplied} bubbles).`:`Translated ${done} page(s), ${totalApplied} bubbles.`+(failed?` ${failed} page(s) failed.`:''),failed?8000:5000);
  }catch(err){status('');toast(err.message);}
  finally{
    trRunning=false;trAbort=false;
    btn.classList.remove('danger');btn.innerHTML=origHtml;
    setTimeout(()=>setProgress(null),350);
  }
}

// ---- settings
let appCfg={},modelStatus={},deviceStatus={},appPaths={},scanKeys=[];
const DET_SHORT={rapidocr:'RapidOCR',ctd:'CTD',ysgyolo:'YSGYolo',koharu:'Koharu'};
const REC_SHORT={rapidocr_v4:'PP-v4',ppocr_v5_en:'EN v5',ppocr_v5_ko:'KO v5',manga_ocr:'MangaOCR',vlm:'VLM'};
function updateOcrPill(){
  const d=DET_SHORT[appCfg.ocr_detector]||'RapidOCR', r=REC_SHORT[appCfg.ocr_recognizer]||'PP-v4';
  const hw=deviceStatus.active_short?` · ${deviceStatus.active_short}`:'';
  $('ocrPillTxt').textContent=`${d} · ${r}${hw}`;
}
async function loadAppSettings(){
  try{
    const r=await (await api('/api/settings')).json();
    appCfg=r.settings||{};modelStatus=r.models||{};deviceStatus=r.device||{};appPaths=r.paths||{};
    if(appCfg.default_fmt&&!loadPrefs().fmt)$('fmt').value=appCfg.default_fmt;
    if(appPaths.output){$('outPath').textContent='Saves go to '+appPaths.output;$('outPath').title=appPaths.output}
    scanKeys=r.scan_keys||[];
    $('sCleanMode').value=appCfg.inpaint_clean_mode||'auto';
    $('sCleanEngine').value=appCfg.inpaint_engine||'auto_hybrid';
    updateOcrPill();
    await trLoadSettings();
  }catch(e){}
}
async function openOutFolder(){
  try{await api('/api/open_folder',{method:'POST',body:'{}'});toast('Opened the save folder.')}
  catch(err){toast('Could not open folder: '+err.message)}
}
function setSettingsTab(t){
  $('tabOcr').classList.toggle('on',t==='ocr');$('tabGen').classList.toggle('on',t==='gen');$('tabTr').classList.toggle('on',t==='tr');
  $('paneOcr').style.display=t==='ocr'?'flex':'none';$('paneGen').style.display=t==='gen'?'flex':'none';$('paneTr').style.display=t==='tr'?'flex':'none';
}
function setBadge(el,ok,txt){el.className='badge '+(ok?'ok':'warn');el.textContent=txt}
function refreshSettingsUI(){
  const det=$('sDet').value,rec=$('sRec').value;
  $('boxYsg').style.display=det==='ysgyolo'?'flex':'none';
  $('boxVlm').style.display=rec==='vlm'?'flex':'none';
  const db=$('detBadge'),dh=$('detHint'),dbd=$('btnDlDet');
  dbd.style.display='none';
  if(det==='rapidocr'){setBadge(db,true,'Built-in');dh.textContent='Fast general text line detector bundled with GlyphToon.';}
  else if(det==='ctd'){
    const m=modelStatus.ctd||{};
    setBadge(db,!!m.ready,m.ready?`Ready (${m.size_mb} MB)`:`Not downloaded (${m.size_hint||'~90 MB'})`);
    dbd.style.display=m.ready?'none':'inline-block';
    dh.textContent='Dedicated comic/manhwa text detector. Auto-downloads on first scan if not downloaded now.';
  }else if(det==='ysgyolo'){
    const m=modelStatus.ysgyolo||{};
    setBadge(db,!!m.ready,m.ready?'Model found':'Model missing');
    dh.textContent='Detects speech bubbles while skipping SFX and watermarks. Provide a YOLO .onnx file path.';
  }
  const rb=$('recBadge'),rh=$('recHint'),rbd=$('btnDlRec');
  rbd.style.display='none';
  if(rec==='rapidocr_v4'){setBadge(rb,true,'Built-in');rh.textContent='Bundled PP-OCRv4 recognizer with word-level comic refinement.';}
  else if(rec==='ppocr_v5_en'||rec==='ppocr_v5_ko'){
    const m=modelStatus[rec]||{};
    setBadge(rb,!!m.ready,m.ready?`Ready (${m.size_mb} MB)`:`Not downloaded (${m.size_hint||'~10 MB'})`);
    rbd.style.display=m.ready?'none':'inline-block';
    rh.textContent=rec==='ppocr_v5_en'?'Trained on spaced English text; avoids comic space collapse and U/L errors.':'Korean Hangul recognizer for raw manhwa.';
  }else if(rec==='manga_ocr'){
    const m=modelStatus.manga_ocr||{};
    setBadge(rb,!!m.ready,m.ready?'Installed':'Not installed');
    rh.textContent='Best for vertical Japanese manga. Install inside your venv with: pip install manga-ocr';
  }else if(rec==='vlm'){
    setBadge(rb,true,'API');
    rh.textContent='Sends each detected line crop to a local/remote OpenAI-compatible Vision LLM (e.g. Ollama, LM Studio, PaddleOCR-VL).';
  }
  const dev=$('sDevice').value, devB=$('devBadge'), devH=$('devHint');
  if(dev==='cpu'){
    setBadge(devB,true,'CPU');
    devH.textContent='Forces CPU execution for all local ONNX / Manga-OCR models.';
  }else if(deviceStatus.gpu_available){
    setBadge(devB,true,`GPU (${deviceStatus.gpu_label})`);
    devH.textContent=`Using ${deviceStatus.gpu_provider} for ONNX OCR & detection, with automatic CPU fallback.`;
  }else{
    setBadge(devB,false,'CPU (no GPU provider)');
    devH.textContent='No ONNX GPU provider detected. On Windows, run: pip uninstall onnxruntime -y && pip install onnxruntime-directml (or onnxruntime-gpu for CUDA).';
  }

  // Cleaning engine badge (LaMa + MI-GAN availability)
  const eng=$('sCleanEngine').value, engB=$('engineBadge'), engH=$('engineHint');
  const lama=modelStatus.lama_onnx||{}, migan=modelStatus.migan_onnx||{};
  const anyNeural=!!(lama.ready||migan.ready);
  $('btnDlLama').style.display='none';
  if($('btnDlMigan'))$('btnDlMigan').style.display='none';
  if(eng==='opencv'){setBadge(engB,true,'OpenCV');engH.textContent='Flat fill only — fast, no model download.';}
  else if(eng==='lama_onnx'){
    if(lama.ready){setBadge(engB,true,`LaMa ready (${lama.size_mb} MB)`);engH.textContent='Neural inpainting via LaMa FP32 ONNX (falls back to MI-GAN → OpenCV).';}
    else{setBadge(engB,false,'LaMa not downloaded');engH.textContent=`Download LaMa (${lama.size_hint||'~208 MB'}) or MI-GAN (${migan.size_hint||'~28 MB'}) to enable neural inpainting.`;}
    $('btnDlLama').style.display=lama.ready?'none':'inline-block';
    if($('btnDlMigan'))$('btnDlMigan').style.display=migan.ready?'none':'inline-block';
  }else if(eng==='migan_onnx'){
    if(migan.ready){setBadge(engB,true,`MI-GAN ready (${migan.size_mb} MB)`);engH.textContent='Fast neural inpainting via MI-GAN ONNX (MIT, zero DFT ops).';}
    else{setBadge(engB,false,'MI-GAN not downloaded');engH.textContent=`Download MI-GAN (${migan.size_hint||'~28 MB'}) for fast, lightweight neural inpainting.`;}
    if($('btnDlMigan'))$('btnDlMigan').style.display=migan.ready?'none':'inline-block';
  }else{ // auto_hybrid
    if(lama.ready){setBadge(engB,true,'LaMa + OpenCV');engH.textContent='Uses LaMa for artwork (MI-GAN → OpenCV fallback), OpenCV for flat bubbles.';}
    else if(migan.ready){setBadge(engB,true,`MI-GAN + OpenCV`);engH.textContent='Uses MI-GAN for artwork, OpenCV for flat bubbles.';}
    else{setBadge(engB,true,'OpenCV (no neural model)');engH.textContent='Download LaMa (~208 MB) or MI-GAN (~28 MB) to enable neural cleaning over artwork.';}
    $('btnDlLama').style.display=lama.ready?'none':'inline-block';
    if($('btnDlMigan'))$('btnDlMigan').style.display=migan.ready?'none':'inline-block';
  }

  // Cleaning mode hint
  const cm=$('sCleanMode').value, ch=$('cleanHint');
  if(cm==='auto'){setBadge($('cleanBadge'),true,'Auto');ch.textContent='Flat fill for solid bubbles, neural for artwork.';}
  else if(cm==='flat'){setBadge($('cleanBadge'),true,'Flat');ch.textContent='OpenCV flat fill for every bubble.';}
  else if(cm==='neural'){setBadge($('cleanBadge'),anyNeural,'Neural');ch.textContent=anyNeural?'Neural inpainting (LaMa / MI-GAN) for every bubble.':'No neural model downloaded — falls back to OpenCV flat fill.';}
  else if(cm==='floating'){setBadge($('cleanBadge'),true,'Floating');ch.textContent='Original bubble art is kept; retyped text is placed beside each bubble.';}
}
async function openSettings(){
  await loadAppSettings();
  $('sDet').value=appCfg.ocr_detector||'rapidocr';
  $('sRec').value=appCfg.ocr_recognizer||'rapidocr_v4';
  $('sDevice').value=appCfg.ocr_device||'auto';
  $('sWordRefine').checked=appCfg.ocr_word_refine!==false;
  $('sCleanText').checked=appCfg.ocr_clean_text!==false;
  $('sAutocorrect').checked=appCfg.ocr_autocorrect===true;
  if($('sIncludeSfx'))$('sIncludeSfx').checked=appCfg.det_include_sfx===true;
  $('sMinScore').value=appCfg.ocr_min_score!=null?appCfg.ocr_min_score:0.45;
  $('vMinScore').textContent=(+$('sMinScore').value).toFixed(2);
  $('sYsgPath').value=appCfg.ysgyolo_path||'';
  $('sVlmUrl').value=appCfg.vlm_base_url||'http://127.0.0.1:11434/v1';
  $('sVlmModel').value=appCfg.vlm_model||'qwen2.5vl:7b';
  vlmKeyCleared=false;
  $('sVlmKey').value='';
  $('sVlmKey').placeholder=appCfg.vlm_api_key_set?'Saved (leave blank to keep)':(appCfg.vlm_api_key_env?'Using GLYPHT_VLM_API_KEY env var':'Leave empty for local servers');
  $('btnClearVlmKey').style.display=appCfg.vlm_api_key_set?'':'none';
  $('sStitchSeams').checked=appCfg.stitch_seams!==false;
  $('sDefFmt').value=appCfg.default_fmt||'png';
  $('sTrShowOrig').checked=loadPrefs().showOrig!==false;
  $('sCleanMode').value=appCfg.inpaint_clean_mode||'auto';
  $('sCleanEngine').value=appCfg.inpaint_engine||'auto_hybrid';
  $('pathsInfo').innerHTML=`Output: ${escapeHtml(appPaths.output||'')}<br>Fonts: ${escapeHtml(appPaths.fonts||'')}<br>Models: ${escapeHtml(appPaths.models||'')}<br>Settings: ${escapeHtml(appPaths.settings||'')}`;
  refreshSettingsUI();
  setSettingsTab('ocr');
  lastFocus=document.activeElement;openModalId='settingsModal';
  $('settingsModal').classList.add('open');
  $('sDet').focus();
}
let vlmKeyCleared=false;
function clearVlmKey(){
  vlmKeyCleared=true;
  $('sVlmKey').value='';
  $('sVlmKey').placeholder='Will be cleared on Save';
  $('btnClearVlmKey').style.display='none';
}
function closeSettings(){
  const was=$('settingsModal').classList.contains('open');
  $('settingsModal').classList.remove('open');
  if(was&&openModalId==='settingsModal'){openModalId=null;lastFocus?.focus?.()}
}
async function dlModel(key){
  status(`Downloading ${key}…`,true);
  toast(`Downloading ${key} model…`,6000);
  try{
    const r=await (await api('/api/models/download',{method:'POST',body:JSON.stringify({model:key})})).json();
    modelStatus=r.models||modelStatus;
    refreshSettingsUI();
    status('');toast(`${key} model ready.`);
  }catch(err){status('');toast('Download failed: '+err.message,6000)}
}
async function saveSettings(){
  const body={
    ocr_detector:$('sDet').value,
    ocr_recognizer:$('sRec').value,
    ocr_device:$('sDevice').value,
    ocr_word_refine:$('sWordRefine').checked,
    ocr_clean_text:$('sCleanText').checked,
    ocr_autocorrect:$('sAutocorrect').checked,
    det_include_sfx:$('sIncludeSfx')?$('sIncludeSfx').checked:false,
    ocr_min_score:+$('sMinScore').value,
    ysgyolo_path:$('sYsgPath').value.trim(),
    vlm_base_url:$('sVlmUrl').value.trim(),
    vlm_model:$('sVlmModel').value.trim(),
    vlm_api_key:$('sVlmKey').value.trim(),
    vlm_api_key_clear:vlmKeyCleared,
    stitch_seams:$('sStitchSeams').checked,
    default_fmt:$('sDefFmt').value,
    // Inpainting (Phase 2)
    inpaint_clean_mode:$('sCleanMode').value,
    inpaint_engine:$('sCleanEngine').value,
    // Translation settings
    translate_provider:$('sTrProvider').value,
    translate_base_url:$('sTrBaseUrl').value,
    translate_model:$('sTrModel').value.trim(),
    translate_api_key:$('sTrKey').value.trim(),
    translate_api_key_clear:trKeyCleared,
    translate_source_lang:$('sTrSrc').value,
    translate_target_lang:$('sTrTgt').value,
    translate_style:$('sTrStyle').value,
    translate_glossary:$('sTrGlossary').value,
    translate_context_lines:$('sTrCtx').value===''?6:+$('sTrCtx').value,
    translate_rpm_limit:$('sTrRpm').value===''?10:+$('sTrRpm').value,
  };
  const rescan=scanKeys.some(k=>k in body&&String(body[k])!==String(appCfg[k]??''));
  if(rescan&&pages.some(p=>p.scanned)&&!confirm('These settings change how text is read, so scanned pages must be scanned again. Text edits and translations on them will be discarded (use Backup edits first to keep them). Save anyway?'))return;
  try{
    const r=await (await api('/api/settings',{method:'POST',body:JSON.stringify(body)})).json();
    trKeyCleared=false;vlmKeyCleared=false;
    appCfg=r.settings;modelStatus=r.models;deviceStatus=r.device||deviceStatus;
    if(appCfg.default_fmt&&!loadPrefs().fmt)$('fmt').value=appCfg.default_fmt;
    updateOcrPill();
    closeSettings();
    if(r.ocr_changed){
      closeMaskEditor();
      pages.forEach((p,i)=>{
        dropPreviews(p);
        p.scanned=false;p.blocks=null;p.detected=false;p.detBoxes=null;p.translated=false;p.origTextById={};
        p.deletedIds=[];p.deletedBoxes=[];p.undoStack=[];p.redoStack=[];p.stale=true;updateSlotVisual(i);
      });
      drawPages();drawBlocks();drawBoxesAll();
      toast('Settings saved. Click Process Page or Process All to scan with the new settings.');
    }else{
      pages.forEach(p=>{p.stale=true;p.cleanStale=true});   // cleaning settings may have changed
      queue(0);
      toast('Settings saved.');
    }
  }catch(err){toast(err.message)}
}

applyPrefs();
setWorkMode(workMode,{silent:true});
updateNav();
loadFonts();
loadAppSettings();


// ---- manual mask brush: paint / erase the area that gets cleaned for one bubble
let maskEd=null;   // {i,p,b,cv,ctx,ring,brush,r,stroke,chain}
function maskStatus(res){
  const n=res.strokes||0;
  $('maskUndo').disabled=$('maskReset').disabled=!n;
  maskEd.b.strokes=n;
  $('maskTitle').textContent=`Mask · bubble #${maskEd.b.id+1}`+(n?` · ${n} stroke${n>1?'s':''}`:'');
}
function paintMaskOverlay(res){
  const m=maskEd;if(!m)return;
  m.ctx.clearRect(0,0,m.cv.width,m.cv.height);
  const img=new Image();
  img.onload=()=>{if(maskEd===m)m.ctx.drawImage(img,res.roi[0],res.roi[1])};
  img.src='data:image/png;base64,'+res.png;
  maskStatus(res);
}
async function openMaskEditor(b){
  if(cur<0)return;
  if(maskEd)closeMaskEditor();
  if(addBubble)toggleAddBubble(false);
  if(mode!=='orig')setMode('orig');
  const i=cur,p=pages[i],slot=$('slot-'+i);
  if(!slot)return;
  try{
    const res=await (await api(`/api/mask/${p.id}/${b.id}`)).json();
    const cv=document.createElement('canvas');cv.width=p.w;cv.height=p.h;cv.className='mask-cv';
    const ring=document.createElement('div');ring.className='mask-ring';
    slot.appendChild(cv);slot.appendChild(ring);slot.classList.add('masking');
    maskEd={i,p,b,cv,ctx:cv.getContext('2d'),ring,brush:'add',r:+$('maskSize').value,stroke:null,chain:Promise.resolve()};
    setMaskBrush('add');updateMaskRing();
    $('maskBar').classList.add('on');
    paintMaskOverlay(res);
    jump(b);
    attachMaskPointer(maskEd);
  }catch(err){toast('Could not open the mask: '+err.message)}
}
function setMaskBrush(m){
  if(!maskEd)return;
  maskEd.brush=m;
  $('maskAdd').classList.toggle('primary',m==='add');$('maskAdd').setAttribute('aria-pressed',m==='add');
  $('maskErase').classList.toggle('primary',m==='erase');$('maskErase').setAttribute('aria-pressed',m==='erase');
}
function updateMaskRing(){
  const m=maskEd;if(!m)return;
  m.r=+$('maskSize').value;$('vMaskSize').textContent=m.r;
  m.ring.style.aspectRatio='1';
  m.ring.style.width=(2*m.r/m.p.w*100)+'%';m.ring.style.height='auto';
}
function maskSend(body){
  const m=maskEd;if(!m)return;
  m.chain=m.chain.then(async()=>{
    try{
      const res=await (await api(`/api/mask/${m.p.id}/${m.b.id}`,{method:'POST',body:JSON.stringify(body)})).json();
      m.p.stale=true;
      if(maskEd===m)paintMaskOverlay(res);
    }catch(err){toast('Mask edit failed: '+err.message);if(maskEd===m)api(`/api/mask/${m.p.id}/${m.b.id}`).then(r=>r.json()).then(paintMaskOverlay).catch(()=>{})}
  });
}
function attachMaskPointer(m){
  const pt=e=>{
    const r=m.cv.getBoundingClientRect();
    return [Math.round((e.clientX-r.left)/r.width*m.p.w),Math.round((e.clientY-r.top)/r.height*m.p.h)];
  };
  const dot=(x,y)=>{
    m.ctx.save();
    m.ctx.globalCompositeOperation=m.stroke.mode==='erase'?'destination-out':'source-over';
    m.ctx.fillStyle='rgba(255,40,60,.6)';
    m.ctx.beginPath();m.ctx.arc(x,y,m.stroke.radius,0,6.2832);m.ctx.fill();m.ctx.restore();
  };
  const seg=(a,b)=>{ // fill the gap between two pointer samples with round dabs
    const d=Math.hypot(b[0]-a[0],b[1]-a[1]),step=Math.max(1,m.stroke.radius/2);
    for(let t=step;t<d;t+=step)dot(a[0]+(b[0]-a[0])*t/d,a[1]+(b[1]-a[1])*t/d);
    dot(b[0],b[1]);
  };
  m.cv.addEventListener('pointerdown',e=>{
    if(e.button!==0)return;
    e.preventDefault();
    try{m.cv.setPointerCapture(e.pointerId)}catch(_){}
    const q=pt(e);
    m.stroke={mode:m.brush,radius:m.r,points:[q]};dot(q[0],q[1]);
  });
  m.cv.addEventListener('pointermove',e=>{
    const r=m.cv.getBoundingClientRect();
    m.ring.style.display='block';
    m.ring.style.left=(e.clientX-r.left)/r.width*100+'%';m.ring.style.top=(e.clientY-r.top)/r.height*100+'%';
    if(!m.stroke)return;
    const q=pt(e),last=m.stroke.points[m.stroke.points.length-1];
    if(Math.hypot(q[0]-last[0],q[1]-last[1])<Math.max(1,m.stroke.radius/4))return;
    m.stroke.points.push(q);seg(last,q);
  });
  const end=e=>{
    if(!m.stroke)return;
    const s=m.stroke;m.stroke=null;
    maskSend({op:'stroke',mode:s.mode,radius:s.radius,points:s.points});
  };
  m.cv.addEventListener('pointerup',end);
  m.cv.addEventListener('pointercancel',end);
  m.cv.addEventListener('pointerleave',()=>{if(!m.stroke)m.ring.style.display='none'});
}
function closeMaskEditor(){
  const m=maskEd;if(!m)return;
  maskEd=null;
  m.cv.remove();m.ring.remove();
  $('slot-'+m.i)?.classList.remove('masking');
  $('maskBar').classList.remove('on');
  m.chain.then(()=>{
    if(m.p.stale&&pages[cur]===m.p)queue(0);   // re-render once, with the new mask
    if(pages[cur]===m.p)drawBlocks();
  });
}
$('maskAdd').onclick=()=>setMaskBrush('add');
$('maskErase').onclick=()=>setMaskBrush('erase');
$('maskSize').oninput=updateMaskRing;
$('maskUndo').onclick=()=>maskSend({op:'undo'});
$('maskReset').onclick=()=>maskSend({op:'reset'});
$('maskDone').onclick=closeMaskEditor;


// ---- pipeline stages (Detect -> Scan -> Translate -> Inpaint) and work mode
function setWorkMode(m,{silent=false}={}){
  workMode=m==='font'?'font':'scanlation';
  document.body.classList.toggle('mode-font',workMode==='font');
  $('wmScan').classList.toggle('on',workMode==='scanlation');$('wmScan').setAttribute('aria-pressed',workMode==='scanlation');
  $('wmFont').classList.toggle('on',workMode==='font');$('wmFont').setAttribute('aria-pressed',workMode==='font');
  $('nInpaint').textContent=workMode==='font'?'3':'4';
  savePrefs();
  if(!silent)toast(workMode==='font'?'Font Changer: keeps the original words, no translation step.':'Scanlation: detect, read, translate, clean and retype.',3500);
}
function updateStageUI(){
  const p=cur>=0?pages[cur]:null;
  const set=(id,v)=>{const e=$(id);if(e)e.classList.toggle('done',!!v)};
  set('stDetect',p&&(p.detected||p.scanned));
  set('stScan',p&&p.scanned);
  set('btnTrPage',p&&p.translated);
  set('stInpaint',p&&p.cleanUrl&&!p.cleanStale);
}
async function stageDetect(){
  if(cur<0){toast('Open a page first.');return}
  const i=cur,p=pages[i];
  if(p.scanned){setMode('orig');toast('Already detected and scanned. Showing the boxes; Re-scan starts over.');return}
  try{
    status('Detecting text…',true);
    const r=await (await api('/api/detect/'+p.id,{method:'POST',body:JSON.stringify({force:false})})).json();
    p.detBoxes=r.boxes;p.detected=true;
    status('');setMode('orig');drawBoxesFor(i);updateStageUI();
    toast(`Detected ${r.boxes.length} text box${r.boxes.length===1?'':'es'} (not read yet — press Scan).`);
  }catch(err){status('');toast('Detect failed: '+err.message)}
}
async function stageScan(){
  if(cur<0){toast('Open a page first.');return}
  const i=cur,p=pages[i];
  if(p.scanned){setMode('orig');toast('Already scanned. Re-scan starts over.');return}
  try{
    await ensureScanned(p,i);
    status('');drawPages();drawBlocks();setMode('orig');drawBoxesFor(i);updateStageUI();
    toast(`Read ${p.blocks.length} bubble${p.blocks.length===1?'':'s'}.`);
  }catch(err){status('');toast('Scan failed: '+err.message)}
}
async function stageInpaint({stay=false}={}){
  if(cur<0){toast('Open a page first.');return}
  if(fontId==null){toast('Pick a font first.');return}
  const i=cur,p=pages[i];
  try{
    await ensureScanned(p,i);drawPages();drawBlocks();
    status('Inpainting…',true);
    const blob=await (await api('/api/render/'+p.id+'?fmt=jpg&stage=clean',{method:'POST',body:payload(p,i)})).blob();
    if(!pages.includes(p)){status('');return}
    const old=p.cleanUrl;p.cleanUrl=URL.createObjectURL(blob);p.cleanStale=false;
    if(old)URL.revokeObjectURL(old);
    status('');
    if(!stay&&mode!=='clean')setMode('clean');else updateSlotVisual(i);
    updateStageUI();
    if(!stay)toast('Old text removed. Switch to Result to see the retyped page.');
  }catch(err){status('');toast('Inpaint failed: '+err.message)}
}
