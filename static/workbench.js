
(()=>{
const root=document.getElementById('workbench');if(!root)return;
const task=Number(root.dataset.task),datasetId=root.dataset.dataset,steps=[...document.querySelectorAll('.step')];let step=0,currentExperiment=Number(root.dataset.exp)||0;
const $=(s)=>document.querySelector(s);
const hints=[['Изучение данных','Посмотрите распределения, пропуски и связи факторов с целевой переменной.'],['Факторы и гипотезы','Выберите признаки, определите их типы и запишите гипотезу.'],['Создание модели','Разбейте выборку, обучите модель и сохраните эксперимент в SQLite.'],['Оценка качества','Сравните MAE, RMSE и R² на тестовых данных и проверьте остатки.'],['Интерпретация','Изучите коэффициенты, выполните прогноз и экспортируйте результаты.']];
function showStep(i){step=Math.min(4,Math.max(0,i));steps.forEach((el,j)=>{el.classList.toggle('active',j===step);el.setAttribute('aria-selected',j===step?'true':'false')});document.querySelectorAll('.tab-panel').forEach((el,j)=>el.classList.toggle('active',j===step));$('#step-guide-title').textContent=hints[step][0];$('#step-guide-text').textContent=hints[step][1];$('#step-count').textContent=`0${step+1} / 05`;$('#progress-line-fill').style.width=`${(step+1)*20}%`;$('#bottom-indicator').textContent=`Этап ${step+1} из 5`;$('#prev-step').disabled=step===0;$('#next-step').disabled=step===4;window.scrollTo({top:0,behavior:'smooth'});if(step===0&&!loadedAnalysis)loadAnalysis();if(step>=3&&currentExperiment)loadExperiment();if(step===4){loadRecords();loadLog();}}
steps.forEach((el,i)=>el.addEventListener('click',()=>showStep(i)));$('#prev-step').addEventListener('click',()=>showStep(step-1));$('#next-step').addEventListener('click',()=>showStep(step+1));
function selectedFeatures(){return [...document.querySelectorAll('input[name=feature]:checked')].map(x=>x.value)}function updateFactorCount(){$('#factor-count').textContent=selectedFeatures().length}document.querySelectorAll('input[name=feature]').forEach(el=>el.addEventListener('change',updateFactorCount));$('#choose-all').addEventListener('click',()=>{document.querySelectorAll('input[name=feature]').forEach(el=>el.checked=true);updateFactorCount()});$('#choose-none').addEventListener('click',()=>{document.querySelectorAll('input[name=feature]').forEach(el=>el.checked=false);updateFactorCount()});
$('#algorithm').addEventListener('change',()=>{$('#alpha-wrap').style.display=$('#algorithm').value==='Ridge'?'block':'none'});
function updateSplit(){const t=+$('#test-size').value,v=0,n=100-t;$('#test-label').textContent=t+'%';$('#train-percent').textContent=n+'%';$('#val-percent').textContent='0%';$('#test-percent').textContent=t+'%';$('#split-train').style.width=n+'%';$('#split-val').style.width='0%';$('#split-test').style.width=t+'%'}$('#test-size').addEventListener('input',updateSplit);updateSplit();
let loadedAnalysis=false, analysisRequest=null, analysisNeedsRefresh=false;
async function loadAnalysis(){
 if(!datasetId){$('#data-preview').innerHTML='<div class="empty">Сначала импортируйте совместимый датасет.</div>';return;}
 if(analysisRequest){analysisNeedsRefresh=true;return analysisRequest;}
 $('#data-preview').innerHTML='<p class="muted">Загрузка ИАД из выбранного датасета…</p>';
 analysisRequest=(async()=>{try{
  const factor=$('#analysis-factor').value;
  const res=await fetch(`/api/analysis/${task}?dataset_id=${encodeURIComponent(datasetId)}&factor=${encodeURIComponent(factor)}`,{headers:{'Accept':'application/json'}});
  const body=await res.json();if(!res.ok)throw Error(body.error||`Ошибка чтения (${res.status})`);
  $('#target-histogram').innerHTML=barChart(body.histogram,{color:'#567ce5'});
  $('#missing-chart').innerHTML=barChart(body.missing,{color:'#8c82df',decimals:0});
  $('#relationship-chart').innerHTML=barChart(body.relationship,{color:'#37b9a8',decimals:1});
  $('#data-preview').innerHTML=renderTable(body.preview,14);loadedAnalysis=true;
 }catch(err){$('#data-preview').innerHTML=`<div class="empty">Не удалось загрузить ИАД: ${escapeHtml(err.message)}</div>`;toast('Не удалось загрузить анализ: '+err.message);}
 finally{analysisRequest=null;if(analysisNeedsRefresh){analysisNeedsRefresh=false;loadAnalysis();}}})();return analysisRequest;
}
$('#refresh-analysis').addEventListener('click',loadAnalysis);$('#analysis-factor').addEventListener('change',loadAnalysis);
$('#train-button').addEventListener('click',async()=>{const features=selectedFeatures();if(!features.length)return toast('Выберите хотя бы один фактор');const btn=$('#train-button'),out=$('#train-feedback');btn.disabled=true;btn.textContent='◌ Обучение и запись в SQLite…';out.className='training-feedback';out.textContent='Идёт разделение пациентов, преобразование признаков, обучение и сохранение результата. Не закрывайте эту вкладку.';try{const metrics=[...document.querySelectorAll('input[name=reg-metric]:checked')].map(x=>x.value);if(!metrics.length)return toast('Выберите хотя бы одну метрику');const payload={features,metrics,algorithm:$('#algorithm').value,alpha:Number($('#alpha').value),seed:Number($('#seed').value),test_fraction:Number($('#test-size').value)/100,val_fraction:0,hypothesis:$('#hypothesis').value,...processingChoices()};const res=await fetch(`/api/train/${task}?dataset_id=${encodeURIComponent(datasetId)}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const data=await res.json();if(!res.ok)throw Error(data.error||'Ошибка обучения');currentExperiment=data.id;out.innerHTML=`<b>✓ Эксперимент №${data.id} сохранён</b><br>${metrics.map(m=>`${m}: ${fmt(({MAE:data.metrics.test.mae,RMSE:data.metrics.test.rmse,R2:data.metrics.test.r2})[m])}`).join(' · ')}.<br>Разбиение: обучение ${data.counts.train} записей, тест ${data.counts.test}.`; toast('Эксперимент №'+data.id+' сохранён в базе данных!');document.getElementById('preview-processing')?.click();for(const el of document.querySelectorAll('.exp-select')){el.insertAdjacentHTML('afterbegin',`<option value="${data.id}">№${data.id} · ${escapeHtml(payload.algorithm)} · новый</option>`);el.value=String(data.id)}setTimeout(()=>showStep(3),600);}catch(err){out.className='training-feedback error';out.textContent='Не удалось обучить: '+err.message;toast('Ошибка: '+err.message)}finally{btn.disabled=false;btn.textContent='▶ Обучить модель'}});
for(const el of document.querySelectorAll('.exp-select'))el.addEventListener('change',()=>{currentExperiment=Number(el.value);loadExperiment()});$('#refresh-exp').addEventListener('click',loadExperiment);
function metricsCard(label,value,note){return `<div class="metric-item"><small>${label}</small><strong>${value===null?'—':fmt(value,3)}</strong><span>${note}</span></div>`}
async function loadExperiment(){if(!currentExperiment){$('#evaluation-metrics').innerHTML='<div class="empty">Сначала обучите модель.</div>';return;}try{const res=await fetch('/api/experiment/'+currentExperiment);const data=await res.json();if(!res.ok)throw Error(data.error||'Ошибка');const test=data.metrics.find(x=>x.split==='test'),validation=data.metrics.find(x=>x.split==='validation');const model=data.model||{};$('#saved-model-details').innerHTML=`<div class="model-summary-grid"><div><small>Название модели</small><b>${escapeHtml(model.name||'Линейная регрессия')}</b></div><div><small>Алгоритм</small><b>${escapeHtml(model.algorithm||data.algorithm||'—')}</b></div><div><small>Тип задачи</small><b>${escapeHtml(model.task_type_name||'Линейная регрессия')}</b></div><div><small>Версия scikit-learn</small><b>${escapeHtml(model.sklearn_version||'—')}</b></div><div><small>Дата эксперимента</small><b>${escapeHtml(data.created||'—')}</b></div></div><div class="hypothesis-result"><small>Исследовательская гипотеза</small><p>${escapeHtml(data.hypothesis||'Гипотеза не была указана при обучении.')}</p></div><div class="muted">Факторы модели: ${data.features.map(escapeHtml).join(', ')}</div>`;$('#evaluation-metrics').innerHTML=test?['mae','rmse','r2'].filter(k=>test[k]!==undefined).map(k=>metricsCard(({mae:'MAE',rmse:'RMSE',r2:'R²'})[k]+' · ТЕСТ',test[k],`Базовая: ${fmt(test['baseline_'+k],2)} · Пациентов: ${test.n_patients}`)).join(''):'<div class="empty">Нет оценок теста</div>';$('#predicted-chart').innerHTML=scatterChart(data.predictions);const residuals=data.predictions.map(x=>x.actual-x.predicted).filter(Number.isFinite);if(residuals.length){let min=Math.min(...residuals),max=Math.max(...residuals);if(min===max)max=min+1;const bins=15,counts=Array(bins).fill(0);residuals.forEach(x=>counts[Math.min(bins-1,Math.floor((x-min)/(max-min)*bins))]++);$('#residual-chart').innerHTML=barChart(counts.map((x,i)=>({label:(min+(max-min)*i/bins).toFixed(1),value:x})),{color:'#8d82e1'})}else $('#residual-chart').innerHTML='<div class="empty">Нет данных</div>';
const sorted=[...data.coefficients].sort((a,b)=>Math.abs(b.coefficient)-Math.abs(a.coefficient)).slice(0,12);$('#coefficients-chart').innerHTML=barChart(sorted.map(x=>({label:x.feature.replace('categorical__','').replace('numeric__','').slice(0,18),value:Math.abs(x.coefficient)})),{color:'#36bda7',decimals:2});$('#export-link').href='/export/'+currentExperiment;$('#export-link').removeAttribute('aria-disabled');loadSavedSplit();}catch(err){toast('Не удалось загрузить эксперимент: '+err.message)}}
let savedSplitPage=1;
async function loadSavedSplit(){if(!currentExperiment){$('#saved-split-summary').textContent='Сначала обучите модель.';$('#saved-split-table').innerHTML='';return;}const split=$('#saved-split').value;try{const res=await fetch(`/api/task-experiment/${currentExperiment}/samples?split=${split}&page=${savedSplitPage}&per_page=25`);const data=await res.json();if(!res.ok)throw Error(data.error||'Не удалось загрузить выборку');$('#saved-split-summary').textContent=`${split==='train'?'Обучающая':'Тестовая'} выборка: ${data.count.toLocaleString('ru-RU')} записей · страница ${data.page} из ${data.pages}`;$('#saved-split-table').innerHTML=renderTable(data.rows,25);$('#saved-page').textContent=`Страница ${data.page} из ${data.pages}`;$('#saved-prev').disabled=data.page<=1;$('#saved-next').disabled=data.page>=data.pages;$('#saved-split-export').href=`/api/task-experiment/${currentExperiment}/samples.csv?split=${split}`;}catch(e){$('#saved-split-summary').textContent=e.message;$('#saved-split-table').innerHTML='';}}
$('#saved-split')?.addEventListener('change',()=>{savedSplitPage=1;loadSavedSplit()});$('#saved-prev')?.addEventListener('click',()=>{savedSplitPage=Math.max(1,savedSplitPage-1);loadSavedSplit()});$('#saved-next')?.addEventListener('click',()=>{savedSplitPage++;loadSavedSplit()});
let recordsLoaded=false;async function loadRecords(){if(recordsLoaded)return;try{const res=await fetch(`/api/records/${task}`);const values=await res.json();$('#encounter').innerHTML='<option value="">Выберите ID</option>'+values.map(x=>`<option value="${escapeHtml(x)}">${escapeHtml(x)}</option>`).join('');recordsLoaded=true;}catch(e){toast('Ошибка загрузки ID')}}
$('#predict-button').addEventListener('click',async()=>{if(!currentExperiment)return toast('Сначала обучите модель');const encounter_id=$('#encounter').value;if(!encounter_id)return toast('Выберите госпитализацию');const res=await fetch('/api/predict/'+currentExperiment,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({encounter_id})}),data=await res.json();if(!res.ok)return toast(data.error||'Ошибка прогноза');const units=task===1?'дней':'исследований';$('#predict-output').innerHTML=`<div class="prediction-box"><small>Прогноз для ID ${escapeHtml(encounter_id)}</small><b>${data.rounded} ${units}</b><span>Исходное значение: ${fmt(data.prediction,3)} · Факт: ${fmt(data.actual,0)}</span></div>`;toast('Прогноз рассчитан по сохранённой модели')});
async function loadLog(){try{const res=await fetch('/api/log'),data=await res.json();$('#event-log').innerHTML=renderTable(data,15)}catch(e){}}

// Interactive factor chart carousel and Pearson correlation heatmap.
let factorVisuals = [], carouselIndex = 0;
const graphLabel = {
  age:'Возрастная группа', gender:'Пол', admission_type_id:'Тип поступления',
  admission_source_id:'Источник поступления', medical_specialty:'Специальность врача',
  diag_1:'Основной диагноз',diag_2:'Вторичный диагноз',diag_3:'Дополнительный диагноз',
  number_outpatient:'Амбулаторные обращения',number_emergency:'Экстренные обращения',
  number_inpatient:'Предыдущие госпитализации',time_in_hospital:'Длительность госпитализации',
  num_lab_procedures:'Лабораторные исследования'
};
const factorName=k=>graphLabel[k]||k;
const graphNum=n=>Number(n).toLocaleString('ru-RU',{maximumFractionDigits:2});
const graphRange=(a,b)=>a===b?[a-1,b+1]:[a,b];
function factorScatter(f){
  const pts=(f.points||[]).filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y));
  if(!pts.length)return '<div class="empty">Нет числовых значений для построения</div>';
  const W=740,H=350,l=64,r=28,t=25,b=60;
  const [xmin,xmax]=graphRange(Math.min(...pts.map(p=>p.x)),Math.max(...pts.map(p=>p.x)));
  const [ymin,ymax]=graphRange(Math.min(...pts.map(p=>p.y)),Math.max(...pts.map(p=>p.y)));
  const px=x=>l+(x-xmin)/(xmax-xmin)*(W-l-r);
  const py=y=>H-b-(y-ymin)/(ymax-ymin)*(H-t-b);
  let out=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Диаграмма рассеяния ${escapeHtml(f.name)}">`;
  for(let i=0;i<=4;i++){
    const y=t+i*(H-t-b)/4, val=ymax-i*(ymax-ymin)/4;
    out+=`<line x1="${l}" y1="${y}" x2="${W-r}" y2="${y}" stroke="#e8eff9"/>`;
    out+=`<text x="${l-10}" y="${y+4}" text-anchor="end" fill="#74839d" font-size="12">${graphNum(val)}</text>`;
  }
  for(let i=0;i<=4;i++){
    const x=l+i*(W-l-r)/4;
    out+=`<text x="${x}" y="${H-b+20}" text-anchor="middle" fill="#74839d" font-size="12">${graphNum(xmin+i*(xmax-xmin)/4)}</text>`;
  }
  out+=pts.map(p=>`<circle cx="${px(p.x).toFixed(2)}" cy="${py(p.y).toFixed(2)}" r="2.5" fill="#6287ec" fill-opacity=".22"><title>X: ${graphNum(p.x)}; Y: ${graphNum(p.y)}</title></circle>`).join('');
  const means=(f.means||[]).filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y)).sort((a,b)=>a.x-b.x);
  if(means.length){out+=`<polyline points="${means.map(p=>`${px(p.x)},${py(p.y)}`).join(' ')}" fill="none" stroke="#0caa98" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>`;
    out+=means.map(p=>`<circle cx="${px(p.x)}" cy="${py(p.y)}" r="4" fill="#0caa98"><title>Среднее Y: ${graphNum(p.y)}, n=${p.count}</title></circle>`).join('');}
  out+=`<text x="${W/2}" y="${H-7}" font-size="13" text-anchor="middle" fill="#647893">${escapeHtml(factorName(f.name))}</text>`;
  return out+'</svg>';
}
function factorBars(f){
  const rows=f.values||[];if(!rows.length)return '<div class="empty">Нет данных</div>';
  const W=740,H=350,l=62,r=22,t=24,b=95,n=rows.length;
  const mn=Math.min(0,...rows.map(x=>x.value)),mx=Math.max(1,...rows.map(x=>x.value));
  const py=y=>H-b-(y-mn)/(mx-mn)*(H-t-b);
  const bw=(W-l-r)/n,rectW=Math.max(7,bw*.7);
  let out=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Среднее целевой переменной по категориям">`;
  for(let i=0;i<=4;i++){
    const y=t+(H-t-b)*i/4;
    out+=`<line x1="${l}" x2="${W-r}" y1="${y}" y2="${y}" stroke="#e8eff9"/><text x="${l-8}" y="${y+5}" text-anchor="end" font-size="12" fill="#74839d">${graphNum(mx-(mx-mn)*i/4)}</text>`;
  }
  rows.forEach((p,i)=>{
    const x=l+i*bw+(bw-rectW)/2,y=py(p.value),h=Math.max(1,py(0)-y);
    out+=`<rect x="${x}" y="${y}" width="${rectW}" height="${h}" rx="4" fill="#6287ec"><title>${escapeHtml(p.label)}: среднее ${graphNum(p.value)}, n=${p.count}</title></rect>`;
    const lab=String(p.label).slice(0,15);
    out+=`<text transform="translate(${x+rectW/2},${H-b+13}) rotate(-43)" font-size="11" text-anchor="end" fill="#647893">${escapeHtml(lab)}</text>`;
  });
  return out+'</svg>';
}
function showFactor(index){
  if(!factorVisuals.length)return;
  carouselIndex=(index+factorVisuals.length)%factorVisuals.length;
  const f=factorVisuals[carouselIndex];
  $('#factor-chart').innerHTML=f.kind==='numeric'?factorScatter(f):factorBars(f);
  $('#factor-title').textContent=factorName(f.name);
  $('#factor-subtitle').textContent=f.kind==='numeric'?'Точки — госпитализации; бирюзовая линия — средние значения по X':'Среднее значение целевой переменной в каждой из наиболее частых категорий';
  $('#factor-pagination').textContent=`${carouselIndex+1} / ${factorVisuals.length}`;
  $('#factor-selector').value=String(carouselIndex);
  $('#factor-stat').textContent=`${f.n.toLocaleString('ru-RU')} наблюдений` + (f.kind==='numeric'&&f.correlation!==null?` · Пирсон r = ${f.correlation}`:'');
  $('#analysis-factor').value=f.name;
}
function heatColor(v){
  if(v===null)return '#e7ecf4';
  const q=Math.min(1,Math.abs(v));
  return v>=0?`rgb(${Math.round(244-143*q)},${Math.round(248-97*q)},${Math.round(253-35*q)})`:
              `rgb(${Math.round(252-20*q)},${Math.round(246-129*q)},${Math.round(247-119*q)})`;
}
function showCorrelation(matrix){
  const cols=matrix.columns,values=matrix.values;
  const W=740, cell=105,left=200,top=118;
  const width=left+cols.length*cell+20,height=top+cols.length*cell+18;
  let out=`<svg viewBox="0 0 ${width} ${height}" style="min-width:580px" role="img" aria-label="Корреляционная матрица Пирсона">`;
  cols.forEach((col,i)=>{
    out+=`<text x="${left+i*cell+cell/2}" y="${top-13}" text-anchor="start" font-size="12" fill="#526785" transform="rotate(-48 ${left+i*cell+cell/2} ${top-13})">${escapeHtml(col)}</text>`;
    out+=`<text x="${left-12}" y="${top+i*cell+cell/2+4}" text-anchor="end" font-size="12" fill="#526785">${escapeHtml(col)}</text>`;
    cols.forEach((_,j)=>{
      const v=values[i][j],x=left+j*cell,y=top+i*cell;
      out+=`<rect x="${x+2}" y="${y+2}" rx="8" width="${cell-4}" height="${cell-4}" fill="${heatColor(v)}"><title>${escapeHtml(col)} / ${escapeHtml(cols[j])}: ${v===null?'нет данных':v}</title></rect>`;
      out+=`<text x="${x+cell/2}" y="${y+cell/2+5}" text-anchor="middle" font-size="17" font-weight="700" fill="#183451">${v===null?'—':Number(v).toFixed(2)}</text>`;
    });
  });
  $('#correlation-chart').innerHTML=out+'</svg>';
}
async function loadVisualizations(){
  const panel=$('#relationship-chart')?.closest('.panel');
  if(!panel||$('#factor-carousel'))return;
  panel.insertAdjacentHTML('afterend',`
  <div class="panel" id="factor-carousel">
    <div class="panel-header"><div><h3>Карусель графиков по факторам</h3><p class="muted">Графики строятся по реальному CSV для задачи №${task}.</p></div><span class="pill">X → Y</span></div>
    <div class="factor-carousel-controls"><button type="button" class="btn outline" id="factor-prev" aria-label="Предыдущий фактор">←</button>
      <select id="factor-selector" class="select compact" aria-label="Выбрать фактор"></select>
      <button type="button" class="btn outline" id="factor-next" aria-label="Следующий фактор">→</button>
      <strong id="factor-pagination">—</strong></div>
    <div class="factor-carousel-heading"><div><h3 id="factor-title">Загрузка…</h3><p class="muted" id="factor-subtitle"></p></div><span class="pill" id="factor-stat"></span></div>
    <div class="plot" id="factor-chart"><div class="empty">Подготовка графиков…</div></div>
    <p class="caption">Числовые: диаграмма рассеяния (до 900 наблюдений) и средние по значениям X. Категориальные: среднее Y для 12 наиболее частых групп. Используется целевая переменная текущей задачи.</p>
  </div>
  <div class="panel" id="correlation-panel">
    <div class="panel-header"><div><h3>Корреляционная матрица</h3><p class="muted">Коэффициент Пирсона между числовыми факторами и целевой переменной.</p></div><span class="pill">r от −1 до +1</span></div>
    <div class="correlation-scroll" id="correlation-chart"><div class="empty">Вычисление корреляций…</div></div>
    <div class="corr-legend"><span>−1 · обратная связь</span><span>0 · нет линейной связи</span><span>+1 · прямая связь</span></div>
    <p class="caption">Категориальные коды, включая пол, диагнозы, тип поступления и возрастные интервалы, исключены: их числовое кодирование не означает количественную шкалу. Корреляция не доказывает причинно-следственную связь.</p>
  </div>`);
  $('#factor-prev').addEventListener('click',()=>showFactor(carouselIndex-1));
  $('#factor-next').addEventListener('click',()=>showFactor(carouselIndex+1));
  $('#factor-selector').addEventListener('change',e=>showFactor(Number(e.target.value)));
  try{
    if(!datasetId)throw Error('Сначала импортируйте исходный CSV на главной странице.');
    const response=await fetch(`/api/visualizations/${task}?dataset_id=${encodeURIComponent(datasetId)}`,{headers:{'Accept':'application/json'}});
    const data=await response.json();if(!response.ok)throw Error(data.error||`Не удалось построить графики (${response.status})`);
    factorVisuals=data.factors;
    $('#factor-selector').innerHTML=factorVisuals.map((f,i)=>`<option value="${i}">${escapeHtml(factorName(f.name))} (${escapeHtml(f.name)})</option>`).join('');
    showFactor(0);showCorrelation(data.correlation);
  }catch(e){$('#factor-chart').innerHTML=`<div class="empty">${escapeHtml(e.message)}</div>`;$('#correlation-chart').innerHTML=`<div class="empty">${escapeHtml(e.message)}</div>`;}
}
function processingChoices(){
  const encoding={},scaling={};
  document.querySelectorAll('.encoding-method').forEach(el=>{if(el.closest('.processing-factor').querySelector('input[name=feature]').checked)encoding[el.dataset.feature]=el.value});
  document.querySelectorAll('.scaling-method').forEach(el=>{if(el.closest('.processing-factor').querySelector('input[name=feature]').checked)scaling[el.dataset.feature]=el.value});
  return {encoding,scaling};
}
function previewTable(columns,rows,isObjects){
  const headers=columns.map(c=>`<th>${escapeHtml(String(c))}</th>`).join('');
  const lines=rows.map(row=>`<tr>${columns.map((c,i)=>`<td>${escapeHtml(String(isObjects?(row[c]??'—'):(row[i]??'—')))}</td>`).join('')}</tr>`).join('');
  return `<div class="table-wrap"><table class="data-table processing-table"><thead><tr>${headers}</tr></thead><tbody>${lines}</tbody></table></div>`;
}
const previewButton=$('#preview-processing');
if(previewButton)previewButton.addEventListener('click',async()=>{
  const holder=$('#processing-preview'),features=selectedFeatures();
  if(!features.length)return toast('Выбери хотя бы один фактор');
  previewButton.disabled=true;holder.innerHTML='<div class="empty">Обработка обучающей выборки…</div>';
  try{
    const payload={features,...processingChoices(),seed:Number($('#seed').value),test_fraction:Number($('#test-size').value)/100,val_fraction:Number($('#val-size').value)/100};
    const res=await fetch(`/api/preprocessing-preview/${task}?dataset_id=${encodeURIComponent(datasetId)}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const data=await res.json();if(!res.ok)throw Error(data.error||'Ошибка предпросмотра');
    holder.innerHTML=`<p class="muted">${escapeHtml(data.message)} Обучающих строк: <b>${data.train_rows}</b>. После обработки: <b>${data.total_columns}</b> столбцов; показаны первые ${data.transformed_columns.length}.</p>
    <h4>Исходные данные (до)</h4>${previewTable(data.original_columns,data.original_rows,true)}
    <h4>Преобразованные значения (после)</h4>${previewTable(data.transformed_columns,data.transformed_rows,false)}`;
    toast('Предобработка выполнена: показаны исходные и преобразованные значения');
  }catch(e){holder.innerHTML=`<div class="empty">${escapeHtml(e.message)}</div>`;toast('Ошибка: '+e.message)}
  finally{previewButton.disabled=false;}
});
loadVisualizations();

showStep(0);
})();
