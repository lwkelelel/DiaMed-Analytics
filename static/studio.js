(()=>{
'use strict';
const $=s=>document.querySelector(s), root=$('#studio'); if(!root)return;
const state={columns:[],targetOptions:{regression:[],classification:[]},datasetId:root.dataset.dataset||'',experimentId:null,taskType:'regression',metrics:[],imbalance:null,sampleLoaded:false,selectedFeatures:[]};
let datasetLoadToken=0,previewRequestToken=0;

// Обработчик замены регистрируется сразу после инициализации DOM, отдельно от
// остальной логики конструктора: ошибка в другом виджете не должна отключать кнопку.
const replaceInput=$('#replace-dataset-file');
const replaceButton=$('#replace-dataset');
const replaceStatus=$('#dataset-summary');
if(replaceInput&&replaceButton&&replaceStatus){
 replaceInput.addEventListener('change',()=>{
  const f=replaceInput.files?.[0];
  if(f)replaceStatus.textContent=`Выбран файл: ${f.name} (${(f.size/1024/1024).toFixed(2)} МБ). Нажмите «Обновить этот датасет».`;
 });
 replaceButton.addEventListener('click',async()=>{
  const file=replaceInput.files?.[0];
  const datasetId=$('#studio-dataset')?.value||state.datasetId;
  if(!file){replaceStatus.textContent='Сначала выберите CSV-файл в поле выше.';replaceInput.focus();return;}
  if(!datasetId){replaceStatus.textContent='Сначала выберите датасет.';return;}
  if(!file.name.toLowerCase().endsWith('.csv')){replaceStatus.textContent='Выберите файл с расширением .csv.';return;}
  if(!window.confirm('Заменить содержимое выбранного датасета? Действие доступно только до создания экспериментов.'))return;
  state.datasetId=datasetId;
  const form=new FormData();form.append('csv_file',file,file.name);
  replaceButton.disabled=true;replaceButton.textContent='Загрузка CSV…';
  replaceStatus.textContent='Загружаю CSV и обновляю записи датасета…';
  try{
   const d=await api(`/api/studio/dataset/${encodeURIComponent(datasetId)}/replace`,{method:'POST',body:form});
   replaceStatus.textContent=`${d.message||'Содержимое датасета обновлено.'} ${d.rows} строк, ${d.columns} столбцов.`;
   replaceInput.value='';
   const updatedOption = Array.from(datasetSelector.options).find(option => option.value === datasetId);
   if (updatedOption) updatedOption.dataset.userUploaded = '1';
   updateDatasetDeleteButton();
   await loadDataset();
  }catch(e){
   console.error('Ошибка замены CSV:',e);
   replaceStatus.textContent=`Не удалось заменить CSV: ${e.message}`;
  }finally{
   replaceButton.disabled=false;replaceButton.textContent='Обновить этот датасет';
  }
 });
}
const datasetSelector = $('#studio-dataset');
const deleteDatasetButton = $('#delete-dataset');
function updateDatasetDeleteButton() {
 deleteDatasetButton.hidden = datasetSelector.selectedOptions[0]?.dataset.userUploaded !== '1';
}
datasetSelector.addEventListener('change', updateDatasetDeleteButton);
updateDatasetDeleteButton();
deleteDatasetButton.addEventListener('click', async () => {
 const option = datasetSelector.selectedOptions[0];
 if (!option || !window.confirm(`Удалить из списка ${option.textContent.trim()}? Связанные эксперименты сохранятся.`)) return;
 const status = $('#dataset-delete-status');
 deleteDatasetButton.disabled = true;
 datasetSelector.disabled = true;
 status.textContent = 'Удаление датасета…';
 try {
  const result = await api(`/api/studio/dataset/${encodeURIComponent(option.value)}/delete`, {method:'POST'});
  if (!result.ok || String(result.dataset_id) !== option.value) {
   throw Error('Сервер не подтвердил удаление выбранного датасета.');
  }
  option.remove();
  for (const id of ['dataset-columns','dataset-preview','data-analysis']) $('#'+id).replaceChildren();
  $('#dataset-summary').textContent = datasetSelector.value ? 'Загрузка структуры датасета…' : 'Загрузите CSV или выберите готовый датасет.';
  datasetSelector.dispatchEvent(new Event('change'));
  status.textContent = result.message;
 } catch (error) {
  status.textContent = `Не удалось удалить датасет: ${error.message}`;
 } finally {
  datasetSelector.disabled = false;
  deleteDatasetButton.disabled = false;
 }
});
const escapeHtml=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const metricOptions={regression:[['MSE','MSE — средняя квадратичная ошибка'],['MAE','MAE — средняя абсолютная ошибка'],['RMSE','RMSE — корень из MSE'],['R2','R² — коэффициент детерминации']],classification:[['Accuracy','Accuracy — доля правильных ответов'],['Precision','Precision — точность положительных прогнозов'],['Recall','Recall — полнота положительного класса'],['F1','F1 — баланс Precision и Recall'],['ROC-AUC','ROC-AUC — площадь под ROC-кривой']]};
async function api(url,options={}){const r=await fetch(url,options);const contentType=r.headers.get('content-type')||'';let d;if(contentType.includes('application/json')){try{d=await r.json();}catch(_){throw Error(`Сервер вернул повреждённый JSON (HTTP ${r.status}).`);}}else{const body=(await r.text()).slice(0,240).replace(/\s+/g,' ').trim();console.error('Ожидался JSON от API:',url,r.status,body);throw Error(`Сервер вернул не JSON, а HTML/текст (HTTP ${r.status}). Проверьте журнал Flask. ${body?`Ответ: ${body}`:''}`);}if(!r.ok)throw Error(d?.error||d?.message||`Ошибка запроса (HTTP ${r.status})`);return d;}
function checkedFeatures(){const live=[...document.querySelectorAll('#studio-factors .studio-factor:checked')].map(x=>x.value);state.selectedFeatures=live;return live;}
function studioPreviewTable(columns,rows,objectRows=true){
 const head=columns.map(c=>`<th>${escapeHtml(c)}</th>`).join('');
 const body=rows.map(row=>`<tr>${columns.map((c,i)=>`<td>${escapeHtml(String(objectRows?(row[c]??'—'):(row[i]??'—')))}</td>`).join('')}</tr>`).join('');
 return `<div class="table-wrap"><table class="data-table processing-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}
async function previewStudioPreprocessing(){
 const button=$('#studio-preview-processing'),holder=$('#studio-processing-preview');
 const requestToken=++previewRequestToken;
 const features=checkedFeatures(),target=$('#target-column').value;
 if(!state.datasetId||!target){button.disabled=false;holder.innerHTML='<div class="empty">Сначала выберите датасет и целевую переменную.</div>';return;}
 if(!features.length){button.disabled=false;holder.innerHTML='<div class="empty">Выберите хотя бы один фактор на этапе «Факторы и гипотезы».</div>';return;}
 button.disabled=true;holder.innerHTML='<div class="empty">Выполняется предобработка обучающей выборки…</div>';
 try{
  const payload={dataset_id:Number(state.datasetId),task_type:state.taskType,target,features,encoding:selectedEncoding(),scaling:document.querySelector('#studio-scaling').value,
   test_fraction:Number($('#test-fraction').value)/100,val_fraction:Number($('#val-fraction').value)/100,seed:Number($('#seed').value)};
  const d=await api('/api/studio/preprocessing-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(requestToken!==previewRequestToken)return;
  const counts=`Обучение: ${d.train_rows.toLocaleString('ru-RU')} ${d.validation_rows?`· Валидация: ${d.validation_rows.toLocaleString('ru-RU')}`:''} · Тест: ${d.test_rows.toLocaleString('ru-RU')}`;
  holder.innerHTML=`<p class="muted">${escapeHtml(d.message)} ${escapeHtml(counts)}. После обработки: <b>${d.total_columns}</b> столбцов; показаны первые ${d.transformed_columns.length}.</p>
   ${d.target_mapping&&Object.keys(d.target_mapping).length?`<p class="muted">Кодирование цели: ${Object.entries(d.target_mapping).map(([k,v])=>`${escapeHtml(k)} → ${v}`).join('; ')}</p>`:''}
   <h4>Исходные данные (до)</h4>${studioPreviewTable(d.original_columns,d.original_rows,true)}
   <h4>Преобразованные значения (после)</h4>${studioPreviewTable(d.transformed_columns,d.transformed_rows,false)}`;
 }catch(e){if(requestToken===previewRequestToken)holder.innerHTML=`<div class="empty">${escapeHtml(e.message)}</div>`;}
 finally{if(requestToken===previewRequestToken)button.disabled=false;}
}
function refreshCount(){const n=checkedFeatures().length;$('#factor-count').textContent=`Выбрано: ${n} / 200`;document.querySelectorAll('.studio-factor').forEach(x=>x.disabled=!x.checked&&n>=200);}
function renderMetrics(){
 const options=metricOptions[state.taskType];
 const auto=$('#auto-metrics').checked;
 const recommended=state.taskType==='regression'?['MAE','RMSE']:(state.imbalance?.recommended_metrics||[]);
 const selected=auto?recommended:state.metrics.filter(m=>options.some(([code])=>code===m));
 state.metrics=selected;
 $('#metric-select').innerHTML=options.map(([code,label])=>`<label class="metric-choice"><input type="checkbox" value="${code}" ${selected.includes(code)?'checked':''} ${auto?'disabled':''}><span title="${({'MAE':'Средняя абсолютная ошибка в единицах Y. Меньше — лучше; отдельные большие ошибки влияют линейно.','RMSE':'Корень из MSE в исходных единицах Y; сильнее реагирует на большие ошибки и выбросы.','R2':'Доля вариации Y, объяснённая моделью; ближе к 1 — лучше.','Accuracy':'Доля верных прогнозов; может вводить в заблуждение при дисбалансе.','Precision':'Среди прогнозов класса 1 какая доля действительно относится к классу 1.','Recall':'Какую долю реальных объектов класса 1 модель обнаружила.','F1':'Гармоническое среднее Precision и Recall.','ROC-AUC':'Качество ранжирования классов по вероятностям; не зависит от одного порога.'})[code]||label}">${label}</span></label>`).join('');
 $('#metric-select').querySelectorAll('input').forEach(x=>x.addEventListener('change',()=>state.metrics=[...$('#metric-select').querySelectorAll('input:checked')].map(y=>y.value)));
 $('#metric-recommendation').textContent=state.taskType==='classification'?(state.imbalance?.recommendation||'Выберите метрики классификации; доступны Accuracy, Precision, Recall, F1 и ROC-AUC.'):'MAE показывает среднюю абсолютную ошибку, а RMSE сильнее учитывает крупные промахи. Обе метрики выражены в единицах цели.';
}
function renderFactors(){
 const currentlyChecked=[...document.querySelectorAll('#studio-factors .studio-factor:checked')].map(x=>x.value);
 const selected=new Set([...state.selectedFeatures,...currentlyChecked]);
 const encodings=new Map([...document.querySelectorAll('.factor-encoding')].map(select=>[select.dataset.factor,select.value]));
 const target=$('#target-column').value;
 const excluded=state.targetOptions.excluded_factors?.[target]||[];
 const cols=state.columns.filter(c=>c.name!==target&&!excluded.includes(c.name));
 const validNames=new Set(cols.map(c=>c.name));
 state.selectedFeatures=[...selected].filter(name=>validNames.has(name)).slice(0,200);
 const selectedNames=new Set(state.selectedFeatures);
 const cats=cols.filter(c=>c.kind==='categorical'),nums=cols.filter(c=>c.kind!=='categorical');
 const card=c=>`<label class="factor"><input class="studio-factor" type="checkbox" value="${escapeHtml(c.name)}" ${selectedNames.has(c.name)?'checked':''}><span class="factor-check">✓</span><span class="factor-main"><b>${escapeHtml(c.name)}</b><small>${c.kind==='numeric'?'Числовой':'Категориальный'} · пропуски ${c.missing}% · уникальных ${c.unique}</small>${c.kind==='categorical'?`<select class="factor-encoding" data-factor="${escapeHtml(c.name)}" title="One-Hot: отдельный бинарный столбец для каждой категории. Ordinal: категории получают целочисленные коды; подходит только при осмысленном порядке. Target Encoding: категория заменяется статистикой целевой переменной с кросс-фиттингом."><option value="One-Hot">One-Hot</option><option value="Ordinal">Ordinal</option><option value="Target Encoding">Target Encoding</option></select>`:''}</span></label>`;
 $('#studio-factors').innerHTML=`${excluded.some(name=>state.columns.some(c=>c.name===name))?`<p class="muted">Исключены факторы, раскрывающие цель: ${excluded.map(escapeHtml).join(', ')}.</p>`:''}<div class="factor-category"><h4>Категориальные признаки (${cats.length})</h4><div class="factor-grid">${cats.map(card).join('')||'<div class="empty">Нет категориальных признаков</div>'}</div></div><div class="factor-category"><h4>Числовые признаки (${nums.length})</h4><div class="factor-grid">${nums.map(card).join('')||'<div class="empty">Нет числовых признаков</div>'}</div></div>`;
 document.querySelectorAll('.factor-encoding').forEach(select=>{if(encodings.has(select.dataset.factor))select.value=encodings.get(select.dataset.factor);});
 document.querySelectorAll('.studio-factor').forEach(x=>x.addEventListener('change',()=>{state.selectedFeatures=checkedFeatures();refreshCount();}));refreshCount();
}
function selectedEncoding(){const out={};document.querySelectorAll('.factor-encoding').forEach(x=>{if(document.querySelector(`.studio-factor[value="${CSS.escape(x.dataset.factor)}"]`)?.checked)out[x.dataset.factor]=x.value;});return out;}
async function loadTargetOptions(token=datasetLoadToken){const d=await api(`/api/studio/target-options/${state.datasetId}`);if(token!==datasetLoadToken)return;state.targetOptions=d;state.columns=d.columns;updateTargetList();}

function updateTargetList(){const list=state.targetOptions[state.taskType]||[];const previous=$('#target-column').value;$('#target-column').innerHTML=list.map(c=>`<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('');$('#target-column').insertAdjacentHTML('afterbegin',list.length?'<option value="">Выберите целевой признак</option>':'<option value="">Нет подходящих целевых признаков</option>');if(list.includes(previous))$('#target-column').value=previous;
 $('#model-description').textContent=state.taskType==='classification'?'Модель: логистическая регрессия (LogisticRegression), class_weight=balanced. Она выдаёт вероятность класса 1, после чего применяется порог классификации.':'Модель: линейная регрессия (LinearRegression). Она прогнозирует числовое значение целевого признака.';
 $('#target-help').textContent=state.taskType==='classification'?'Доступны категориальные признаки со значениями 0 и 1.':'Линейная регрессия доступна для числовых признаков. Категориальные столбцы и бинарные метки исключены из списка Y.';
 const unavailable=state.columns.filter(c=>!list.includes(c.name)).map(c=>c.name);
 $('#excluded-columns').textContent=unavailable.length?'Недоступны как цель для этой задачи: '+unavailable.join(', '):'';
 $('#excluded-columns').hidden=!unavailable.length;renderFactors();if(state.taskType==='classification'){ $('#threshold-settings').hidden=false;$('#regression-metric-help').hidden=true;renderMetrics();checkImbalance();}else{$('#threshold-settings').hidden=true;$('#regression-metric-help').hidden=false;state.imbalance=null;$('#imbalance-panel').hidden=true;renderMetrics();}}
let imbalanceRequest=0;
async function checkImbalance(){const request=++imbalanceRequest;const target=$('#target-column').value;$('#imbalance-panel').hidden=true;state.imbalance=null;if(!target){renderMetrics();return;}try{const d=await api('/api/studio/imbalance',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:Number(state.datasetId),target})});if(request!==imbalanceRequest||state.taskType!=='classification')return;state.imbalance=d.imbalance;$('#imbalance-panel').hidden=false;$('#imbalance-panel').innerHTML=`<b>Проверка дисбаланса классов</b><p>Кодирование цели: ${Object.entries(d.target_mapping||{}).map(([label,value])=>`${escapeHtml(label)} → ${value}`).join('; ')}</p><p>Класс 0: ${d.imbalance.counts['0'].toLocaleString('ru-RU')} · Класс 1: ${d.imbalance.counts['1'].toLocaleString('ru-RU')}</p><p>Отношение большинства к меньшинству: ${d.imbalance.ratio}:1 · доля меньшего класса: ${d.imbalance.minority_share}%</p><strong>${d.imbalance.imbalanced?'Обнаружен дисбаланс (отношение ≥ 1,5:1).':'Существенный дисбаланс не обнаружен.'}</strong><p>${escapeHtml(d.imbalance.recommendation||'')}</p>`;renderMetrics();}catch(e){if(request!==imbalanceRequest||state.taskType!=='classification')return;$('#imbalance-panel').hidden=false;$('#imbalance-panel').textContent=e.message;}}
function histogramSvg(item){const bins=item.histogram||[];if(!bins.length)return '<p class="chart-empty">Нет данных для гистограммы</p>';const max=Math.max(1,...bins.map(x=>x.count));const w=520,h=190,left=34,bottom=34,top=12,plotH=h-top-bottom,barW=(w-left-12)/bins.length;return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Гистограмма ${escapeHtml(item.name)}"><line x1="${left}" y1="${top}" x2="${left}" y2="${h-bottom}" stroke="#9aa9bd"/><line x1="${left}" y1="${h-bottom}" x2="${w-8}" y2="${h-bottom}" stroke="#9aa9bd"/>${bins.map((b,i)=>{const bh=b.count/max*plotH,x=left+i*barW+2;return `<rect x="${x}" y="${h-bottom-bh}" width="${Math.max(2,barW-4)}" height="${bh}" rx="3" fill="#6485df"><title>${escapeHtml(b.label)}: ${b.count}</title></rect>`}).join('')}<text x="${left}" y="${h-10}" font-size="10" fill="#718099">${escapeHtml(String(item.min??''))}</text><text x="${w-10}" y="${h-10}" text-anchor="end" font-size="10" fill="#718099">${escapeHtml(String(item.max??''))}</text></svg>`;}
function categorySvg(item){const entries=Object.entries(item.top_values||{}).slice(0,8);if(!entries.length)return '<p class="chart-empty">Нет категорий для отображения</p>';const max=Math.max(1,...entries.map(x=>x[1]));return `<div class="category-bars">${entries.map(([name,count])=>`<div class="category-bar-row"><span title="${escapeHtml(name)}">${escapeHtml(name)}</span><div><i style="width:${count/max*100}%"></i></div><b>${count}</b></div>`).join('')}</div>`;}
function correlationSvg(correlation){const names=correlation?.columns||[],values=correlation?.values||[];if(!names.length)return '<p class="chart-empty">Недостаточно числовых факторов</p>';const cell=Math.max(30,Math.min(48,500/names.length)),left=130,top=12,w=left+cell*names.length+8,h=top+cell*names.length+8;return `<div class="correlation-scroll"><svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Матрица корреляций">${names.map((name,i)=>`<text x="${left-8}" y="${top+i*cell+cell*.62}" text-anchor="end" font-size="${names.length>7?9:10}" fill="#60738e">${escapeHtml(name.length>18?name.slice(0,16)+'…':name)}</text>`).join('')}${values.map((row,i)=>row.map((v,j)=>{const value=Number(v)||0;const opacity=Math.abs(value);const fill=value>=0?`rgba(66,103,217,${.12+opacity*.78})`:`rgba(224,112,112,${.12+opacity*.78})`;return `<rect x="${left+j*cell}" y="${top+i*cell}" width="${cell-2}" height="${cell-2}" rx="3" fill="${fill}"><title>${escapeHtml(names[i])} × ${escapeHtml(names[j])}: ${v??'нет данных'}</title></rect><text x="${left+j*cell+cell/2}" y="${top+i*cell+cell*.62}" text-anchor="middle" font-size="9" fill="${opacity>.55?'white':'#34445d'}">${v===null?'—':Number(v).toFixed(2)}</text>`}).join('')).join('')}</svg></div>`;}
function renderDataAnalysis(d){const nums=d.summaries.filter(x=>x.kind==='numeric').slice(0,6),cats=d.summaries.filter(x=>x.kind==='categorical').slice(0,4);$('#data-analysis').innerHTML=`<div class="analysis-intro">Графики построены по загруженному датасету. Для наглядности показаны до 6 числовых и до 4 категориальных признаков; корреляционная матрица ограничена 10 числовыми признаками.</div><div class="analysis-chart-grid">${nums.map(x=>`<article class="analysis-chart-card"><div class="analysis-chart-title"><b>Распределение: ${escapeHtml(x.name)}</b><small>Гистограмма · ${x.unique} уникальных значений</small></div>${histogramSvg(x)}</article>`).join('')||'<div class="analysis-chart-card">Нет числовых признаков для гистограмм</div>'}${cats.map(x=>`<article class="analysis-chart-card"><div class="analysis-chart-title"><b>Частоты: ${escapeHtml(x.name)}</b><small>Наиболее частые категории</small></div>${categorySvg(x)}</article>`).join('')}</div><article class="analysis-chart-card correlation-card"><div class="analysis-chart-title"><b>Корреляционная матрица числовых признаков</b><small>Коэффициент Пирсона: от −1 до +1</small></div>${correlationSvg(d.correlation)}</article>`;}
function updateSavedExperiments(experiments){
 const selector=$('#saved-experiment');
 selector.innerHTML='<option value="">Выберите эксперимент</option>';
 for(const e of experiments)selector.add(new Option(`№${e.id} · ${e.target_column} · ${e.created_at}`,e.id));
 selector.value=state.experimentId||experiments[0]?.id||'';
 state.experimentId=Number(selector.value)||null;
 if(!state.experimentId){$('#saved-model').textContent='';$('#sample-table').innerHTML='';$('#sample-pagination').innerHTML='';$('#sample-summary').textContent='Для этого датасета ещё нет сохранённых выборок.';$('#save-sample').disabled=true;}
}
async function loadDataset(){const token=++datasetLoadToken;state.datasetId=$('#studio-dataset').value;if(!state.datasetId){$('#dataset-summary').textContent='Сначала импортируйте CSV на главной странице.';return;}try{const d=await api(`/api/studio/dataset/${state.datasetId}`);if(token!==datasetLoadToken)return;updateSavedExperiments(d.experiments);$('#dataset-summary').innerHTML=`<b>${escapeHtml(d.dataset.name)}</b> · ${d.dataset.rows.toLocaleString('ru-RU')} строк · ${d.columns.length} факторов. Типы данных проверены по фактическим значениям.${(d.type_warnings||[]).map(w=>`<div class="notice warning" style="margin-top:10px">${escapeHtml(w.message)}</div>`).join('')}`;
 const columnRows=(items)=>items.map(c=>`<tr><td>${escapeHtml(c.name)}</td><td>${c.missing}%</td><td>${c.unique}</td><td><select class="column-type-select" size="1" data-column="${escapeHtml(c.name)}"><option value="categorical" ${c.kind==='categorical'?'selected':''}>Категориальный</option><option value="numeric" ${c.kind==='numeric'?'selected':''}>Числовой</option></select></td></tr>`).join('');
 $('#dataset-columns').innerHTML=`<div class="column-groups"><div><h4>Категориальные признаки</h4><table><thead><tr><th>Столбец</th><th>Пропуски</th><th>Уникальных</th><th>Тип данных</th></tr></thead><tbody>${columnRows(d.columns.filter(c=>c.kind==='categorical'))}</tbody></table></div><div><h4>Числовые признаки</h4><table><thead><tr><th>Столбец</th><th>Пропуски</th><th>Уникальных</th><th>Тип данных</th></tr></thead><tbody>${columnRows(d.columns.filter(c=>c.kind==='numeric'))}</tbody></table></div></div><p class="help-text">Тип данных задаёт способ предобработки. Факторы и цель выбираются на следующем этапе.</p>`;
 document.querySelectorAll('.column-type-select').forEach(sel=>sel.addEventListener('change',async()=>{sel.disabled=true;try{const result=await api(`/api/studio/dataset/${state.datasetId}/column-type`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({column:sel.dataset.column,data_type:sel.value})});if(result.warning)alert(result.message);await loadDataset();}catch(e){alert(e.message);}finally{sel.disabled=false;}}));
 renderDataAnalysis(d);
 const cols=Object.keys(d.preview[0]||{});$('#dataset-preview').innerHTML=`<p class="muted studio-note">Предпросмотр первых ${d.preview.length} строк из CSV</p><table><thead><tr>${cols.map(c=>`<th>${escapeHtml(c)}</th>`).join('')}</tr></thead><tbody>${d.preview.map(row=>`<tr>${cols.map(c=>`<td>${escapeHtml(row[c]??'—')}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
 await loadTargetOptions(token);}catch(e){if(token===datasetLoadToken)$('#dataset-summary').textContent=e.message;}}
function updateSplit(){
 const hasValidation=state.taskType==='classification';
 for(const id of ['validation-field','validation-share','split-val'])$('#'+id).hidden=!hasValidation;
 const t=Number($('#test-fraction').value),v=hasValidation?Number($('#val-fraction').value):0,tr=100-t-v;if(tr<=0)return;$('#split-train').style.width=tr+'%';$('#split-val').style.width=v+'%';$('#split-test').style.width=t+'%';$('#train-share').textContent=tr+'%';$('#val-share').textContent=v+'%';$('#test-share').textContent=t+'%';}
function factorScatter(points,xLabel){
 const rows=(points||[]).filter(p=>Number.isFinite(Number(p.x))&&Number.isFinite(Number(p.y)));
 if(!rows.length)return '<div class="empty">Нет числового фактора для диаграммы рассеяния. Выберите хотя бы один числовой фактор X.</div>';
 const sampled=rows.length>900?rows.filter((_,i)=>i%Math.ceil(rows.length/900)===0).slice(0,900):rows;
 let xmin=Math.min(...sampled.map(p=>Number(p.x))),xmax=Math.max(...sampled.map(p=>Number(p.x))),ymin=Math.min(...sampled.map(p=>Number(p.y))),ymax=Math.max(...sampled.map(p=>Number(p.y)));
 if(xmin===xmax){xmin-=1;xmax+=1;}if(ymin===ymax){ymin-=1;ymax+=1;}
 const W=740,H=350,L=68,R=24,T=22,B=56,px=v=>L+(v-xmin)/(xmax-xmin)*(W-L-R),py=v=>H-B-(v-ymin)/(ymax-ymin)*(H-T-B);
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Диаграмма рассеяния ${escapeHtml(xLabel)} и целевой переменной">`;
 for(let i=0;i<=4;i++){const xv=xmin+(xmax-xmin)*i/4,yv=ymax-(ymax-ymin)*i/4,x=px(xv),y=py(yv);svg+=`<line x1="${L}" y1="${y}" x2="${W-R}" y2="${y}" stroke="#e8eff9"/><text x="${L-10}" y="${y+4}" text-anchor="end" font-size="11" fill="#74839d">${yv.toFixed(1)}</text><text x="${x}" y="${H-B+20}" text-anchor="middle" font-size="11" fill="#74839d">${xv.toFixed(1)}</text>`;}
 svg+=sampled.map(p=>`<circle cx="${px(Number(p.x)).toFixed(2)}" cy="${py(Number(p.y)).toFixed(2)}" r="3" fill="#6287ec" fill-opacity=".4"><title>X: ${Number(p.x).toFixed(3)} · Y: ${Number(p.y).toFixed(3)}</title></circle>`).join('');
 svg+=`<text x="${(L+W-R)/2}" y="${H-7}" text-anchor="middle" font-size="12" fill="#647893">${escapeHtml(xLabel)}</text><text transform="translate(16 ${(T+H-B)/2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#647893">Целевое значение Y</text></svg>`;
 return `<p class="caption">Показано наблюдений: ${sampled.length.toLocaleString('ru-RU')}</p>${svg}`;
}
function regressionScatter(points){
 const rows=(points||[]).filter(p=>Number.isFinite(Number(p.actual))&&Number.isFinite(Number(p.predicted)));
 if(!rows.length)return '<div class="empty">Нет точек тестовой выборки для диаграммы рассеяния.</div>';
 const sampled=rows.length>1000?rows.filter((_,i)=>i%Math.ceil(rows.length/1000)===0).slice(0,1000):rows;
 let lo=Math.min(...sampled.map(p=>Math.min(Number(p.actual),Number(p.predicted))));
 let hi=Math.max(...sampled.map(p=>Math.max(Number(p.actual),Number(p.predicted))));
 if(lo===hi){lo-=1;hi+=1;} const pad=(hi-lo)*.06;lo-=pad;hi+=pad;
 const W=740,H=360,L=68,R=24,T=22,B=58,px=v=>L+(v-lo)/(hi-lo)*(W-L-R),py=v=>H-B-(v-lo)/(hi-lo)*(H-T-B);
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Диаграмма рассеяния фактических и прогнозируемых значений">`;
 for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4,x=px(v),y=py(v);svg+=`<line x1="${L}" y1="${y}" x2="${W-R}" y2="${y}" stroke="#e8eff9"/><line x1="${x}" y1="${T}" x2="${x}" y2="${H-B}" stroke="#f0f3f8"/><text x="${L-10}" y="${y+4}" text-anchor="end" font-size="11" fill="#74839d">${v.toFixed(1)}</text><text x="${x}" y="${H-B+20}" text-anchor="middle" font-size="11" fill="#74839d">${v.toFixed(1)}</text>`;}
 svg+=`<line x1="${px(lo)}" y1="${py(lo)}" x2="${px(hi)}" y2="${py(hi)}" stroke="#0caa98" stroke-width="2" stroke-dasharray="7 5"/>`;
 svg+=sampled.map(p=>`<circle cx="${px(Number(p.actual)).toFixed(2)}" cy="${py(Number(p.predicted)).toFixed(2)}" r="3" fill="#6287ec" fill-opacity=".42"><title>Факт: ${Number(p.actual).toFixed(3)} · Прогноз: ${Number(p.predicted).toFixed(3)}</title></circle>`).join('');
 svg+=`<text x="${(L+W-R)/2}" y="${H-8}" text-anchor="middle" font-size="12" fill="#647893">Фактическое значение</text><text transform="translate(16 ${(T+H-B)/2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#647893">Прогноз модели</text></svg>`;
 return `<div class="scatter-legend"><span><i></i> Тестовые наблюдения (${sampled.length.toLocaleString('ru-RU')})</span><span class="ideal-line">— Идеальный прогноз</span></div>${svg}`;
}

function learningCurveSvg(curve){
 if(!curve?.available){$('#learning-curve-status').textContent=curve?.reason||'Не удалось построить кривую обучаемости.';$('#learning-curve-chart').innerHTML='';return;}
 const n=curve.sizes.length,all=[...curve.train_scores,...curve.validation_scores],lo=Math.min(0,...all),hi=Math.max(1,...all),W=740,H=300,L=62,R=24,T=20,B=48;
 const px=i=>L+i/(n-1)*(W-L-R),py=v=>H-B-(v-lo)/(hi-lo||1)*(H-T-B);
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Кривая обучаемости модели">`;
 for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4,y=py(v);svg+=`<line x1="${L}" y1="${y}" x2="${W-R}" y2="${y}" stroke="#e8eff9"/><text x="${L-10}" y="${y+4}" text-anchor="end" font-size="11" fill="#74839d">${v.toFixed(2)}</text>`;}
 const line=(arr,color)=>`<polyline fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" points="${arr.map((v,i)=>`${px(i)},${py(v)}`).join(' ')}"/>`;
 svg+=line(curve.train_scores,'#5879dc')+line(curve.validation_scores,'#20a58c');
 for(let i=0;i<n;i++){svg+=`<circle cx="${px(i)}" cy="${py(curve.train_scores[i])}" r="4" fill="#5879dc"><title>Обучающая: ${curve.train_scores[i].toFixed(3)}</title></circle><circle cx="${px(i)}" cy="${py(curve.validation_scores[i])}" r="4" fill="#20a58c"><title>Контрольная: ${curve.validation_scores[i].toFixed(3)}</title></circle><text x="${px(i)}" y="${H-B+20}" text-anchor="middle" font-size="10" fill="#74839d">${curve.sizes[i].toLocaleString('ru-RU')}</text>`;}
 svg+=`<text x="${(L+W-R)/2}" y="${H-7}" text-anchor="middle" font-size="11" fill="#647893">Количество обучающих наблюдений</text></svg>`;
 $('#learning-curve-chart').innerHTML=`<div class="learning-legend"><span><i class="train-dot"></i> Обучающая выборка</span><span><i class="valid-dot"></i> ${escapeHtml(curve.validation_name)} выборка</span><b>Метрика: ${escapeHtml(curve.metric)}</b></div>${svg}`;
 $('#learning-curve-status').innerHTML=`<b>${escapeHtml(curve.status)}</b><p>${escapeHtml(curve.advice)}</p><small>Разрыв между оценками на полном объёме: ${Number(curve.gap).toFixed(3)}.</small>`;
}

async function train(){const features=checkedFeatures(),target=$('#target-column').value;if(!target)return alert('Выберите целевую переменную.');if(!features.length)return alert('Выберите хотя бы один фактор.');if(features.length>200)return alert('Максимум 200 факторов.');if(!$('#auto-metrics').checked&&!state.metrics.length)return alert('Выберите хотя бы одну метрику.');
 const btn=$('#run-experiment');btn.disabled=true;$('#train-status').textContent='Формирование выборок и обучение модели…';$('#results-panel').hidden=true;
 try{const mode=document.querySelector('input[name="threshold-mode"]:checked')?.value||'auto';const cfg={dataset_id:Number(state.datasetId),task_type:state.taskType,target,features,metrics:state.metrics,auto_metrics:$('#auto-metrics').checked,test_fraction:Number($('#test-fraction').value)/100,val_fraction:Number($('#val-fraction').value)/100,encoding:selectedEncoding(),scaling:document.querySelector('#studio-scaling').value,seed:Number($('#seed').value),threshold:Number($('#threshold').value),threshold_mode:mode,hypothesis:$('#hypothesis').value};
 const d=await api('/api/studio/train',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});state.experimentId=d.id;
 const history=$('#saved-experiment');
 history.add(new Option(`№${d.id} · ${d.target}`,d.id),1);
 history.value=d.id;$('#results-panel').hidden=false;$('#experiment-id').textContent='Эксперимент №'+d.id;$('#result-summary').textContent=d.message+' Модель: '+d.model_name+'. Цель: '+d.target+'. Факторы: '+features.length+'.';$('#result-hypothesis').innerHTML=`<div class="result-details"><div class="result-detail hypothesis-detail"><span class="result-detail-label">Гипотеза</span><div class="result-detail-value">${escapeHtml(d.hypothesis||'Не задана пользователем.')}</div></div><div class="result-detail-grid"><div class="result-detail"><span class="result-detail-label">Модель</span><div class="result-detail-value">${escapeHtml(d.model_name||'—')}</div></div><div class="result-detail"><span class="result-detail-label">Тип задачи</span><div class="result-detail-value">${d.task_type==='regression'?'Линейная регрессия':'Бинарная классификация'}</div></div><div class="result-detail"><span class="result-detail-label">Целевая переменная</span><div class="result-detail-value result-code">${escapeHtml(d.target||'—')}</div></div><div class="result-detail"><span class="result-detail-label">Факторы · ${d.features.length}</span><div class="result-detail-value result-code">${d.features.map(escapeHtml).join(', ')}</div></div></div><div class="result-detail preprocessing-detail"><span class="result-detail-label">Предобработка данных</span><div class="result-detail-value">${escapeHtml(d.preprocessing||'—')}</div></div></div>`;
 const bands = d.error_bands || [];
 const isClass = d.task_type === 'classification';
 const bandLabel = isClass ? 'Вероятность класса 1' : 'Диапазон прогноза';
 const errorLabel = isClass ? 'Доля ошибок' : 'MAE';
 const formatBand = value => isClass ? (value*100).toFixed(1)+'%' : value.toFixed(2);
 $('#error-bands').innerHTML = bands.length ? `<h3>Где модель ошибается чаще</h3>
   <p class="muted">Тестовые записи отсортированы по прогнозу и разделены на группы примерно одинакового размера. Границы соседних групп могут совпадать.</p>
   <div class="table-wrap"><table class="data-table"><thead><tr><th>${bandLabel}</th><th>Строк</th><th>${errorLabel}</th></tr></thead><tbody>
   ${bands.map(row=>`<tr><td>${formatBand(row.min)} – ${formatBand(row.max)}</td><td>${row.count}</td><td>${formatBand(row.error)}</td></tr>`).join('')}
   </tbody></table></div>` : '';
 const baseline = d.baseline;
 const baselinePanel = $('#baseline-result');
 baselinePanel.hidden = !baseline;
 if (baseline) {
  const classification = baseline.metric === 'Accuracy';
  const formatScore = value => classification ? (value * 100).toFixed(2) + '%' : value.toFixed(4);
  const improvement = classification ? baseline.model - baseline.reference : baseline.reference - baseline.model;
  const difference = classification ? (Math.abs(improvement) * 100).toFixed(2) + ' п. п.' : Math.abs(improvement).toFixed(4) + ' ед. целевого признака';
  const conclusion = Math.abs(improvement) < 0.00005
   ? 'Оценки практически совпадают.'
   : `По этой метрике модель ${improvement > 0 ? 'лучше' : 'хуже'} базового прогноза на ${difference}.`;
  baselinePanel.innerHTML = `
   <h3>Сравнение с базовым прогнозом</h3>
   <div class="metric-grid">
    <div class="metric-item"><small>Модель · ${baseline.metric}</small><strong>${formatScore(baseline.model)}</strong></div>
    <div class="metric-item"><small>Базовый прогноз · ${baseline.metric}</small><strong>${formatScore(baseline.reference)}</strong></div>
   </div>
   <p><b>${conclusion}</b></p>
   <details open>
    <summary>Как это работает</summary>
    <ol>
     <li>${classification
      ? `На обучающей выборке находим самый частый класс — ${baseline.constant}. Базовое правило присваивает этот класс каждой записи.`
      : `На обучающей выборке находим медиану целевого признака — ${baseline.constant.toFixed(2)}. Базовое правило выдаёт это число для каждой записи.`}</li>
     <li>Запускаем модель и базовое правило на одних и тех же тестовых записях. Сравниваем каждый прогноз с фактическим значением.</li>
     <li>${classification
      ? 'Accuracy — доля верных ответов. Чем она выше, тем лучше. Разницу между долями показываем в процентных пунктах. При дисбалансе классов также смотрим на Precision, Recall и F1.'
      : 'MAE — среднее абсолютное отклонение от фактического значения. Чем оно меньше, тем лучше. Разница показывает, на сколько единиц цели в среднем изменилась ошибка.'}</li>
    </ol>
   </details>`;
 }
 $('#result-metrics').innerHTML=`<div class="sample-overview">${Object.entries(d.counts).filter(([k,v])=>v>0).map(([k,v])=>`<div><b>${v.toLocaleString('ru-RU')}</b><small>${({train:'Обучающих',validation:'Валидационных',test:'Тестовых'})[k]} строк</small></div>`).join('')}</div>`+Object.entries(d.metrics).map(([split,metrics])=>`<div class="panel metric-split"><h4>${({train:'Обучающая',validation:'Валидационная',test:'Тестовая'})[split]} · ${d.counts[split]} строк</h4><div class="metric-grid">${Object.entries(metrics).filter(([k])=>k!=='confusion_matrix').map(([k,v])=>`<div class="metric-item"><small>${k}</small><strong>${v===null?'—':Number(v).toFixed(4)}</strong></div>`).join('')}</div>${metrics.confusion_matrix?`<p class="muted">Матрица ошибок: TN ${metrics.confusion_matrix.tn} · FP ${metrics.confusion_matrix.fp} · FN ${metrics.confusion_matrix.fn} · TP ${metrics.confusion_matrix.tp}</p>`:''}</div>`).join('');

 $('#regression-scatter-panel').hidden=state.taskType!=='regression';
 $('#regression-factor-scatter-panel').hidden=state.taskType!=='regression';
 if(state.taskType==='regression'){
   $('#regression-scatter').innerHTML=regressionScatter(d.test_scatter||[]);
   const factorPlot=d.factor_scatter||{};
   $('#regression-factor-scatter').innerHTML=factorScatter(factorPlot.points||[],factorPlot.feature||'Числовой фактор X');
 }
 learningCurveSvg(d.learning_curve);
 $('#result-imbalance').innerHTML=d.imbalance?`<p class="info-strip">Дисбаланс: ${d.imbalance.ratio}:1; доля меньшего класса ${d.imbalance.minority_share}%.</p>`:'';
 $('#threshold-result').innerHTML=d.threshold!==null?`<p class="info-strip"><b>Порог классификации: ${d.threshold.toFixed(2)}</b> — ${d.threshold_mode==='auto'?(d.threshold_tuned?'подобран на валидационной выборке по F1':'оставлен 0.50, так как валидационная выборка не сформирована'):'задан пользователем вручную'} и применён при расчёте метрик.</p>`:'';
 $('#train-status').textContent='Сохранено в SQLite. Ниже можно открыть каждую выборку.';await loadSamples('train');showStep(3);$('#results-panel').scrollIntoView({behavior:'smooth',block:'start'});
 }catch(e){$('#train-status').textContent=e.message;alert(e.message);}finally{btn.disabled=false;}}
async function loadSamples(split,page=1){if(!state.experimentId)return;state.sampleSplit=split;state.samplePage=page;$('#save-sample').disabled=true;document.querySelectorAll('[data-split]').forEach(b=>b.classList.toggle('active',b.dataset.split===split));$('#sample-summary').textContent='Загрузка сохранённой выборки из SQLite…';$('#sample-table').innerHTML='<div class="empty">Чтение записей…</div>';try{const d=await api(`/api/studio/experiment/${state.experimentId}/samples?split=${split}&page=${page}&per_page=50`);state.sampleLoaded=true;$('#save-sample').disabled=false;$('#sample-summary').textContent=`${({train:'Обучающая',validation:'Валидационная',test:'Тестовая'})[split]} выборка: ${d.count.toLocaleString('ru-RU')} строк в SQLite. Показаны записи ${d.count?((d.page-1)*d.per_page+1):0}–${Math.min(d.page*d.per_page,d.count)} из ${d.count}.`;const cols=Object.keys(d.rows[0]||{});$('#sample-table').innerHTML=d.rows.length?`<table><thead><tr>${cols.map(c=>`<th>${escapeHtml(c)}</th>`).join('')}</tr></thead><tbody>${d.rows.map(r=>`<tr>${cols.map(c=>`<td>${escapeHtml(r[c]??'—')}</td>`).join('')}</tr>`).join('')}</tbody></table>`:'<div class="empty">В этой выборке нет строк.</div>';$('#save-sample').onclick=()=>{location.href=`/api/studio/experiment/${state.experimentId}/samples.csv?split=${split}`;};$('#sample-pagination').innerHTML=`<button class="btn outline" id="sample-prev" ${d.page<=1?'disabled':''}>← Назад</button><span class="muted">Страница ${d.page} из ${d.pages}</span><button class="btn outline" id="sample-next" ${d.page>=d.pages?'disabled':''}>Вперёд →</button>`;$('#sample-prev').onclick=()=>loadSamples(split,d.page-1);$('#sample-next').onclick=()=>loadSamples(split,d.page+1);}catch(e){state.sampleLoaded=false;$('#sample-summary').textContent='Не удалось загрузить сохранённую выборку: '+e.message;$('#sample-table').innerHTML='<div class="empty">Проверьте подключение к серверу и наличие сохранённых строк в SQLite.</div>';}}
async function loadStudioInterpretation(){
 if(!state.experimentId)return;
 const coefBox=$('#studio-coefficients'),recordSelect=$('#studio-predict-record'),predictButton=$('#studio-predict-button');
 coefBox.innerHTML='<div class="empty">Загрузка коэффициентов…</div>';
 $('#studio-predict-output').innerHTML='<div class="empty">Выберите запись и рассчитайте прогноз.</div>';
 predictButton.disabled=true;
 try{
  const d=await api(`/api/studio/experiment/${state.experimentId}`);
  $('#saved-model').textContent=`${d.algorithm} · Y = ${d.target} · Гипотеза: ${d.hypothesis||'не указана'}`;
  if(d.leaked_factors?.length)$('#saved-model').textContent+=` · Результаты искажены утечкой цели через ${d.leaked_factors.join(', ')}. Переобучите модель.`;
  $('#validation-tab').hidden=d.task_type!=='classification'||!d.splits.validation;
  const rows=d.coefficients||[];
  if(!rows.length)coefBox.innerHTML='<div class="empty">Для этой модели коэффициенты или важности факторов недоступны.</div>';
  else{
   const max=Math.max(1e-12,...rows.map(x=>Math.abs(Number(x.coefficient)||0)));
   coefBox.innerHTML=`<div class="coefficient-list">${rows.slice(0,20).map(x=>{const v=Number(x.coefficient)||0;const width=Math.abs(v)/max*100;return `<div class="coefficient-row"><div class="coefficient-label" title="${escapeHtml(x.feature)}">${escapeHtml(x.feature)}</div><div class="coefficient-track"><i style="width:${width}%"></i></div><b>${v.toFixed(4)}</b></div>`}).join('')}</div>`;
  }
  const records=await api(`/api/studio/experiment/${state.experimentId}/records`);
  recordSelect.innerHTML='<option value="">Выберите запись</option>'+records.records.map(r=>`<option value="${escapeHtml(r.id)}">${escapeHtml(r.id)}${r.target!==null?` · Y=${escapeHtml(r.target)}`:''}</option>`).join('');
  predictButton.disabled=false;
 }catch(e){coefBox.innerHTML=`<div class="empty">${escapeHtml(e.message)}</div>`;recordSelect.innerHTML='<option value="">Не удалось загрузить записи</option>';}
}
$('#studio-predict-button').addEventListener('click',async()=>{
 const encounterId=$('#studio-predict-record').value,button=$('#studio-predict-button'),out=$('#studio-predict-output');
 if(!state.experimentId||!encounterId){out.innerHTML='<div class="empty">Выберите запись для проверки прогноза.</div>';return;}
 button.disabled=true;out.innerHTML='<div class="empty">Вычисление прогноза…</div>';
 try{
  const d=await api(`/api/studio/experiment/${state.experimentId}/predict`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({encounter_id:encounterId})});
  const classification=Object.prototype.hasOwnProperty.call(d,'predicted_class');
  out.innerHTML=`<div class="prediction-result"><div><small>${classification?'Предсказанный класс':'Прогноз модели'}</small><strong>${classification?d.predicted_class:Number(d.prediction).toFixed(4)}</strong></div><dl class="prediction-facts">${classification?`<div><dt>Вероятность класса 1</dt><dd>${(d.probability_class_1*100).toFixed(2)}%</dd></div><div><dt>Порог</dt><dd>${d.threshold.toFixed(2)}</dd></div>`:''}<div><dt>Фактическое Y</dt><dd>${escapeHtml(d.actual??'не указано')}</dd></div><div><dt>Запись</dt><dd>${escapeHtml(d.encounter_id)}</dd></div></dl><details><summary>Значения факторов</summary><div class="prediction-features">${Object.entries(d.features).map(([k,v])=>`<div><span>${escapeHtml(k)}</span><b>${escapeHtml(v??'—')}</b></div>`).join('')}</div></details></div>`;
 }catch(e){out.innerHTML=`<div class="empty">Ошибка прогноза: ${escapeHtml(e.message)}</div>`;}
 finally{button.disabled=false;}
});

const studioGuides=[
 ['Изучение данных','Изучите структуру датасета, типы столбцов, пропуски и распределения признаков.'],
 ['Факторы и гипотезы','Выберите тип задачи, целевой признак, факторы и сформулируйте исследовательскую гипотезу.'],
 ['Создание модели','Настройте разбиение данных, параметры обучения и набор метрик, затем запустите эксперимент.'],
 ['Оценка качества','Изучите результаты обучения, метрики и графики качества модели.'],
 ['Интерпретация','Изучите коэффициенты факторов, проверьте прогноз на отдельной записи и просмотрите сохранённые выборки.']
];
function showStep(n){
 n=Math.max(0,Math.min(4,n));
 document.querySelectorAll('[data-step-panel]').forEach(x=>{x.hidden=Number(x.dataset.stepPanel)!==n;});
 document.querySelectorAll('.studio-steps [data-step]').forEach(x=>{const active=Number(x.dataset.step)===n;x.classList.toggle('active',active);x.setAttribute('aria-selected',active?'true':'false');});
 $('#studio-guide-title').textContent=studioGuides[n][0];$('#studio-guide-text').textContent=studioGuides[n][1];
 $('#studio-step-count').textContent=`0${n+1} / 05`;$('#studio-progress-fill').style.width=`${(n+1)*20}%`;
 $('#bottom-indicator').textContent=`Этап ${n+1} из 5`;$('#prev-step').disabled=n===0;$('#next-step').disabled=n===4;
 if(n===4&&state.experimentId){loadStudioInterpretation();if(!state.sampleLoaded)loadSamples('train');}
}
$('#suggest-hypothesis').addEventListener('click',()=>{
 const target=$('#target-column').value;
 const features=checkedFeatures();
 if(!target||!features.length){alert('Сначала выберите цель и хотя бы один фактор.');return;}
 const factors=features.slice(0,4).join(', ')+(features.length>4?' и другие выбранные факторы':'');
 const field=$('#hypothesis');
 if(field.value.trim()&&!confirm('Заменить текущий текст гипотезы?'))return;
 field.value=state.taskType==='classification'
  ? `Предполагаем, что ${factors} связаны с вероятностью класса 1 для «${target}». Проверим, различает ли модель классы на тестовой выборке.`
  : `Предполагаем, что ${factors} связаны со значением «${target}». Проверим, точнее ли прогноз модели на тестовой выборке, чем прогноз средним значением обучающей выборки.`;
 field.focus();
});

$('#edit-experiment').addEventListener('click',async()=>{
 const id=state.experimentId, status=$('#edit-status');
 if(!id){status.textContent='Выберите сохранённый эксперимент.';return;}
 const button=$('#edit-experiment');
 button.disabled=true;
 try{
  const d=await api(`/api/studio/experiment/${id}`);
  if(String(d.dataset_id)!==String(state.datasetId)||id!==state.experimentId)return;
  if(!state.targetOptions[d.task_type]?.includes(d.target))throw new Error('Сохранённая цель несовместима с текущим типом столбца.');
  state.taskType=$('#task-type').value=d.task_type;
  ++imbalanceRequest;
  state.imbalance=null;
  updateTargetList();
  $('#target-column').value=d.target;
  document.querySelectorAll('.studio-factor').forEach(box=>{box.checked=false;});
  state.selectedFeatures=d.features;
  renderFactors();
  document.querySelectorAll('.factor-encoding').forEach(select=>{
   if(d.encoding[select.dataset.factor])select.value=d.encoding[select.dataset.factor];
  });
  $('#hypothesis').value=d.hypothesis||'';
  $('#studio-scaling').value=d.scaling;
  $('#seed').value=d.seed;
  $('#test-fraction').value=Math.round(d.test_fraction*100);
  $('#val-fraction').value=Math.round(d.val_fraction*100);
  $('#threshold').value=d.threshold??0.5;
  $('#threshold').dispatchEvent(new Event('input'));
  document.querySelectorAll('input[name="threshold-mode"]').forEach(radio=>{radio.checked=radio.value===d.threshold_mode;});
  $('#threshold').disabled=d.threshold_mode==='auto';
  if(d.task_type==='classification')await checkImbalance();
  $('#auto-metrics').checked=false;
  state.metrics=d.metrics;
  renderMetrics();
  updateSplit();
  ++previewRequestToken;
  $('#studio-preview-processing').disabled=false;
  $('#studio-processing-preview').textContent='Предпросмотр можно запустить кнопкой.';
  status.textContent='';
  showStep(1);
 }catch(error){status.textContent=error.message;}
 finally{button.disabled=false;}
});

document.querySelectorAll('.studio-steps [data-step]').forEach(b=>b.addEventListener('click',()=>showStep(Number(b.dataset.step))));$('#toggle-analysis').addEventListener('click',()=>{const el=$('#data-analysis');el.hidden=!el.hidden;$('#toggle-analysis').textContent=el.hidden?'Показать анализ данных':'Скрыть анализ данных';});$('#data-analysis').hidden=false;showStep(0);
$('#task-type').addEventListener('change',()=>{state.taskType=$('#task-type').value;updateTargetList();updateSplit();});$('#target-column').addEventListener('change',()=>{renderFactors();if(state.taskType==='classification')checkImbalance();});$('#saved-experiment').addEventListener('change',()=>{state.experimentId=Number($('#saved-experiment').value)||null;state.sampleLoaded=false;if(state.experimentId){loadStudioInterpretation();loadSamples('train');}});$('#studio-dataset').addEventListener('change',()=>{state.experimentId=null;state.sampleLoaded=false;state.selectedFeatures=[];$('#studio-processing-preview').innerHTML='<div class="empty">Выберите цель и факторы, затем перейдите к созданию модели.</div>';loadDataset();});$('#reload-dataset').addEventListener('click',loadDataset);$('#select-all-factors').addEventListener('click',()=>{const boxes=[...document.querySelectorAll('#studio-factors .studio-factor')];boxes.filter(x=>!x.disabled).slice(0,200).forEach(x=>{x.checked=true;});state.selectedFeatures=checkedFeatures();refreshCount();if(boxes.length>200)$('#factor-count').textContent=`Выбрано: ${checkedFeatures().length} / 200 (доступны первые 200)`;});$('#clear-factors').addEventListener('click',()=>{document.querySelectorAll('#studio-factors .studio-factor').forEach(x=>x.checked=false);state.selectedFeatures=[];refreshCount();});$('#test-fraction').addEventListener('input',updateSplit);$('#val-fraction').addEventListener('input',updateSplit);$('#threshold').addEventListener('input',()=>$('#threshold-value').textContent=Number($('#threshold').value).toFixed(2));document.querySelectorAll('input[name="threshold-mode"]').forEach(x=>x.addEventListener('change',()=>$('#threshold').disabled=x.value==='auto'&&x.checked));$('#auto-metrics').addEventListener('change',renderMetrics);$('#run-experiment').addEventListener('click',train);$('#studio-preview-processing').addEventListener('click',previewStudioPreprocessing);$('#prev-step').addEventListener('click',()=>showStep(Number(document.querySelector('.studio-steps [data-step].active')?.dataset.step||0)-1));$('#next-step').addEventListener('click',()=>showStep(Number(document.querySelector('.studio-steps [data-step].active')?.dataset.step||0)+1));document.querySelectorAll('[data-split]').forEach(b=>b.addEventListener('click',()=>loadSamples(b.dataset.split)));updateSplit();$('#threshold').disabled=true;if(state.datasetId)loadDataset();
})();
