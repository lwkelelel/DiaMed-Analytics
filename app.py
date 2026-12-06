"""DiaMed Analytics. Локальное Flask-приложение для двух задач линейной регрессии."""
import hashlib
import io
import json
import threading
import sqlite3
from datetime import datetime
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from flask import Flask, Response, abort, flash, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from database import ROOT, connect, init_db, log_event, query
from ml import (TASKS, CATEGORICAL, normalize, split_by_patient, build_model, scores,
                validate_processing, transformed_preview, SCALERS, ENCODINGS)
from studio_ml import (infer_columns, normalize_frame, validate_type_overrides, prepare_xy, split_indices, imbalance_info,
                       build_pipeline, evaluate_regression, evaluate_classification, binary_target_mapping, MAX_FACTORS, TARGET_DEPENDENCIES)
NUMERIC = {
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses"
}

app = Flask(__name__)
app.secret_key = 'diamed-local-classroom-2026'
app.json.ensure_ascii = False
app.config['MAX_CONTENT_LENGTH'] = 45 * 1024 * 1024
DATA_DIR = ROOT / 'data'
MODEL_DIR = ROOT / 'models'
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
init_db()

STEP_NAMES = ['ИАД', 'Факторы и гипотезы', 'Модель', 'Оценка', 'Интерпретация']
DESCRIPTIONS = {
    1: 'Оценка продолжительности пребывания пациента в стационаре по характеристикам и истории обращений.',
    2: 'Оценка лабораторной нагрузки на основании диагноза и информации о госпитализации.'
}
HYPOTHESES = {
    1: 'Длительность пребывания зависит от возраста, диагноза, источника поступления и истории обращений.',
    2: 'Количество лабораторных исследований связано с диагнозами, специализацией врача и историей обращений.'
}


def dataset_rows():
    return query('SELECT * FROM datasets ORDER BY id DESC')


def current_dataset():
    rows = dataset_rows()
    requested = request.args.get('dataset_id', type=int)
    return next((r for r in rows if r['id'] == requested), rows[0] if rows else None)


def dataset_for_task(task_id):
    """Use the explicitly requested dataset or the newest dataset compatible with a teaching task."""
    rows = dataset_rows()
    requested = request.args.get('dataset_id', type=int)
    if requested is not None:
        return next((r for r in rows if r['id'] == requested), None)
    # ID columns are intentionally excluded from dataset_columns metadata.
    required = set(TASKS[task_id]['features'] + [TASKS[task_id]['target']])
    for ds in rows:
        available = {r['column_name'] for r in query(
            'SELECT column_name FROM dataset_columns WHERE dataset_id=?', (ds['id'],))}
        path = Path(ds['filepath'])
        if not path.is_absolute():
            path = ROOT / path
        if not required.issubset(available) and path.exists():
            # Older database snapshots may have missing or partial dataset_columns metadata.
            try:
                available.update(pd.read_csv(path, nrows=0).columns.astype(str))
            except Exception:
                pass
        if required.issubset(available) and path.exists():
            return ds
    return rows[0] if rows else None


_dataframe_cache = OrderedDict()
_dataframe_cache_lock = threading.RLock()


def dataframe_for(ds):
    """Read and normalize each unchanged CSV once; task IAD endpoints share this cache."""
    if not ds:
        return None
    path = Path(ds['filepath'])
    if not path.is_absolute():
        path = ROOT / path
    try:
        stat = path.stat()
    except OSError:
        return None
    cache_key = (int(ds['id']), str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _dataframe_cache_lock:
        cached = _dataframe_cache.get(cache_key)
        if cached is not None:
            _dataframe_cache.move_to_end(cache_key)
            return cached
        try:
            frame = normalize(pd.read_csv(path, low_memory=False))
        except Exception:
            return None
        _dataframe_cache[cache_key] = frame
        _dataframe_cache.move_to_end(cache_key)
        while len(_dataframe_cache) > 3:
            _dataframe_cache.popitem(last=False)
        return frame


def ensure_hospitalizations(dataset_id, frame):
    """Backfill SQLite row storage for datasets imported by older app versions."""
    if frame is None or frame.empty or 'encounter_id' not in frame.columns:
        return {}
    if 'patient_nbr' not in frame.columns:
        frame = frame.copy()
        frame['patient_nbr'] = frame['encounter_id'].astype(str)
    clean = frame.astype(object).where(pd.notna(frame), None)
    batch = []
    with connect() as con:
        for row in clean.to_dict('records'):
            encounter = str(row.get('encounter_id'))
            patient = str(row.get('patient_nbr') or encounter)
            batch.append((dataset_id, encounter, patient, json.dumps(row, ensure_ascii=False, default=str)))
            if len(batch) >= 1000:
                con.executemany('INSERT OR IGNORE INTO hospitalizations(dataset_id,encounter_id,patient_nbr,raw_json) VALUES(?,?,?,?)', batch)
                batch.clear()
        if batch:
            con.executemany('INSERT OR IGNORE INTO hospitalizations(dataset_id,encounter_id,patient_nbr,raw_json) VALUES(?,?,?,?)', batch)
        rows = con.execute('SELECT id,encounter_id FROM hospitalizations WHERE dataset_id=?', (dataset_id,)).fetchall()
    return {str(row['encounter_id']): row['id'] for row in rows}


def dataset_type_overrides(dataset_id):
    """Ручные типы столбцов, сохранённые пользователем для конкретной версии датасета."""
    rows=query('SELECT column_name,manual_data_type FROM dataset_columns WHERE dataset_id=? AND manual_data_type IS NOT NULL',(dataset_id,))
    return {r['column_name']:r['manual_data_type'] for r in rows}

def dataset_role_overrides(dataset_id):
    """Ручные роли столбцов: auto, feature, target или exclude."""
    rows=query('SELECT column_name,manual_role FROM dataset_columns WHERE dataset_id=? AND manual_role IS NOT NULL',(dataset_id,))
    return {r['column_name']:r['manual_role'] for r in rows}


def import_csv(path, enforce_limit=False):
    """Сохраняет исходный CSV, структуру столбцов и строки в SQLite."""
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    digest = h.hexdigest()
    previous = query('SELECT id FROM datasets WHERE sha256=?', (digest,))
    if previous:
        return previous[0]['id'], False
    df = pd.read_csv(path, low_memory=False)
    df = df.loc[:, ~df.columns.astype(str).str.match(r'^Unnamed:')]
    if df.empty or len(df.columns) < 2:
        raise ValueError('В CSV должны быть строки и минимум два столбца.')
    if len(set(map(str,df.columns))) != len(df.columns):
        raise ValueError('Названия столбцов CSV должны быть уникальными.')
    factors=[c for c in df.columns if c not in ('encounter_id','patient_nbr')]
    # Полный CSV сохраняется без ограничения по числу факторов. Лимит 30
    # применяется позднее к набору X конкретного эксперимента.
    if 'encounter_id' not in df:
        df.insert(0,'encounter_id',[f'row_{i+1}' for i in range(len(df))])
    if df['encounter_id'].duplicated().any():
        raise ValueError('В CSV обнаружены повторяющиеся encounter_id.')
    if 'patient_nbr' not in df:
        df.insert(1,'patient_nbr',df['encounter_id'].astype(str))
    else:
        df['patient_nbr']=df['patient_nbr'].fillna(df['encounter_id']).astype(str)
    # Для исходного медицинского набора добавляем бинарную цель ранней повторной госпитализации.
    if 'readmitted' in df.columns and 'readmitted_30d' not in df.columns:
        df['readmitted_30d']=df['readmitted'].astype(str).map({'<30':1,'NO':0,'>30':0})
    # Исходный CSV не перезаписываем: SHA-256 остаётся отпечатком исходной загрузки.
    # Нормализованная копия содержит технические ID и производную метку readmitted_30d.
    normalized_path=DATA_DIR / f'normalized_{digest[:16]}.csv'
    df.to_csv(normalized_path,index=False)
    metadata=infer_columns(df)
    with connect() as con:
        cursor = con.execute('INSERT INTO datasets(name,filename,sha256,imported_at,row_count,filepath) VALUES(?,?,?,?,?,?)',
            (path.stem, path.name, digest, datetime.now().isoformat(timespec='seconds'), len(df), str(normalized_path.relative_to(ROOT))))
        dataset_id = cursor.lastrowid
        df_clean = df.astype(object).where(pd.notna(df), None)
        batch = []
        for row in df_clean.to_dict('records'):
            batch.append((dataset_id, str(row['encounter_id']), str(row.get('patient_nbr') or ''),
                          json.dumps(row, ensure_ascii=False, default=str)))
            if len(batch) == 1000:
                con.executemany('INSERT INTO hospitalizations(dataset_id,encounter_id,patient_nbr,raw_json) VALUES(?,?,?,?)',batch)
                batch.clear()
        if batch:
            con.executemany('INSERT INTO hospitalizations(dataset_id,encounter_id,patient_nbr,raw_json) VALUES(?,?,?,?)',batch)
        con.executemany('''INSERT INTO dataset_columns(dataset_id,column_name,data_type,role,missing_percent,unique_count,position)
            VALUES(?,?,?,?,?,?,?)''',[(dataset_id,m['name'],m['kind'],('numeric_feature_or_regression_target' if m['kind']=='numeric' else 'categorical_feature_or_classification_target'),m['missing'],m['unique'],i)
                                      for i,m in enumerate(metadata)])
    log_event('Импорт CSV', f'Набор #{dataset_id}: {len(df)} строк, {len(metadata)} факторов')
    return dataset_id, True


def store_experiment(dataset_id, task_id, data, features, model, splits, all_scores, algorithm, alpha, test_fraction, val_fraction, seed, hypothesis, encoding, scaling, selected_metrics):
    now = datetime.now().isoformat(timespec='seconds')
    model_path = MODEL_DIR / ('regression_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.joblib')
    joblib.dump(model, model_path)
    factor_names = model.named_steps['preprocessing'].get_feature_names_out()
    coefficients = model.named_steps['model'].coef_
    baseline = float(data.iloc[splits['train']][TASKS[task_id]['target']].mean())
    rows = query('SELECT id,encounter_id FROM hospitalizations WHERE dataset_id=?', (dataset_id,))
    ids = {r['encounter_id']: r['id'] for r in rows}
    try:
        with connect() as con:
            cursor = con.execute('''INSERT INTO experiments(task_id,dataset_id,created_at,algorithm,seed,test_fraction,validation_fraction,
                 alpha,intercept,features_json,preprocessing_json,model_file,sklearn_version,status)
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (task_id,dataset_id,now,algorithm,seed,test_fraction,val_fraction,alpha,
                 float(model.named_steps['model'].intercept_),json.dumps(features,ensure_ascii=False),
                 json.dumps({'encoding':encoding,'scaling':scaling,'hypothesis':hypothesis,
                             'baseline_mean':baseline},ensure_ascii=False),(str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path)),sklearn.__version__,'Обучена'))
            exp_id = cursor.lastrowid
            model_type_id=con.execute("SELECT id FROM task_types WHERE code='regression'").fetchone()['id']
            model_cur=con.execute('INSERT INTO models(name,algorithm,task_type_id,model_file,sklearn_version,created_at,metadata_json) VALUES(?,?,?,?,?,?,?)', ('Модель: '+TASKS[task_id]['title'],algorithm,model_type_id,str(model_path.relative_to(ROOT)),sklearn.__version__,now,json.dumps({'scope':'specialized','task_id':task_id},ensure_ascii=False)))
            con.execute('UPDATE experiments SET model_id=?, selected_metrics_json=?, task_type_id=NULL WHERE id=?',(model_cur.lastrowid,json.dumps(selected_metrics),exp_id))
            method_ids = {r['name']:r['id'] for r in con.execute('SELECT id,name FROM method_catalog')}
            con.executemany('''INSERT INTO experiment_factors
                (experiment_id,csv_column,factor_kind,missing_strategy,encoding_strategy,
                 encoding_method_id,scaling_method_id,missing_method_id,processing_params_json)
                VALUES(?,?,?,?,?,?,?,?,?)''', [
                (exp_id, f, 'Категориальный' if f in CATEGORICAL else 'Числовой',
                 'частая категория' if f in CATEGORICAL else 'медиана',
                 encoding[f] if f in CATEGORICAL else scaling[f],
                 method_ids[encoding[f]] if f in CATEGORICAL else None,
                 None if f in CATEGORICAL or scaling[f]=='Без масштабирования' else method_ids[scaling[f]],
                 method_ids['SimpleImputer_most_frequent' if f in CATEGORICAL else 'SimpleImputer_median'],
                 json.dumps({'encoding':encoding.get(f),'scaling':scaling.get(f)},ensure_ascii=False))
                for f in features])
            con.executemany('INSERT INTO coefficients(experiment_id,feature,coefficient) VALUES(?,?,?)',
                [(exp_id,str(name),float(coef)) for name,coef in zip(factor_names,coefficients)])
            for split, row_indexes in splits.items():
                if not len(row_indexes):
                    continue
                part = data.iloc[row_indexes]
                pred = model.predict(part[features])
                con.executemany('INSERT INTO sample_membership(experiment_id,hospitalization_id,split) VALUES(?,?,?)',
                    [(exp_id,ids[str(encounter)],split) for encounter in part['encounter_id'] if str(encounter) in ids])
                con.executemany('INSERT INTO predictions(experiment_id,hospitalization_id,split,actual,predicted,created_at) VALUES(?,?,?,?,?,?)',
                    [(exp_id,ids.get(str(encounter)),split,float(actual),float(predicted),now)
                     for encounter,actual,predicted in zip(part['encounter_id'],part[TASKS[task_id]['target']],pred)])
                metric = all_scores[split]
                metric_ids={r['code']:r['id'] for r in con.execute('SELECT id,code FROM metric_catalog')}
                for code, field, baseline_field in [('MAE','mae','baseline_mae'),('RMSE','rmse','baseline_rmse'),('R2','r2','baseline_r2')]:
                    if code not in selected_metrics:
                        continue
                    for kind, fieldname in [('Основная',field),('Базовая',baseline_field)]:
                        value = metric.get(fieldname)
                        if value is not None and np.isfinite(value):
                            con.execute('''INSERT INTO metric_values
                                (experiment_id,metric_id,split,model_type,value,n_rows,n_patients)
                                VALUES(?,?,?,?,?,?,?)''',
                                (exp_id,metric_ids[code],split,kind,float(value),
                                 len(part),int(part['patient_nbr'].nunique())))
        try:
            log_event('Модель обучена', f'Задача №{task_id}, {algorithm}. Рассчитаны метрики: {", ".join(selected_metrics)}',exp_id)
        except Exception:
            # Эксперимент уже зафиксирован транзакцией; сбой журнала не должен удалять его модель.
            pass
        return exp_id
    except Exception:
        model_path.unlink(missing_ok=True)
        raise


@app.get('/')
def home():
    return render_template('home.html', tasks=TASKS, descriptions=DESCRIPTIONS, datasets=dataset_rows(), dataset=current_dataset(), examples=STUDIO_EXAMPLES, active='home')


@app.post('/import')
def import_data():
    file = request.files.get('csv_file')
    if file and file.filename:
        if Path(file.filename).suffix.lower() != '.csv':
            flash('Выберите файл с расширением .csv', 'error')
            return redirect(url_for('home'))
        destination = DATA_DIR / ('uploaded_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv')
        file.save(destination)
    else:
        destination = DATA_DIR / 'diabetic_data.csv'
    if not destination.exists():
        flash('CSV не найден. Выберите файл вручную.', 'error')
        return redirect(url_for('home'))
    try:
        dataset_id, created = import_csv(destination, enforce_limit=bool(file and file.filename))
        factor_count=len(query('SELECT id FROM dataset_columns WHERE dataset_id=?',(dataset_id,)))
        message=(f'Набор №{dataset_id} импортирован в SQLite.' if created else f'Набор №{dataset_id} уже содержится в базе данных.')
        if factor_count>MAX_FACTORS:
            message+=f' В файле {factor_count} признаков; в одном эксперименте разрешено выбрать не более {MAX_FACTORS}. Остальные столбцы сохранены в датасете и доступны для выбора.'
            flash(message,'warning')
        else:
            flash(message,'success')
    except Exception as e:
        flash('Не удалось импортировать: ' + str(e),'error')
    return redirect(url_for('home'))


@app.post('/api/studio/dataset/<int:dataset_id>/replace')
def replace_dataset(dataset_id):
    # Заменяет набор только при отсутствии экспериментов, сохраняя историю результатов.
    ds=query('SELECT * FROM datasets WHERE id=?',(dataset_id,))
    if not ds:return jsonify(error='Датасет не найден.'),404
    if query('SELECT id FROM experiments WHERE dataset_id=? LIMIT 1',(dataset_id,)):
        return jsonify(error='Нельзя заменить этот датасет: на его основе уже созданы эксперименты. Загрузите CSV как новый датасет, чтобы сохранить историю и результаты.'),409
    file=request.files.get('csv_file')
    if not file or not file.filename:return jsonify(error='Выберите CSV-файл.'),400
    if Path(file.filename).suffix.lower()!='.csv':return jsonify(error='Допускаются только файлы CSV.'),400
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    destination=DATA_DIR/('updated_'+str(dataset_id)+'_'+stamp+'.csv')
    normalized_destination=DATA_DIR/('updated_normalized_'+str(dataset_id)+'_'+stamp+'.csv')
    try:
        file.save(destination)
        digest=hashlib.sha256(destination.read_bytes()).hexdigest()
        duplicate=query('SELECT id FROM datasets WHERE sha256=? AND id<>?',(digest,dataset_id))
        if duplicate:raise ValueError(f'Такое содержимое уже загружено как датасет №{duplicate[0]["id"]}.')
        df=pd.read_csv(destination,low_memory=False)
        df=df.loc[:,~df.columns.astype(str).str.match(r'^Unnamed:')]
        if df.empty or len(df.columns)<2:raise ValueError('В CSV должны быть строки и минимум два столбца.')
        if len(set(map(str,df.columns)))!=len(df.columns):raise ValueError('Названия столбцов CSV должны быть уникальными.')
        if 'encounter_id' not in df:df.insert(0,'encounter_id',[f'row_{i+1}' for i in range(len(df))])
        if df['encounter_id'].duplicated().any():raise ValueError('В CSV обнаружены повторяющиеся encounter_id.')
        if 'patient_nbr' not in df:df.insert(1,'patient_nbr',df['encounter_id'].astype(str))
        else:df['patient_nbr']=df['patient_nbr'].fillna(df['encounter_id']).astype(str)
        if 'readmitted' in df.columns and 'readmitted_30d' not in df.columns:
            df['readmitted_30d']=df['readmitted'].astype(str).map({'<30':1,'NO':0,'>30':0})
        metadata=infer_columns(df)
        df.to_csv(normalized_destination,index=False)
        clean=df.astype(object).where(pd.notna(df),None)
        with connect() as con:
            con.execute('DELETE FROM analysis_results WHERE dataset_id=?',(dataset_id,))
            con.execute('DELETE FROM hospitalizations WHERE dataset_id=?',(dataset_id,))
            con.execute('DELETE FROM dataset_columns WHERE dataset_id=?',(dataset_id,))
            con.execute('UPDATE datasets SET name=?,filename=?,sha256=?,imported_at=?,row_count=?,filepath=? WHERE id=?',
                (Path(file.filename).stem,Path(file.filename).name,digest,datetime.now().isoformat(timespec='seconds'),len(df),str(normalized_destination.relative_to(ROOT)),dataset_id))
            batch=[]
            for row in clean.to_dict('records'):
                batch.append((dataset_id,str(row['encounter_id']),str(row.get('patient_nbr') or ''),json.dumps(row,ensure_ascii=False,default=str)))
                if len(batch)>=1000:
                    con.executemany('INSERT INTO hospitalizations(dataset_id,encounter_id,patient_nbr,raw_json) VALUES(?,?,?,?)',batch);batch.clear()
            if batch:con.executemany('INSERT INTO hospitalizations(dataset_id,encounter_id,patient_nbr,raw_json) VALUES(?,?,?,?)',batch)
            con.executemany('''INSERT INTO dataset_columns(dataset_id,column_name,data_type,role,missing_percent,unique_count,position)
                VALUES(?,?,?,?,?,?,?)''',[(dataset_id,m['name'],m['kind'],('numeric_feature_or_regression_target' if m['kind']=='numeric' else 'categorical_feature_or_classification_target'),m['missing'],m['unique'],i) for i,m in enumerate(metadata)])
        # Logging is secondary: a logging failure must not report a committed
        # replacement as failed or delete the CSV now referenced by the database.
        try:
            log_event('Обновление датасета',f'Набор #{dataset_id}: {len(df)} строк, {len(metadata)} столбцов')
        except Exception:
            app.logger.exception('Не удалось записать событие обновления датасета')
        return jsonify(ok=True,dataset_id=dataset_id,rows=len(df),columns=len(metadata),message=('Содержимое датасета обновлено. ' + (f'Обнаружено {len([c for c in df.columns if c not in ("encounter_id","patient_nbr")])} факторов; в одном эксперименте разрешено выбрать не более 200, остальные сохранены.' if len([c for c in df.columns if c not in ("encounter_id","patient_nbr")])>MAX_FACTORS else '')))
    except sqlite3.OperationalError as e:
        destination.unlink(missing_ok=True)
        normalized_destination.unlink(missing_ok=True)
        if 'locked' in str(e).lower() or 'busy' in str(e).lower():
            return jsonify(error='База данных сейчас занята другой операцией. Подождите несколько секунд и повторите замену CSV.'),503
        return jsonify(error=str(e)),500
    except Exception as e:
        destination.unlink(missing_ok=True)
        normalized_destination.unlink(missing_ok=True)
        return jsonify(error=str(e)),400


STUDIO_EXAMPLES = {
    'wisconsin': 'Wisconsin Breast Cancer · классификация · 569 строк',
    'diabetes_progression': 'Diabetes Progression · регрессия · 442 строки',
    'wine_binary': 'Wine · бинарная классификация · 178 строк',
}


@app.post('/studio/example')
def studio_import_example():
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

    key = request.form.get('example')
    if key not in STUDIO_EXAMPLES:
        abort(400)
    frame = {
        'wisconsin': load_breast_cancer,
        'diabetes_progression': load_diabetes,
        'wine_binary': load_wine,
    }[key](as_frame=True).frame
    if key == 'wine_binary':
        frame['target'] = frame['target'].eq(0).astype(int)
    path = DATA_DIR / f'{key}.csv'
    frame.to_csv(path, index=False)
    dataset_id, _ = import_csv(path, enforce_limit=True)
    return redirect(url_for('studio', dataset_id=dataset_id))


@app.get('/studio')
def studio():
    dataset_id=request.args.get('dataset_id', type=int)
    selected=query('SELECT * FROM datasets WHERE id=?',(dataset_id,)) if dataset_id else []
    ds=selected[0] if selected else current_dataset()
    columns=query('SELECT * FROM dataset_columns WHERE dataset_id=? ORDER BY position',(ds['id'],)) if ds else []
    return render_template('studio.html',dataset=ds,datasets=dataset_rows(),columns=columns,examples=STUDIO_EXAMPLES,active='studio')

@app.get('/api/studio/dataset/<int:dataset_id>')
def studio_dataset(dataset_id):
    ds=query('SELECT * FROM datasets WHERE id=?',(dataset_id,))
    if not ds: return jsonify(error='Датасет не найден.'),404
    df=dataframe_for(ds[0])
    if df is None: return jsonify(error='CSV-файл недоступен.'),404
    overrides=dataset_type_overrides(dataset_id)
    effective_overrides, type_warnings = validate_type_overrides(df, overrides)
    # GET endpoint is deliberately read-only. Persisting automatic type fixes here
    # caused concurrent writes while a CSV replacement was updating the same DB.
    # The effective fallback is applied to this response; explicit user changes
    # are persisted only by the POST column-type endpoint.
    overrides=effective_overrides
    df=normalize_frame(df,overrides)
    columns=infer_columns(df,overrides)
    # Для старых импортов метаданные создаются при первом обращении.
    # Do not backfill dataset_columns from GET: page refreshes must not acquire
    # a SQLite write lock while another request is replacing the CSV.
    summaries=[]
    for c in columns:
        series=df[c['name']].dropna()
        item={'name':c['name'],'kind':c['kind'],'missing':c['missing'],'unique':c['unique']}
        if c['kind']=='numeric':
            vals=pd.to_numeric(series,errors='coerce').dropna()
            item.update(mean=round(float(vals.mean()),3) if len(vals) else None, median=round(float(vals.median()),3) if len(vals) else None, min=float(vals.min()) if len(vals) else None, max=float(vals.max()) if len(vals) else None)
            # Histogram with a bounded number of bins for fast first-page rendering.
            if len(vals):
                counts, edges = np.histogram(vals.to_numpy(dtype=float), bins=min(12, max(5, int(np.sqrt(len(vals))))))
                item['histogram']=[{'label':f'{edges[i]:.3g}–{edges[i+1]:.3g}','count':int(counts[i]),'left':float(edges[i]),'right':float(edges[i+1])} for i in range(len(counts))]
            else:
                item['histogram']=[]
        else:
            item['top_values']={str(k):int(v) for k,v in series.astype(str).value_counts().head(8).items()}
        summaries.append(item)
    # Correlation matrix is descriptive only; limit to the first 10 numeric columns.
    numeric_names=[c['name'] for c in columns if c['kind']=='numeric'][:10]
    if numeric_names:
        corr=df[numeric_names].apply(pd.to_numeric,errors='coerce').corr(method='pearson')
        correlation={'columns':numeric_names,'values':[[round(float(v),3) if pd.notna(v) else None for v in row] for row in corr.to_numpy()]}
    else:
        correlation={'columns':[],'values':[]}
    saved_types=overrides
    saved_roles=dataset_role_overrides(dataset_id)
    for c in columns:
        c['manual_override']=c['name'] in saved_types
        c['role']=saved_roles.get(c['name'],'auto')
    return jsonify(dataset={'id':dataset_id,'name':ds[0]['name'],'rows':len(df),'columns':len(columns)},columns=columns,summaries=summaries,correlation=correlation,
                   experiments=query('''SELECT id, target_column, created_at FROM experiments
                       WHERE dataset_id=? AND task_type_id IS NOT NULL ORDER BY id DESC''',(dataset_id,)),
                   preview=df.head(8).replace({np.nan:None}).astype(object).to_dict('records'),type_warnings=list(type_warnings.values()))

@app.post('/api/studio/dataset/<int:dataset_id>/column-type')
def studio_set_column_type(dataset_id):
    cfg=request.get_json(silent=True) or {}
    column=str(cfg.get('column','')).strip()
    data_type=cfg.get('data_type')
    if data_type not in ('numeric','categorical'):
        return jsonify(error='Тип должен быть numeric или categorical.'),400
    # dataframe_for() needs both id and filepath; selecting only id caused KeyError.
    ds=query('SELECT * FROM datasets WHERE id=?',(dataset_id,))
    if not ds:return jsonify(error='Датасет не найден.'),404
    exists=query('SELECT id FROM dataset_columns WHERE dataset_id=? AND column_name=?',(dataset_id,column))
    if not exists:return jsonify(error='Столбец не найден.'),404
    try:
        source=dataframe_for(ds[0])
    except Exception as exc:
        app.logger.exception('Не удалось прочитать CSV при изменении типа столбца')
        return jsonify(ok=False,error=f'Не удалось прочитать CSV-файл датасета: {exc}'),500
    if source is None:return jsonify(error='CSV-файл недоступен.'),404
    warning=None
    if data_type=='numeric':
        effective, warnings=validate_type_overrides(source,{column:'numeric'})
        warning=warnings.get(column)
        if warning:
            data_type='categorical'
    with connect() as con:
        con.execute('UPDATE dataset_columns SET manual_data_type=?, data_type=?, role=? WHERE dataset_id=? AND column_name=?',
                    (data_type,data_type,('numeric_feature_or_regression_target' if data_type=='numeric' else 'categorical_feature_or_classification_target'),dataset_id,column))
    log_event('Изменение типа столбца',f'Датасет #{dataset_id}, {column}: {data_type}')
    message=warning['message'] if warning else 'Тип столбца сохранён. Список целевых переменных будет обновлён.'
    return jsonify(ok=True,column=column,data_type=data_type,message=message,warning=warning)


@app.post('/api/studio/dataset/<int:dataset_id>/column-role')
def studio_set_column_role(dataset_id):
    cfg=request.get_json(silent=True) or {}
    column=str(cfg.get('column','')).strip()
    role=cfg.get('role')
    if role not in ('auto','feature','target','exclude'):
        return jsonify(error='Роль должна быть auto, feature, target или exclude.'),400
    ds=query('SELECT id FROM datasets WHERE id=?',(dataset_id,))
    if not ds:return jsonify(error='Датасет не найден.'),404
    exists=query('SELECT id FROM dataset_columns WHERE dataset_id=? AND column_name=?',(dataset_id,column))
    if not exists:return jsonify(error='Столбец не найден.'),404
    with connect() as con:
        con.execute('UPDATE dataset_columns SET manual_role=? WHERE dataset_id=? AND column_name=?',
                    (None if role=='auto' else role,dataset_id,column))
    log_event('Изменение роли столбца',f'Датасет #{dataset_id}, {column}: {role}')
    return jsonify(ok=True,column=column,role=role,message='Роль столбца сохранена.')


@app.get('/api/studio/target-options/<int:dataset_id>')
def studio_target_options(dataset_id):
    ds=query('SELECT * FROM datasets WHERE id=?',(dataset_id,))
    if not ds: return jsonify(error='Датасет не найден.'),404
    source=dataframe_for(ds[0])
    if source is None:return jsonify(error='CSV-файл недоступен.'),404
    overrides=dataset_type_overrides(dataset_id)
    df=normalize_frame(source,overrides)
    columns=infer_columns(df,overrides)
    roles=dataset_role_overrides(dataset_id)
    regression=[c['name'] for c in columns if c['kind']=='numeric' and df[c['name']].nunique(dropna=True)>1]
    classification=[]
    classification_details={}
    for c in columns:
        if c['kind'] != 'categorical':
            continue
        mapping=binary_target_mapping(df[c['name']], strict=True)
        if mapping is not None:
            classification.append(c['name'])
            counts={0:0,1:0}
            for raw_value,class_value in mapping.items():
                counts[class_value]=int((df[c['name']]==raw_value).sum())
            classification_details[c['name']]={
                'mapping':{str(k):int(v) for k,v in mapping.items()},
                'counts':{'0':counts[0],'1':counts[1]},
                'minority_count':min(counts.values())
            }
    for c in columns:c['role']=roles.get(c['name'],'auto')
    return jsonify(regression=regression,classification=classification,
                   classification_details=classification_details,columns=columns,excluded_factors=TARGET_DEPENDENCIES)

@app.post('/api/studio/imbalance')
def studio_imbalance():
    cfg=request.get_json(silent=True) or {}; ds=query('SELECT * FROM datasets WHERE id=?',(cfg.get('dataset_id'),))
    if not ds:return jsonify(error='Датасет не найден.'),404
    source=dataframe_for(ds[0])
    if source is None:return jsonify(error='CSV-файл недоступен.'),404
    df=normalize_frame(source,dataset_type_overrides(ds[0]['id'])); target=cfg.get('target')
    if target not in df:return jsonify(error='Целевой признак не найден.'),400
    mapping=binary_target_mapping(df[target], strict=True)
    if mapping is None:return jsonify(error='Для классификации нужна целевая переменная ровно с двумя фактическими значениями.'),400
    y=df[target].replace('Не указано',np.nan).map(mapping).dropna().astype(int)
    return jsonify(imbalance=imbalance_info(y),target_mapping={str(k):v for k,v in mapping.items()})

@app.post('/api/studio/preprocessing-preview')
def studio_preprocessing_preview():
    """Показывает реальные значения факторов до/после преобразования.

    Преобразователь обучается только на train-части того же разбиения,
    которое использует универсальный эксперимент.
    """
    cfg=request.get_json(silent=True) or {}
    try:
        dataset_id=int(cfg.get('dataset_id'))
        ds=query('SELECT * FROM datasets WHERE id=?',(dataset_id,))
        if not ds: raise ValueError('Датасет не найден.')
        source=dataframe_for(ds[0])
        if source is None: raise ValueError('CSV-файл датасета недоступен.')
        task_type=cfg.get('task_type')
        target=str(cfg.get('target') or '')
        features=list(dict.fromkeys(cfg.get('features') or []))
        if task_type not in ('regression','classification'):
            raise ValueError('Выберите тип задачи.')
        if not features or len(features)>MAX_FACTORS:
            raise ValueError('Выберите от 1 до 200 факторов.')
        options = studio_target_options(dataset_id).get_json()
        if target not in options.get(task_type, []):
            raise ValueError('Выберите целевой признак, совместимый с типом задачи.')
        df=normalize_frame(source,dataset_type_overrides(dataset_id))
        data,X,y,categorical,numeric,prep,target_mapping=prepare_xy(
            df,target,features,task_type,cfg.get('encoding') or {},
            cfg.get('scaling','StandardScaler'), dataset_type_overrides(dataset_id))
        if 'patient_nbr' not in data:
            data['patient_nbr']=data['encounter_id'].astype(str)
        val_fraction=float(cfg.get('val_fraction',.1)) if task_type=='classification' else 0.0
        splits=split_indices(data,float(cfg.get('test_fraction',.2)),val_fraction,
                             int(cfg.get('seed',42)),stratify_y=y if task_type=='classification' else None)
        train_ix=splits['train']
        if len(train_ix)<2: raise ValueError('Недостаточно строк в обучающей выборке для предобработки.')
        # fit_transform только на train: валидация и тест не влияют на
        # импутацию, масштабирование и кодирование. Для TargetEncoder это
        # также сохраняет кросс-фиттинг, используемый Pipeline при обучении.
        train_X=X.iloc[train_ix]
        train_y=y.iloc[train_ix]
        train_transformed=prep.fit_transform(train_X,train_y)
        sample_positions=np.arange(min(8,len(train_ix)))
        sample=train_X.iloc[sample_positions].copy()
        transformed=train_transformed[sample_positions]
        names=[str(n) for n in prep.get_feature_names_out()]
        if hasattr(transformed,'toarray'):
            transformed=transformed.toarray()
        else:
            transformed=np.asarray(transformed)
        # Ограничиваем ширину таблицы, но сообщаем полное число признаков.
        positions=list(range(min(18,len(names))))
        values=[]
        for row in transformed[:,positions]:
            values.append([round(float(v),5) if np.isfinite(v) else None for v in row])
        original=sample.replace({np.nan:None}).astype(object).to_dict('records')
        counts={k:int(len(v)) for k,v in splits.items()}
        return jsonify(ok=True,original_columns=list(sample.columns),original_rows=original,
            transformed_columns=[names[i] for i in positions],transformed_rows=values,
            total_columns=len(names),train_rows=counts['train'],
            validation_rows=counts['validation'],test_rows=counts['test'],
            message='Параметры предобработки обучены только на обучающей выборке. Показаны одни и те же строки до и после преобразования.',
            target_mapping={str(k):v for k,v in (target_mapping or {}).items()})
    except Exception as e:
        return jsonify(error=str(e)),400


@app.post('/api/studio/train')
def studio_train():
    cfg=request.get_json(silent=True) or {}
    try:
        dataset_id=int(cfg.get('dataset_id')); ds=query('SELECT * FROM datasets WHERE id=?',(dataset_id,))
        if not ds: raise ValueError('Датасет не найден.')
        source=dataframe_for(ds[0])
        if source is None: raise ValueError('CSV-файл датасета недоступен.')
        df=normalize_frame(source,dataset_type_overrides(dataset_id)); task_type=cfg.get('task_type'); target=cfg.get('target')
        features=cfg.get('features') or []; selected=list(dict.fromkeys(cfg.get('metrics') or []))
        options = studio_target_options(dataset_id).get_json()
        if target not in options.get(task_type, []):
            raise ValueError('Целевая переменная несовместима с типом задачи.')
        allowed={'regression':['MAE','MSE','RMSE','R2'],'classification':['Accuracy','Precision','Recall','F1','ROC-AUC']}
        if task_type not in allowed: raise ValueError('Выберите тип задачи.')
        if not selected or any(m not in allowed[task_type] for m in selected): raise ValueError('Выберите допустимые метрики.')
        if not features or len(features) > MAX_FACTORS:
            raise ValueError('Выберите от 1 до 200 факторов.')
        scaling=cfg.get('scaling','StandardScaler')
        encoding=cfg.get('encoding') or {}
        if not isinstance(encoding,dict): raise ValueError('Некорректные настройки кодирования.')
        data,X,y,categorical,numeric,prep,target_mapping=prepare_xy(df,target,features,task_type,encoding,scaling,dataset_type_overrides(dataset_id))
        # Исключаем строки без идентификатора пациента и целевого значения; train/val/test не пересекаются по пациентам.
        if 'patient_nbr' not in data:data['patient_nbr']=data['encounter_id'].astype(str)
        val_fraction=float(cfg.get('val_fraction',.1)) if task_type=='classification' else 0.0
        splits=split_indices(data,float(cfg.get('test_fraction',.2)),val_fraction,int(cfg.get('seed',42)),stratify_y=y if task_type=='classification' else None)
        threshold_mode=cfg.get('threshold_mode','auto')
        if threshold_mode not in ('auto','manual'): raise ValueError('Неизвестный режим выбора порога.')
        threshold=float(cfg.get('threshold',.5))
        if not .05<=threshold<=.95:raise ValueError('Порог должен быть от 0.05 до 0.95.')
        model=build_pipeline(prep,task_type,cfg.get('algorithm','default'))
        model.fit(X.iloc[splits['train']],y.iloc[splits['train']])
        val_probs=None
        threshold_tuned=task_type=='classification' and threshold_mode=='auto'
        if threshold_tuned and not len(splits['validation']):
            raise ValueError('Для автоматического порога задайте ненулевую долю валидационной выборки.')
        if threshold_tuned:
            val_probs=model.predict_proba(X.iloc[splits['validation']])[:,1]
            # Автоматический порог максимизирует F1 на validation, не используя test.
            from sklearn.metrics import f1_score
            candidates=np.arange(.10,.91,.01)
            threshold=float(max(candidates,key=lambda t:f1_score(y.iloc[splits['validation']],(val_probs>=t).astype(int),zero_division=0)))
        now=datetime.now().isoformat(timespec='seconds')
        model_path=MODEL_DIR/('studio_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.joblib');joblib.dump(model,model_path)
        split_results={};split_counts={};regression_test_points=[];regression_factor_points=[];regression_scatter_feature=(numeric[0] if numeric else None)
        idmap=ensure_hospitalizations(dataset_id,source)
        try:
            with connect() as con:
                task_type_id=con.execute('SELECT id FROM task_types WHERE code=?',(task_type,)).fetchone()['id']
                expcur=con.execute('''INSERT INTO experiments(task_id,dataset_id,created_at,algorithm,seed,test_fraction,validation_fraction,alpha,intercept,
                    features_json,preprocessing_json,model_file,sklearn_version,status,task_type_id,target_column,threshold,selected_metrics_json,hypothesis)
                    VALUES(1,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (dataset_id,now,cfg.get('algorithm','LinearRegression' if task_type=='regression' else 'LogisticRegression'),int(cfg.get('seed',42)),
                     float(cfg.get('test_fraction',.2)),val_fraction,1.0,0.0,json.dumps(features,ensure_ascii=False),
                     json.dumps({'categorical':categorical,'numeric':numeric,'encoding':encoding,'scaling':scaling,'threshold_mode':threshold_mode,'target_mapping':{str(k):v for k,v in (target_mapping or {}).items()}},ensure_ascii=False),str(model_path.relative_to(ROOT)),sklearn.__version__,'Обучена',
                     task_type_id,target,threshold if task_type=='classification' else None,json.dumps(selected),str(cfg.get('hypothesis',''))[:2000]))
                exp_id=expcur.lastrowid
                modelcur=con.execute('INSERT INTO models(name,algorithm,task_type_id,model_file,sklearn_version,created_at,metadata_json) VALUES(?,?,?,?,?,?,?)', ('Модель универсального эксперимента',cfg.get('algorithm','LinearRegression' if task_type=='regression' else 'LogisticRegression'),task_type_id,str(model_path.relative_to(ROOT)),sklearn.__version__,now,json.dumps({'scope':'universal','target':target},ensure_ascii=False)))
                con.execute('UPDATE experiments SET model_id=? WHERE id=?',(modelcur.lastrowid,exp_id))
                # Сохраняем интерпретируемые веса для линейной и логистической
                # регрессии; для RandomForest используем feature_importances_.
                try:
                    names=model.named_steps['preprocessing'].get_feature_names_out()
                    estimator=model.named_steps['model']
                    if hasattr(estimator,'coef_'):
                        weights=np.asarray(estimator.coef_)
                        if weights.ndim>1:
                            weights=weights[0]  # бинарная логистическая регрессия
                        weights=weights.reshape(-1)
                    elif hasattr(estimator,'feature_importances_'):
                        weights=np.asarray(estimator.feature_importances_).reshape(-1)
                    else:
                        weights=[]
                    con.executemany('INSERT INTO coefficients(experiment_id,feature,coefficient) VALUES(?,?,?)',
                        [(exp_id,str(name),float(value)) for name,value in zip(names,weights)
                         if np.isfinite(value)])
                except Exception:
                    pass
                for split,ix in splits.items():
                    if not len(ix):continue
                    part=data.iloc[ix]; yy=y.iloc[ix]
                    if task_type=='regression':
                        pred=model.predict(X.iloc[ix]); values=evaluate_regression(yy,pred,selected)
                        if split=='test':
                            regression_test_points=[{'actual':float(a),'predicted':float(p)} for a,p in zip(yy,pred)
                                                    if np.isfinite(a) and np.isfinite(p)]
                            if regression_scatter_feature:
                                factor_values=pd.to_numeric(part[regression_scatter_feature],errors='coerce')
                                factor_frame=pd.DataFrame({'x':factor_values,'y':yy}).dropna()
                                if len(factor_frame)>900:
                                    factor_frame=factor_frame.sample(n=900,random_state=42)
                                regression_factor_points=[{'x':float(x),'y':float(y)} for x,y in factor_frame.itertuples(index=False,name=None)]
                    else:
                        probs=model.predict_proba(X.iloc[ix])[:,1]; values=evaluate_classification(yy,probs,threshold,selected)
                    split_results[split]=values;split_counts[split]=len(ix)
                    metric_ids={r['code']:r['id'] for r in con.execute('SELECT id,code FROM metric_catalog')}
                    patient_count=int(part['patient_nbr'].nunique()) if 'patient_nbr' in part else len(part)
                    for metric_code,metric_value in values.items():
                        if metric_code in metric_ids and isinstance(metric_value,(int,float,np.integer,np.floating)) and np.isfinite(metric_value):
                            con.execute('''INSERT OR REPLACE INTO metric_values(experiment_id,metric_id,split,model_type,value,n_rows,n_patients)
                                VALUES(?,?,?,?,?,?,?)''',(exp_id,metric_ids[metric_code],split,'Основная',float(metric_value),len(part),patient_count))
                    for idx in ix:
                        encounter=str(data.iloc[idx]['encounter_id']);hid=idmap.get(encounter)
                        if hid:con.execute('INSERT OR IGNORE INTO sample_membership(experiment_id,hospitalization_id,split) VALUES(?,?,?)',(exp_id,hid,split))
                    if task_type=='regression':
                        for encounter,actual,predicted in zip(part['encounter_id'],yy,pred):
                            con.execute('INSERT INTO predictions(experiment_id,hospitalization_id,split,actual,predicted,created_at) VALUES(?,?,?,?,?,?)',
                                (exp_id,idmap.get(str(encounter)),split,float(actual),float(predicted),now))
                    else:
                        for encounter,actual,predicted in zip(part['encounter_id'],yy,(probs>=threshold).astype(int)):
                            con.execute('INSERT INTO predictions(experiment_id,hospitalization_id,split,actual,predicted,created_at) VALUES(?,?,?,?,?,?)',
                                (exp_id,idmap.get(str(encounter)),split,float(actual),float(predicted),now))
                con.execute('INSERT INTO event_log(at,action,details,experiment_id) VALUES(?,?,?,?)',(now,'Универсальный эксперимент',f'{task_type}; target={target}; сохранены выборки: {split_counts}',exp_id))
        except Exception:
            model_path.unlink(missing_ok=True);raise
        return jsonify(ok=True,id=exp_id,task_type=task_type,target=target,target_mapping={str(k):v for k,v in (target_mapping or {}).items()},threshold=threshold if task_type=='classification' else None,threshold_mode=threshold_mode,threshold_tuned=threshold_tuned,
            model_name=('Линейная регрессия (LinearRegression)' if task_type=='regression' else 'Логистическая регрессия (LogisticRegression, class_weight=balanced)'),algorithm=('LinearRegression' if task_type=='regression' else 'LogisticRegression'),features=features,preprocessing=('Числовые: медиана + '+scaling+'; категориальные: наиболее частое значение + выбранное кодирование ('+', '.join(f'{k}: {v}' for k,v in encoding.items()) or 'One-Hot по умолчанию')+')',hypothesis=str(cfg.get('hypothesis',''))[:2000],metrics=split_results,counts=split_counts,imbalance=imbalance_info(y) if task_type=='classification' else None,
            test_scatter=regression_test_points if task_type=='regression' else None,
            factor_scatter={'feature':regression_scatter_feature,'points':regression_factor_points} if task_type=='regression' else None,
            message=('Модель обучена. Выборки сохранены в SQLite.' if task_type=='regression' else 'Модель обучена. Train/validation/test сохранены в SQLite.'))
    except Exception as e:return jsonify(error=str(e)),400

@app.get('/api/studio/experiment/<int:exp_id>/samples')
def studio_samples(exp_id):
    split=request.args.get('split','train')
    if split not in ('train','validation','test'):return jsonify(error='Некорректная выборка.'),400
    exp=query('SELECT task_type_id FROM experiments WHERE id=?',(exp_id,))
    if not exp:return jsonify(error='Эксперимент не найден.'),404
    page=max(1,request.args.get('page',1,type=int))
    per_page=request.args.get('per_page',50,type=int)
    per_page=max(10,min(200,per_page or 50))
    count=query('SELECT COUNT(*) n FROM sample_membership WHERE experiment_id=? AND split=?',(exp_id,split))[0]['n']
    if count == 0:
        # Repair older experiments whose predictions were saved before sample_membership was populated.
        with connect() as con:
            con.execute('''INSERT OR IGNORE INTO sample_membership(experiment_id,hospitalization_id,split)
                SELECT experiment_id,hospitalization_id,COALESCE(split,'train') FROM predictions
                WHERE experiment_id=? AND hospitalization_id IS NOT NULL AND split IN ('train','validation','test')''', (exp_id,))
        count=query('SELECT COUNT(*) n FROM sample_membership WHERE experiment_id=? AND split=?',(exp_id,split))[0]['n']
    rows=query('''SELECT h.encounter_id,h.patient_nbr,h.raw_json FROM sample_membership sm
        JOIN hospitalizations h ON h.id=sm.hospitalization_id WHERE sm.experiment_id=? AND sm.split=?
        ORDER BY h.id LIMIT ? OFFSET ?''',(exp_id,split,per_page,(page-1)*per_page))
    result=[]
    for row in rows:
        try:
            record=json.loads(row['raw_json'])
            if 'readmitted' in record and 'readmitted_30d' not in record:
                record['readmitted_30d']={'<30':1,'NO':0,'>30':0}.get(str(record['readmitted']))
            result.append(record)
        except Exception:pass
    pages=max(1,(count+per_page-1)//per_page)
    return jsonify(split=split,count=count,rows=result,page=page,pages=pages,per_page=per_page)

@app.get('/api/studio/experiment/<int:exp_id>/samples.csv')
def studio_samples_csv(exp_id):
    import io
    from flask import Response
    split=request.args.get('split','train')
    if split not in ('train','validation','test'): return jsonify(error='Некорректная выборка.'),400
    rows=query('''SELECT h.encounter_id,h.patient_nbr,h.raw_json FROM sample_membership sm
        JOIN hospitalizations h ON h.id=sm.hospitalization_id WHERE sm.experiment_id=? AND sm.split=? ORDER BY h.id''',(exp_id,split))
    records=[]
    for row in rows:
        try:
            record=json.loads(row['raw_json'])
            if 'readmitted' in record and 'readmitted_30d' not in record:
                record['readmitted_30d']={'<30':1,'NO':0,'>30':0}.get(str(record['readmitted']))
            records.append(record)
        except Exception: pass
    if not records:return jsonify(error='Выборка пуста или эксперимент не найден.'),404
    frame=pd.DataFrame(records); stream=io.StringIO(); frame.to_csv(stream,index=False,encoding='utf-8-sig')
    return Response(stream.getvalue(),mimetype='text/csv; charset=utf-8',headers={'Content-Disposition':f'attachment; filename=experiment_{exp_id}_{split}.csv'})

@app.get('/api/studio/experiment/<int:exp_id>')
def studio_experiment(exp_id):
    rows=query('SELECT * FROM experiments WHERE id=?',(exp_id,))
    if not rows:return jsonify(error='Эксперимент не найден.'),404
    e=rows[0]
    coef=query('SELECT feature,coefficient FROM coefficients WHERE experiment_id=?',(exp_id,))
    coef=sorted(coef,key=lambda row:abs(row['coefficient']),reverse=True)[:30]
    saved_features=json.loads(e['features_json'])
    leaked_factors=[name for name in TARGET_DEPENDENCIES.get(e['target_column'], []) if name in saved_features]
    config=json.loads(e['preprocessing_json'] or '{}')
    return jsonify(dataset_id=e['dataset_id'],seed=e['seed'],test_fraction=e['test_fraction'],
                   val_fraction=e['validation_fraction'],encoding=config.get('encoding', {}),
                   scaling=config.get('scaling', 'StandardScaler'),
                   threshold_mode=config.get('threshold_mode', 'manual'),id=exp_id,leaked_factors=leaked_factors,algorithm=e['algorithm'],target=e['target_column'],task_type_id=e['task_type_id'],threshold=e['threshold'],
                   features=json.loads(e['features_json']),metrics=json.loads(e['selected_metrics_json']),hypothesis=e['hypothesis'],
                   coefficients=coef,task_type=(query('SELECT code FROM task_types WHERE id=?',(e['task_type_id'],))[0]['code'] if e['task_type_id'] else 'regression'),
                   splits={r['split']:r['n'] for r in query('SELECT split,COUNT(*) n FROM sample_membership WHERE experiment_id=? GROUP BY split',(exp_id,))})


@app.get('/api/studio/experiment/<int:exp_id>/records')
def studio_experiment_records(exp_id):
    rows=query('SELECT id,dataset_id,target_column FROM experiments WHERE id=?',(exp_id,))
    if not rows:return jsonify(error='Эксперимент не найден.'),404
    exp=rows[0]
    ds=query('SELECT * FROM datasets WHERE id=?',(exp['dataset_id'],))
    frame=dataframe_for(ds[0] if ds else None)
    if frame is None:return jsonify(error='Исходный CSV датасета недоступен.'),400
    if 'encounter_id' not in frame.columns:return jsonify(error='В датасете отсутствует идентификатор записи.'),400
    target=exp['target_column']
    records=[]
    for _,row in frame.head(300).iterrows():
        records.append({'id':str(row['encounter_id']),'target':(None if target not in frame or pd.isna(row.get(target)) else str(row.get(target)))})
    return jsonify(records=records)


@app.post('/api/studio/experiment/<int:exp_id>/predict')
def studio_experiment_predict(exp_id):
    rows=query('SELECT * FROM experiments WHERE id=?',(exp_id,))
    if not rows:return jsonify(error='Эксперимент не найден.'),404
    exp=rows[0]
    ds=query('SELECT * FROM datasets WHERE id=?',(exp['dataset_id'],))
    source=dataframe_for(ds[0] if ds else None)
    if source is None:return jsonify(error='Исходный CSV датасета недоступен.'),400
    source=normalize_frame(source,dataset_type_overrides(exp['dataset_id']))
    record=str((request.get_json(silent=True) or {}).get('encounter_id',''))
    if 'encounter_id' not in source.columns:return jsonify(error='В датасете отсутствует идентификатор записи.'),400
    example=source[source['encounter_id'].astype(str)==record].head(1)
    if example.empty:return jsonify(error='Запись не найдена в исходном датасете.'),404
    model_path=Path(exp['model_file'])
    if not model_path.is_absolute():model_path=ROOT/model_path
    if not model_path.exists():return jsonify(error='Файл обученной модели отсутствует.'),404
    model=joblib.load(model_path)
    features=json.loads(exp['features_json'])
    missing=[f for f in features if f not in example.columns]
    if missing:return jsonify(error='В исходной записи отсутствуют факторы: '+', '.join(missing)),400
    X=example[features]
    task_type='classification' if exp['task_type_id']==2 else 'regression'
    if task_type=='classification':
        probability=float(model.predict_proba(X)[0,1])
        threshold=float(exp['threshold'] if exp['threshold'] is not None else .5)
        predicted=int(probability>=threshold)
        result={'probability_class_1':probability,'threshold':threshold,'predicted_class':predicted}
    else:
        result={'prediction':float(model.predict(X)[0])}
    target=exp['target_column']
    actual=None
    if target in example.columns and pd.notna(example.iloc[0][target]):actual=str(example.iloc[0][target])
    result.update(encounter_id=record,actual=actual,features={f:(None if pd.isna(example.iloc[0][f]) else str(example.iloc[0][f])) for f in features})
    return jsonify(result)

@app.get('/regression/<int:task_id>')
def task_view(task_id):
    if task_id not in TASKS:
        abort(404)
    ds = dataset_for_task(task_id)
    exps = query("SELECT * FROM experiments WHERE task_id=? AND (selected_metrics_json='[]' OR task_type_id IS NULL) ORDER BY id DESC LIMIT 100",(task_id,))
    current_id = request.args.get('experiment',type=int)
    current_exp = next((e for e in exps if e['id']==current_id),exps[0] if exps else None)
    dataset = dataframe_for(ds)
    required_columns=set(TASKS[task_id]['features']+[TASKS[task_id]['target'],'patient_nbr'])
    if dataset is not None and not required_columns.issubset(dataset.columns):
        flash('Текущий датасет не содержит столбцы этой учебной задачи. Откройте универсальный конструктор или выберите исходный Diabetes CSV.','warning')
        return redirect(url_for('studio'))
    overview = None
    if dataset is not None:
        target = TASKS[task_id]['target']
        overview = {'rows':len(dataset),'patients':int(dataset['patient_nbr'].nunique()),
                    'mean':float(dataset[target].mean()),'columns':len(dataset.columns)}
    return render_template(f'task_{task_id}.html',task_id=task_id,task=TASKS[task_id],tasks=TASKS, dataset=ds,
        datasets=dataset_rows(), overview=overview, experiments=exps, experiment=current_exp,
        features=TASKS[task_id]['features'], hypothesis=HYPOTHESES[task_id],
        steps=STEP_NAMES,description=DESCRIPTIONS[task_id],active=str(task_id))


@app.get('/api/analysis/<int:task_id>')
def analysis(task_id):
    if task_id not in TASKS: abort(404)
    ds = dataset_for_task(task_id)
    df = dataframe_for(ds)
    if df is None: return jsonify(error='Не найден доступный CSV-датасет для учебной задачи. Импортируйте исходный Diabetes CSV или выберите совместимый набор.'),400
    task = TASKS[task_id]
    target = task['target']
    cols = task['features']
    required = set(cols + [target, 'encounter_id', 'patient_nbr'])
    absent = sorted(required - set(df.columns))
    if absent:
        return jsonify(error='Выбранный датасет не содержит столбцы учебного сценария: ' + ', '.join(absent)), 400
    missing = [{'name':c,'value':round(float(df[c].isna().mean()*100),1)} for c in cols]
    hist = df[target].value_counts().sort_index().reset_index()
    hist.columns = ['label','value']
    preview = df[['encounter_id','patient_nbr']+cols+[target]].head(14).replace({np.nan:None}).to_dict('records')
    result = {'histogram':hist.to_dict('records'),'missing':missing,'preview':preview,
              'stats':{'min':float(df[target].min()),'max':float(df[target].max()),'median':float(df[target].median())}}
    chosen = request.args.get('factor') or cols[0]
    if chosen not in cols: chosen = cols[0]
    sample = df[[chosen,target]].dropna()
    if chosen in CATEGORICAL:
        agg = (sample.groupby(chosen,observed=True)[target].agg(['mean','count'])
               .sort_values('count',ascending=False).head(12).reset_index())
        result['relationship'] = [{'label':str(row[chosen]),'value':round(float(row['mean']),2),'count':int(row['count'])}
                                  for _,row in agg.iterrows()]
        result['relation_type'] = 'category'
    else:
        bins = sample.groupby(chosen,observed=True)[target].agg(['mean','count']).reset_index().sort_values(chosen).head(25)
        result['relationship'] = [{'label':str(row[chosen]),'value':round(float(row['mean']),2),'count':int(row['count'])}
                                  for _,row in bins.iterrows()]
        result['relation_type'] = 'numeric'
    return jsonify(result)


@app.get('/api/visualizations/<int:task_id>')
def visualizations(task_id):
    """Factor carousel data and Pearson correlation matrix for numeric features."""
    if task_id not in TASKS:
        abort(404)
    ds = dataset_for_task(task_id)
    df = dataframe_for(ds)
    if df is None:
        return jsonify(error='Не найден доступный CSV-датасет для учебной задачи. Импортируйте исходный Diabetes CSV или выберите совместимый набор.'), 400
    task = TASKS[task_id]
    target = task['target']
    required = set(task['features'] + [target])
    absent = sorted(required - set(df.columns))
    if absent:
        return jsonify(error='Выбранный датасет не содержит столбцы учебного сценария: ' + ', '.join(absent)), 400
    factors = []
    for col in task['features']:
        pair = df[[col, target]].dropna()
        if col in CATEGORICAL:
            # Codes and categories are labels, not continuous numeric quantities.
            grouped = (pair.groupby(col, observed=True)[target]
                       .agg(['mean', 'count', 'median']).sort_values('count', ascending=False)
                       .head(12))
            values = [{'label': str(idx), 'value': round(float(row['mean']), 3),
                       'median': round(float(row['median']), 3), 'count': int(row['count'])}
                      for idx, row in grouped.iterrows()]
            factors.append({'name': col, 'kind': 'category', 'values': values,
                            'n': int(len(pair))})
        else:
            pair = pair.copy()
            pair[col] = pd.to_numeric(pair[col], errors='coerce')
            pair = pair.dropna()
            # The scatter shows a deterministic representative sample, not all 100k points.
            sampled = pair.sample(n=min(900, len(pair)), random_state=42)
            points = [{'x': float(x), 'y': float(y)} for x, y in sampled.itertuples(index=False, name=None)]
            grouped = pair.groupby(col, observed=True)[target].agg(['mean', 'count']).reset_index()
            if len(grouped) > 35:
                grouped = grouped.sort_values('count', ascending=False).head(35).sort_values(col)
            means = [{'x': float(row[col]), 'y': round(float(row['mean']), 3),
                      'count': int(row['count'])} for _, row in grouped.iterrows()]
            corr = pair[col].corr(pair[target]) if len(pair) > 1 else float('nan')
            factors.append({'name': col, 'kind': 'numeric', 'points': points, 'means': means,
                            'correlation': round(float(corr), 4) if pd.notna(corr) else None,
                            'n': int(len(pair))})
    numeric_names = [x for x in task['features'] if x in NUMERIC] + [target]
    numeric_frame = df[numeric_names].apply(pd.to_numeric, errors='coerce')
    matrix = numeric_frame.corr(method='pearson')
    correlation = {'columns': numeric_names,
                   'values': [[round(float(value), 3) if pd.notna(value) else None
                               for value in row] for row in matrix.to_numpy()]}
    # Факторы, статистика для карусели и корреляционная матрица сохраняются в SQLite.
    now=datetime.now().isoformat(timespec='seconds')
    with connect() as con:
        for factor in factors:
            con.execute('''INSERT INTO analysis_results(dataset_id,task_id,analysis_type,factor_name,
                params_json,result_json,image_path,created_at) VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(dataset_id,task_id,analysis_type,factor_name)
                DO UPDATE SET result_json=excluded.result_json,created_at=excluded.created_at''',
                (ds['id'],task_id,'График фактора',factor['name'],
                 json.dumps({'target':target},ensure_ascii=False),json.dumps(factor,ensure_ascii=False),None,now))
        con.execute('''INSERT INTO analysis_results(dataset_id,task_id,analysis_type,factor_name,
            params_json,result_json,image_path,created_at) VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(dataset_id,task_id,analysis_type,factor_name)
            DO UPDATE SET result_json=excluded.result_json,created_at=excluded.created_at''',
            (ds['id'],task_id,'Корреляционная матрица','',
             json.dumps({'method':'pearson'},ensure_ascii=False),json.dumps(correlation,ensure_ascii=False),None,now))
    return jsonify(target=target, factors=factors, correlation=correlation)


def read_processing_config(config, features):
    encoding = config.get('encoding') or {}
    scaling = config.get('scaling') or {}
    if not isinstance(encoding,dict) or not isinstance(scaling,dict):
        raise ValueError('Некорректные настройки обработки факторов.')
    return validate_processing(features, encoding, scaling)


@app.post('/api/preprocessing-preview/<int:task_id>')
def preprocessing_preview(task_id):
    if task_id not in TASKS: abort(404)
    ds=current_dataset()
    df=dataframe_for(ds)
    if df is None: return jsonify(error='Сначала импортируйте CSV.'),400
    try:
        config=request.get_json(silent=True) or {}
        features=config.get('features',[])
        if not isinstance(features,list) or not features or any(f not in TASKS[task_id]['features'] for f in features):
            raise ValueError('Выберите хотя бы один фактор.')
        encoding,scaling=read_processing_config(config,features)
        usable=df.dropna(subset=[TASKS[task_id]['target'],'patient_nbr']).reset_index(drop=True)
        splits=split_by_patient(usable,float(config.get('test_fraction',.2)),
                               0.0,int(config.get('seed',42)))
        source=usable.iloc[splits['train']][features]
        pipe=build_model(features,'LinearRegression',1,encoding,scaling)
        # Здесь обучается ТОЛЬКО преобразователь, без расчёта коэффициентов регрессии.
        pipe.named_steps['preprocessing'].fit(source, usable.iloc[splits['train']][TASKS[task_id]['target']])
        result=transformed_preview(pipe,source)
        result.update({'encoding':encoding,'scaling':scaling,'train_rows':len(source),
                       'message':'Параметры обработки обучены только на train. Значения ниже — реальный фрагмент преобразованной матрицы.'})
        return jsonify(result)
    except Exception as e:
        return jsonify(error=str(e)),400


@app.post('/api/train/<int:task_id>')
def train(task_id):
    if task_id not in TASKS: abort(404)
    ds = current_dataset()
    if not ds: return jsonify(error='Сначала импортируйте датасет на главной странице.'),400
    df = dataframe_for(ds)
    if df is None: return jsonify(error='Исходный CSV недоступен.'),400
    config = request.get_json(silent=True) or {}
    features = config.get('features',[])
    if not isinstance(features,list) or not features or any(f not in TASKS[task_id]['features'] for f in features):
        return jsonify(error='Выберите хотя бы один корректный фактор.'),400
    try:
        test_fraction = float(config.get('test_fraction',0.2))
        val_fraction = 0.0  # В специализированных модулях линейной регрессии validation не используется.
        seed = int(config.get('seed',42))
        alpha = float(config.get('alpha',10))
        algorithm = config.get('algorithm','LinearRegression')
        if algorithm not in ('LinearRegression','Ridge'): raise ValueError('Неизвестный алгоритм.')
        if not .05 <= test_fraction <= .5:
            raise ValueError('Доли выборок заданы некорректно.')
        if not 0 <= seed <= 10000000: raise ValueError('Seed должен быть неотрицательным.')
        if not 0.001 <= alpha <= 100000: raise ValueError('Alpha вне допустимого диапазона.')
        usable = df.dropna(subset=[TASKS[task_id]['target'],'patient_nbr']).reset_index(drop=True)
        if usable['encounter_id'].duplicated().any(): raise ValueError('Повторяются ID госпитализаций.')
        splits = split_by_patient(usable,test_fraction,0.0,seed)
        if not len(splits['train']) or not len(splits['test']): raise ValueError('Выборки оказались пустыми.')
        encoding,scaling=read_processing_config(config,features)
        model = build_model(features,algorithm,alpha,encoding,scaling)
        train_part = usable.iloc[splits['train']]
        model.fit(train_part[features],train_part[TASKS[task_id]['target']])
        baseline = float(train_part[TASKS[task_id]['target']].mean())
        selected_metrics=list(dict.fromkeys(config.get('metrics') or []))
        allowed_metrics={'MAE','RMSE','R2'}
        if not selected_metrics or any(m not in allowed_metrics for m in selected_metrics):
            raise ValueError('Выберите хотя бы одну допустимую метрику: MAE, RMSE или R².')
        metrics = {}
        for split, ix in splits.items():
            if len(ix):
                part = usable.iloc[ix]
                from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                actual=part[TASKS[task_id]['target']]; predicted=model.predict(part[features]); base=np.full(len(part),baseline)
                row={}
                if 'MAE' in selected_metrics:
                    row.update(mae=float(mean_absolute_error(actual,predicted)),baseline_mae=float(mean_absolute_error(actual,base)))
                if 'RMSE' in selected_metrics:
                    row.update(rmse=float(np.sqrt(mean_squared_error(actual,predicted))),baseline_rmse=float(np.sqrt(mean_squared_error(actual,base))))
                if 'R2' in selected_metrics:
                    row.update(r2=float(r2_score(actual,predicted)) if len(actual)>1 else None,baseline_r2=float(r2_score(actual,base)) if len(actual)>1 else None)
                metrics[split]=row
        exp_id = store_experiment(ds['id'],task_id,usable,features,model,splits,metrics,algorithm,alpha,
                                  test_fraction,0.0,seed,str(config.get('hypothesis',''))[:2000],encoding,scaling,selected_metrics)
        return jsonify(ok=True,id=exp_id,metrics=metrics,selected_metrics=selected_metrics,counts={k:len(v) for k,v in splits.items()},
                       message=f'Эксперимент №{exp_id} обучен. Train/test сохранены в SQLite; метрики: {", ".join(selected_metrics)}.')
    except Exception as exc:
        return jsonify(error=str(exc)),400


@app.get('/api/task-experiment/<int:exp_id>/samples')
def task_experiment_samples(exp_id):
    exp=query('SELECT id,task_id,task_type_id FROM experiments WHERE id=?',(exp_id,))
    if not exp or exp[0]['task_id'] not in TASKS or exp[0]['task_type_id'] is not None:
        return jsonify(error='Эксперимент не найден.'),404
    split=request.args.get('split','train')
    if split not in ('train','test'):
        return jsonify(error='Для линейной регрессии доступны только train и test.'),400
    page=max(1,request.args.get('page',1,type=int)); per_page=max(10,min(100,request.args.get('per_page',25,type=int)))
    count=query('SELECT COUNT(*) n FROM sample_membership WHERE experiment_id=? AND split=?',(exp_id,split))[0]['n']
    rows=query("""SELECT h.raw_json FROM sample_membership sm JOIN hospitalizations h ON h.id=sm.hospitalization_id
                  WHERE sm.experiment_id=? AND sm.split=? ORDER BY h.id LIMIT ? OFFSET ?""",
               (exp_id,split,per_page,(page-1)*per_page))
    records=[]
    for r in rows:
        try: records.append(json.loads(r['raw_json']))
        except Exception: pass
    return jsonify(experiment_id=exp_id,split=split,count=count,page=page,pages=max(1,(count+per_page-1)//per_page),rows=records)


@app.get('/api/task-experiment/<int:exp_id>/samples.csv')
def task_experiment_samples_csv(exp_id):
    import io
    from flask import Response
    exp=query('SELECT id,task_id,task_type_id FROM experiments WHERE id=?',(exp_id,))
    if not exp or exp[0]['task_id'] not in TASKS or exp[0]['task_type_id'] is not None: return jsonify(error='Эксперимент не найден.'),404
    split=request.args.get('split','train')
    if split not in ('train','test'): return jsonify(error='Некорректная выборка.'),400
    rows=query("""SELECT h.raw_json FROM sample_membership sm JOIN hospitalizations h ON h.id=sm.hospitalization_id
                  WHERE sm.experiment_id=? AND sm.split=? ORDER BY h.id""",(exp_id,split))
    records=[]
    for r in rows:
        try: records.append(json.loads(r['raw_json']))
        except Exception: pass
    if not records: return jsonify(error='Выборка пуста.'),404
    stream=io.StringIO(); pd.DataFrame(records).to_csv(stream,index=False,encoding='utf-8-sig')
    return Response(stream.getvalue(),mimetype='text/csv; charset=utf-8',headers={'Content-Disposition':f'attachment; filename=experiment_{exp_id}_{split}.csv'})


@app.get('/api/experiment/<int:exp_id>')
def experiment_details(exp_id):
    exp = query('SELECT * FROM experiments WHERE id=?',(exp_id,))
    if not exp: abort(404)
    metric_records = query('''SELECT mv.split,mv.n_rows,mv.n_patients,mv.model_type,
           mc.code,mv.value FROM metric_values mv JOIN metric_catalog mc ON mc.id=mv.metric_id
           WHERE mv.experiment_id=? ORDER BY mv.split,mc.id''',(exp_id,))
    assembled={}
    for r in metric_records:
        row=assembled.setdefault(r['split'],{'split':r['split'],'n_rows':r['n_rows'],
                                           'n_patients':r['n_patients']})
        label={'MAE':'mae','RMSE':'rmse','R2':'r2','MSE':'mse','Accuracy':'accuracy','Precision':'precision','Recall':'recall','F1':'f1','ROC-AUC':'roc_auc'}.get(r['code'],r['code'].lower())
        key=('baseline_'+label) if r['model_type']=='Базовая' else label
        row[key]=r['value']
    metric=list(assembled.values())
    coef = query('SELECT feature,coefficient FROM coefficients WHERE experiment_id=?',(exp_id,))
    predicts = query('SELECT actual,predicted,split FROM predictions WHERE experiment_id=? AND split="test" LIMIT 400',(exp_id,))
    top = sorted(coef,key=lambda row:abs(row['coefficient']),reverse=True)[:16]
    try:
        preprocessing = json.loads(exp[0]['preprocessing_json'] or '{}')
    except (TypeError, ValueError):
        preprocessing = {}
    model_rows = query('''SELECT m.id,m.name,m.algorithm,m.sklearn_version,m.created_at,
                                 tt.name AS task_type_name
                          FROM models m LEFT JOIN task_types tt ON tt.id=m.task_type_id
                          WHERE m.id=?''', (exp[0]['model_id'],)) if exp[0]['model_id'] else []
    model_info = dict(model_rows[0]) if model_rows else {
        'id': None, 'name': 'Линейная регрессия', 'algorithm': exp[0]['algorithm'],
        'sklearn_version': exp[0]['sklearn_version'], 'task_type_name': 'Линейная регрессия'}
    info = {'id':exp_id,'algorithm':exp[0]['algorithm'],'created':exp[0]['created_at'],
            'model':model_info,'hypothesis':preprocessing.get('hypothesis',''),
            'features':json.loads(exp[0]['features_json']),'metrics':metric,'coefficients':top,'predictions':predicts,
            'settings':{'test_fraction':exp[0]['test_fraction'],'val_fraction':exp[0]['validation_fraction'],
                        'seed':exp[0]['seed']}}
    return jsonify(info)


@app.post('/api/predict/<int:exp_id>')
def predict(exp_id):
    exps = query('SELECT * FROM experiments WHERE id=?',(exp_id,))
    if not exps: abort(404)
    exp = exps[0]
    ds = query('SELECT * FROM datasets WHERE id=?',(exp['dataset_id'],))
    df = dataframe_for(ds[0] if ds else None)
    if df is None: return jsonify(error='Исходный CSV не найден'),400
    payload = request.get_json(silent=True) or {}
    record = str(payload.get('encounter_id',''))
    example = df[df['encounter_id'].astype(str)==record].head(1)
    if example.empty: return jsonify(error='Госпитализация не найдена'),404
    model_path = Path(exp['model_file'])
    if not model_path.is_absolute(): model_path = ROOT / model_path
    if not model_path.exists(): return jsonify(error='Файл модели отсутствует'),404
    model = joblib.load(model_path)
    features = json.loads(exp['features_json'])
    value = float(model.predict(example[features])[0])
    rounded = int(np.clip(round(value),1,14)) if exp['task_id']==1 else max(0,round(value))
    log_event('Запрос прогноза',f'Эксперимент {exp_id}, госпитализация {record}',exp_id)
    return jsonify(prediction=value,rounded=rounded,actual=float(example[TASKS[exp['task_id']]['target']].iloc[0]),
                   features={f:str(example[f].iloc[0]) for f in features})


@app.get('/api/records/<int:task_id>')
def records(task_id):
    if task_id not in TASKS: abort(404)
    df = dataframe_for(dataset_for_task(task_id))
    if df is None: return jsonify([])
    return jsonify([str(x) for x in df['encounter_id'].head(120).tolist()])


@app.get('/export/<int:exp_id>')
def export_predictions(exp_id):
    rows = query('SELECT split,actual,predicted FROM predictions WHERE experiment_id=? ORDER BY id',(exp_id,))
    if not rows: abort(404)
    data = pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig')
    return Response(data,mimetype='text/csv',headers={'Content-Disposition':f'attachment; filename=forecast_{exp_id}.csv'})


@app.get('/api/log')
def logs():
    return jsonify(query('SELECT at,action,details FROM event_log ORDER BY id DESC LIMIT 30'))


if __name__ == '__main__':
    print('DiaMed Analytics | Откройте http://127.0.0.1:5000')
    app.run(host='127.0.0.1',port=5000,debug=False)
