"""Универсальный конвейер регрессии и бинарной классификации DiaMed."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix)

TARGET_DEPENDENCIES = {
    'readmitted_30d': ['readmitted'],
    'readmitted': ['readmitted_30d'],
    'time_in_hospital': ['readmitted', 'readmitted_30d'],
}

ID_COLUMNS = {'encounter_id', 'patient_nbr'}
# Известные кодовые поля Diabetes трактуются как категории, а не как количественные шкалы.
CATEGORICAL_HINTS = {
    'race','gender','age','weight','admission_type_id','discharge_disposition_id','admission_source_id',
    'payer_code','medical_specialty','diag_1','diag_2','diag_3','max_glu_serum','A1Cresult','change','diabetesMed',
    'metformin','repaglinide','nateglinide','chlorpropamide','glimepiride','glipizide','glyburide','tolbutamide',
    'pioglitazone','rosiglitazone','acarbose','miglitol','troglitazone','tolazamide','insulin',
    'glyburide-metformin','glipizide-metformin','glimepiride-pioglitazone','metformin-rosiglitazone',
    'metformin-pioglitazone','acetohexamide','citoglipton','examide'
}
MAX_FACTORS = 200

def infer_columns(df, overrides=None):
    result=[]
    overrides = dict(overrides or {})
    for name in df.columns:
        if name in ID_COLUMNS:
            continue
        s=df[name].replace('?', np.nan).dropna()
        numeric=pd.to_numeric(s,errors='coerce')
        if overrides.get(name) in ('numeric','categorical'):
            kind=overrides[name]
        elif name in CATEGORICAL_HINTS:
            kind='categorical'
        elif len(s) and numeric.notna().mean() >= .95:
            vals=set(numeric.unique().tolist())
            kind='categorical' if vals.issubset({0,1}) else 'numeric'
        else:
            kind='categorical'
        result.append({'name':str(name),'kind':kind,'missing':round(float(df[name].isna().mean()*100),2),
                       'unique':int(df[name].nunique(dropna=True))})
    return result

def validate_type_overrides(df, overrides=None):
    """Возвращает безопасные ручные типы и предупреждения о несовместимых данных.

    Числовой тип допустим, если не менее 95% непустых исходных значений
    действительно преобразуются в числа. Иначе столбец остаётся категориальным:
    это предотвращает превращение всех значений (например, race) в NaN.
    """
    effective = dict(overrides or {})
    warnings = {}
    for column, kind in list(effective.items()):
        if kind != 'numeric' or column not in df.columns:
            continue
        source = df[column].replace('?', np.nan)
        nonmissing = source.notna().sum()
        converted = pd.to_numeric(source, errors='coerce')
        valid = int(converted.notna().sum())
        ratio = valid / nonmissing if nonmissing else 0.0
        if nonmissing == 0 or ratio < .95:
            effective[column] = 'categorical'
            warnings[column] = {
                'requested_type': 'numeric', 'effective_type': 'categorical',
                'valid_numeric': valid, 'nonmissing': int(nonmissing),
                'message': (f'Столбец «{column}» содержит нечисловые значения '
                            f'({valid} из {int(nonmissing)} преобразуются в числа). '
                            'Тип автоматически изменён на «Категориальный», чтобы не потерять данные.'),
            }
    return effective, warnings


def normalize_frame(df, overrides=None):
    out=df.copy().replace('?',np.nan)
    overrides, _ = validate_type_overrides(out, overrides)
    # В исходном Diabetes 130-US Hospitals readmitted имеет значения NO, >30 и <30.
    # Для бинарной классификации создаём отдельную целевую метку ранней повторной госпитализации.
    if 'readmitted' in out.columns and 'readmitted_30d' not in out.columns:
        out['readmitted_30d']=out['readmitted'].astype(str).map({'<30':1,'NO':0,'>30':0})
    for c in out.columns:
        if c in ID_COLUMNS:
            out[c]=out[c].fillna('').astype(str)
            continue
        s=out[c]
        if overrides.get(c)=='categorical' or (c not in overrides and c in CATEGORICAL_HINTS):
            out[c]=s.astype('string').fillna('Не указано').astype(str)
            continue
        if overrides.get(c)=='numeric':
            out[c]=pd.to_numeric(s,errors='coerce')
            continue
        num=pd.to_numeric(s,errors='coerce')
        nonmissing=s.notna().sum()
        if nonmissing and num.notna().sum()/nonmissing >= .95:
            out[c]=num
        else:
            out[c]=s.astype('string').fillna('Не указано').astype(str)
    return out


def binary_target_mapping(series, *, strict=False):
    """Преобразует любой бинарный категориальный признак в метки 0/1.

    Числовые 0/1 сохраняются. Для распространённых текстовых пар используется
    понятная семантика (No/Yes, No/Steady, No/Ch и т.п.). Для остальных пар
    применяется стабильный алфавитный порядок; фактическое соответствие
    обязательно возвращается интерфейсу и показывается пользователю.
    """
    missing_tokens={'не указано','неизвестно','unknown','invalid','?',''}
    raw=series.dropna().unique().tolist()
    values=[]
    for value in raw:
        if str(value).strip().casefold() not in missing_tokens:
            values.append(value)
    if len(values)!=2:
        return None

    numeric=pd.to_numeric(pd.Series(values),errors='coerce')
    if not numeric.isna().any() and set(numeric.astype(float).tolist())=={0.0,1.0}:
        return {values[i]: int(float(numeric.iloc[i])) for i in range(2)}

    if strict:
        return None

    def token(value):
        return str(value).strip().casefold()
    tokens=[token(v) for v in values]
    zero_tokens={'no','n','false','нет','0','negative','neg','absent','none','down'}
    one_tokens={'yes','y','true','да','1','positive','pos','present','steady','ch','up'}
    zero_idx=next((i for i,t in enumerate(tokens) if t in zero_tokens),None)
    one_idx=next((i for i,t in enumerate(tokens) if t in one_tokens),None)
    if zero_idx is not None and one_idx is not None and zero_idx!=one_idx:
        return {values[zero_idx]:0,values[one_idx]:1}

    # Нейтральное и воспроизводимое соответствие для прочих двух категорий.
    ordered=sorted(range(2),key=lambda i:(tokens[i],str(values[i])))
    return {values[ordered[0]]:0,values[ordered[1]]:1}

def prepare_xy(df, target, features, task_type, encoding=None, scaling="StandardScaler", overrides=None):
    leaked = [name for name in TARGET_DEPENDENCIES.get(target, []) if name in features]
    if leaked:
        raise ValueError('Факторы раскрывают целевое значение: ' + ', '.join(leaked))
    if target not in df.columns: raise ValueError('Целевой признак отсутствует в датасете.')
    if not features or len(features)>MAX_FACTORS: raise ValueError('Выберите от 1 до 200 факторов.')
    if target in features or any(f in ID_COLUMNS or f not in df.columns for f in features): raise ValueError('Некорректный список факторов.')
    yraw=df[target]
    target_mapping=None
    if task_type=='classification':
        target_mapping=binary_target_mapping(yraw)
        if target_mapping is None:
            raise ValueError('Для классификации целевой признак должен содержать ровно два фактических значения.')
        y=yraw.replace('Не указано',np.nan).map(target_mapping)
    elif task_type=='regression':
        y=pd.to_numeric(yraw,errors='coerce')
    else: raise ValueError('Выберите тип задачи.')
    keep=y.notna()
    data=df.loc[keep].copy().reset_index(drop=True)
    y=y.loc[keep].astype(int if task_type=='classification' else float).reset_index(drop=True)
    X=data[features].copy()
    copies = []
    for name in X:
        values = X[name].replace('Не указано', np.nan)
        observed = values.notna()
        if observed.sum() < 3 or y[observed].nunique() < 2:
            continue
        numeric_values = pd.to_numeric(values[observed], errors='coerce')
        if numeric_values.eq(y[observed]).all():
            copies.append(name)
        elif task_type == 'classification' and values[observed].nunique() == 2:
            pairs = pd.DataFrame({'factor': values[observed], 'target': y[observed]}).drop_duplicates()
            if len(pairs) == 2:
                copies.append(name)
    if copies:
        raise ValueError('Обнаружены копии или бинарные перекодировки цели: ' + ', '.join(copies))
    empty=[c for c in features if X[c].isna().all()]
    if empty: raise ValueError('Полностью пустые факторы нельзя использовать: '+', '.join(empty))
    kinds = {c['name']: c['kind'] for c in infer_columns(df, overrides)}
    categorical = [c for c in features if kinds[c] == 'categorical']
    X[categorical] = X[categorical].astype(object)
    numeric=[c for c in features if c not in categorical]
    transformers=[]
    encoding=encoding or {}
    scalers = {'StandardScaler': StandardScaler, 'MinMaxScaler': MinMaxScaler}
    if scaling not in scalers:
        raise ValueError('Неизвестный метод масштабирования.')
    if numeric:
        transformers.append(('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',scalers[scaling]())]),numeric))
    for i, col in enumerate(categorical):
        method=encoding.get(col,'One-Hot')
        if method not in ('One-Hot','Ordinal','Target Encoding'):
            raise ValueError(f'Неизвестный метод кодирования для {col}: {method}')
        encoder=(OneHotEncoder(handle_unknown='ignore') if method=='One-Hot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1) if method=='Ordinal' else TargetEncoder(target_type='continuous' if task_type=='regression' else 'binary', cv=5))
        transformers.append((f'cat_{i}',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',encoder)]),[col]))
    prep=ColumnTransformer(transformers,remainder='drop')
    return data,X,y,categorical,numeric,prep,target_mapping

def split_indices(data, test_fraction, val_fraction, seed, stratify_y=None):
    """Разделяет данные по пациентам, стараясь сохранить оба класса в каждой части."""
    from sklearn.model_selection import GroupShuffleSplit
    groups=data['patient_nbr'].fillna(data.get('encounter_id', data.index)).astype(str).to_numpy() if 'patient_nbr' in data else data.index.astype(str).to_numpy()
    ix=np.arange(len(data))
    if len(data)<10: raise ValueError('Для разбиения требуется не менее 10 строк с заполненной целевой переменной.')
    if not .05<=test_fraction<=.5 or not 0<=val_fraction<=.4 or test_fraction+val_fraction>=.85:
        raise ValueError('Проверьте доли обучающей, тестовой и валидационной выборок.')

    y_values=None if stratify_y is None else np.asarray(stratify_y, dtype=int)
    if y_values is not None and len(y_values)!=len(data):
        raise ValueError('Размер целевой переменной не совпадает с числом строк датасета.')

    def make_split(indices, fraction, random_seed, label):
        local_groups=groups[indices]
        unique_groups=np.unique(local_groups)
        if len(unique_groups)<2:
            raise ValueError(f'Недостаточно разных пациентов для формирования {label}.')
        if y_values is None:
            splitter=GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=random_seed)
            a,b=next(splitter.split(indices,groups=local_groups))
            return indices[a],indices[b]

        overall=float(y_values[indices].mean())
        best=None; best_score=float('inf')
        candidates=[]
        # Сначала пробуем стратифицированное групповое разбиение: оно учитывает
        # одновременно метки классов и запрет на попадание пациента в разные части.
        try:
            from sklearn.model_selection import StratifiedGroupKFold
            n_splits=max(2,min(10,int(round(1.0/max(fraction,0.05)))))
            sgkf=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=random_seed)
            for a,b in sgkf.split(indices,y_values[indices],groups=local_groups):
                candidates.append((indices[a],indices[b]))
        except (ValueError, TypeError):
            pass
        # Резервный поиск по случайным групповым разбиениям; увеличенное число
        # попыток помогает при редком классе и неодинаковом числе записей пациентов.
        splitter=GroupShuffleSplit(n_splits=2048,test_size=fraction,random_state=random_seed)
        try:
            candidates.extend((indices[a],indices[b]) for a,b in splitter.split(indices,groups=local_groups))
        except ValueError:
            pass

        for left,right in candidates:
            if not len(left) or not len(right):
                continue
            if len(np.unique(y_values[left]))<2 or len(np.unique(y_values[right]))<2:
                continue
            left_share=float(y_values[left].mean()); right_share=float(y_values[right].mean())
            size_error=abs(len(right)/len(indices)-fraction)
            score=abs(left_share-overall)+abs(right_share-overall)+2.0*size_error
            if score<best_score:
                best_score=score; best=(left,right)
        if best is None:
            class_groups={}
            for cls in (0,1):
                mask=y_values[indices]==cls
                class_groups[str(cls)]=int(pd.Series(local_groups[mask]).nunique())
            raise ValueError(
                f'Не удалось сформировать {label} с обоими классами 0 и 1 без разделения записей одного пациента. '
                f'Класс 0 встречается у {class_groups["0"]} пациентов, класс 1 — у {class_groups["1"]}. '
                'Для каждой части с обоими классами нужно достаточное число разных пациентов каждого класса. '
                'Уменьшите долю тестовой/валидационной выборки или отключите валидацию.'
            )
        return best

    trainval,test=make_split(ix,test_fraction,seed,'тестовую выборку')
    if val_fraction:
        rel=val_fraction/(1-test_fraction)
        train,val=make_split(trainval,rel,seed+1000,'обучающую и валидационную выборки')
    else:
        train,val=trainval,np.array([],dtype=int)
    # Защитная проверка: один пациент не должен появляться в разных выборках.
    group_sets=[set(groups[x]) for x in (train,val,test) if len(x)]
    for i in range(len(group_sets)):
        for j in range(i+1,len(group_sets)):
            if group_sets[i] & group_sets[j]:
                raise ValueError('Обнаружено пересечение пациентов между выборками; разбиение отменено.')
    return {'train':train,'validation':val,'test':test}

def imbalance_info(y):
    counts=pd.Series(y).value_counts().to_dict()
    n0=int(counts.get(0,0)); n1=int(counts.get(1,0)); minority=min(n0,n1); majority=max(n0,n1)
    ratio=round(majority/minority,3) if minority else None
    imbalanced=bool(ratio and ratio>=1.5)
    if ratio and ratio>=3:
        recommended=['F1','Recall','Precision','ROC-AUC']
        advice='Выраженный дисбаланс: в первую очередь оценивайте F1, Recall, Precision и ROC-AUC. Accuracy показывайте дополнительно, но не используйте как единственный критерий.'
    elif imbalanced:
        recommended=['F1','Recall','Precision']
        advice='Есть дисбаланс: рекомендуются F1, Recall и Precision; Accuracy следует интерпретировать осторожно.'
    else:
        recommended=['Accuracy','F1']
        advice='Существенный дисбаланс не обнаружен: можно использовать Accuracy вместе с F1.'
    return {'counts':{'0':n0,'1':n1},'ratio':ratio,'minority_share':round(minority/(n0+n1)*100,2) if n0+n1 else 0,
            'imbalanced':imbalanced,'recommended_metrics':recommended,'recommendation':advice}

def evaluate_regression(y,pred,selected):
    out={}
    if 'MAE' in selected: out['MAE']=float(mean_absolute_error(y,pred))
    if 'MSE' in selected: out['MSE']=float(mean_squared_error(y,pred))
    if 'RMSE' in selected: out['RMSE']=float(np.sqrt(mean_squared_error(y,pred)))
    if 'R2' in selected: out['R2']=float(r2_score(y,pred)) if len(y)>1 else None
    return out

def evaluate_classification(y,proba,threshold,selected):
    pred=(proba>=threshold).astype(int); out={}
    if 'Accuracy' in selected: out['Accuracy']=float(accuracy_score(y,pred))
    if 'Precision' in selected: out['Precision']=float(precision_score(y,pred,zero_division=0))
    if 'Recall' in selected: out['Recall']=float(recall_score(y,pred,zero_division=0))
    if 'F1' in selected: out['F1']=float(f1_score(y,pred,zero_division=0))
    if 'ROC-AUC' in selected: out['ROC-AUC']=float(roc_auc_score(y,proba)) if len(np.unique(y))==2 else None
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    out['confusion_matrix']={'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    return out

def build_pipeline(prep,task_type,algorithm='default'):
    if task_type=='regression': model=LinearRegression()
    elif algorithm=='RandomForestClassifier': model=RandomForestClassifier(n_estimators=250,class_weight='balanced',random_state=42,n_jobs=-1)
    else: model=LogisticRegression(max_iter=1500,class_weight='balanced',solver='liblinear')
    return Pipeline([('preprocessing',prep),('model',model)])
