"""Обучение регрессии с настраиваемой предобработкой без утечки данных."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler, MinMaxScaler

TASKS = {
    1: {'target':'time_in_hospital','owner':'Ахметова М.Ф.','title':'Продолжительность госпитализации (дни)',
        'features':['age','gender','admission_type_id','admission_source_id','medical_specialty','diag_1',
                    'number_outpatient','number_emergency','number_inpatient']},
    2: {'target':'num_lab_procedures','owner':'Закиров И.И.','title':'Количество лабораторных исследований',
        'features':['age','gender','admission_type_id','admission_source_id','medical_specialty','diag_1',
                    'diag_2','diag_3','number_outpatient','number_emergency','number_inpatient']}
}
CATEGORICAL = ['age','gender','admission_type_id','admission_source_id','medical_specialty','diag_1','diag_2','diag_3']
NUMERIC = ['number_outpatient','number_emergency','number_inpatient']
ENCODINGS = ('One-Hot','Ordinal','Target Encoding')
SCALERS = ('StandardScaler','MinMaxScaler','Без масштабирования')


def normalize(df):
    data = df.copy().replace('?', np.nan)
    for column in NUMERIC + ['time_in_hospital','num_lab_procedures']:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors='coerce')
    for column in CATEGORICAL:
        if column in data:
            data[column] = data[column].astype('string').fillna('Не указано').astype(str)
    return data


def split_by_patient(data, test_fraction, val_fraction, seed):
    groups = data['patient_nbr'].fillna(data['encounter_id']).astype(str)
    indexes = np.arange(len(data))
    first = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_val, test = next(first.split(indexes, groups=groups))
    if val_fraction > 0:
        relative_val = val_fraction / (1-test_fraction)
        second = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed+1)
        subtrain, subval = next(second.split(train_val, groups=groups.iloc[train_val]))
        train, val = train_val[subtrain], train_val[subval]
    else:
        train, val = train_val, np.array([], dtype=int)
    return {'train':train,'validation':val,'test':test}


def validate_processing(features, encoding=None, scaling=None):
    encoding = dict(encoding or {})
    scaling = dict(scaling or {})
    if any(k not in features or k not in CATEGORICAL for k in encoding):
        raise ValueError('Кодирование можно задавать только выбранным категориальным факторам.')
    if any(k not in features or k in CATEGORICAL for k in scaling):
        raise ValueError('Масштабирование можно задавать только выбранным числовым факторам.')
    for f in features:
        if f in CATEGORICAL:
            if encoding.get(f,'One-Hot') not in ENCODINGS:
                raise ValueError(f'Неизвестное кодирование фактора {f}.')
        else:
            if scaling.get(f,'StandardScaler') not in SCALERS:
                raise ValueError(f'Неизвестное масштабирование фактора {f}.')
    return ({f:encoding.get(f,'One-Hot') for f in features if f in CATEGORICAL},
            {f:scaling.get(f,'StandardScaler') for f in features if f not in CATEGORICAL})



def build_model(features, algorithm, alpha, encoding=None, scaling=None):
    encoding, scaling = validate_processing(
        features, encoding, scaling
    )

    transformers = []

    for f in features:
        if f in CATEGORICAL:
            # Кодирование категориальных признаков
            if encoding[f] == 'One-Hot':
                encoder = OneHotEncoder(handle_unknown='ignore')

            elif encoding[f] == 'Ordinal':
                encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

            elif encoding[f] == 'Target Encoding':
                encoder = TargetEncoder(
                    target_type='continuous',
                    smooth='auto',
                    cv=5,
                    shuffle=True,
                    random_state=42
                )

            else:
                raise ValueError(
                    f"Неизвестный метод кодирования: {encoding[f]}"
                )

            steps = [
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', encoder)
            ]

        else:
            # Масштабирование числовых признаков
            steps = [
                ('imputer', SimpleImputer(strategy='median'))
            ]

            scaler = scaling[f]

            if scaler == 'StandardScaler':
                steps.append(('scaler', StandardScaler()))

            elif scaler == 'MinMaxScaler':
                steps.append(('scaler', MinMaxScaler()))

            elif scaler != 'Без масштабирования':
                raise ValueError(
                    f"Неизвестный метод масштабирования: {scaler}"
                )

        transformers.append((
            f'feature_{f}',
            Pipeline(steps),
            [f]
        ))

    transformer = ColumnTransformer(
        transformers,
        sparse_threshold=0.3,
        verbose_feature_names_out=True
    )

    regressor = (
        Ridge(alpha=alpha, solver='lsqr')
        if algorithm == 'Ridge'
        else LinearRegression()
    )

    return Pipeline([
        ('preprocessing', transformer),
        ('model', regressor)
    ])



def transformed_preview(pipeline, source, max_rows=8, max_columns=18):
    """Реальные значения до/после обработки; числовые столбцы показываем первыми."""
    part = source.sample(n=min(max_rows,len(source)),random_state=42).copy()
    transformer = pipeline.named_steps['preprocessing']
    transformed = transformer.transform(part)
    names = [str(n) for n in transformer.get_feature_names_out()]
    numeric_names = [f for f in source.columns if f not in CATEGORICAL]
    numeric_positions = [i for i,n in enumerate(names)
                         if any(n.startswith(f'feature_{f}__') for f in numeric_names)]
    positions = (numeric_positions + [i for i in range(len(names)) if i not in numeric_positions])[:max_columns]
    selected = transformed[:,positions]
    if hasattr(selected,'toarray'):
        selected = selected.toarray()
    else:
        selected = np.asarray(selected)
    values = [[round(float(v),5) if np.isfinite(v) else None for v in row] for row in selected]
    return {'original_columns':list(part.columns),
            'original_rows':part.replace({np.nan:None}).astype(object).to_dict('records'),
            'transformed_columns':[names[i] for i in positions], 'transformed_rows':values,
            'total_columns':len(names),'total_rows':len(source)}


def scores(y, pred, baseline):
    return {'mae':float(mean_absolute_error(y,pred)),
            'rmse':float(np.sqrt(mean_squared_error(y,pred))),
            'r2':float(r2_score(y,pred)) if len(y)>1 else None,
            'baseline_mae':float(mean_absolute_error(y,baseline)),
            'baseline_rmse':float(np.sqrt(mean_squared_error(y,baseline))),
            'baseline_r2':float(r2_score(y,baseline)) if len(y)>1 else None}
