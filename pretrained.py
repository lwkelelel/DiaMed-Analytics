"""Подготовка и применение фиксированных пользовательских моделей DiaMed."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from ml import TASKS, CATEGORICAL, normalize, build_model

ALGORITHM = 'Ridge'
ALPHA = 10.0

FIELD_INFO = {
    'age': ('Возрастная группа', 'Выберите возрастную группу пациента.'),
    'gender': ('Пол', 'Укажите значение, соответствующее исходным данным.'),
    'admission_type_id': ('Тип поступления', 'Категория поступления в стационар.'),
    'admission_source_id': ('Источник поступления', 'Откуда пациент поступил в стационар.'),
    'medical_specialty': ('Медицинская специальность', 'Специальность отделения или врача.'),
    'diag_1': ('Основной диагноз', 'Выберите понятное описание группы диагноза. Точный исходный код используется автоматически.'),
    'diag_2': ('Дополнительный диагноз 1', 'Выберите описание группы второго диагноза, если он известен.'),
    'diag_3': ('Дополнительный диагноз 2', 'Выберите описание группы третьего диагноза, если он известен.'),
    'number_outpatient': ('Амбулаторные обращения', 'Количество амбулаторных обращений.'),
    'number_emergency': ('Экстренные обращения', 'Количество обращений за экстренной помощью.'),
    'number_inpatient': ('Предыдущие госпитализации', 'Количество предыдущих госпитализаций.'),
}

TASK_DESCRIPTIONS = {
    1: 'Оценивает ожидаемую продолжительность пребывания в стационаре на основе девяти характеристик госпитализации.',
    2: 'Оценивает ожидаемое количество лабораторных исследований на основе одиннадцати характеристик госпитализации.',
}


def artifact_path(model_dir: Path, task_id: int) -> Path:
    return model_dir / f'pretrained_task_{task_id}.joblib'


def metadata_path(model_dir: Path, task_id: int) -> Path:
    return model_dir / f'pretrained_task_{task_id}.json'


def is_ready(model_dir: Path, task_id: int, dataset_id: int) -> bool:
    path, meta = artifact_path(model_dir, task_id), metadata_path(model_dir, task_id)
    if not path.exists() or not meta.exists():
        return False
    try:
        data = json.loads(meta.read_text(encoding='utf-8'))
        return data.get('dataset_id') == int(dataset_id) and data.get('sklearn_version') == sklearn.__version__
    except Exception:
        return False


def train_and_save(frame: pd.DataFrame, task_id: int, dataset_id: int, model_dir: Path) -> dict:
    task = TASKS[task_id]
    required = task['features'] + [task['target']]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError('В наборе данных не хватает столбцов: ' + ', '.join(missing))
    data = normalize(frame[required].copy())
    data[task['target']] = pd.to_numeric(data[task['target']], errors='coerce')
    data = data.dropna(subset=[task['target']])
    if len(data) < 100:
        raise ValueError('Для подготовки готовой модели нужно не менее 100 строк с заполненным целевым показателем.')
    model = build_model(task['features'], ALGORITHM, ALPHA)
    model.fit(data[task['features']], data[task['target']])
    model_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_path(model_dir, task_id)
    joblib.dump({'pipeline': model, 'task_id': task_id, 'features': task['features'],
                 'target': task['target'], 'dataset_id': int(dataset_id)}, path)
    meta = {'task_id': task_id, 'dataset_id': int(dataset_id), 'rows': int(len(data)),
            'algorithm': ALGORITHM, 'alpha': ALPHA, 'sklearn_version': sklearn.__version__}
    metadata_path(model_dir, task_id).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return meta


def load_artifact(model_dir: Path, task_id: int):
    return joblib.load(artifact_path(model_dir, task_id))


def field_definitions(task_id: int, frame: pd.DataFrame | None = None):
    result = []
    for key in TASKS[task_id]['features']:
        label, help_text = FIELD_INFO.get(key, (key, 'Укажите значение фактора.'))
        categorical = key in CATEGORICAL
        options = []
        if categorical and frame is not None and key in frame:
            raw_values = [str(x) for x in frame[key].dropna().astype(str).value_counts().head(1000).index.tolist()]
            for value in raw_values:
                friendly = FRIENDLY_VALUES.get(key, {}).get(value)
                if key in {'diag_1', 'diag_2', 'diag_3'}:
                    friendly = diagnosis_label(value)
                options.append({'value': value, 'label': friendly or value})
        minimum, maximum = 0, None
        if not categorical and frame is not None and key in frame:
            numeric_values = pd.to_numeric(frame[key], errors='coerce').dropna()
            if len(numeric_values):
                minimum, maximum = float(max(0, numeric_values.min())), float(numeric_values.max())
                help_text += (f' Ограничение по диапазону исходных данных: {minimum:g} ≤ значение ≤ {maximum:g}.' if maximum is not None else f' Ограничение: значение ≥ {minimum:g}.')
        result.append({'key': key, 'label': label, 'help': help_text,
                       'kind': ('select' if options else 'text') if categorical else 'number', 'options': options,
                       'min': minimum if not categorical else None, 'max': maximum, 'step': '1'})
    return result


def predict(artifact: dict, values: dict, fields=None) -> float:
    features = artifact['features']
    if set(values) != set(features):
        raise ValueError(f"Для этой модели необходимо заполнить ровно {len(features)} полей.")
    row = {}
    field_by_key = {field['key']: field for field in (fields or [])}
    for key in features:
        value = values[key]
        if value is None or str(value).strip() == '':
            raise ValueError('Заполните все поля формы. Если значение неизвестно, используйте «Не указано».')
        if key in CATEGORICAL:
            row[key] = str(value).strip()
        else:
            try:
                number = float(str(value).replace(',', '.'))
            except (TypeError, ValueError):
                raise ValueError(f'Поле «{FIELD_INFO.get(key, (key,))[0]}» должно содержать число.')
            field = field_by_key.get(key, {})
            if not np.isfinite(number) or number < field.get('min', 0) or (field.get('max') is not None and number > field['max']):
                limit = (f"от {field.get('min', 0):g} до {field['max']:g}" if field.get('max') is not None else f"не меньше {field.get('min', 0):g}")
                raise ValueError(f'Поле «{FIELD_INFO.get(key, (key,))[0]}» должно быть в диапазоне {limit}.')
            row[key] = number
    frame = pd.DataFrame([row], columns=features)
    frame = normalize(frame)
    return float(artifact['pipeline'].predict(frame[features])[0])

# Понятные подписи для распространённых категорий датасета Diabetes 130-US Hospitals.
FRIENDLY_VALUES = {
    'gender': {'Male': 'Мужской', 'Female': 'Женский', 'Unknown/Invalid': 'Не указано'},
    'admission_type_id': {'1': 'Экстренное поступление', '2': 'Срочное поступление', '3': 'Плановое поступление',
                          '4': 'Поступление новорождённого', '5': 'Тип поступления не указан', '6': 'Тип поступления не определён',
                          '7': 'Поступление через травматологический центр', '8': 'Тип поступления не сопоставлен'},
    'admission_source_id': {'1': 'Направление от врача', '2': 'Направление из клиники', '3': 'Направление от медицинской организации',
                            '4': 'Перевод из другого стационара', '5': 'Перевод из учреждения сестринского ухода',
                            '6': 'Перевод из другого медицинского учреждения', '7': 'Поступление через отделение неотложной помощи',
                            '8': 'Поступление по направлению судебных органов', '9': 'Источник поступления не указан',
                            '10': 'Перевод из учреждения критической помощи', '11': 'Обычные роды', '12': 'Преждевременные роды',
                            '13': 'Заболевание новорождённого', '14': 'Внебольничное рождение', '15': 'Источник поступления не указан',
                            '17': 'Перевод из службы медицинской помощи на дому'},
    'age': {'[0-10)': '0–9 лет', '[10-20)': '10–19 лет', '[20-30)': '20–29 лет', '[30-40)': '30–39 лет',
            '[40-50)': '40–49 лет', '[50-60)': '50–59 лет', '[60-70)': '60–69 лет', '[70-80)': '70–79 лет',
            '[80-90)': '80–89 лет', '[90-100)': '90–99 лет'},
}


def diagnosis_label(code: str) -> str:
    """Return a cautious human-readable ICD-9 family label, preserving the raw code."""
    value = str(code).strip()
    if value in {'?', '', 'Не указано', 'nan', 'None'}:
        return 'Не указано'
    exact = {
        '250.00': 'Сахарный диабет 2-го типа без осложнений', '250.02': 'Сахарный диабет 2-го типа с нарушением контроля',
        '401.9': 'Эссенциальная (первичная) гипертензия', '414.01': 'Атеросклеротическая болезнь сердца',
        '428.0': 'Застойная сердечная недостаточность', '427.31': 'Фибрилляция предсердий',
        '496': 'Хроническая обструктивная болезнь лёгких', '486': 'Пневмония',
        '584.9': 'Острая почечная недостаточность', '599.0': 'Инфекция мочевыводящих путей',
        '272.4': 'Нарушение обмена липопротеинов (дислипидемия)', '403.90': 'Гипертензивная хроническая болезнь почек',
        '518.81': 'Острая дыхательная недостаточность', '410.71': 'Острый инфаркт миокарда без подъёма ST',
        'V58.67': 'Длительное применение инсулина', '585.9': 'Хроническая болезнь почек',
    }
    if value in exact:
        return exact[value]
    try:
        number = float(value)
    except (TypeError, ValueError):
        if value.upper().startswith('V'):
            return f'Фактор, влияющий на состояние здоровья (код {value})'
        if value.upper().startswith('E'):
            return f'Внешняя причина заболевания или травмы (код {value})'
        return f'Другой или специальный код ({value})'
    if 250 <= number < 251: name = 'Сахарный диабет'
    elif 390 <= number < 460: name = 'Болезни системы кровообращения'
    elif 460 <= number < 520: name = 'Болезни органов дыхания'
    elif 520 <= number < 580: name = 'Болезни органов пищеварения'
    elif 580 <= number < 630: name = 'Болезни мочеполовой системы'
    elif 630 <= number < 680: name = 'Беременность, роды и послеродовой период'
    elif 680 <= number < 710: name = 'Болезни кожи и подкожной клетчатки'
    elif 710 <= number < 740: name = 'Болезни костно-мышечной системы'
    elif 740 <= number < 760: name = 'Врождённые аномалии'
    elif 760 <= number < 780: name = 'Состояния перинатального периода'
    elif 780 <= number < 800: name = 'Симптомы и отклонения, не классифицированные в других рубриках'
    elif 800 <= number < 1000: name = 'Травмы и отравления'
    elif 140 <= number < 240: name = 'Новообразования'
    elif 1 <= number < 140: name = 'Инфекционные и паразитарные заболевания'
    else: name = 'Другая категория диагноза'
    return f'{name} — код {value}'


def universal_field_definitions(features, frame, preprocessing=None):
    """Build user-facing fields for a saved Universal Experiment without changing model inputs."""
    preprocessing = preprocessing or {}
    categorical = set(preprocessing.get('categorical') or [])
    numeric = set(preprocessing.get('numeric') or [])
    fields = []
    for key in features:
        if key in categorical or (key not in numeric and key in frame and
                                  (not pd.api.types.is_numeric_dtype(frame[key]) or frame[key].nunique(dropna=True) <= 30)):
            raw = frame[key].dropna().astype(str).value_counts().head(1000).index.tolist() if key in frame else []
            options = []
            for value in raw:
                label = FRIENDLY_VALUES.get(key, {}).get(value)
                if key in {'diag_1', 'diag_2', 'diag_3'}:
                    label = diagnosis_label(value)
                if not label:
                    label = value
                options.append({'value': value, 'label': label})
            fields.append({'key': key, 'label': FIELD_INFO.get(key, (key,))[0] if key in FIELD_INFO else key.replace('_', ' ').capitalize(),
                           'help': FIELD_INFO.get(key, ('', 'Выберите наиболее подходящее значение.'))[1],
                           'kind': 'text', 'options': options})
        else:
            series = pd.to_numeric(frame[key], errors='coerce').dropna() if key in frame else pd.Series(dtype=float)
            lo = float(series.min()) if len(series) else 0
            hi = float(series.max()) if len(series) else None
            integer = bool(len(series) and np.allclose(series, np.round(series)))
            unit = 'целое число' if integer else 'число'
            bounds = (f'Диапазон в исходных данных: {lo:g} … {hi:g}.' if hi is not None else '')
            fields.append({'key': key, 'label': FIELD_INFO.get(key, (key.replace('_', ' ').capitalize(),))[0],
                           'help': (FIELD_INFO.get(key, ('', 'Введите числовое значение.'))[1] + ' ' + bounds),
                           'kind': 'number', 'example': float(series.median()) if len(series) else 0, 'step': 'any'})
    return fields
