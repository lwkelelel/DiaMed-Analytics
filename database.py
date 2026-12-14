import json
import sqlite3
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / 'diamed.sqlite3'


def connect():
    # Wait for short concurrent writes instead of failing immediately with
    # 'database is locked'. WAL allows readers while a writer is active.
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute('PRAGMA busy_timeout=30000')
    con.execute('PRAGMA foreign_keys=ON')
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with connect() as con:
        con.execute('PRAGMA journal_mode=WAL')
        con.executescript('''
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
            imported_at TEXT NOT NULL, row_count INTEGER NOT NULL, filepath TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS hospitalizations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER NOT NULL,
            encounter_id TEXT NOT NULL, patient_nbr TEXT,
            raw_json TEXT NOT NULL,
            FOREIGN KEY(dataset_id) REFERENCES datasets(id),
            UNIQUE(dataset_id, encounter_id)
        );
        CREATE TABLE IF NOT EXISTS regression_tasks (
            id INTEGER PRIMARY KEY, title TEXT NOT NULL,
            target_column TEXT NOT NULL, owner TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id INTEGER NOT NULL, dataset_id INTEGER NOT NULL,
            created_at TEXT NOT NULL, algorithm TEXT NOT NULL,
            seed INTEGER NOT NULL, test_fraction REAL NOT NULL,
            validation_fraction REAL NOT NULL, alpha REAL NOT NULL,
            intercept REAL NOT NULL, features_json TEXT NOT NULL,
            preprocessing_json TEXT NOT NULL, model_file TEXT NOT NULL,
            sklearn_version TEXT NOT NULL, status TEXT NOT NULL,
            FOREIGN KEY(task_id) REFERENCES regression_tasks(id),
            FOREIGN KEY(dataset_id) REFERENCES datasets(id)
        );
        CREATE TABLE IF NOT EXISTS experiment_factors (
            id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id INTEGER NOT NULL,
            csv_column TEXT NOT NULL, factor_kind TEXT NOT NULL,
            missing_strategy TEXT NOT NULL, encoding_strategy TEXT NOT NULL,
            FOREIGN KEY(experiment_id) REFERENCES experiments(id)
        );
        CREATE TABLE IF NOT EXISTS sample_membership (
            experiment_id INTEGER NOT NULL, hospitalization_id INTEGER NOT NULL,
            split TEXT NOT NULL CHECK(split IN ('train','validation','test')),
            PRIMARY KEY(experiment_id,hospitalization_id),
            FOREIGN KEY(experiment_id) REFERENCES experiments(id),
            FOREIGN KEY(hospitalization_id) REFERENCES hospitalizations(id)
        );
        CREATE TABLE IF NOT EXISTS coefficients (
            experiment_id INTEGER NOT NULL, feature TEXT NOT NULL,
            coefficient REAL NOT NULL,
            PRIMARY KEY(experiment_id,feature),
            FOREIGN KEY(experiment_id) REFERENCES experiments(id)
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id INTEGER NOT NULL,
            hospitalization_id INTEGER, split TEXT, actual REAL,
            predicted REAL NOT NULL, created_at TEXT NOT NULL,
            FOREIGN KEY(experiment_id) REFERENCES experiments(id),
            FOREIGN KEY(hospitalization_id) REFERENCES hospitalizations(id)
        );
        CREATE TABLE IF NOT EXISTS event_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL,
            action TEXT NOT NULL, details TEXT NOT NULL,
            experiment_id INTEGER,
            FOREIGN KEY(experiment_id) REFERENCES experiments(id)
        );
        ''')
        con.executemany('INSERT OR IGNORE INTO regression_tasks VALUES (?,?,?,?)', [
            (1, 'Прогнозирование длительности госпитализации', 'time_in_hospital', 'Ахметова М.Ф.'),
            (2, 'Прогнозирование числа лабораторных исследований', 'num_lab_procedures', 'Закиров И.И.')
        ])

    with connect() as con:
        con.execute('BEGIN IMMEDIATE')
        if 'archived' not in {row['name'] for row in con.execute('PRAGMA table_info(datasets)')}:
            con.execute('ALTER TABLE datasets ADD COLUMN archived INTEGER NOT NULL DEFAULT 0')

    upgrade_schema()


def log_event(action, details, experiment_id=None):
    with connect() as con:
        con.execute('INSERT INTO event_log(at,action,details,experiment_id) VALUES(?,?,?,?)',
                    (datetime.now().isoformat(timespec='seconds'), action, details, experiment_id))


def query(sql, args=()):
    with connect() as con:
        return [dict(x) for x in con.execute(sql,args).fetchall()]

# Новая нормализованная часть БД. Существующие таблицы оставлены для безопасной миграции.
METHODS = [
    ('One-Hot','Кодирование','Категории превращаются в отдельные бинарные столбцы'),
    ('Ordinal','Кодирование','Категории преобразуются в числовые коды'),
    ('Target Encoding','Кодирование','Категория заменяется сглаженным средним целевой переменной; для обучения применяется кросс-фиттинг'),
    ('StandardScaler','Масштабирование','(x - mean) / std'),
    ('MinMaxScaler','Масштабирование','(x - min) / (max - min)'),
    ('RobustScaler','Масштабирование','(x - median) / IQR'),
    ('SimpleImputer_median','Пропуски','Замена пропусков медианой'),
    ('SimpleImputer_most_frequent','Пропуски','Замена пропусков наиболее частым значением')]
METRICS = [
    ('MAE','Средняя абсолютная ошибка','MAE = (1/n) * Σ|y_i - ŷ_i|','Меньше — лучше'),
    ('RMSE','Корень из средней квадратической ошибки','RMSE = sqrt((1/n) * Σ(y_i - ŷ_i)^2)','Меньше — лучше'),
    ('R2','Коэффициент детерминации','R² = 1 - Σ(y_i - ŷ_i)^2 / Σ(y_i - ȳ)^2','Больше — лучше'),
    ('MSE','Средняя квадратическая ошибка','MSE = (1/n) * Σ(y_i - ŷ_i)^2','Меньше — лучше; сильнее штрафует крупные ошибки'),
    ('Accuracy','Доля правильных ответов','(TP + TN) / (TP + TN + FP + FN)','Больше — лучше; может вводить в заблуждение при дисбалансе'),
    ('Precision','Точность положительных прогнозов','TP / (TP + FP)','Больше — лучше; важно снижать ложноположительные ответы'),
    ('Recall','Полнота положительного класса','TP / (TP + FN)','Больше — лучше; важно находить больше объектов класса 1'),
    ('F1','F-мера','2 * Precision * Recall / (Precision + Recall)','Больше — лучше; баланс Precision и Recall'),
    ('ROC-AUC','Площадь под ROC-кривой','AUC(ROC)','Больше — лучше; оценивает ранжирование вероятностей')]


def upgrade_schema():
    """Создание справочников и перенос старых метрик без удаления существующих данных."""
    with connect() as con:
        con.executescript('''
        CREATE TABLE IF NOT EXISTS method_catalog (
          id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL,
          category TEXT NOT NULL, description TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS metric_catalog (
          id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT UNIQUE NOT NULL,
          name TEXT NOT NULL, formula TEXT NOT NULL, description TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS metric_values (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          experiment_id INTEGER NOT NULL REFERENCES experiments(id),
          metric_id INTEGER NOT NULL REFERENCES metric_catalog(id),
          split TEXT NOT NULL, model_type TEXT NOT NULL CHECK(model_type IN ('Основная','Базовая')),
          value REAL NOT NULL, n_rows INTEGER, n_patients INTEGER,
          UNIQUE(experiment_id,metric_id,split,model_type)
        );
        CREATE TABLE IF NOT EXISTS task_types (
          id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT UNIQUE NOT NULL,
          name TEXT NOT NULL, description TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS models (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, algorithm TEXT NOT NULL, task_type_id INTEGER NOT NULL REFERENCES task_types(id), model_file TEXT NOT NULL, sklearn_version TEXT NOT NULL, created_at TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}');
        CREATE TABLE IF NOT EXISTS dataset_columns (
          id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER NOT NULL REFERENCES datasets(id),
          column_name TEXT NOT NULL, data_type TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'factor',
          missing_percent REAL NOT NULL DEFAULT 0, unique_count INTEGER NOT NULL DEFAULT 0,
          position INTEGER NOT NULL, manual_data_type TEXT, manual_role TEXT, UNIQUE(dataset_id,column_name)
        );
        CREATE TABLE IF NOT EXISTS analysis_results (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          dataset_id INTEGER NOT NULL REFERENCES datasets(id),
          task_id INTEGER NOT NULL REFERENCES regression_tasks(id),
          analysis_type TEXT NOT NULL, factor_name TEXT NOT NULL DEFAULT '',
          params_json TEXT NOT NULL, result_json TEXT NOT NULL,
          image_path TEXT, created_at TEXT NOT NULL,
          UNIQUE(dataset_id,task_id,analysis_type,factor_name)
        );
        ''')
        con.executemany('INSERT OR IGNORE INTO task_types(code,name,description) VALUES(?,?,?)', [
          ('regression','Линейная регрессия','Прогнозирование числового целевого признака.'),
          ('classification','Классификация','Определение принадлежности объекта к одному из двух классов 0 и 1.')])
        dataset_col_names={r['name'] for r in con.execute('PRAGMA table_info(dataset_columns)')}
        if 'manual_data_type' not in dataset_col_names:
            con.execute('ALTER TABLE dataset_columns ADD COLUMN manual_data_type TEXT')
        if 'manual_role' not in dataset_col_names:
            con.execute('ALTER TABLE dataset_columns ADD COLUMN manual_role TEXT')
        exp_cols={r['name'] for r in con.execute('PRAGMA table_info(experiments)')}
        for name,kind in [('task_type_id','INTEGER REFERENCES task_types(id)'),('model_id','INTEGER REFERENCES models(id)'),('target_column',"TEXT NOT NULL DEFAULT ''"),
                          ('threshold','REAL'),('selected_metrics_json',"TEXT NOT NULL DEFAULT '[]'"),('hypothesis',"TEXT NOT NULL DEFAULT ''")]:
            if name not in exp_cols:
                con.execute(f'ALTER TABLE experiments ADD COLUMN {name} {kind}')
        # NULL у специализированных экспериментов сохраняется; универсальным тип назначаем только тем, у кого есть target_column.
        regression_id=con.execute("SELECT id FROM task_types WHERE code='regression'").fetchone()['id']
        classification_id=con.execute("SELECT id FROM task_types WHERE code='classification'").fetchone()['id']
        con.execute("UPDATE experiments SET task_type_id=CASE WHEN lower(algorithm) LIKE '%logistic%' OR lower(algorithm) LIKE '%classifier%' THEN ? ELSE ? END WHERE target_column<>'' AND task_type_id IS NULL", (classification_id, regression_id))
        for exp in con.execute('SELECT id,algorithm,model_file,sklearn_version,created_at,task_type_id FROM experiments WHERE model_id IS NULL').fetchall():
            model_task_type=exp['task_type_id'] or regression_id
            cur=con.execute('INSERT INTO models(name,algorithm,task_type_id,model_file,sklearn_version,created_at,metadata_json) VALUES(?,?,?,?,?,?,?)', ('Модель эксперимента №'+str(exp['id']),exp['algorithm'],model_task_type,exp['model_file'],exp['sklearn_version'],exp['created_at'],'{}'))
            con.execute('UPDATE experiments SET model_id=? WHERE id=?',(cur.lastrowid,exp['id']))
        con.execute("UPDATE experiments SET target_column=(SELECT target_column FROM regression_tasks WHERE regression_tasks.id=experiments.task_id) WHERE target_column=''")
        cols={r['name'] for r in con.execute('PRAGMA table_info(experiment_factors)')}
        for name in ('encoding_method_id','scaling_method_id','missing_method_id','processing_params_json'):
            if name not in cols:
                kind='TEXT' if name=='processing_params_json' else 'INTEGER REFERENCES method_catalog(id)'
                con.execute(f'ALTER TABLE experiment_factors ADD COLUMN {name} {kind}')
        con.executemany('INSERT OR IGNORE INTO method_catalog(name,category,description) VALUES(?,?,?)',METHODS)
        con.executemany('INSERT OR IGNORE INTO metric_catalog(code,name,formula,description) VALUES(?,?,?,?)',METRICS)
        # Старую таблицу model_metrics не удаляем: она сохраняет историю прежних запусков.
        codes={r['code']:r['id'] for r in con.execute('SELECT id,code FROM metric_catalog')}
        legacy_exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_metrics'").fetchone() is not None
        old=con.execute('SELECT * FROM model_metrics').fetchall() if legacy_exists else []
        for record in old:
            for code,key,base in [('MAE','mae','baseline_mae'),('RMSE','rmse','baseline_rmse'),('R2','r2','baseline_r2')]:
                for kind,field in [('Основная',key),('Базовая',base)]:
                    if record[field] is not None:
                        con.execute('''INSERT OR IGNORE INTO metric_values
                          (experiment_id,metric_id,split,model_type,value,n_rows,n_patients)
                          VALUES(?,?,?,?,?,?,?)''',
                          (record['experiment_id'],codes[code],record['split'],kind,
                           record[field],record['n_rows'],record['n_patients']))
        if legacy_exists:
            # Таблица сохранена для аудита, но больше не используется для новых расчётов.
            con.execute('ALTER TABLE model_metrics RENAME TO legacy_model_metrics')
        # Миграция информации о методах из старых факторов
        method_ids={r['name']:r['id'] for r in con.execute('SELECT id,name FROM method_catalog')}
        for f in con.execute('SELECT * FROM experiment_factors WHERE encoding_method_id IS NULL AND scaling_method_id IS NULL').fetchall():
            categorical=f['factor_kind']=='Категориальный'
            con.execute('''UPDATE experiment_factors SET encoding_method_id=?,scaling_method_id=?,missing_method_id=?,
              processing_params_json=COALESCE(processing_params_json,'{}') WHERE id=?''',
              (method_ids['One-Hot'] if categorical else None,
               None if categorical else method_ids['StandardScaler'],
               method_ids['SimpleImputer_most_frequent' if categorical else 'SimpleImputer_median'],f['id']))
