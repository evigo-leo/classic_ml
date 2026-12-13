import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer


def train_test_add_time_delta(train_data, test_data):
    """
    Разметить интервалы между транзакциями на новых данных (test)
    с учетом исторических данных (train)
    """
    train = train_data.copy()
    test = test_data.copy()

    # Введём флаг для итогового разделения выборок
    train["is_test"] = 0
    test["is_test"] = 1

    # Объединяем в общую временную шкалу
    data_full = pd.concat([train, test], ignore_index=True)

    # Сортируем по карте и времени и считаем разницу с прошлой транзакцией
    data_full = add_time_delta(data_full)

    # Делим обратно на train и test
    train = data_full[data_full["is_test"] == 0].drop(columns=["is_test"]).copy()
    test = data_full[data_full["is_test"] == 1].drop(columns=["is_test"]).copy()
    return train, test


def date_transform(data):
    """Получить составляющие от полной даты"""
    data_out = data.copy()
    data_out["trans_date_trans_time"] = pd.to_datetime(data_out["trans_date_trans_time"])
    data_out["year"] = data_out["trans_date_trans_time"].dt.year
    data_out["month"] = data_out["trans_date_trans_time"].dt.month
    data_out["day_of_week"] = data_out["trans_date_trans_time"].dt.day_of_week
    data_out["hour"] = data_out["trans_date_trans_time"].dt.hour
    return data_out.drop("trans_date_trans_time", axis=1)


def get_age(data):
    """Вычислить возраст"""
    data_out = data.copy()
    data_out["dob"] = pd.to_datetime(data_out["dob"])
    data_out["trans_date_trans_time"] = pd.to_datetime(data_out["trans_date_trans_time"])
    data_out["age"] = ((data_out.trans_date_trans_time - data_out.dob) / pd.Timedelta(days=365.2425)).astype(int)
    return data_out.drop(columns=["dob", "trans_date_trans_time"])


def get_distance(data):
    """Вычислить расстояние между клиентом и мерчантом"""
    data_out = data.copy()
    # Переводим градусы в радианы
    lat1, lon1, lat2, lon2 = np.radians(data_out[['lat', 'long', 'merch_lat', 'merch_long']].to_numpy().T)

    # Разница координат
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    # Формула гаверсинусов
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    c = np.arcsin(np.sqrt(a))

    # Радиус Земли в километрах
    R = 6371.0
    data_out["distance_km"] = 2 * R * c
    return data_out.drop(columns=['lat', 'long', 'merch_lat', 'merch_long'])


def add_time_delta(data):
    """Вычислить время между транзакциями по каждой карте"""
    data_out = data.copy()
    data_out = data_out.sort_values(by=["cc_num", "unix_time"])

    # Считаем дельту времени в секундах между текущей и прошлой транзакцией карты
    data_out["time_delta_sec"] = data_out.groupby("cc_num")["unix_time"].diff()
    # Заполняем самую первую транзакцию клиента большим числом (например, 10 дней в сек), чтобы не было NaN
    data_out["time_delta_sec"] = data_out["time_delta_sec"].fillna(864000)
    # Возвращаем строки строго в тот порядок и с теми индексами, которые были на входе
    data_out = data_out.loc[data.index]
    return data_out.drop("unix_time", axis=1)


def get_log_city_pop(data):
    """Логарифмировать численность населения городов"""
    data_out = data.copy()
    data_out["log_city_pop"] = np.log10(data_out.city_pop)
    return data_out.drop("city_pop", axis=1)


# Время
def hour_cycle_transform(data):
    """Преобразует часы в полярные координаты"""
    data_out = data.copy()
    data_out['hour_sin'] = np.sin(2 * np.pi * data_out['hour'] / 24.0)
    data_out['hour_cos'] = np.cos(2 * np.pi * data_out['hour'] / 24.0)
    return data_out.drop(columns=['hour'])


# Класс-трансформер для вычисления признака относительного отклонения суммы транзакции от медианного значения 
class AmtMedianTransformer(BaseEstimator, TransformerMixin):
    """
    Класс-трансформер для вычисления относительного отклонения 
    суммы транзакции от медианы трат для каждого номера карты 
    или относительно медианы по всем клиентам для новых карт
    """
    def __init__(self, num_card="cc_num", amt="amt", new_col="amt_diff_per_median"):
        self.num_card = num_card
        self.amt = amt
        self.new_col = new_col

    def fit(self, X, y=None):
        # Считаем медиану для каждой карты только на train
        self.card_medians_ = X.groupby(self.num_card)[self.amt].median()
        
        # Запоминаем общую медиану на случай, если в тесте встретится новая карта
        self.global_median_ = X[self.amt].median()
        return self

    def transform(self, X):
        X_out = X.copy()
        
        # Подставляем запомненную медиану по номеру карты
        medians = X_out[self.num_card].map(self.card_medians_)
        
        # Если карта новая (ее не было в train), заполняем общей медианой
        medians = medians.fillna(self.global_median_)
        
        # Считаем относительное отклонение
        X_out[self.new_col] = np.maximum(0, (X_out[self.amt] - medians) / medians)

        # Удаляем лишние колонки
        X_out = X_out.drop("cc_num", axis=1)
        
        # Записываем названия столбцов в переменнную и восстанавливаем индексы
        self.out_cols_ = list(X_out.columns)
        X_out.index = X.index
        
        return X_out

    def get_feature_names_out(self, input_features=None):
        """Вывод названий выходных признаков"""
        return self.out_cols_


class PriceShockTransformer(BaseEstimator, TransformerMixin):
    """Класс-трансформер для вычисления индекса ценового шока"""
    def __init__(self, irs_dfs_by_year):
        """irs_dfs_by_year: словарь вида {2019: irs_19, 2020: irs_20}"""
        self.irs_dfs_by_year = irs_dfs_by_year

    def _prepare_irs_lookup(self):
        """Собирает единый очищенный справочник по всем переданным годам."""
        profiles = []
        for year, df_irs in self.irs_dfs_by_year.items():
            # Фильтруем технические зип-коды
            clean = df_irs[~df_irs['zipcode'].isin([0, 99999])]

            # Группируем по зип-коду
            grouped = clean.groupby('zipcode')[['A00100', 'N1']].sum().reset_index()
            grouped['year'] = year
            grouped = grouped.rename(
                columns={
                    'zipcode': 'zip',
                    'A00100': 'income',
                    'N1': 'total_returns',
                }
            )
            profiles.append(grouped)

        # Объединяем все годы в одну справочную таблицу
        return pd.concat(profiles, ignore_index=True)

    def fit(self, X, y=None):
        # 1. Готовим справочник
        self.zip_lookup_ = self._prepare_irs_lookup()

        # 2. Делаем пробный merge на train, чтобы запомнить медианы строго по обучающей выборке
        temp = X[['zip', 'year']].merge(
            self.zip_lookup_, on=['zip', 'year'], how='left'
        )
        self.median_income_ = temp['income'].median()
        self.median_returns_ = temp['total_returns'].median()

        return self

    def transform(self, X):
        X_out = X.copy()

        # Присоединяем сразу оба года одним merge по ['zip', 'year']
        X_out = X_out.merge(self.zip_lookup_, on=['zip', 'year'], how='left')

        # Заполняем пропуски медианами, запомненными на этапе fit()
        X_out['income'] = X_out['income'].fillna(self.median_income_)
        X_out['total_returns'] = X_out['total_returns'].fillna(
            self.median_returns_
        )

        # Считаем индекс ценового шока
        month_income = X_out['income'] * 1000 / (X_out['total_returns'] * 12)
        X_out['price_shock_index'] = X_out['amt'] / month_income

        # Удаляем вспомогательные столбцы
        X_out = X_out.drop(columns=['year', 'zip', 'income', 'total_returns'])

        # Записываем названия столбцов в переменную и восстанавливаем индексы
        self.out_cols_ = list(X_out.columns)
        X_out.index = X.index

        return X_out

    def get_feature_names_out(self, input_features=None):
        """Вывод названий выходных признаков"""
        return self.out_cols_


def make_func_transformer(func, out_cols=None):
    """Обертка над FunctionTransformer"""
    return FunctionTransformer(
        func=func,
        feature_names_out=(lambda self, input_features: out_cols) if out_cols is not None else None
    )


def make_col_transformer(transformers,
                         remainder="passthrough",
                         verbose_feature_names_out=False,
                         n_jobs=-1):
    """Обертка над ColumnTransformer"""
    return ColumnTransformer(
        transformers=transformers,
        remainder=remainder,                                  # Остальные колонки датафрейма сохранятся
        verbose_feature_names_out=verbose_feature_names_out,  # Имена останутся чистыми (без 'date_features__')
        n_jobs=n_jobs                                         # Запустить на всех ядрах
    )
