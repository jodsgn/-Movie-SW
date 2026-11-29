
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent

def main():
    movies = pd.read_csv(
        ROOT / 'ml-1m/movies.dat',
        sep='::',
        engine='python',
        encoding='latin-1',
        names=['movieId', 'title', 'genres']
    )

    ratings = pd.read_csv(
        ROOT / 'ml-1m/ratings.dat',
        sep='::',
        engine='python',
        names=['userId', 'movieId', 'rating', 'timestamp']
    )
    a, b = train_test_split(
        ratings, test_size=0.5, random_state=42
    )

    def summary(df):
        return df.groupby('movieId').rating.agg(['mean', 'count'])

    data = movies.merge(
        summary(a).add_prefix('a_'), on='movieId'
    ).merge(
        summary(b).add_prefix('b_'), on='movieId'
    )

    data = data[
        (data.a_count >= 10) & (data.b_count >= 10)
    ].copy()

    data['year'] = pd.to_numeric(
        data.title.str.extract(r'\((\d{4})\)\s*$')[0],
        errors='coerce'
    )
    data = data.dropna(subset=['year'])

    genres = data.genres.str.get_dummies(
        sep='|'
    ).add_prefix('genre_')

    X = pd.concat(
        [data[['a_mean', 'a_count', 'year']], genres],
        axis=1
    )
    y = data.b_mean

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 세 가지 머신러닝 모델의 성능 비교
    candidates = [
        GridSearchCV(
            Ridge(),
            {'alpha': [0.01, 0.1, 1, 10, 100]},
            cv=5, scoring='r2'
        ),
        GridSearchCV(
            RandomForestRegressor(
                random_state=42, n_jobs=-1
            ),
            {
                'n_estimators': [100, 200],
                'max_depth': [4, 8, None],
                'min_samples_leaf': [2, 5, 10]
            },
            cv=5, scoring='r2'
        ),
        GridSearchCV(
            GradientBoostingRegressor(random_state=42),
            {
                'n_estimators': [100, 200],
                'learning_rate': [0.03, 0.05, 0.1],
                'max_depth': [2, 3],
                'loss': ['squared_error', 'huber']
            },
            cv=5, scoring='r2'
        )
    ]

    for model in candidates:
        model.fit(X_train, y_train)
        print(
            type(model.estimator).__name__,
            'CV R2:', round(model.best_score_, 4),
            model.best_params_
        )

    best = max(candidates, key=lambda m: m.best_score_)
    pred = best.predict(X_test)

    print('최종 선택 모델:', type(best.best_estimator_).__name__)
    print(
        '영화 수:', len(data),
        '테스트 R2:', round(r2_score(y_test, pred), 4),
        'MAE:', round(mean_absolute_error(y_test, pred), 4)
    )

    joblib.dump({
        'model': best.best_estimator_,
        'columns': list(X.columns),
        'movies': data[
            ['movieId', 'title', 'genres', 'year',
             'a_mean', 'a_count']
        ].reset_index(drop=True)
    },ROOT / 'model_1m.joblib')

if __name__ == '__main__':
    main()
