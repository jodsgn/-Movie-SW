from pathlib import Path
import math
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent

def predict(bundle, rows):
    x = pd.concat([rows[['a_mean','a_count','year']], rows.genres.str.get_dummies(sep='|').add_prefix('genre_')],axis=1)
    return bundle['model'].predict(x.reindex(columns=bundle['columns'],fill_value=0)).clip(.5,5)

def predict_movie_rating(bundle, genres):
    try:
        year = int(input('개봉 연도: '))
    except ValueError:
        print('개봉 연도는 정수로 입력하세요.')
        return
    if not 1870 <= year <= 2100:
        print('개봉 연도는 1870~2100 사이로 입력하세요.')
        return

    try:
        mean = float(input('초기 관객 평균 평점(0.5~5): '))
    except ValueError:
        print('초기 관객 평균 평점은 숫자로 입력하세요.')
        return
    if not math.isfinite(mean) or not .5 <= mean <= 5:
        print('초기 관객 평균 평점은 0.5~5 사이로 입력하세요.')
        return

    try:
        count = int(input('평가 인원(10명 이상): '))
    except ValueError:
        print('평가 인원은 정수로 입력하세요.')
        return
    if count < 10:
        print('평가 인원은 10명 이상이어야 합니다.')
        return

    genre = input('장르 ('+', '.join(genres)+', 여러 개는 |로 구분): ').strip()
    genre_names = [name.strip() for name in genre.split('|')] if genre else []
    if not genre_names or any(not name for name in genre_names):
        print('장르를 입력하세요.')
        return

    genre_lookup = {name.casefold(): name for name in genres}
    invalid_genres = sorted({name for name in genre_names if name.casefold() not in genre_lookup})
    if invalid_genres:
        print('유효하지 않은 장르입니다: ' + ', '.join(invalid_genres))
        print('사용 가능한 장르: ' + ', '.join(genres))
        return

    canonical_genres = list(dict.fromkeys(genre_lookup[name.casefold()] for name in genre_names))
    row = pd.DataFrame([dict(
        year=year,
        a_mean=mean,
        a_count=count,
        genres='|'.join(canonical_genres),
    )])
    rating = predict(bundle, row)[0]
    print('\n영화 평점 예측 결과')
    print(f'예상 평점: {rating:.2f} / 5.00')
    print(f'입력 정보: 개봉 연도 {year}, 초기 평균 평점 {mean:.2f}, 평가 인원 {count}명')
    print(f'장르: {", ".join(canonical_genres)}')
    print('참고: 입력한 정보를 바탕으로 한 모델 예측이며 실제 평점을 보장하지 않습니다.')

def recommend_by_genres(bundle, movies, genres):
    genre = input('장르 ('+', '.join(genres)+', 여러 개는 |로 구분): ').strip()
    genre_names = [name.strip() for name in genre.split('|')] if genre else []
    if not genre_names or any(not name for name in genre_names):
        print('장르를 입력하세요.')
        return

    genre_lookup = {name.casefold(): name for name in genres}
    invalid_genres = sorted({name for name in genre_names if name.casefold() not in genre_lookup})
    if invalid_genres:
        print('유효하지 않은 장르입니다: ' + ', '.join(invalid_genres))
        print('사용 가능한 장르: ' + ', '.join(genres))
        return

    selected_genres = list(dict.fromkeys(genre_lookup[name.casefold()] for name in genre_names))
    selected_genre_set = set(selected_genres)
    rows = movies[
        movies.genres.apply(lambda value: selected_genre_set.issubset(value.split('|')))
    ].copy()
    if rows.empty:
        print('선택한 모든 장르에 해당하는 영화가 없습니다.')
        return

    rows['prediction'] = predict(bundle, rows)
    result = rows[rows.prediction >= .5].sort_values('prediction', ascending=False).head(5)
    if result.empty:
        print('조건에 맞는 영화가 없습니다.')
        return

    print('\n장르별 추천 TOP 5')
    print(f'선택 장르: {", ".join(selected_genres)} (모든 장르 포함)')
    for rank, (_, row) in enumerate(result.iterrows(), start=1):
        print(f'{rank}. {row.title}')
        print(f'   예상 평점: {row.prediction:.2f} / 5.00 | 개봉 연도: {row.year}')
        print(f'   장르: {row.genres.replace("|", ", ")}')

def main():
    if not (ROOT/'model_1m.joblib').exists():
        print('먼저 python train_1m.py를 실행하세요.'); return
    bundle = joblib.load(ROOT/'model_1m.joblib')
    movies = bundle['movies']
    genres = sorted({g for s in movies.genres for g in s.split('|')})
    while True:
        print('\n1. 영화 평점 예측  2. 장르별 추천  3. 연도·평점 조건 추천  0. 종료')
        choice = input('선택: ').strip()
        try:
            if choice == '0': break
            if choice == '1':
                predict_movie_rating(bundle, genres)
            elif choice == '2':
                recommend_by_genres(bundle, movies, genres)
            elif choice == '3':
                try:
                    start = int(input('최소 개봉 연도: '))
                except ValueError:
                    print('최소 개봉 연도는 정수로 입력하세요.')
                    continue
                try:
                    end = int(input('최대 개봉 연도: '))
                except ValueError:
                    print('최대 개봉 연도는 정수로 입력하세요.')
                    continue
                if not (1870 <= start <= 2100 and 1870 <= end <= 2100):
                    print('개봉 연도는 1870~2100 사이로 입력하세요.')
                    continue
                if start > end:
                    print('최소 개봉 연도가 최대 개봉 연도보다 클 수 없습니다.')
                    continue
                try:
                    threshold = float(input('최소 예상 평점(0.5~5): '))
                except ValueError:
                    print('최소 예상 평점은 숫자로 입력하세요.')
                    continue
                if not math.isfinite(threshold) or not .5 <= threshold <= 5:
                    print('최소 예상 평점은 0.5~5 사이로 입력하세요.')
                    continue
                rows = movies[movies.year.between(start,end)].copy()
                if rows.empty: print('조건에 맞는 영화가 없습니다.'); continue
                rows['prediction'] = predict(bundle,rows)
                result = rows[rows.prediction >= threshold].sort_values('prediction',ascending=False).head(5)
                if result.empty: print('조건에 맞는 영화가 없습니다.')
                else:
                    for rank, (_, r) in enumerate(result.iterrows(), start=1):
                        print(f"{rank}. {r.title} | 예상 평점 {r.prediction:.2f}/5")
            else: print('메뉴 번호를 확인하세요.')
        except ValueError: print('입력 범위와 형식을 확인하세요.')

if __name__ == '__main__': main()
