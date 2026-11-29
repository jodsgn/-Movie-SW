from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent

def predict(bundle, rows):
    x = pd.concat([rows[['a_mean','a_count','year']], rows.genres.str.get_dummies(sep='|').add_prefix('genre_')],axis=1)
    return bundle['model'].predict(x.reindex(columns=bundle['columns'],fill_value=0)).clip(.5,5)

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
                year = int(input('개봉 연도: ')); mean = float(input('초기 관객 평균 평점(0.5~5): ')); count = int(input('평가 인원(10명 이상): '))
                genre = input('장르 ('+', '.join(genres)+', 여러 개는 |로 구분): ').strip()
                if not (1870 <= year <= 2100 and .5 <= mean <= 5 and count >= 10 and set(genre.split('|')) <= set(genres)): raise ValueError
                row = pd.DataFrame([dict(year=year,a_mean=mean,a_count=count,genres=genre)])
                print(f'예상 평점: {predict(bundle,row)[0]:.2f}/5')
            elif choice in ('2','3'):
                if choice == '2':
                    genre = input('장르 ('+', '.join(genres)+'): ').strip()
                    rows = movies[movies.genres.apply(lambda s: genre in s.split('|'))].copy()
                    threshold = .5
                else:
                    start = int(input('최소 개봉 연도: ')); end = int(input('최대 개봉 연도: ')); threshold = float(input('최소 예상 평점(0.5~5): '))
                    if start > end or not .5 <= threshold <= 5: raise ValueError
                    rows = movies[movies.year.between(start,end)].copy()
                if rows.empty: print('조건에 맞는 영화가 없습니다.'); continue
                rows['prediction'] = predict(bundle,rows)
                result = rows[rows.prediction >= threshold].sort_values('prediction',ascending=False).head(5)
                if result.empty: print('조건에 맞는 영화가 없습니다.')
                for _, r in result.iterrows(): print(f"{r.title} | 예상 평점 {r.prediction:.2f}/5")
            else: print('메뉴 번호를 확인하세요.')
        except ValueError: print('입력 범위와 형식을 확인하세요.')

if __name__ == '__main__': main()
