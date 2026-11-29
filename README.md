# 영화 평점 예측 및 추천
1. https://grouplens.org/datasets/movielens/latest/ 에서 small 데이터셋을 다운로드하고 압축을 풀어 이 폴더에 ml-latest-small/movies.csv, ratings.csv가 있도록 배치한다.
2. VS Code에서 이 폴더를 열고 터미널에서 `python -m pip install -r requirements.txt` 실행.
3. `python train.py` 실행. 출력된 CV R2, 테스트 R2, MAE와 영화 수를 보고서에 기록한다.
4. `python app.py` 실행. 메뉴 1~3을 각각 테스트한다.
5. GitHub Copilot을 이용해 각 기능을 직접 검토·수정하고 기능별로 실제 commit 및 push를 수행한다. 데이터셋은 재배포하지 않고 다운로드 링크를 제공한다.

현재 실제 데이터 다운로드가 불가능한 환경에서 작성된 초안으로, 실제 성능은 미확인이다. R² 0.80은 목표이며 보장되지 않는다. 평점은 무작위로 나눈 관객 집단의 평균을 예측하며 실제 미래 평점이나 개인 취향을 보장하지 않는다.
