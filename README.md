# LadderWealth AI API (초기 서버)

## 현재 구현
- FastAPI 기반 API
- Yahoo Finance 데이터를 `yfinance`로 조회 (비공식·지연 가능, 실시간 보장 불가)
- 5년 일봉 데이터를 이용한 Random Forest 예측
- 1/7/30일(거래일 근사: 1/5/21 거래일) 전망, 예측 구간, 상승 확률 추정
- 시간 순서 기반 홀드아웃 검증(MAE, 방향 적중률)
- 5분 캐시

## 로컬 실행
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
API 문서: http://localhost:8000/docs
헬스체크: http://localhost:8000/api/health
예시: http://localhost:8000/api/analyze/AAPL
예시(삼성전자): http://localhost:8000/api/analyze/005930.KS

## Render 배포
1. 이 `backend` 폴더를 GitHub 저장소 루트로 올리거나 별도 저장소에 업로드.
2. Render에서 New > Blueprint로 저장소 연결 후 `render.yaml` 배포.
3. 배포된 `https://...onrender.com` 주소를 복사.
4. Netlify의 LadderWealth 앱 > 예측 탭 > 데이터 연결에 주소 입력 후 저장/연결 확인.
5. `CORS_ORIGINS`를 실제 Netlify 사이트 주소로 제한.

## 중요 제한 및 다음 작업
- 이 버전은 실제 증권사 실시간 시세가 아닙니다. Yahoo Finance의 종가/지연 데이터이며, 데이터 제공·라이선스·가용성이 보장되지 않습니다.
- 실시간 또는 공식 지연 시세가 필요하면 KRX/증권사 또는 상용 데이터 제공자(예: Twelve Data, Finnhub 등)의 계약·API 키를 확보하고 서버 측 어댑터를 추가해야 합니다. 키를 HTML/브라우저에 넣지 마세요.
- 프리 티어 서버는 절전/콜드스타트가 있을 수 있습니다. 1초 단위 실시간 스트리밍이 아니라 사용자가 분석 버튼을 눌렀을 때 조회하는 요청형 MVP입니다.
- 모델은 연구용 기준선입니다. 거래비용·세금·슬리피지·기업행사·생존편향을 모두 반영한 투자전략 백테스트는 아직 포함하지 않습니다.
- 실제 매매 전에 별도 워크포워드·페이퍼 트레이딩 검증이 필요합니다.
