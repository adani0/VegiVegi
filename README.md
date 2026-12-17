# VegiVegi · 도매시장 채소 가격 급등 예측

배추·무·양파·대파의 전국 도매가격이 **정확히 7달력일 뒤 20% 이상 오를지** 예측했다.

[가격 경유](scripts/rerun_20261125/evaluate_exact7_factorial.py) · [직접 예측](scripts/rerun_20261125/evaluate_exact7_factorial_direct.py) · [경보 수 고정](scripts/rerun_20261125/evaluate_exact7_matched_alert_budget.py) · [결과 재집계](replay/replay.py)

학습에는 별도 거래·기상 자료와 모형별 실행 환경이 필요하다. 원자료, 모형 가중치, 예측 점수와 집계 CSV는 로컬에 보관했다. 저장 점수와 대조표를 원래 경로에 두고 `python replay/replay.py`를 실행하면 `replay/results/`에 결과표가 생성된다.

Git 작성일과 커밋일은 보관된 작업 기록에서 복원했다. GitHub 푸시 시각은 별도로 기록된다.
