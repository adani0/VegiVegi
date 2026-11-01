"""Regression tests for the actual ingestion/threshold failures found in audit."""
import unittest
import pandas as pd
from repair_crop_reports import classify,retrieve,normalize
import audit_temporal_oof as temporal

class RepairTests(unittest.TestCase):
    def test_wrong_crop_and_category(self):
        self.assertEqual(classify('마늘\n양파의 가격과 배추 김치 수요','seasoning')[0],None)
        self.assertEqual(classify('당근\n무 가격 변동','leaf_root')[0],None)
        self.assertEqual(classify('양배추\n배추 가격','leaf_root')[0],None)
        self.assertEqual(classify('배 추\n생산량 증가','leaf_root')[0],'배추')
        self.assertEqual(classify('배추\n생산량 증가','seasoning')[0],None)
        self.assertEqual(classify('요약\n배추\n무\n양파','leaf_root')[0],None)
        self.assertEqual(classify('양파·마늘 생산량 실측 결과\n양파\n생산량 증가','seasoning')[0],None)

    def test_retrieval_no_empty_wrong_future_or_stale(self):
        base=dict(item='배추',category='leaf_root',url='source',page=3)
        ev=pd.DataFrame([dict(base,document='empty',text='가격',available_date='2025-12-20'),
            dict(base,document='valid',text='생산량 전년 대비 증가 '+('작황 양호 '*20),available_date='2025-12-01'),
            dict(base,document='future',text='생산량 증가 '*30,available_date='2026-02-01'),
            dict(base,document='wrong',category='seasoning',text='생산량 증가 '*30,available_date='2025-12-25')])
        ev['available_date']=pd.to_datetime(ev.available_date)
        result=retrieve(ev,'배추','2026-01-01')
        self.assertEqual(result['report_document'],'valid')
        self.assertEqual(result['evidence_status'],'ok')
        self.assertEqual(retrieve(ev,'배추','2027-01-01')['evidence_status'],'missing_or_stale')

    def test_control_char_normalization(self):
        self.assertEqual(normalize('생산량\x07증가'),'생산량 증가')
        self.assertEqual(normalize('재 배 면 적'),'재배면적')

    def test_forecast_continuation_headings(self):
        self.assertEqual(classify('가격전망\n11월 대파 가격 전년 대비 하락','seasoning')[0],'대파')
        self.assertEqual(classify('생산전망 | 2025년산 중만생종 양파 생산량 증가','seasoning')[0],'양파')
        self.assertEqual(classify('11월 깐마늘 가격 전년 대비 상승','seasoning')[0],None)
        self.assertEqual(classify('06\n무 겨울무 저장량 증가','leaf_root')[0],'무')

    def test_fold_purge(self):
        dates=pd.date_range('2024-01-01','2025-12-31')
        f=pd.DataFrame({'경매일자':dates,'future_date':dates+pd.Timedelta(days=7),'spike_label':0})
        for start,end,train,valid in temporal.folds(f):
            self.assertLess(train.future_date.max(),valid['경매일자'].min())
            self.assertLessEqual(valid.future_date.max(),end)

if __name__=='__main__':unittest.main()
