"""Add crop features recovered from the OCR evidence of catalogued KREI reports."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from repair_crop_reports import ALL
from run_current_session_models import report_features


OCR_CHART = re.compile(
    r'^[•·●○◆■□>》〉]+(?:고랭지|노지|봄|여름|가을|겨울|저장)*('
    + '|'.join(sorted(ALL, key=len, reverse=True))
    + r')(?:도매가격|반입량|생산량|출하량|생육실측|재배면적)'
)


def extra_evidence(record, missing):
    selected = {page['page']: page for page in record['evidence']}
    pending = missing - {page['item'] for page in selected.values()}
    for page in record['pages']:
        if page['method'] != 'ambiguous_or_no_heading' or not pending:
            continue
        crops = set()
        for line in page['text'].splitlines():
            hit = OCR_CHART.match(re.sub(r'\s+', '', line))
            if hit:
                crops.add(hit.group(1))
        if len(crops) == 1:
            item = next(iter(crops))
            if item in pending:
                selected[page['page']] = dict(page, item=item, method='unambiguous_bulleted_crop_chart')
    return selected.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    args=parser.parse_args()
    root=args.archive
    native=pd.read_csv(root/'crop_report_features.csv',dtype={'report_issue':str},
                       parse_dates=['available_date','published_date','report_available_date'])
    docs=pd.read_csv(root/'documents.csv',dtype={'issue':str},parse_dates=['published']).set_index('document')
    evidence=[]
    for path in sorted((root/'ocr').glob('*.json')):
        record=json.loads(path.read_bytes())
        filename=record['document']
        doc=docs.loc[filename]
        if doc.sha256 != record['sha256']:
            raise ValueError(f'OCR file does not belong to this published report: {filename}')
        missing=set(str(doc.crops_missing).split(','))
        for line in extra_evidence(record, missing):
            if line['item'] not in missing:
                raise ValueError(f'OCR evidence duplicates a previously classified crop: {filename}')
            if line['text'].strip():
                evidence.append(dict(**line,document=filename,url=doc.url,available_date=doc.published))
    if not evidence:
        raise ValueError('No missing crop sections were recovered by OCR')
    pages=pd.DataFrame(evidence)
    additions=report_features(pages).merge(docs.reset_index()[['document','issue','category','published']],
                                           on='document',validate='many_to_one')
    additions=additions.rename(columns={'issue':'report_issue','category':'report_category','published':'published_date'})
    additions['report_available_date']=additions.published_date+pd.Timedelta(days=1)
    additions['feature_source']='windows_ocr_crop_heading'
    result=pd.concat([native,additions],ignore_index=True).sort_values(['item','report_issue'])
    if result.duplicated(['item','report_issue']).any():
        raise ValueError('OCR additions duplicate an already joined crop and issue')
    result.to_csv(root/'crop_report_features_with_ocr.csv',index=False,encoding='utf-8-sig')
    pages.to_json(root/'evidence_ocr_pages.jsonl',orient='records',lines=True,force_ascii=False)
    coverage=docs.reset_index()[['document','category','issue']].merge(result.groupby('document').item.agg(
        lambda crops:','.join(sorted(crops))).rename('crops_with_features'),on='document',how='left')
    coverage.to_csv(root/'document_coverage.csv',index=False,encoding='utf-8-sig')
    print('Recovered',len(additions),'crop-issues from',additions.document.nunique(),'issues. Total',len(result),flush=True)
    print(additions.groupby(additions.report_issue.str[:4]).size().to_string(),flush=True)
    print(result.loc[result.report_issue.eq('202611'),['item','report_available_date','feature_source']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()


