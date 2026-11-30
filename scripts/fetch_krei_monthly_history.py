"""Archive official KREI monthly issues and extract grounded crop features."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path

import pandas as pd
import pymupdf
from pypdf import PdfReader
from pypdf.errors import PdfReadError
import requests

from repair_crop_reports import classify, TARGET
from run_current_session_models import report_features


PORTAL = 'https://aglook.krei.re.kr/main/uObserveMonth'
CODES = {'leaf_root':'OVR0000000008', 'seasoning':'OVR0000000036'}


def list_issues(category, year, root):
    file = root / f'{category}_{year}.json'
    path = f'{PORTAL}/{CODES[category]}'
    if file.exists():
        rows = json.loads(file.read_bytes())
    else:
        reply = requests.get(path+'/monthList', params={'queryType':year}, timeout=(8, 30))
        reply.raise_for_status()
        rows = reply.json()
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'Missing {category} issues for {year}')
        file.write_bytes(reply.content)
    valid = []
    for row in rows:
        issue = row.get('pub_YYYYMM', '')
        if not issue or issue[:4] != str(year):
            raise ValueError(f'Unexpected issue year for {year}, {category}: {issue}')
        if not row.get('orgtext_FILE_ORGNAME'):
            continue
        publication = pd.to_datetime(row['pub_YYYYMMDD'], format='%Y%m%d', errors='raise')
        start = pd.Period(issue, freq='M').start_time
        if not start-pd.Timedelta(days=15) <= publication <= start+pd.offsets.MonthEnd():
            raise ValueError(f'Issue date is outside the assigned month: {issue}, {publication}')
        valid.append(dict(category=category, issue=issue, published=publication, title=row['orgtext_TITLE'],
                          filename=row['orgtext_FILE_ORGNAME'], expected_bytes=row['orgtext_FILESIZE'],
                          document=f'{category}_{issue}.pdf', url=f'{path}/download/{row["org_ID"]}/ORGTEXT_FILE'))
    return valid


def classified_pages(raw, category):
    reader = PdfReader(BytesIO(raw))
    if reader.is_encrypted:
        with pymupdf.open(stream=raw, filetype='pdf') as document:
            if document.needs_pass:
                raise ValueError('The source PDF requires a password')
            for page in document:
                text = page.get_text('text', sort=True)
                yield (*classify(text, category), text)
        return
    for page in reader.pages:
        text = page.extract_text() or ''
        item, method = classify(text, category)
        if not item and method == 'ambiguous_or_no_heading':
            text = page.extract_text(extraction_mode='layout') or ''
            item, method = classify(text, category)
        yield item, method, text


def read_issue(rec, legacy, archive, old):
    loc = legacy / rec['document']
    if not loc.is_file():
        loc = archive / rec['document']
    if loc.is_file():
        raw = loc.read_bytes()
    else:
        reply = requests.get(rec['url'], timeout=(10, 45))
        reply.raise_for_status()
        raw = reply.content
        if not raw.startswith(b'%PDF-'):
            raise ValueError(f'Official endpoint did not return a PDF: {rec["document"]}')
        loc.write_bytes(raw)
    if rec['expected_bytes'] and len(raw) != rec['expected_bytes']:
        raise ValueError(f'Archive size differs from official metadata: {rec["document"]}')
    known = old[old.source.eq(rec['url']) & old.document.eq(rec['document'])].copy()
    used = set(known.item)
    evidence = []
    if used != TARGET[rec['category']]:
        for index, (item, method, text) in enumerate(classified_pages(raw, rec['category']), 1):
            if item and item not in used:
                evidence.append(dict(item=item, document=rec['document'], available_date=rec['published'],
                                     url=rec['url'], page=index, text=text, category=rec['category'], method=method))
    new = report_features(pd.DataFrame(evidence)) if evidence else pd.DataFrame(columns=known.columns)
    features = new.copy() if known.empty else known.copy()
    if not known.empty and not new.empty:
        features = pd.concat([known, new], ignore_index=True)
    if not features.empty:
        # Keep the more conservative day if archived PDF extraction gave a later imprint.
        existing_imprint = pd.to_datetime(features['available_date'])
        features['published_date'] = rec['published']
        features['report_available_date'] = existing_imprint.where(existing_imprint > rec['published'],
                                                                    rec['published']) + pd.Timedelta(days=1)
        features['report_issue'] = rec['issue']
        features['report_category'] = rec['category']
        features['feature_source'] = features.item.map(
            lambda item: 'archived_crop_features' if item in used else 'verified_pdf_page_heading')
    doc = {**rec, 'local_pdf':str(loc), 'bytes':len(raw), 'sha256':hashlib.sha256(raw).hexdigest(),
           'crops_with_features':','.join(sorted(features.item)), 'crops_missing':','.join(sorted(TARGET[rec['category']]-set(features.item)))}
    return doc, features, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out','legacy'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--from-issue', default='201712')
    parser.add_argument('--through-issue', default='202611')
    args = parser.parse_args()
    for part in ('official_index', 'pdf'):
        (args.out/part).mkdir(parents=True,exist_ok=True)
    old = pd.read_csv(args.legacy/'crop_report_features.csv')
    with ThreadPoolExecutor(max_workers=4) as pool:
        listings = pool.map(lambda job: list_issues(*job,args.out/'official_index'),
                            [(category, year) for year in range(int(args.from_issue[:4]), int(args.through_issue[:4])+1)
                             for category in CODES])
        tasks = [row for listing in listings for row in listing if args.from_issue <= row['issue'] <= args.through_issue]
    ids = [(row['category'], row['issue']) for row in tasks]
    if not tasks or len(ids) != len(set(ids)):
        raise ValueError('Official month keys are missing or duplicated')
    docs, features, evidence, failures = [], [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(read_issue, row, args.legacy, args.out/'pdf', old) for row in tasks]
        for i,(row, future) in enumerate(zip(tasks, futures, strict=True), 1):
            try:
                document, values, pages = future.result()
                docs.append(document)
                features.append(values)
                evidence.extend(pages)
            except (requests.RequestException, ValueError, OSError, PdfReadError) as exc:
                failures.append(dict(**row,error=str(exc)))
            if i % 20 == 0:
                print(f'KREI {i}/{len(tasks)} issues; {len(failures)} failed',flush=True)
    manifest = pd.DataFrame(docs).sort_values(['category','issue'])
    result = pd.concat([part for part in features if not part.empty], ignore_index=True)
    if result.duplicated(['item','report_issue']).any() or not result.item.isin(set.union(*TARGET.values())).all():
        raise ValueError('Unexpected report crop and issue keys')
    manifest.to_csv(args.out/'documents.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(failures, columns=[*tasks[0], 'error']).to_csv(args.out/'download_failures.csv',index=False,encoding='utf-8-sig')
    result.sort_values(['item','report_issue']).to_csv(args.out/'crop_report_features.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(evidence).to_json(args.out/'evidence_pages.jsonl',orient='records',lines=True,force_ascii=False)
    print('KREI archived',len(docs),'of',len(tasks),'issues;',len(result),'crop-issues;',len(failures),'failures',flush=True)


if __name__ == '__main__':
    main()


