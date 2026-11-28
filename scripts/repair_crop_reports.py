"""Page-level Korean OCR fallback and conservative crop-section classification.

Original PDFs remain immutable. OCR and classification decisions are auditable.
"""
from pathlib import Path
import sys,re,json,asyncio,hashlib,unicodedata
import pandas as pd
sys.path.append(r'C:\Users\USER\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages')
from io import BytesIO
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/current_session/krei'
TARGET={'leaf_root':{'배추','무'},'seasoning':{'양파','대파'}}
ALL=['양배추','배추','당근','무','건고추','고추','마늘','양파','대파','쪽파','감자']
TERMS=['생산량','작황','생육','재배면적','단수','출하량']

def normalize(text):
    text=unicodedata.normalize('NFKC',text)
    text=re.sub(r'[^\S\n]+',' ',re.sub(r'[\x00-\x09\x0b-\x1f]',' ',text))
    for word in TERMS:text=re.sub(r'\s*'.join(word),word,text)
    return text

def classify(text,category):
    rawlines=[s.strip() for s in text.splitlines() if s.strip()]
    lines=[re.sub(r'\s+','',s) for s in rawlines]
    # Joint crop measurement pages must not attach garlic numbers to onions.
    # Regex alternatives are longest-first to avoid counting cabbage twice
    # inside the separate commodity "양배추".
    for line in rawlines[:6]:
        crops=set(re.findall('|'.join(sorted(ALL,key=len,reverse=True)),line))
        if len(crops)>1 and re.search(r'[·•ㆍ,]|및',line):return None,'mixed_crop_heading'
    # Explicit crop headings beat mention counts; summary/survey/index are excluded.
    if any(k in ''.join(lines[:5]) for k in ['요약','소비자','소비실태','소비행태']):return None,'summary_or_survey'
    headings=[]
    for i,line in enumerate(lines[:15]):
        for crop in ALL:
            if re.fullmatch(r'(?:\d{1,2})?[▼◆■]?'+crop,line):
                headings.append((i,crop))
    unique={x[1] for x in headings}
    if len(unique)==1:
        crop=next(iter(unique))
        return (crop,'explicit_heading') if crop in TARGET[category] else (None,'other_crop_heading:'+crop)
    # Some PDF layouts place the heading after graph labels. Require a unique
    # standalone crop in the whole page, never simply the most mentioned target.
    standalone={crop for line in lines for crop in ALL if line==crop}
    if len(standalone)==1:
        crop=next(iter(standalone))
        return (crop,'unique_standalone_heading') if crop in TARGET[category] else (None,'other_crop_heading:'+crop)
    # Older layouts put "무 겨울무 저장량..." on a single heading line.
    # Match an explicit token only in the opening lines, with all crops present
    # in the vocabulary so garlic/carrots cannot become target substitutes.
    prefix=[]
    for line in rawlines[:4]:
        for crop in ALL:
            if re.match(r'^\d{0,2}\s*'+crop+r'\s+\S',line):prefix.append(crop)
    if len(set(prefix))==1:
        crop=prefix[0]
        return (crop,'opening_crop_token') if crop in TARGET[category] else (None,'other_crop_heading:'+crop)
    # OCR can lose a decorative heading. A unique crop in anchored graph/table
    # titles provides independent structural evidence, never raw mention counts.
    titles=set()
    for line in lines:
        for crop in ALL:
            if re.match(r'^[》〉>◆■]*'+crop+r'(?:도매가격|반입량|생육실측|재배면적|출하량|생산량|수입동향|수입량|산지가격)',line):titles.add(crop)
    if len(titles)==1:
        crop=next(iter(titles))
        return (crop,'unique_chart_table_crop_title') if crop in TARGET[category] else (None,'other_crop_title:'+crop)
    # Continuation pages use prose headings, e.g. "11월 대파 가격..." or
    # "생산전망 | 2025년산 중만생종 양파 생산량...". Match only opening
    # heading syntax, including non-target crop aliases, not general prose.
    forecast=set()
    modifiers=r'(?:깐|신선|햇|가을|겨울|여름|봄|조생종|중만생종|노지|저장)*'
    lead=r'(?:(?:가격전망|가격동향|생산전망|출하전망|재배의향|저장동향|입고의향)[┃|I1:：]*)?(?:20\d{2}년산)?(?:\d{1,2}월)?'
    for line in lines[:10]:
        for crop in ALL:
            if re.match('^'+lead+modifiers+crop+r'(?:가격|생산량|출하량|재배|재고량|수입량)',line):forecast.add(crop)
    if len(forecast)==1:
        crop=next(iter(forecast))
        return (crop,'opening_forecast_crop_heading') if crop in TARGET[category] else (None,'other_crop_forecast:'+crop)
    return None,'ambiguous_or_no_heading'

async def recognize(image,engine):
    from winrt.windows.storage.streams import InMemoryRandomAccessStream,DataWriter
    from winrt.windows.graphics.imaging import BitmapDecoder

    b=BytesIO();image.save(b,format='PNG')
    stream=InMemoryRandomAccessStream();writer=DataWriter(stream)
    writer.write_bytes(b.getvalue());await writer.store_async();writer.detach_stream();stream.seek(0)
    decoder=await BitmapDecoder.create_async(stream)
    bitmap=await decoder.get_software_bitmap_async()
    result=await engine.recognize_async(bitmap)
    return '\n'.join(line.text for line in result.lines)

def retrieve(ev,item,date,max_age=100):
    category='leaf_root' if item in TARGET['leaf_root'] else 'seasoning'
    date=pd.Timestamp(date)
    rows=ev[(ev.item==item)&(ev.category==category)&(ev.available_date<=date)&
            ((date-ev.available_date).dt.days<=max_age)].sort_values(['available_date','document','page'],ascending=[False,True,True])
    for doc,g in rows.groupby('document',sort=False):
        snippets=[];used=[]
        for r in g.itertuples():
            parts=[s.strip() for s in r.text.splitlines() if any(k in re.sub(r'\s+','',s) for k in TERMS)]
            if parts:
                snippets.append(f'[{doc} p.{r.page}] '+' '.join(parts)[:850]);used.append(r.page)
        evidence='\n'.join(snippets)[:1800]
        if len(evidence)>=60:
            r=g.iloc[0]
            return dict(evidence=evidence,report_document=doc,report_available_date=str(r.available_date.date()),
                report_url=r.url,report_pages=used,report_age_days=int((date-r.available_date).days),evidence_status='ok')
    # Retain the sample, explicitly withhold retrieval rather than fabricate text
    # or silently label a report-free prediction as an evidence-based forecast.
    return dict(evidence='',report_document=None,report_available_date=None,report_url=None,
        report_pages=[],report_age_days=None,evidence_status='missing_or_stale')

async def main():
    import pypdfium2 as pdfium
    from pypdf import PdfReader
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.globalization import Language

    engine=OcrEngine.try_create_from_language(Language('ko'))
    if engine is None:raise RuntimeError('Korean OCR language unavailable')
    cache=DATA/'ocr_pages';cache.mkdir(exist_ok=True)
    docs=pd.read_csv(DATA/'documents.csv');evidence=[];audit=[]
    for rec in docs.to_dict('records'):
        path=DATA/Path(rec['local_pdf']).name
        reader=PdfReader(path);pdf=pdfium.PdfDocument(path);texts=[]
        for idx,page in enumerate(reader.pages):
            native=normalize(page.extract_text() or '')
            count=len(re.findall('[가-힣]',native));text=native;method='native'
            # Dense crop report pages cannot plausibly have fewer than 150
            # Hangul characters. OCR weak pages including image/outline bodies.
            if count<150:
                cached=cache/f'{path.stem}_p{idx+1}.json'
                if cached.exists():ocr=json.loads(cached.read_text(encoding='utf-8'))['text']
                else:
                    image=pdf[idx].render(scale=2.5).to_pil()
                    ocr=await recognize(image,engine)
                    cached.write_text(json.dumps(dict(text=ocr,pdf_sha256=rec['sha256'],page=idx+1,engine='Windows.Media.Ocr ko',scale=2.5),ensure_ascii=False),encoding='utf-8')
                if len(re.findall('[가-힣]',ocr))>count:text=normalize(ocr);method='ocr'
            texts.append(text)
            item,reason=classify(text,rec['category'])
            audit.append(dict(document=path.name,page=idx+1,method=method,native_hangul=count,
                final_hangul=len(re.findall('[가-힣]',text)),item=item,classification_reason=reason))
            if item and any(k in text.replace(' ','') for k in TERMS):
                evidence.append(dict(item=item,category=rec['category'],issue=f"{rec['year']}-{rec['month']:02d}",
                    page=idx+1,text=text,url=rec['url'],document=path.name,available_date=rec['available_date'],
                    availability_basis=rec['availability_basis'],extraction_method=method,classification_reason=reason))
        pdf.close()
        path.with_suffix('.txt').write_text('\n\n'.join(texts),encoding='utf-8')
        print('REPAIRED',path.name,'pages',len(texts),flush=True)
    pd.DataFrame(audit).to_csv(DATA/'page_quality_audit.csv',index=False,encoding='utf-8-sig')
    ev=pd.DataFrame(evidence);ev.to_json(DATA/'evidence_pages.jsonl',orient='records',lines=True,force_ascii=False)
    qa=pd.DataFrame(audit)
    print(qa.groupby(['method','classification_reason']).size().to_string(),flush=True)
    print('Evidence pages',len(ev),'documents',ev.document.nunique(),flush=True)

def reclassify_existing():
    ev=pd.read_json(DATA/'evidence_pages.jsonl',lines=True)
    qa=pd.read_csv(DATA/'page_quality_audit.csv')
    keep=[]
    for idx,r in ev.iterrows():
        item,reason=classify(r.text,r.category)
        mask=(qa.document==r.document)&(qa.page==r.page)
        qa.loc[mask,'item']=item;qa.loc[mask,'classification_reason']=reason
        if item==r['item']:
            ev.loc[idx,'classification_reason']=reason;keep.append(idx)
    if not keep:raise ValueError('Refusing to replace evidence with an empty classification result')
    ev.loc[keep].to_json(DATA/'evidence_pages.jsonl',orient='records',lines=True,force_ascii=False)
    qa.to_csv(DATA/'page_quality_audit.csv',index=False,encoding='utf-8-sig')
    print('Reclassified cached extracted evidence',len(ev),'->',len(keep),flush=True)

if __name__=='__main__':
    if '--reclassify-existing' in sys.argv:reclassify_existing()
    else:asyncio.run(main())
