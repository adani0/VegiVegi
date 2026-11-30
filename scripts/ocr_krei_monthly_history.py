"""Recover crop evidence on image-only KREI pages with Windows Korean OCR."""

import argparse
import asyncio
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
import sys

from repair_crop_reports import classify, normalize, recognize

ROOT = Path(__file__).resolve().parents[1]


async def ocr(archive, render_path):
    if render_path:
        sys.path.append(str(render_path))
    import pypdfium2 as pdfium
    from winrt.windows.globalization import Language
    from winrt.windows.media.ocr import OcrEngine

    engine=OcrEngine.try_create_from_language(Language('ko'))
    if engine is None:
        raise RuntimeError('Windows Korean OCR language unavailable')
    with (archive/'documents.csv').open(encoding='utf-8-sig',newline='') as fp:
        todo = [row for row in DictReader(fp) if row['crops_missing']]
    output = archive/'ocr'
    output.mkdir(exist_ok=True)
    for pos, row in enumerate(sorted(todo,key=lambda r:r['issue'],reverse=True), 1):
        name = row['document']
        path = output/f'{Path(name).stem}.json'
        raw = (ROOT/row['local_pdf']).read_bytes()
        if row['sha256'] != sha256(raw).hexdigest():
            raise ValueError(f'PDF hash differs for {name}')
        if path.is_file() and json.loads(path.read_bytes())['sha256'] == row['sha256']:
            continue
        missing = set(row['crops_missing'].split(','))
        rich, recognized = [], []
        with pdfium.PdfDocument(raw) as document:
            for i, page in enumerate(document,1):
                try:
                    image = page.render(scale=2.5).to_pil()
                    text = normalize(await recognize(image,engine))
                    item, method = classify(text, row['category'])
                    recognized.append(dict(page=i,item=item,method=method,text=text))
                    if item in missing:
                        rich.append(dict(page=i,item=item,method=method,text=text))
                finally:
                    page.close()
        path.write_text(json.dumps(dict(document=name,sha256=row['sha256'],evidence=rich,pages=recognized),
                                   ensure_ascii=False),encoding='utf-8')
        print(pos, '/', len(todo), name, sorted({p['item'] for p in rich}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--render-path',type=Path)
    args=parser.parse_args()
    asyncio.run(ocr(args.archive,args.render_path))


if __name__=='__main__':
    main()
