"""Variant 15: reproducible checks on saved laboratory outputs."""
import json,csv
from pathlib import Path
p=Path(__file__).parent/'data'
def read(n):return json.loads((p/n).read_text())
a=read('ocr_result.json')
print('Variant 15 | OCR | ocr_result.json')
for t in (0,.75):
 b=[x for x in a if x['confidence']>t]
 print(f'threshold > {t:.2f}: blocks={len(b)}, words={sum(x["word_count"] for x in b)}')
print('NER | saved metrics')
print((p/'ner_metrics.csv').read_text())
for t,s in read('temperature_results.json')['responses'].items():
 d=json.loads(s.strip().removeprefix('```json').removesuffix('```').strip())
 total=sum(x['total'] for x in d['items'])
 print(f'Variant 15 | T={t}: items={total}, JSON total={d["total_amount"]}, OCR=1400, error={abs(1400-d["total_amount"])}')
print('RAG | saved cosine and calculated L2 (not new index)')
for i,x in enumerate(read('rag_results.json')[0]['sources'],1):
 c=1-x['similarity']; print(i,x['page'],round(c,4),round(2*c,4),round(1-2*c,4))
print((p/'chunking_experiment.csv').read_text(encoding='utf-8-sig'))
