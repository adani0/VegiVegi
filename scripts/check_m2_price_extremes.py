"""Inspect extreme prices/returns without editing observations or refitting models."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'model_results/m2_extreme_price_audit_v01_20261102'
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 source=ROOT/'model_results/m2_workflow/03_cleaning/clean_market_panel.csv'
 raw=pd.read_csv(source,parse_dates=['경매일자']);assert len(raw)==92239
 assert not raw.duplicated(['경매일자','도매시장코드','품목명']).any()
 n=raw.groupby(['품목명','경매일자'],as_index=False).agg(volume=('거래물량_kg','sum'),amount=('거래금액_원','sum'),markets=('도매시장코드','nunique'))
 n['price']=n.amount/n.volume
 rows=[];cases=[];profiles=[]
 def audit(g,item,unit):
  g=g.copy();v=g.log_return7.dropna();q1,q3=v.quantile([.25,.75]);fence=q3+3*(q3-q1)
  g['extreme_return7']=g.log_return7>fence;g['fence_log_return7']=fence
  z=g[g.return7.notna()];top=z.loc[z.return7.idxmax()]
  rows.append(dict(item=item,unit=unit,eligible=len(z),extreme_7obs=int(g.extreme_return7.sum()),upper_fence_pct=np.expm1(fence)*100,max_return7_pct=top.return7*100,max_origin=str(top['경매일자'].date()),max_target=str(top.future_date.date()),origin_price=top.price,future_price=top.future_price,origin_volume=top.volume,origin_markets=top.get('markets',None),market=top.get('market','전국')))
  g['unit']=unit
  cases.append(g.nlargest(30,'return7'))
  return g
 for item,nat in n.groupby('품목명'):
  nat=nat.sort_values('경매일자').copy();calendar=nat['경매일자'];nat['future_date']=calendar.shift(-7);nat['future_price']=nat.price.shift(-7);nat['return7']=nat.future_price/nat.price-1;nat['log_return7']=np.log(nat.future_price/nat.price)
  checked=audit(nat,item,'national');profiles.append(checked)
  item_cases=[]
  for (code,name),g in raw[raw['품목명']==item].groupby(['도매시장코드','도매시장명']):
   g=g.set_index('경매일자').reindex(calendar).reset_index()
   g['market']=name;g['code']=code;g['품목명']=item
   g=g.rename(columns={'가격_원kg':'price','거래물량_kg':'volume','거래금액_원':'amount'})
   g['future_date']=calendar.to_numpy();g['future_date']=g['future_date'].shift(-7)
   g['future_price']=g.price.shift(-7);g['future_volume']=g.volume.shift(-7)
   g['return7']=g.future_price/g.price-1;g['log_return7']=np.log(g.future_price/g.price)
   item_cases.append(g)
  audit(pd.concat(item_cases,ignore_index=True),item,'market')
 summary=pd.DataFrame(rows);summary.to_csv(OUT/'extreme_return_summary.csv',index=False,encoding='utf-8-sig')
 allcases=pd.concat(cases,ignore_index=True);allcases.to_csv(OUT/'top_return_cases.csv',index=False,encoding='utf-8-sig')
 pd.concat(profiles,ignore_index=True).to_csv(OUT/'national_extreme_flags.csv',index=False,encoding='utf-8-sig')
 # Relative price-level fences are checked separately within market/crop.
 level=[]
 for (item,code,name),g in raw.groupby(['품목명','도매시장코드','도매시장명']):
  p=g['가격_원kg'];lp=np.log(p);q1,q3=lp.quantile([.25,.75]);high=lp>q3+3*(q3-q1);low=lp<q1-3*(q3-q1)
  for side,flag in [('high',high),('low',low)]:
   for idx,row in g[flag].iterrows():level.append(dict(item=item,code=code,market=name,date=row['경매일자'],side=side,price=row['가격_원kg'],volume=row['거래물량_kg'],amount=row['거래금액_원']))
 pd.DataFrame(level).to_csv(OUT/'market_price_level_flags.csv',index=False,encoding='utf-8-sig')
 # Original source rows exactly supporting the largest national return per crop.
 details=[]
 for row in summary[summary.unit=='national'].itertuples():
  for role,date in [('origin',row.max_origin),('target',row.max_target)]:
   g=raw[(raw['품목명']==row.item)&raw['경매일자'].eq(date)].copy();g['role']=role;g['national_case']=row.item;details.append(g)
 pd.concat(details).to_csv(OUT/'national_max_source_rows.csv',index=False,encoding='utf-8-sig')
 counts=pd.DataFrame(level).groupby(['item','side']).size().unstack(fill_value=0).reset_index();counts.to_csv(OUT/'market_level_flag_counts.csv',index=False,encoding='utf-8-sig')
 (OUT/'protocol.json').write_text(json.dumps(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),threshold='upper Q3+3*IQR of log(P(t+7)/P(t)), per crop and unit separately; descriptive screening only',market_target='same crop national observed calendar; missing endpoints excluded; no bridging 7 sparse market rows',price_level='per market/crop log-price below Q1-3IQR or above Q3+3IQR',excluded_observations=0,models_refit=False,limitation='flag does not prove recording error; no origin/grade/package detail in this aggregate panel'),ensure_ascii=False,indent=2),encoding='utf-8')
 print(summary.to_string(index=False));print('\nprice-level flags\n',counts.to_string(index=False));print('\nnational return median by low participation')
 flags=pd.concat(profiles,ignore_index=True)
 print(flags.groupby(['품목명','extreme_return7']).agg(n=('price','size'),markets=('markets','median'),volume=('volume','median')).to_string())
 # Recheck maximum market-return endpoints against preserved publisher CSVs.
 wanted=[]
 for item,g in allcases[allcases.unit=='market'].groupby('품목명'):
  c=g.loc[g.return7.idxmax()]
  for role,date in [('origin',c['경매일자']),('target',c.future_date)]:
   q=raw[(raw['품목명']==item)&raw['도매시장명'].eq(c.market)&raw['경매일자'].eq(date)].iloc[0]
   wanted.append(dict(경매일자=str(pd.Timestamp(date).date()),도매시장명=c.market,품목명=item,expected_volume=q['거래물량_kg'],expected_amount=q['거래금액_원'],role=role))
 wanted=pd.DataFrame(wanted);matches=[]
 originals=[ROOT/'data/raw/historical_20240731_version.csv',*(ROOT/'data/raw/wholesale_transactions').glob('*.csv')]
 for file in originals:
  encoding='utf-8-sig' if file.name.startswith('historical_') else 'cp949'
  for chunk in pd.read_csv(file,encoding=encoding,chunksize=100000):
   if file.name.startswith('historical_'):chunk=chunk[chunk['경매일자']<'2024-07-08']
   subset=chunk[chunk['경매일자'].isin(wanted['경매일자'])]
   if subset.empty:continue
   q=subset.merge(wanted,on=['경매일자','도매시장명','품목명'],how='inner')
   if len(q):q['source_file']=file.name;matches.append(q)
 confirmed=pd.concat(matches,ignore_index=True).drop_duplicates(['경매일자','도매시장명','품목명'])
 confirmed['volume_matches']=np.isclose(confirmed['변경총물량'],confirmed.expected_volume)
 confirmed['amount_matches']=np.isclose(confirmed['경매낙찰총금액'],confirmed.expected_amount)
 assert len(confirmed)==len(wanted)==8
 assert confirmed.volume_matches.all() and confirmed.amount_matches.all()
 confirmed['source_price']=confirmed['경매낙찰총금액']/confirmed['변경총물량']
 confirmed.to_csv(OUT/'original_csv_verified_endpoints.csv',index=False,encoding='utf-8-sig')
 legacy=pd.read_csv(ROOT/'model_results/m2_dimension_reduction/market_item_embeddings.csv')
 assignments=pd.read_csv(ROOT/'model_results/m2_dimension_reduction/alternatives/alternative_cluster_assignments.csv')
 groups=legacy.merge(assignments,on=['품목명','도매시장코드','도매시장명'])
 group_summary=groups.groupby('log_volume_kmeans_k2').agg(n=('품목명','size'),volume=('거래량중앙값','median'),ret1_std=('일변화율표준편차','median'),ret7_std=('7일변화율표준편차','median')).reset_index()
 group_summary.to_csv(OUT/'existing_cluster_group_summary.csv',index=False,encoding='utf-8-sig')
 print('\noriginal CSV values verified\n',confirmed[['품목명','도매시장명','경매일자','변경총물량','경매낙찰총금액','source_price']].to_string(index=False))
if __name__=='__main__':main()
