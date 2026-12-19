import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sys
from retrieve_candidate_pairs import MAPPING
from pathlib import Path
corpus=sys.argv[1]
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(corpus,dtype=str,keep_default_na=False)
d=d[d.election_date.eq('201106')].copy()
d['parent']=d.cmp_code.str.split('.').str[0]
for cat,(_,lc,rc) in MAPPING.items():
 a=d[d.parent.isin(lc)].drop_duplicates('text').reset_index(drop=True); b=d[d.parent.isin(rc)].drop_duplicates('text').reset_index(drop=True)
 v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True)
 m=v.fit_transform(pd.concat([a.text,b.text])); s=cosine_similarity(m[:len(a)],m[len(a):]); s[a.party_id.to_numpy()[:,None]==b.party_id.to_numpy()[None,:]]=-1
 rows=[]
 for i in range(len(a)):
  for j in np.argsort(-s[i])[:4]:
   if s[i,j]>.12:rows.append((s[i,j],a.iloc[i].corpus_row,a.iloc[i].cmp_code,a.iloc[i].party_id,a.iloc[i].text,b.iloc[j].corpus_row,b.iloc[j].cmp_code,b.iloc[j].party_id,b.iloc[j].text))
 rows.sort(reverse=True)
 pd.DataFrame(rows,columns=['score','lid','lc','lp','lt','rid','rc','rp','rt']).to_csv(out/('2011_'+cat.split()[0]+'.csv'),index=False)
 print(cat,len(rows))
