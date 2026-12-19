"""Generate retrieval-only candidates. Similarity is not opposition or validation."""
import argparse, csv
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAPPING = {
    "market economy": ("economic", ("403","405","412","413"), ("401","402","414")),
    "law and order": ("sociocultural", ("201","301","602"), ("302","601","605")),
    "gender / minorities / equality": ("sociocultural", ("503","604","607","705"), ("603","608","704")),
}
def retrieve(path, output, k=5):
    df=pd.read_csv(path, dtype=str, keep_default_na=False)
    df=df[df.election_date.isin(["201506","201511","201806"])].copy()
    df["parent_code"]=df.cmp_code.str.split(".").str[0]
    # Normalize case and whitespace only for retrieval; preserve source text.
    df["retrieval_text"]=df.text.str.normalize("NFC").str.lower().str.replace(r"\s+"," ",regex=True).str.strip()
    df=df[df.retrieval_text.ne("")]
    records=[]
    fields=["corpus_row","manifesto_id","pos","party_id","election_date","cmp_code","parent_code","text","title","url_original"]
    for category,(axis,lc,rc) in MAPPING.items():
        # Keep identical text only once per directional pool; deterministic source priority.
        a=df[df.parent_code.isin(lc)].sort_values(["election_date","manifesto_id","pos","corpus_row"]).drop_duplicates("retrieval_text").reset_index(drop=True)
        b=df[df.parent_code.isin(rc)].sort_values(["election_date","manifesto_id","pos","corpus_row"]).drop_duplicates("retrieval_text").reset_index(drop=True)
        tfidf=TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32)
        m=tfidf.fit_transform(pd.concat([a.retrieval_text,b.retrieval_text],ignore_index=True))
        sim=cosine_similarity(m[:len(a)],m[len(a):])
        for i in range(len(a)):
            # Exclude exact same text; require different parties for this first candidate pass.
            vals=sim[i].copy()
            vals[(b.party_id==a.loc[i,"party_id"]) | (b.retrieval_text==a.loc[i,"retrieval_text"])]=-1
            js=np.argsort(-vals,kind="stable")[:k]
            for rank,j in enumerate(js,1):
                if vals[j]<=0: continue
                rec={"category":category,"axis":axis,"candidate_id":f'{a.loc[i,"corpus_row"]}__{b.loc[j,"corpus_row"]}',"rank_for_left":rank,"cosine":float(vals[j]),"status":"candidate_unreviewed"}
                for side, row in (("left",a.loc[i]),("right",b.loc[j])):
                    rec.update({f"{side}_{f}":row[f] for f in fields})
                records.append(rec)
        print(category,len(a),len(b))
    result=pd.DataFrame(records).sort_values(["category","cosine","candidate_id"],ascending=[True,False,True])
    result.to_csv(output,index=False,quoting=csv.QUOTE_MINIMAL)
    print("Candidate pairs:",len(result))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("output")
    p.add_argument("--k",type=int,default=5)
    a=p.parse_args()
    retrieve(a.corpus,a.output,a.k)
