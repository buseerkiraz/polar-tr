"""Export source identifiers and final item inclusion metadata without source text."""
import argparse
import pandas as pd
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('analysis_metadata',type=Path)
    p.add_argument('turkish_frozen_master',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    meta=pd.read_csv(a.analysis_metadata,dtype=str,keep_default_na=False)
    cols=['item_id','country','category','topic_group','source_document_left','source_document_right','source_row_left','source_row_right','polar_idx','sample_rank','english_adapted','high_priority_caveat','document_diverse_subset']
    pub=meta[cols].copy()
    tr=pd.read_csv(a.turkish_frozen_master,dtype=str,keep_default_na=False)
    tr=tr[tr.freeze_status=='FROZEN_MAIN']
    cols=['item_id','axis','left_party_id','right_party_id','left_election_date','right_election_date','left_pos','right_pos','left_cmp_code','right_cmp_code','left_parent_code','right_parent_code','left_mapping_basis','right_mapping_basis']
    assert len(tr)==24 and len(pub)==48 and pub.item_id.is_unique
    pub=pub.merge(tr[cols],on='item_id',how='left',validate='one_to_one').fillna('')
    pub['axis']=pub.category.map({'market economy':'economic','law and order':'sociocultural','gender / minorities / equality':'sociocultural'})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pub.to_csv(a.output,index=False)
if __name__=='__main__':main()
