from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .pipeline import load_data, align_spectra, SPEC, TARGETS


def predict_from_saved(data_dir: Path, model_path: Path, output_csv: Path):
    bundle=joblib.load(model_path)
    spectra,axes,ref=load_data(data_dir)
    aligned,_=align_spectra(spectra,axes)
    blind_ids=sorted(set(aligned.sample_id)-set(ref.sample_id))
    rows=[]
    for (scanner,sid),group in aligned[aligned.sample_id.isin(blind_ids)].groupby(['scanner','sample_id']):
        if len(group)!=3: raise ValueError(f'Scanner {scanner}, sample {sid}: expected 3 repeats, got {len(group)}')
        row={'scanner_id':int(scanner),'sample_id':int(sid)}; flags=[]
        for target in TARGETS:
            p=bundle['models'][target].predict(group[SPEC].to_numpy(float)).ravel()
            value=float(p.mean())
            if int(scanner) in bundle['biases']:
                value += float(bundle['biases'][int(scanner)][target])
            flags.append((float(p.max()-p.min())>bundle['thresholds'][target]) or value<bundle['reference_bounds'][target][0] or value>bundle['reference_bounds'][target][1])
            row[target]=value
        row['review']=int(any(flags)); rows.append(row)
    result=pd.DataFrame(rows,columns=['scanner_id','sample_id','TLC/SUM','Starch/SUM','review']).sort_values(['scanner_id','sample_id'])
    if len(result)!=42: raise ValueError(f'Expected 42 predictions, got {len(result)}')
    output_csv=Path(output_csv); output_csv.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(output_csv,index=False,float_format='%.6f')
    return result
