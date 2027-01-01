from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_report(output_dir: Path):
    output_dir=Path(output_dir)
    metrics=pd.read_csv(output_dir/'validation_metrics.csv')
    vp=pd.read_csv(output_dir/'validation_predictions.csv')
    pred=pd.read_csv(output_dir/'predictions.csv')
    meta=json.loads((output_dir/'run_metadata.json').read_text(encoding='utf-8'))
    figs=[]
    # Actual vs predicted, hover includes physical sample ID.
    for target in ['TLC/SUM','Starch/SUM']:
        d=vp[vp.target==target]
        fig=px.scatter(d,x='actual',y='prediction',color='scanner',hover_data=['sample_id'],title=f'{target}: held-out actual vs predicted')
        lo=min(d.actual.min(),d.prediction.min()); hi=max(d.actual.max(),d.prediction.max())
        fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi,line=dict(dash='dash'))
        figs.append(fig.to_html(full_html=False,include_plotlyjs=True if not figs else False))
    residual=px.box(vp,x='scanner',y='residual',color='target',points='all',hover_data=['sample_id'],title='Held-out residuals by scanner (prediction − reference)')
    figs.append(residual.to_html(full_html=False,include_plotlyjs=False))
    # paired transfer view from validation observations for scanner 41; standard correction computed from six train standards
    transfer=[]
    for target in ['TLC/SUM','Starch/SUM']:
        d=vp[(vp.scanner==41)&(vp.target==target)].copy()
        bias=meta['validation_biases'][target]
        for _,r in d.iterrows():
            transfer += [{'sample_id':int(r.sample_id),'target':target,'method':'Uncorrected','absolute_error':abs(r.prediction-r.actual)},
                         {'sample_id':int(r.sample_id),'target':target,'method':'Frozen bias correction','absolute_error':abs(r.prediction+bias-r.actual)}]
    td=pd.DataFrame(transfer)
    if len(td):
        tf=px.line(td,x='sample_id',y='absolute_error',color='method',facet_col='target',markers=True,title='Scanner 41: paired absolute error before/after frozen bias correction')
        figs.append(tf.to_html(full_html=False,include_plotlyjs=False))
    else: figs.append('<p>Scanner 41 validation rows were not available.</p>')
    table=metrics.round(3).to_html(index=False,classes='data',border=0)
    pred_table=pred.head(12).round(3).to_html(index=False,classes='data',border=0)
    html=f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FTIR Calibration Report</title>
<style>body{{font-family:Arial,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#172033;line-height:1.5}}h1,h2{{color:#102a43}}.hero{{background:#eef4f8;padding:20px;border-radius:12px}}.note{{border-left:4px solid #b7791f;padding:10px 16px;background:#fffaf0}}.data{{border-collapse:collapse;width:100%;font-size:14px}}.data th,.data td{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}.data th{{background:#f2f5f7}}.plot{{margin:24px 0}}small{{color:#52606d}}</style></head><body>
<h1>FTIR Scanner Calibration & Blind Inference</h1><p><small>Generated locally from the user's raw scanner files. All values are in original percentage-point units.</small></p>
<div class="hero"><h2>Recommendation</h2><p>Use the MSC + Savitzky–Golay + PLS pipeline as a controlled pilot, not as an independently validated production method. Keep TLC/SUM uncorrected on target scanners 41 and 74; apply the six-standard mean-bias correction to Starch/SUM only.</p></div>
<div class="note"><b>Main limitation:</b> validation uses only five held-out physical samples. The six transfer standards are drawn from the training set, and blind samples have no reference values; therefore the blind predictions cannot establish accuracy or certify scanner transfer. The repeat-range and reference-range flags are screening rules, not validated uncertainty intervals or chemical acceptance limits.</div>
<h2>Split and transfer design</h2><ul><li>Physical-sample grouped split: 19 training IDs ({', '.join(map(str,meta['train_ids']))}) and 5 held-out IDs ({', '.join(map(str,meta['validation_ids']))}).</li><li>Calibration scanners: 3, 4, 11, 22, 52. Final models refit on all 24 labeled samples across these five scanners.</li><li>Target scanners: 41 and 74. Six paired standards: {', '.join(map(str,meta['standard_ids']))}. No other Scanner 74 labeled spectra are used for transfer correction.</li><li>PLS components: 7 for TLC/SUM and 12 for Starch/SUM; MSC followed by Savitzky–Golay (window 11, polynomial order 2).</li></ul>
<h2>Held-out validation metrics</h2>{table}
<h2>Validation predictions</h2>{figs[0]}{figs[1]}
<h2>Residuals by scanner</h2>{figs[2]}
<h2>Paired Scanner 41 transfer comparison</h2>{figs[3]}
<h2>Blind predictions (preview)</h2><p>Full output is in <code>predictions.csv</code>. One row per blind sample per scanner; 42 rows total.</p>{pred_table}
<h2>Review flag definition</h2><p><code>review=1</code> if either target has a three-repeat prediction range above its 95th-percentile source-repeat threshold, or the final prediction lies outside the observed reference minimum–maximum for that target. This is a conservative screening heuristic only.</p>
</body></html>'''
    (output_dir/'report.html').write_text(html,encoding='utf-8')
