import argparse
from pathlib import Path
from .pipeline import train_and_predict
from .report import build_report


def main():
    parser=argparse.ArgumentParser(description='Train FTIR calibration models, infer blind samples, and build an offline report.')
    parser.add_argument('--data-dir',required=True,help='Folder containing seven scanner CSVs and Reference values.xlsx')
    parser.add_argument('--output-dir',default='outputs',help='Output folder (default: outputs)')
    args=parser.parse_args()
    out=Path(args.output_dir)
    predictions,metrics,_,biases,thresholds=train_and_predict(Path(args.data_dir),out)
    build_report(out)
    print(f'Created {len(predictions)} blind predictions in {out / "predictions.csv"}')
    print(f'Created offline report: {out / "report.html"}')
    print('Transfer biases:',biases)
    print('Repeat thresholds:',thresholds)

if __name__=='__main__': main()
