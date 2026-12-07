"""Historical prediction with the exact offline feature and output policy."""
import json
from pathlib import Path
import joblib
from battery_ml.history import validate_history,history_features,quality_report,output_policy
from battery_ml.features import build_features

class HistoryService:
    def __init__(self):
        root=Path(__file__).resolve().parents[1]/'outputs/history'
        self.models=joblib.load(root/'models.joblib')
        self.manifest=json.loads((root/'experiment.json').read_text())

    def predict(self,frame,model=None):
        frame=validate_history(frame)
        key=model or self.manifest['selected']
        if key not in self.models:raise ValueError('Unknown history experiment model.')
        results=[]
        for battery,cell in frame.groupby('battery_id',sort=False):
            cell=cell.reset_index(drop=True)
            comparisons=[]
            for name,(estimator,variant) in self.models.items():
                features=history_features(cell) if variant=='history' else build_features(cell)
                value=float(output_policy(estimator.predict(features.iloc[[-1]]),cell.iloc[[-1]])[0])
                comparisons.append(dict(model=name,predicted_rul=value))
            features=history_features(cell).iloc[-1]
            last=cell.iloc[-1]
            quality=quality_report(cell).iloc[0].to_dict()
            warnings=[]
            if len(cell)<20:warnings.append('Fewer than 20 observations: longer windows use the available history.')
            if quality['missing_cycles']:warnings.append('Missing cycles: windows count observations, slopes use actual cycle spacing.')
            if quality['abrupt_changes'] or quality['low_initial_capacity'] or quality['recovery_above_initial']:warnings.append('Source-quality flags require review before interpreting the estimate.')
            results.append(dict(battery_id=battery,cycle=int(last.cycle),observations=len(cell),selected_model=key,predicted_rul=next(r['predicted_rul'] for r in comparisons if r['model']==key),soh_percent=float(100*last.capacity/last.initial_capacity),recent_slope=float(features.slope_5),longer_slope=float(features.slope_20),warnings=warnings,quality=quality,comparisons=comparisons,features={k:float(v) for k,v in features.items()},interpretation='Slopes describe observed capacity change in Ah/cycle; model disagreement is not a calibrated uncertainty interval.'))
        return dict(results=results,protocol=self.manifest['protocol'])
