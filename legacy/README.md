# Legacy material

Code, reports and artifacts from the original 3rd-semester project and the v1–v3 pipelines. **Nothing here is imported or run by the active v4 application**, and none of these scores are current results.

| Folder | Contents |
|---|---|
| `docs/` | Feature list, Phase 3.5–5 reports and verification report from earlier versions (their accuracy claims are superseded; demo passwords redacted) |
| `backend/` | Earlier predictor, schemas and dataset-statistics modules; unused MongoDB `.env` |
| `utils/` | Earlier data processing, model, explainer, report and plotting helpers |
| `scripts/` | Physics-augmentation, CALCE training, old evaluation and the v3 Ridge explanation script |
| `models/` | v1/v2 pickles (only load trusted pickles) |
| `outputs/evaluation_plots/` | Plots from the superseded physics-augmented evaluation |
| `data/` | Derived statistics and augmented CSVs used by the old scripts |
| `frontend-react/` | An unused React placeholder |
| `misc/` | Old test scripts, health check, Procfile and setup script |

The demo-login module (`utils/auth.py`, hardcoded passwords) was deleted rather than archived. It remains only in git history.
