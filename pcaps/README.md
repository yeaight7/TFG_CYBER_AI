# Phase 2 capture provenance

The historical labeled evaluation used 2,000,000 flow records from real packets captured in an isolated home lab. The operator generated the traffic, extracted flow features and assigned labels by intent. This evaluates transfer to a controlled lab. A specific run’s metrics and clipping settings can be inspected in its [artifacts](../runs/phase2/P2v2_pred_20260610_161231_MAIN/).

| Local input | Contents |
| --- | --- |
| `lab_capture_traffic.csv` | Full labeled flow table, about 825 MB. Older configs record the filename `synthetic_real_traffic.csv`. |
| `lab_capture_traffic_200k.csv` | A 200,000-row subset, about 83 MB. |

Both CSVs are private, ignored inputs. The campaign binds the supplied file by hash. The capture, extraction and label assignment were manual. The retired cloud generator produced unusable flows and was never the source of this evaluation.

See the [offline inference workflow](../docs/phase%202/phase2_plan.md) and [earlier capture archive](archive/README.md).
