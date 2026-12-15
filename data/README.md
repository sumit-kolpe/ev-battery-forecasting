# Data

| File | Contents |
|---|---|
| `driving_10s.parquet` | 290,380 cleaned rows recorded while driving, one per car per 10 seconds |
| `trips.parquet` | 2,389 trips with distance, speed, outside temperature and energy use |
| `pipeline_log.json` | How many values each cleaning step removed |

`bat_temp` holds measured values only. It is never filled in.

## Source and license

These files are adapted from the TUM Electric Vehicle UDS Dataset ([Zenodo](https://zenodo.org/records/17532823), [GitHub](https://github.com/TUMFTM/electric-vehicle-uds-dataset)), which is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes are cleaning, averaging to 10-second rows and splitting into trips. The same license applies to these files, so they may not be used commercially.

M. Schreiber et al., "Lab-to-Field Gap in Battery Aging Studies: Mismatch of Operating Conditions between Laboratory Environments and Real-world Automotive Applications", eTransportation, 2026, [doi:10.1016/j.etran.2025.100518](https://doi.org/10.1016/j.etran.2025.100518).
