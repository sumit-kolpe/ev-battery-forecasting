# Data

| File | Contents |
|---|---|
| `driving_10s.parquet` | 290,380 cleaned rows recorded while driving, one per car per 10 seconds |
| `trips.parquet` | 2,389 trips with distance, speed, outside temperature and energy use |
| `tesla_drives.csv` | 2,711 drives of one Tesla Model 3, May 2022 to February 2025 |
| `tesla_battery_capacity.csv` | 259 capacity readings from the same car |
| `pipeline_log.json` | How many values each cleaning step removed |

`bat_temp` holds measured values only. It is never filled in.

## Source and license

### ID.3 and CUPRA Born files

The two parquet files are adapted from the TUM Electric Vehicle UDS Dataset ([Zenodo](https://zenodo.org/records/17532823), [GitHub](https://github.com/TUMFTM/electric-vehicle-uds-dataset)), which is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes are cleaning, averaging to 10-second rows and splitting into trips. The same license applies to them, so they may not be used commercially.

M. Schreiber et al., "Lab-to-Field Gap in Battery Aging Studies: Mismatch of Operating Conditions between Laboratory Environments and Real-world Automotive Applications", eTransportation, 2026, [doi:10.1016/j.etran.2025.100518](https://doi.org/10.1016/j.etran.2025.100518).

### Tesla files

The two CSV files come from the TUM dataset "Electric Vehicle Usage and State of Health Data" by R. Urban, J. Ayo-Gieß, P. Bilfinger, Y. Lin, K. Abo Gamra, G. Balke, C. Grosu and M. Lienkamp, 2026, [doi:10.14459/2026mp1845276](https://doi.org/10.14459/2026mp1845276). It is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and the same license applies to these files. The drives file keeps 5 of the original columns.
