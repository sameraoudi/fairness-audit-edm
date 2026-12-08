# Output manifest (pipeline v2)

`bash scripts/run_all.sh` produces the 66 deterministic output files below. Rerunning the
pipeline on the development platform (macOS, Python 3.9.6, pinned `requirements.txt`)
reproduces each one byte-for-byte; check with `md5sum` (Linux), `md5 -r` (macOS) or
`Get-FileHash -Algorithm MD5` (Windows).

`results/oulad/predictions.csv` is generated but not committed (see `LARGE_FILES_MANIFEST.md`).
On other platforms, files containing Adversarial Debiasing results (and, in one UCI run,
Reweighing results) may differ in floating-point detail; see section 6 of `RECONCILIATION.md`.

MD5 checksums are computed on Unix line endings (LF). On Windows, pandas writes CRLF line
endings, so checksums will differ. Compare file contents after line-ending normalisation, or use:

```
python -c "import hashlib, pathlib; print(hashlib.md5(pathlib.Path('file.csv').read_bytes().replace(b'\r\n', b'\n')).hexdigest())"
```

This applies to the text files (`.csv`, `.json`, `.md`, `.txt`); the `.npz` split files are
binary and should match directly.

## Deterministic outputs (66)

| # | File | MD5 |
|---|---|---|
| 1 | `data/processed_v2/oulad/X.csv` | `92a7da28d023518ee891ba4b5d8d8831` |
| 2 | `data/processed_v2/oulad/feature_metadata.json` | `b8bad9bc6db52c284c78ddce9fa8ecb2` |
| 3 | `data/processed_v2/oulad/ids.csv` | `01719b2d879e7abe095492941f4682a6` |
| 4 | `data/processed_v2/oulad/sensitive.csv` | `98313d0c92f04586ba83cc6f3d2155c9` |
| 5 | `data/processed_v2/oulad/y.csv` | `927fc5883fce409623bf06c262c03377` |
| 6 | `data/processed_v2/xapi/X.csv` | `28aff96198fec1a454e4bb4f10a996a6` |
| 7 | `data/processed_v2/xapi/feature_metadata.json` | `a6bcf9f1ab557a32210910850466c9c5` |
| 8 | `data/processed_v2/xapi/ids.csv` | `3130acb2f09cdb55590cc8af1dcd59da` |
| 9 | `data/processed_v2/xapi/sensitive.csv` | `5f164f3696a70bfb5527d0cfd7a85ce0` |
| 10 | `data/processed_v2/xapi/y.csv` | `8db2fad467a642e1585b93294ec673ca` |
| 11 | `results/oulad/baseline_split_sensitivity.csv` | `f18bbed2fe80af7b53b05ca738faceff` |
| 12 | `results/oulad/interaction_cells.csv` | `d065ae737f602b04be5d2bd752da1442` |
| 13 | `results/oulad/interaction_test.csv` | `f9700b53d18f1915879fffa713748617` |
| 14 | `results/oulad/interaction_test.txt` | `be75b058660321c85d8095fa0d12c17c` |
| 15 | `results/oulad/interaction_test_clustered.csv` | `06a86a1cf0947973389da369c39cf45c` |
| 16 | `results/oulad/interaction_test_clustered.txt` | `881f4d923247008f118222c99da0186f` |
| 17 | `results/oulad/metrics_runs.csv` | `b3b1615e61eb10d4c5600bd6ba4dac0b` |
| 18 | `results/oulad/metrics_summary.csv` | `7ae45a4f2793ac2050edd0393c0717e8` |
| 19 | `results/oulad/predictions.csv` | `9ef4dc81c54d5010d4e4de7aea205767` |
| 20 | `results/oulad/split_seed42.npz` | `6a37c9b3628c560e52c4606e1a76767f` |
| 21 | `results/oulad/split_summary.json` | `d156e7986478036acd235aab21175911` |
| 22 | `results/oulad/subgroup_confusion.csv` | `08620d4cce31c62d81ece670d5217516` |
| 23 | `results/shap/mean_abs_shap_by_cell.csv` | `7dfc3c04397ef05e10f42eb7d3f26ad7` |
| 24 | `results/shap/mean_abs_shap_by_ses.csv` | `9d1a1c9af65b2ff8a1ce0dd5e755d287` |
| 25 | `results/shap/shap_values_test.csv` | `6845053673223986e7b1b22e4f5de950` |
| 26 | `results/tables/table2_descriptives.csv` | `2c1c9cfd5dcec72e07d3b2ccbe4dce54` |
| 27 | `results/tables/table2_descriptives.md` | `fd27dfad107c142d0acd20fd0c27b77b` |
| 28 | `results/tables/table4_interaction.csv` | `790320374619f4b528d8af2c3dc767d9` |
| 29 | `results/tables/table4_interaction.md` | `6b331303bee997dcd973d18dec1c23c8` |
| 30 | `results/tables/table5_mitigation.csv` | `0ed663c6684eec242233efcd6ce6affb` |
| 31 | `results/tables/table5_mitigation.md` | `9f7720d373c2be658f5f65131cad4ebb` |
| 32 | `results/tables/uci_sweep_collapse.csv` | `533c53c622421f88cd23a8d7b40ec7d0` |
| 33 | `results/tables/uci_sweep_collapse.md` | `70e618babf64c774e2f0ec113f329f8e` |
| 34 | `results/tables/uci_sweep_summary.csv` | `678b6a74056f007929f414d936b2efac` |
| 35 | `results/tables/uci_sweep_summary.md` | `4f5cf639bc3e4a299d100f1f0cc294ca` |
| 36 | `results/uci_sweep/collapse_and_worst_recall.csv` | `df4a22df9156e3d7cadde8002a265dff` |
| 37 | `results/uci_sweep/method_rankings.csv` | `8a7455f25d4689731a6e008cc61de6ae` |
| 38 | `results/uci_sweep/predictions.csv` | `0c558d0e022b064238ba151c136b13a0` |
| 39 | `results/uci_sweep/runs.csv` | `f9c7466fffac42f804018edc0e3b782d` |
| 40 | `results/uci_sweep/subgroups.csv` | `9b745f87936624cab1708585b4bd0a10` |
| 41 | `results/uci_sweep/summary_by_condition.csv` | `6d044b1915da6f356be847609a7f4d8c` |
| 42 | `results/xapi/metrics_runs.csv` | `4d63c5eed2b0ca03652eb429cfc58245` |
| 43 | `results/xapi/metrics_summary.csv` | `3298e17bc2092f159159204541319e6e` |
| 44 | `results/xapi/predictions.csv` | `2805deb51dee2017b937dbd2e1b7725a` |
| 45 | `results/xapi/splits/split_seed42.npz` | `36f11405aa012d8667a44ace4b28e041` |
| 46 | `results/xapi/splits/split_seed43.npz` | `c63a56bf098ffd34f77591b135735a08` |
| 47 | `results/xapi/splits/split_seed44.npz` | `8cd73f0b7130481d80da6cb1c24f2825` |
| 48 | `results/xapi/splits/split_seed45.npz` | `df69121c91a9e002ddc71a47de2cb03f` |
| 49 | `results/xapi/splits/split_seed46.npz` | `cf82a90396779ec8bb85fb0189e97dc9` |
| 50 | `results/xapi/splits/split_seed47.npz` | `3c828690720d5a8824d948f83d0f0829` |
| 51 | `results/xapi/splits/split_seed48.npz` | `49878c9c55b01ede0201cc65c1b34ce2` |
| 52 | `results/xapi/splits/split_seed49.npz` | `6c280580e1d7953f6bacc7fd21117c79` |
| 53 | `results/xapi/splits/split_seed50.npz` | `68aa3ed52edb0e147fb20105cf0168c7` |
| 54 | `results/xapi/splits/split_seed51.npz` | `d7a1493ee32c5b99b61344861f96675b` |
| 55 | `results/xapi/splits/split_seed52.npz` | `98d0dd5f86840cc0ca77f3cb235eb818` |
| 56 | `results/xapi/splits/split_seed53.npz` | `f702ceeefb3fb69f8aa44e6314277a2e` |
| 57 | `results/xapi/splits/split_seed54.npz` | `0c021a0faa1133dcbc5feeba8f17e45b` |
| 58 | `results/xapi/splits/split_seed55.npz` | `adbca42e8b1d2f135c4d7586d0f524eb` |
| 59 | `results/xapi/splits/split_seed56.npz` | `01fa35f42ba5350dc492ba3738990a34` |
| 60 | `results/xapi/splits/split_seed57.npz` | `badfac1d375696d16b7da6f1607de5e1` |
| 61 | `results/xapi/splits/split_seed58.npz` | `1cb85dceee7f9f87d9d015df17de2b4e` |
| 62 | `results/xapi/splits/split_seed59.npz` | `c8c2ec0cc3d39591222996ee9c9c21c2` |
| 63 | `results/xapi/splits/split_seed60.npz` | `6b27e560dc1e9ced35a27566ad98b559` |
| 64 | `results/xapi/splits/split_seed61.npz` | `d127cb72075a779e58e499796d9d97fe` |
| 65 | `results/xapi/subgroup_confusion.csv` | `8831c6ca83e2a429d0be38e15949f4e6` |
| 66 | `results/xapi/wilcoxon_vs_baseline.csv` | `495bb31aa288865431f2d8e1d9989fe6` |

## Other outputs (11, not checksummed)

These are also produced by `run_all.sh` but are excluded from the checksum comparison: they
embed a timestamp (`run_info.json`, PDF metadata) or depend on library builds (PNG rendering,
pickle format). Their content is derived from the deterministic files above.

| # | File | Why not checksummed |
|---|---|---|
| 1 | `figures/fig2_oulad_baseline_tpr_heatmap.pdf` | PDF creation timestamp |
| 2 | `figures/fig2_oulad_baseline_tpr_heatmap.png` | Identical on rerun on the same machine; can differ across matplotlib or FreeType builds |
| 3 | `figures/fig3_xapi_eod_recall_boxplots.pdf` | PDF creation timestamp |
| 4 | `figures/fig3_xapi_eod_recall_boxplots.png` | Identical on rerun on the same machine; can differ across matplotlib or FreeType builds |
| 5 | `figures/fig4_oulad_shap_by_ses.pdf` | PDF creation timestamp |
| 6 | `figures/fig4_oulad_shap_by_ses.png` | Identical on rerun on the same machine; can differ across matplotlib or FreeType builds |
| 7 | `models/v2/oulad/baseline_xgb_seed42.pkl` | Pickled library objects; bytes depend on library versions; not committed (see `.gitignore`) |
| 8 | `results/oulad/run_info.json` | Timestamp and git HEAD |
| 9 | `results/shap/run_info.json` | Timestamp and git HEAD |
| 10 | `results/uci_sweep/run_info.json` | Timestamp and git HEAD |
| 11 | `results/xapi/run_info.json` | Timestamp and git HEAD |
