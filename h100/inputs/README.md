# CC0 P6.3 input snapshot

`techgov_lu_en_cc0.jsonl.gz` is the accepted English→Luxembourgish portion of
[Meisproochegen Iwwersetzungskorpus](https://data.public.lu/en/datasets/meisproochegen-iwwersetzungskorpus-fir-dletzebuergescht/)
(Tech-in-GOV, CC0 1.0). Each row retains its license and source metadata.
There are no LuxAlign pairs or generated annotations in this bundle.

Generated from `LU-EN/LU-EN.jsonl` (raw SHA-256
`62ec64f853c2449daa4a9f680f71a72308ecad3cb24cf9694b70d34565d3de31`)
with `python -m grammetarl.data_sources.external_pairs --sources techgov_lu_en`
and deterministic `gzip -n -9`. The ingester reports 10,880 input records,
1,905 rejected, 3 duplicates and 8,972 emitted. Plain JSONL SHA-256:
`5a4e9d99aa318e52415405e0adf5e575f28744e0b5e2a8f7482e2823ea258ba3`.
Compression is for clone-only transfer to the batch host.
