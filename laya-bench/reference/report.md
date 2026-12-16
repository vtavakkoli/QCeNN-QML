# QCeNN-Laya 7q | ALL ROWS PRESENT | 55/55 rows

Only Typed Decisions uses the released checkpoint. The other models were trained separately. Scores are fractions.

| Metric | Jev | Laya | 7q |
|---|---:|---:|---:|
| Typed Decisions | 0.727 | 0.766 | 0.7285 |
| AG News | 0.910 | 0.950 | 0.3300 |
| DAIR Emotion | 0.480 | 0.595 | 0.1675 |
| Banking77 | 0.870 | 0.425 | 0.4800 |
| ECE scaled* | 0.246 | 0.081 | 0.0257 |
| p50 ms* | 236–276 | 32.8 | 52.37 |
| Locales >15%* | — | 45/51 | 40/51 |
| Weights | Closed API | Apache 2.0 | Custom |
| Cost / 1M tokens | $0.042 | Self-hosted | Self-hosted |

- Typed ECE 0.3063 → 0.0257   |   p95 75.10 ms
- Teacher match 79.75%   |   Replay differences 0
- Typed checkpoint 366,253 bytes   |   Ties 1
- MASSIVE 1399/5100 correct (27.43%)
- Locales above 15%: 40   |   At or below: 11

## Measured task results

|Task|Correct / total|Raw ECE|Scaled ECE|Temperature|Ties|Checkpoint bytes|
|---|---:|---:|---:|---:|---:|---:|
|Typed Decisions|1457/2000|0.3063|0.0257|0.1797|1|366253|
|AG News|132/400|0.0421|0.0419|2.3235|1|4634|
|DAIR Emotion|67/400|0.1294|0.0190|5.8955|1|6682|
|Banking77|192/400|0.3447|0.0789|0.4400|2|79386|

## Comparison limits

Jev 1.13.0 and routed Laya are published references. The Jev Banking result uses 72 labels versus 77 for the other systems. ECE compares different calibration protocols. The 7q ECE row uses Typed Decisions after classical temperature scaling. Timing compares separate hardware and API setups. Self-hosting incurs compute costs. The Jev price is historical. No bill or energy use was measured. QCeNN requires a separate paid commercial license.

The [earlier table](https://huggingface.co/app2610/laya) lists 45/51. The [Laya rerun](https://pypi.org/project/laya/0.4.14/) reports 48/51. QCeNN uses one trained classifier per locale. The threshold is strictly above three times uniform chance on 20 intents. Row completeness is separate from the launcher exit status.

## MASSIVE by locale

|Locale|Accuracy|Above 15%|Raw ECE|Scaled ECE|
|---|---:|---|---:|---:|
|fa-IR|41%|Yes|0.1987|0.1482|
|ms-MY|41%|Yes|0.1997|0.1006|
|es-ES|38%|Yes|0.1728|0.1351|
|fi-FI|37%|Yes|0.1854|0.1532|
|de-DE|35%|Yes|0.1402|0.0860|
|id-ID|35%|Yes|0.1668|0.0812|
|sw-KE|35%|Yes|0.1324|0.0854|
|af-ZA|34%|Yes|0.1229|0.0979|
|hy-AM|34%|Yes|0.1498|0.1207|
|it-IT|34%|Yes|0.1352|0.0906|
|jv-ID|34%|Yes|0.1351|0.0714|
|mn-MN|34%|Yes|0.1216|0.0558|
|nl-NL|34%|Yes|0.1417|0.0926|
|pl-PL|34%|Yes|0.1337|0.1063|
|pt-PT|34%|Yes|0.1486|0.1076|
|sl-SL|34%|Yes|0.1299|0.1277|
|az-AZ|33%|Yes|0.1302|0.0594|
|da-DK|33%|Yes|0.1258|0.0775|
|en-US|33%|Yes|0.1281|0.1005|
|fr-FR|33%|Yes|0.1310|0.0837|
|tr-TR|33%|Yes|0.1186|0.1112|
|hu-HU|32%|Yes|0.1249|0.0758|
|lv-LV|32%|Yes|0.1438|0.1017|
|nb-NO|32%|Yes|0.1168|0.1060|
|sq-AL|32%|Yes|0.1535|0.0831|
|sv-SE|32%|Yes|0.1108|0.0880|
|vi-VN|31%|Yes|0.1117|0.0663|
|ar-SA|30%|Yes|0.0936|0.0992|
|tl-PH|30%|Yes|0.1019|0.1082|
|el-GR|29%|Yes|0.0966|0.0798|
|cy-GB|28%|Yes|0.0830|0.0455|
|he-IL|28%|Yes|0.0660|0.0840|
|is-IS|28%|Yes|0.0856|0.0505|
|ro-RO|28%|Yes|0.0928|0.1047|
|ur-PK|28%|Yes|0.0987|0.1232|
|ka-GE|27%|Yes|0.1249|0.1167|
|ru-RU|26%|Yes|0.1756|0.1648|
|th-TH|26%|Yes|0.0842|0.0880|
|am-ET|25%|Yes|0.0595|0.1026|
|ko-KR|23%|Yes|0.0683|0.0701|
|kn-IN|15%|No|0.1065|0.0645|
|zh-CN|15%|No|0.1266|0.0579|
|hi-IN|13%|No|0.1833|0.1166|
|ta-IN|13%|No|0.1495|0.0715|
|ja-JP|11%|No|0.1330|0.1010|
|bn-BD|10%|No|0.1431|0.0931|
|my-MM|10%|No|0.1766|0.1143|
|km-KH|9%|No|0.1673|0.1254|
|zh-TW|9%|No|0.2159|0.0710|
|te-IN|8%|No|0.1752|0.1254|
|ml-IN|6%|No|0.2244|0.1154|
