# QCeNN-Laya | Seven-qubit evaluation

Only Typed Decisions uses the released checkpoint. Other rows are independently trained supervised circuits. Jev and Laya scores are published references with different protocols.

|Task|Jev|Laya|7q accuracy|Raw ECE|Scaled ECE|
|---|---:|---:|---:|---:|---:|
|typed|0.727|0.766|0.7285 | 0.3063 | 0.0257|
|ag|0.910|0.950|0.3300 | 0.0421 | 0.0419|
|emotion|0.480|0.595|0.1675 | 0.1294 | 0.0190|
|bank|0.870|0.425|0.4800 | 0.3447 | 0.0789|

Typed CPU p50 52.37 ms, p95 75.10 ms. Teacher agreement 79.75%. Replay differences 0.

MASSIVE · 40 above 15% among 51 completed locale-specific models. Target 51. Correct answers 1399 of 5100.

Banking uses 77 labels. Jev uses 72. Calibration, timings and multilingual results are not directly comparable. See README for methods. No cost or speedup claim.
