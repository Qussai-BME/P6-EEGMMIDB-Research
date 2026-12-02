# P6 Fast-track execution amendment

Date: 2026-11-24

This workspace preserves the registered WP5 decoder definitions and C2 controller configuration. It changes execution orchestration only: WP5 runs first; C2 Arm E is the primary confirmatory emulator arm and Arm S is exploratory sensitivity, both run after validated WP5. Outputs are isolated under a dedicated RUN_ID; local EEG files may be read from nested paths; epoch provenance is explicitly recorded.

This is not a claim that the historical C1 fixture regression was re-run: the original fixture inputs were absent from the minimal handoff. The C2 preflight records this gap as `NOT_RUN_MISSING_INPUTS`. A smoke preflight authorizes only an engineering pilot of at most 10 participants. Only a full preflight can authorize the full WP5 campaign.

The model definitions, group-wise evaluation, calibration split, D5 train/test runs, C2 configuration and sample-and-hold replay semantics remain as recorded. Each R1 prediction still represents one EEG epoch repeated over ten 100-ms windows, not continuous online EEG decoding.


## ملاحظة تنفيذية v1.0.4 — 25 نوفمبر 2026 (لا تغير البروتوكول العلمي)

تسجل هذه الفقرة إصلاحات سلامة التنفيذ والتحليل فقط؛ لا تعدّل البروتوكول الأصلي ولا العتبات أو التصميم أو معايير القرار.

- بوابة الحتمية تعيد تنفيذ MyoSim في تشغيلات مستقلة وتقارن result + event log، بدلاً من مقارنة قائمة الإدخال بذاتها.
- بوابة V4 تتحقق من cadence 0.1 s، مدة الحلقة 7.0 s، حدود stale/task timeout، وأسباب الانتقال الفعلية `approach_reached` و`decoded_grasp_command` و`transport_reached` و`object_released_in_target` ضمن ±0.2 s.
- عند `invalid_state_detected` يسمح بإعادة واحدة؛ تعتمد المقاييس على المحاولة النهائية، وتحفظ المحاولتان في audit log منفصل مع `attempt_index`.
- ذراع E هو الذراع التأكيدي الأساسي في C2 (54×500)؛ S تحليل حساسية استكشافي (128×200). partial S لا يسمح بملخصات كاملة أو استنتاجات حساسية.
- يعتمد C2 على WP5_ANALYSIS لقرار H-R1 ولا يعيد ملاءمة GEE. إذا لم تتحقق بوابة WP5، يبقى H-R1 غير مختبر.
- لم تتغير عتبات confidence/confirmation، ولا ملفات `PROTOCOL_C2.md` أو `c2_design.yaml` أو `p6_c2_mysim.yaml` أو بروتوكول C2 الأصلي.
