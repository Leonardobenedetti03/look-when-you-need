# Errors left by the cascade

Made by `scripts/07_list_residual_errors.py` from `results/nested_cv/report_n38_cal/`. Takes not used to pre-train CamFormer (n = 337), threshold gate with the cost rule at β = 0.05, all three repeats.

## CamFormer's errors, class by class (per repeat)

| Class | CamFormer errors | Sent to EgoVLP | Left on CamFormer |
|---|---|---|---|
| Dance | 0.0 | 0.0 | 0.0 |
| Basketball | 7.7 | 7.7 | 0.0 |
| Soccer | 0.7 | 0.7 | 0.0 |
| Cooking | 10.7 | 10.7 | 0.0 |
| Health | 9.0 | 9.0 | 0.0 |
| Bike repair | 11.7 | 10.7 | 1.0 |
| All | 39.7 | 38.7 | 1.0 |

## Takes the cascade gets wrong

| Take | Label | Repeat | Sent to EgoVLP | CamFormer says | p_max | Risk | Conservative risk |
|---|---|---|---|---|---|---|---|
| `georgiatech_bike_06_2` | Bike repair | 0 | no | Cooking | 0.978 | 0.019 | 0.045 |
| `georgiatech_bike_06_2` | Bike repair | 1 | no | Cooking | 0.995 | 0.004 | 0.015 |
| `georgiatech_bike_06_6` | Bike repair | 1 | no | Cooking | 0.993 | 0.006 | 0.020 |

None of them goes to EgoVLP: CamFormer is confident and wrong, so their conservative risk stays below β = 0.05. Section 5.2 of the report argues that no gate reading only CamFormer's output can tell such errors apart from confident correct predictions.
