"""Reference numbers copied from the paper.

He, Z., Ouyang, C., Wen, L., Liu, C., Moreira, C. (2026). TabAttackBench: A benchmark for
adversarial attacks on tabular data. Expert Systems With Applications, 301, 130491.

More tables (for example Table B.11) will be added here in later steps.
"""

# Table 6: clean test accuracy, keyed by (dataset, model).
# Only the two models used in this reproduction (LR and MLP) are included.
TABLE_6_ACCURACY = {
    ("Adult", "LR"): 0.8340,              ("Adult", "MLP"): 0.8337,
    ("BreastCancer", "LR"): 0.9386,       ("BreastCancer", "MLP"): 0.9737,
    ("WineQuality-Red", "LR"): 0.7219,    ("WineQuality-Red", "MLP"): 0.7344,
    ("WineQuality-White", "LR"): 0.6745,  ("WineQuality-White", "MLP"): 0.7469,
    ("house_16H", "LR"): 0.7029,          ("house_16H", "MLP"): 0.8578,
    ("jm1", "LR"): 0.8075,                ("jm1", "MLP"): 0.8098,
    ("phoneme", "LR"): 0.7095,            ("phoneme", "MLP"): 0.7872,
}


# Table B.11: results of every attack at its representative epsilon (Table 7 of the paper).
# Only the four quantities that we reproduce are kept:
#   ASR  - attack success rate
#   SpaR - sparsity rate (average share of features that were changed)
#   L2   - average l2 distance between the original and the adversarial example
#   OR   - outlier rate (share of adversarial examples flagged by the Mahalanobis test)
# Each line: dataset | model | attack | ASR | SpaR | L2 | OR
_TABLE_B11_TEXT = """
Adult|LR|Gaussian|0.1962|0.5216|0.7160|0.2011
Adult|LR|FGSM|0.9997|0.4289|1.9565|0.9986
Adult|LR|PGD|0.9997|0.4289|1.9460|0.9980
Adult|LR|BIM|0.9997|0.4289|1.9565|0.9986
Adult|LR|C&W|0.1999|0.9976|0.0510|0.1598
Adult|LR|DeepFool|0.8334|0.3272|0.4113|0.5236
Adult|MLP|Gaussian|0.2168|0.5229|0.7205|0.2302
Adult|MLP|FGSM|0.2985|0.0496|0.6323|0.7269
Adult|MLP|PGD|0.2906|0.5177|1.3321|0.3941
Adult|MLP|BIM|0.2985|0.0496|0.6323|0.7269
Adult|MLP|C&W|0.2412|0.9975|0.0000|0.1598
Adult|MLP|DeepFool|0.4141|0.0339|0.3624|0.5651
BreastCancer|LR|Gaussian|0.1140|1.0000|0.8718|1.0000
BreastCancer|LR|FGSM|1.0000|0.9977|1.4918|1.0000
BreastCancer|LR|PGD|1.0000|0.9977|1.4039|1.0000
BreastCancer|LR|BIM|1.0000|0.9977|1.4918|1.0000
BreastCancer|LR|C&W|0.9825|0.9991|0.4157|0.9107
BreastCancer|LR|DeepFool|1.0000|0.9363|0.3159|0.8860
BreastCancer|MLP|Gaussian|0.0965|1.0000|0.8610|1.0000
BreastCancer|MLP|FGSM|0.9912|0.9956|1.4714|1.0000
BreastCancer|MLP|PGD|0.9912|0.9976|1.3779|1.0000
BreastCancer|MLP|BIM|1.0000|0.9921|1.4967|1.0000
BreastCancer|MLP|C&W|0.9035|0.9997|0.4474|0.9223
BreastCancer|MLP|DeepFool|0.9474|0.9676|0.4797|0.8148
WineQuality-White|LR|Gaussian|0.3235|0.9994|0.8094|1.0000
WineQuality-White|LR|FGSM|0.9827|0.9997|0.8930|1.0000
WineQuality-White|LR|PGD|0.9378|0.9997|0.8370|1.0000
WineQuality-White|LR|BIM|0.9827|0.9997|0.8930|1.0000
WineQuality-White|LR|C&W|0.9878|0.9936|0.3592|0.7231
WineQuality-White|LR|DeepFool|1.0000|0.6745|0.3166|0.7265
WineQuality-White|MLP|Gaussian|0.3939|0.9993|0.8239|1.0000
WineQuality-White|MLP|FGSM|1.0000|0.9997|0.8665|1.0000
WineQuality-White|MLP|PGD|1.0000|0.9997|0.7106|1.0000
WineQuality-White|MLP|BIM|1.0000|0.9761|0.7791|1.0000
WineQuality-White|MLP|C&W|1.0000|0.9952|0.1535|0.4265
WineQuality-White|MLP|DeepFool|1.0000|0.7468|0.1251|0.4643
WineQuality-Red|LR|Gaussian|0.4063|0.9965|0.8256|0.9923
WineQuality-Red|LR|FGSM|1.0000|0.9955|0.8850|1.0000
WineQuality-Red|LR|PGD|1.0000|0.9955|0.8296|1.0000
WineQuality-Red|LR|BIM|1.0000|0.9955|0.8850|1.0000
WineQuality-Red|LR|C&W|1.0000|0.9835|0.1703|0.2156
WineQuality-Red|LR|DeepFool|1.0000|0.7188|0.1288|0.2313
WineQuality-Red|MLP|Gaussian|0.4313|0.9960|0.8200|0.9855
WineQuality-Red|MLP|FGSM|1.0000|0.9940|0.8872|1.0000
WineQuality-Red|MLP|PGD|1.0000|0.9991|0.7989|1.0000
WineQuality-Red|MLP|BIM|1.0000|0.9946|0.8605|1.0000
WineQuality-Red|MLP|C&W|1.0000|0.9844|0.1546|0.1969
WineQuality-Red|MLP|DeepFool|1.0000|0.7287|0.1618|0.1563
phoneme|LR|Gaussian|0.3062|1.0000|0.7827|0.9879
phoneme|LR|FGSM|0.6605|1.0000|0.6507|0.7213
phoneme|LR|PGD|0.5449|1.0000|0.5967|0.6078
phoneme|LR|BIM|0.6605|1.0000|0.6507|0.7213
phoneme|LR|C&W|0.2905|0.9178|0.0000|0.0669
phoneme|LR|DeepFool|0.9991|0.7093|0.3903|0.2398
phoneme|MLP|Gaussian|0.3432|1.0000|0.8085|0.9865
phoneme|MLP|FGSM|1.0000|1.0000|0.6562|0.7123
phoneme|MLP|PGD|0.9954|1.0000|0.5568|0.3931
phoneme|MLP|BIM|1.0000|0.9630|0.6144|0.4838
phoneme|MLP|C&W|0.4607|0.9627|0.3044|0.3233
phoneme|MLP|DeepFool|1.0000|0.7872|0.2305|0.0463
jm1|LR|Gaussian|0.1925|0.8952|0.7096|1.0000
jm1|LR|FGSM|0.9573|0.8155|0.6913|1.0000
jm1|LR|PGD|0.9499|0.8165|0.6906|1.0000
jm1|LR|BIM|0.9573|0.8155|0.6913|1.0000
jm1|LR|C&W|0.1925|0.9993|0.0000|0.1551
jm1|LR|DeepFool|0.3436|0.3140|0.2277|0.5160
jm1|MLP|Gaussian|0.6587|0.8882|0.7300|1.0000
jm1|MLP|FGSM|0.9995|0.9534|1.1506|1.0000
jm1|MLP|PGD|0.9995|0.9534|1.1487|1.0000
jm1|MLP|BIM|0.9995|0.9534|1.1505|1.0000
jm1|MLP|C&W|0.4483|0.9999|0.1335|0.6373
jm1|MLP|DeepFool|0.9995|0.7997|0.1679|0.8336
house_16H|LR|Gaussian|0.2967|0.9626|0.7776|1.0000
house_16H|LR|FGSM|0.9952|0.8966|0.9539|1.0000
house_16H|LR|PGD|0.9903|0.8968|0.9142|1.0000
house_16H|LR|BIM|0.9952|0.8966|0.9539|1.0000
house_16H|LR|C&W|0.7369|0.9929|0.3681|0.6498
house_16H|LR|DeepFool|0.9993|0.6018|0.3277|0.7418
house_16H|MLP|Gaussian|0.4742|0.9220|0.7923|1.0000
house_16H|MLP|FGSM|1.0000|0.9472|1.0094|1.0000
house_16H|MLP|PGD|1.0000|0.9299|0.8950|1.0000
house_16H|MLP|BIM|1.0000|0.9163|0.9432|1.0000
house_16H|MLP|C&W|0.9978|0.9964|0.1374|0.3717
house_16H|MLP|DeepFool|1.0000|0.8143|0.0675|0.4237
"""

TABLE_B11 = {}
for _line in _TABLE_B11_TEXT.strip().splitlines():
    _dataset, _model, _attack, _asr, _spar, _l2, _or = _line.split("|")
    TABLE_B11[(_dataset, _model, _attack)] = dict(
        asr=float(_asr), sparsity=float(_spar), l2=float(_l2), outlier_rate=float(_or))


# Figure 7 of the paper: sparsity of the attacks on Adult, split into categorical and numerical features.
# Keyed by (model, attack): (all features, categorical features, numerical features).
FIGURE_7_ADULT_SPARSITY = {
    ("LR", "FGSM"): (0.43, 0.40, 0.93), ("LR", "PGD"): (0.43, 0.40, 0.93), ("LR", "BIM"): (0.43, 0.40, 0.93),
    ("LR", "C&W"): (0.01, 0.00, 0.12), ("LR", "DeepFool"): (0.31, 0.29, 0.74),
    ("MLP", "FGSM"): (0.05, 0.00, 0.87), ("MLP", "PGD"): (0.52, 0.50, 0.78), ("MLP", "BIM"): (0.05, 0.00, 0.87),
    ("MLP", "C&W"): (0.00, 0.00, 0.00), ("MLP", "DeepFool"): (0.03, 0.00, 0.59),
}
