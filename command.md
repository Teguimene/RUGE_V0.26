
## Exécution machine
1. Lancement de l'environement virtuel `.\.venv\Scripts\Activate.ps1` si non, créer un environement virtuel `python -m venv .venv`

2. Lancement sans règles négatives
# complex model
`python -m ruge_python --model complex -train ..\datasets\yago37\train.txt -valid ..\datasets\yago37\valid.txt -test ..\datasets\yago37\test.txt -rule ..\datasets\yago37\groundings.txt -m 37 -n 123189 -k 150 -d 0.003 -c 0.01 -ne 10 -ge 1.0 -gr 0.5 '-#' 1000 -skip 50 -eval 1000 --seed 123 --device cuda --output output\yago37\complex_positive_rules_only`


`python -m ruge_python.evaluate --model complex -train ..\datasets\yago37\train.txt -valid ..\datasets\yago37\valid.txt -test ..\datasets\yago37\test.txt -m 37 -n 123189 -k 150 --checkpoint output\yago37\complex_positive_rules_only\ruge_python_best.pt --device cuda`

# rotate model
- Yago37
`python -m ruge_python --model rotate -train ..\datasets\yago37\train.txt -valid ..\datasets\yago37\valid.txt -test ..\datasets\yago37\test.txt -rule ..\datasets\yago37\groundings.txt -m 37 -n 123189 -k 200 -d 0.01 -c 0.01 -ne 10 -ge 0.5 -gr 0.5 -gamma 40 '-#' 1000 -skip 50 -eval 1000 --seed 123 --device cuda --output output\yago37\rotate_positive_rules_only`

2. Lancement du programme avec règles négatives
# complex model

# rotate model
- fb15k
`python -m ruge_python --model rotate -train ..\datasets\fb15k\train.txt -valid ..\datasets\fb15k\valid.txt -test ..\datasets\fb15k\test.txt -rule ..\datasets\fb15k\groundings.txt --negative-rule ..\datasets\fb15k\fb15k_neg_groundings.txt -m 1345 -n 14951 -k 200 -d 0.01 -c 0.01 -ne 10 --exclusion-weight 0.1 -ge 0.5 -gr 0.5 -gamma 40 '-#' 1000 -skip 100 -eval 1000 --seed 123 --device cuda --output output\fb15k\rotate_neg_rule`

- Yago37
`python -m ruge_python --model rotate -train ..\datasets\yago37\train.txt -valid ..\datasets\yago37\valid.txt -test ..\datasets\yago37\test.txt -rule ..\datasets\yago37\groundings.txt --negative-rule ..\datasets\yago37\yago37_neg_groundings.txt -m 37 -n 123189 -k 200 -d 0.01 -c 0.01 -ne 10 --exclusion-weight 0.1 -ge 0.5 -gr 0.5 -gamma 40 '-#' 1000 -skip 100 -eval 1000 --seed 123 --device cuda --output output\yago37\rotate_neg_rule`