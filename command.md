
## Exécution machine
1. Lancement de l'environement virtuel `.\.venv\Scripts\Activate.ps1` si non, créer un environement virtuel `python -m venv .venv`
2. Lancement du programme
`python -m ruge_python --model rotate -train ..\datasets\fb15k\train.txt -valid ..\datasets\fb15k\valid.txt -test ..\datasets\fb15k\test.txt -rule ..\datasets\fb15k\groundings.txt --negative-rule ..\datasets\fb15k\fb15k_neg_groundings.txt -m 1345 -n 14951 -k 200 -d 0.01 -c 0.01 -ne 10 --exclusion-weight 0.1 -ge 0.5 -gr 0.5 -gamma 40 '-#' 1000 -skip 100 -eval 1000 --seed 123 --device cuda --output output\fb15k\rotate_neg_rule`