# RUGE en Python (PyTorch)

Cette implémentation est développée séparément de `RUGE/` et `RUGE_RotatE/`.
Elle porte les deux modèles RUGE, ComplEx et RotatE, utilise CUDA lorsqu'il est
disponible et conserve les fichiers numériques d'entrée ainsi que les matrices
de sortie Java.

## Installation

Kaggle fournit normalement déjà PyTorch. Depuis la racine du dépôt :

```bash
python -m pip install -e ./RUGE_Python
```

Tests (run from `RUGE_Python/`):

```bash
python -m unittest discover -s tests -v
```

## Entraînement ComplEx avec les règles RUGE

```bash
python -m ruge_python --model complex \
  -train datasets/yago37/train.txt \
  -valid datasets/yago37/valid.txt \
  -test datasets/yago37/test.txt \
  -rule datasets/yago37/groundings.txt \
  -m 37 -n 123189 -k 150 -d 0.003 -c 0.01 -ne 10 \
  -ge 1.0 -gr 0.5 -# 1000 -skip 50 -eval 1000
```

## Entraînement RotatE avec les règles RUGE

```bash
python -m ruge_python --model rotate \
  -train datasets/yago37/train.txt \
  -valid datasets/yago37/valid.txt \
  -test datasets/yago37/test.txt \
  -rule datasets/yago37/groundings.txt \
  -m 37 -n 123189 -k 150 -d 0.003 -c 0.01 -ne 10 \
  -ge 1.0 -gr 0.5 -gamma 12 -# 1000 -skip 50 -eval 1000
```

## Préparer l'expérience FB15K : RUGE simple et règles inverses

Le dossier `datasets/fb15k` contient les triplets texte et les règles, mais pas
encore les mappings numériques ni les groundings. Depuis la racine du dépôt,
convertis les trois partitions puis instancie les règles positives sur le train :

```bash
python -m ruge_python.preprocess convert \
  --entity-map datasets/fb15k/entityid.txt \
  --relation-map datasets/fb15k/relationid.txt \
  --raw-train datasets/fb15k/fb15k_triples.train \
  --raw-valid datasets/fb15k/fb15k_triples.valid \
  --raw-test datasets/fb15k/fb15k_triples.test \
  --train-out datasets/fb15k/train.txt \
  --valid-out datasets/fb15k/valid.txt \
  --test-out datasets/fb15k/test.txt

python -m ruge_python.preprocess ground \
  --relation-map datasets/fb15k/relationid.txt \
  --rules datasets/fb15k/fb15k_rule \
  --train datasets/fb15k/train.txt \
  --output datasets/fb15k/groundings.txt
```

Le jeu FB15K doit donner 14 951 entités, 1 345 relations, 483 142 triplets
d'entraînement, 50 000 de validation et 59 071 de test. Vérifie les compteurs
affichés et examine le rapport des exclusions avant de les utiliser :

```bash
python -m ruge_python.preprocess mine-inverse \
  --relation-map datasets/fb15k/relationid.txt \
  --train datasets/fb15k/train.txt \
  --output datasets/fb15k/inverse_exclusion_report.tsv \
  --min-support 20 --min-confidence 0.8
```

Si les relations retenues sont pertinentes pour cette expérience, génère les
groundings négatifs. Les partitions de validation et de test sont fournies
uniquement pour écarter des cibles négatives qui y sont déjà connues positives :
le trainer refuse les groundings négatifs contradictoires. Elles ne servent pas
de prémisses ni à calculer la confiance. Les autres triplets absents du train
restent des négatifs hypothétiques, pas des faits faux vérifiés.

```bash
python -m ruge_python.preprocess ground-inverse \
  --relation-map datasets/fb15k/relationid.txt \
  --train datasets/fb15k/train.txt \
  --known-positive datasets/fb15k/valid.txt datasets/fb15k/test.txt \
  --output datasets/fb15k/inverse_exclusion_groundings.txt \
  --min-support 20 --min-confidence 0.8
```

Pour une première comparaison contrôlée, entraîne les deux modèles RotatE avec
les mêmes paramètres et la même graine : le modèle simple utilise les règles
positives; le modèle inverse ajoute les exclusions. Gamma 40 sert ici de valeur
initiale, pas de valeur optimale démontrée pour FB15K.

```bash
python -m ruge_python --model rotate \
  -train datasets/fb15k/train.txt -valid datasets/fb15k/valid.txt \
  -test datasets/fb15k/test.txt \
  -rule datasets/fb15k/groundings.txt \
  -m 1345 -n 14951 -k 150 -d 0.003 -c 0.01 -ne 10 \
  -ge 0.5 -gr 0.5 -gamma 40 -# 1000 -skip 50 -eval 1000 \
  --seed 123 --output output/fb15k/simple

python -m ruge_python --model rotate \
  -train datasets/fb15k/train.txt -valid datasets/fb15k/valid.txt \
  -test datasets/fb15k/test.txt \
  -rule datasets/fb15k/groundings.txt \
  --negative-rule datasets/fb15k/inverse_exclusion_groundings.txt \
  -m 1345 -n 14951 -k 150 -d 0.003 -c 0.01 -ne 10 \
  --exclusion-weight 1.0 \
  -ge 0.5 -gr 0.5 -gamma 40 -# 1000 -skip 50 -eval 1000 \
  --seed 123 --output output/fb15k/inverse
```

Pour entraîner avec les positifs de `train.txt` et les seules exclusions, sans
règles positives ni négatifs aléatoires, omets `-rule` et utilise `-ne 0` :

```bash
python -m ruge_python --model rotate \
  -train datasets/fb15k/train.txt -valid datasets/fb15k/valid.txt \
  -test datasets/fb15k/test.txt \
  --negative-rule datasets/fb15k/inverse_exclusion_groundings.txt \
  -m 1345 -n 14951 -k 150 -d 0.003 -c 0.01 -ne 0 \
  --exclusion-weight 1.0 \
  -ge 0.5 -gr 0.5 -gamma 40 -# 1000 -skip 50 -eval 1000 \
  --seed 123 --output output/fb15k/positive_with_exclusions
```

Avec `-ne 0`, les positifs de `train.txt` sont optimisés dans la perte supervisée
et les cibles des groundings négatifs dans une perte d'exclusion distincte,
pondérée par leur confiance. Chaque grounding est utilisé une fois par époque;
les exclusions ne sont ni répétées ni mélangées aux positifs. `--exclusion-weight`
pondère cette perte indépendamment de `-c`, qui contrôle les règles positives.
Compare plusieurs valeurs de ce poids sur la validation (par exemple 0.1, 0.3 et
1.0), en gardant les autres paramètres identiques. Les exclusions doivent rester
dans leur fichier de groundings, pas être ajoutées à `train.txt`.

Enfin, évalue chaque meilleur checkpoint sur le même test filtré :

```bash
python -m ruge_python.evaluate --model rotate \
  --checkpoint output/fb15k/simple/ruge_python_best.pt \
  -train datasets/fb15k/train.txt -valid datasets/fb15k/valid.txt \
  -test datasets/fb15k/test.txt -m 1345 -n 14951 -k 150

python -m ruge_python.evaluate --model rotate \
  --checkpoint output/fb15k/inverse/ruge_python_best.pt \
  -train datasets/fb15k/train.txt -valid datasets/fb15k/valid.txt \
  -test datasets/fb15k/test.txt -m 1345 -n 14951 -k 150
```

Le critère de sélection du checkpoint reste le MRR de validation. `-eval 1000`
limite chaque validation d'entraînement à 1 000 triplets; pour la sélection
finale, augmente cette valeur ou valide sur toute la partition. Garde les
sorties séparées afin de ne pas écraser les modèles YAGO37.

`--device auto` sélectionne CUDA si disponible, sinon le CPU. `--precision
float64` est le défaut pour se rapprocher des calculs Java en double précision;
`--precision float32` permet un entraînement GPU plus rapide.

L'entraînement affiche une barre `tqdm` mise à jour à chaque mini-batch, et les
évaluations de validation et de test affichent leur progression par triplet.
Les barres indiquent le temps écoulé et une estimation du temps restant.

Les matrices sont écrites dans le format texte de Java, avec les noms
`MatrixE.real.best`, `MatrixE.imag.best`, et les matrices de relation propres à
chaque modèle. Un checkpoint PyTorch est aussi enregistré sous
`ruge_python_best.pt`.

## Évaluation filtrée sur le test

Après installation, un checkpoint PyTorch peut être évalué ainsi :

```bash
python -m ruge_python.evaluate --model rotate \
  --checkpoint ruge_python_best.pt \
  -train datasets/yago37/train.txt \
  -valid datasets/yago37/valid.txt \
  -test datasets/yago37/test.txt -m 37 -n 123189 -k 150

python -m ruge_python.evaluate --model rotate \
  --checkpoint ruge_python_best.pt \
  -train datasets/yago37/train.txt \
  -valid datasets/yago37/valid.txt \
  -test datasets/yago37/test.txt -m 37 -n 123189 -k 150 \
  --role-filter
```

`--role-filter` restreint les candidats sujets aux entités observées comme
sujets dans le train et les candidats objets à celles observées comme objets.
Les groupes sont globaux et peuvent se chevaucher. L'entraînement ne change pas.
Les directions dont la cible n'appartient pas au groupe correspondant sont
omises; la couverture affichée permet d'interpréter le MRR et les Hits obtenus.
Compare cette évaluation à la même commande sans `--role-filter`.

Pour lire les fichiers texte compatibles avec Java, remplace `--checkpoint`
par `--matrix-dir .` et précise `-gamma 12` pour RotatE.

## Produire des prédictions top-K

Pour compléter un sujet et une relation avec les objets les mieux classés :

```bash
python -m ruge_python.predict \
  --checkpoint ruge_python_best.pt \
  --entity-map datasets/yago37/entityid.txt \
  --relation-map datasets/yago37/relationid.txt \
  --train datasets/yago37/train.txt \
  --subject "<Ibrahim_Sekagya>" \
  --relation "<playsFor>" \
  --top-k 10
```

Pour compléter une relation et un objet avec les sujets les mieux classés,
remplace `--subject` par `--object "<nom-de-l-entite>"`. Les faits déjà présents
dans le train sont filtrés. Les scores servent à classer les candidats; ce ne
sont pas des probabilités. Les triplets retournés pourront ensuite être fournis
à l'étape d'explication par règles.

Ajoute `--candidate "<nom-de-l-entite>"` pour afficher aussi le rang filtré
et le score d'un candidat précis, même s'il n'est pas dans le top-K. Cela permet
de comparer le même triplet avec deux checkpoints, par exemple avec et sans
groundings de règles négatives.

## Comparer et expliquer les prédictions

La commande suivante compare les top-10 des checkpoints simple et avec règles.
Pour chaque candidat, elle affiche les rangs et scores des deux modèles ainsi
que les groundings positifs ou négatifs dont toutes les prémisses sont dans le
train. `--candidate` ajoute un triplet précis même s'il est hors du top-10.

```bash
python -m ruge_python.explain \
  --simple-checkpoint output/simple/ruge_python_best.pt \
  --rule-checkpoint output/inverse_rule/ruge_python_best.pt \
  --entity-map datasets/yago37/entityid.txt \
  --relation-map datasets/yago37/relationid.txt \
  --train datasets/yago37/train.txt \
  --positive-groundings datasets/yago37/groundings.txt \
  --negative-groundings datasets/yago37/inverse_exclusion_groundings.txt \
  --subject "<CS_Sedan_Ardennes>" \
  --relation "<playsFor>" \
  --candidate "<Matthieu_Bochu>" \
  --top-k 10
```

Les checkpoints doivent avoir le même type de modèle, les mêmes dimensions et
le même gamma. Les scores ne sont pas des probabilités. Une absence de grounding
correspondant est signalée comme telle; aucune justification n'est inventée.

Pour mesurer la couverture sur un échantillon reproductible de requêtes du test,
remplace `--subject`, `--relation` et `--candidate` par :

```bash
--sample-test-queries datasets/yago37/test.txt --query-count 20 --seed 123
```

Pour traiter toutes les paires sujet-relation uniques du test sans imprimer le
détail de chaque requête, utilise plutôt :

```bash
--sample-test-queries datasets/yago37/test.txt --all-test-queries --summary-only
```

Le programme utilise les paires sujet-relation du test pour choisir les
requêtes et les objets test comme réponses de référence, mais n'utilise que les
faits du train comme prémisses. En mode détaillé, il affiche les rangs et les
preuves; en mode résumé, il donne la couverture par les groundings positifs et
négatifs, ainsi que les résultats par relation. Le Hits@K affiché est un
diagnostic avec filtrage des seuls faits du train; il ne remplace pas
l'évaluation filtrée officielle du test. Le traitement complet peut être long;
le mode résumé évite une sortie textuelle massive. Les réponses test servent à
l'évaluation, jamais comme preuves.

## Prétraitement

Les commandes Python `convert` et `ground` remplacent les deux utilitaires Java.
Les fichiers de mapping existants sont réutilisés pour ne pas renuméroter les
entités et relations :

```bash
python -m ruge_python.preprocess convert \
  --entity-map datasets/yago37/entityid.txt \
  --relation-map datasets/yago37/relationid.txt \
  --raw-train datasets/yago37/yago37_triples.train \
  --raw-valid datasets/yago37/yago37_triples.valid \
  --raw-test datasets/yago37/yago37_triples.test \
  --train-out datasets/yago37/train.txt \
  --valid-out datasets/yago37/valid.txt \
  --test-out datasets/yago37/test.txt

python -m ruge_python.preprocess ground \
  --relation-map datasets/yago37/relationid.txt \
  --rules datasets/yago37/yago37_rule \
  --train datasets/yago37/train.txt \
  --output datasets/yago37/groundings.txt
```

Sans fichiers de mapping existants, la conversion crée des IDs déterministes
triés. Cette situation ne reproduit pas l'ordre non spécifié des `HashMap`
Java; les mappings existants sont donc à conserver pour des comparaisons.

Les groundings historiques, sans marqueur de polarité, sont lus comme positifs.
Le chargeur accepte aussi des lignes où `positive` ou `negative` suit l'index
`unseen`, par exemple `2 negative (0 1 2) (2 0 1) 0.9`. À cette étape, le
trainer réduit la probabilité courante d'une cible négative finale de
`rule_weight × confidence × probabilité(prémisses)`, puis borne le résultat
entre 0 et 1. Une cible déjà connue positive dans train, validation ou test
provoque une erreur au lieu d'être entraînée avec une étiquette contradictoire.
Après audit des groundings, ajoute `--negative-rule
datasets/yago37/inverse_exclusion_groundings.txt` à la commande d'entraînement
pour les charger en plus du fichier donné par `-rule`.

Pour auditer les candidats de règle inverse `r(x,y) ⇒ ¬r(y,x)` à partir du
train, sans les appliquer à l'entraînement :

```bash
python -m ruge_python.preprocess mine-inverse \
  --relation-map datasets/yago37/relationid.txt \
  --train datasets/yago37/train.txt \
  --output datasets/yago37/inverse_exclusion_report.tsv \
  --min-support 20 --min-confidence 0.8
```

Le rapport contient toutes les relations et indique celles qui passent les
seuils. La confiance lissée utilise `((support - violations) + 1) /
(support + 2)`. Elle mesure la cohérence observée dans le train, pas la
probabilité que les triplets absents soient réellement faux.

Pour l'expérience initiale, les groundings de toutes les relations qui passent
les seuils sont écrits séparément. Les positifs connus fournis sont exclus des
cibles négatives; la confiance, elle, est toujours calculée uniquement sur le
train. Cela inclut notamment `hasGender`; `--relation` peut servir plus tard à
limiter l'expérience à une sélection de relations :

```bash
python -m ruge_python.preprocess ground-inverse \
  --relation-map datasets/yago37/relationid.txt \
  --train datasets/yago37/train.txt \
  --known-positive datasets/yago37/valid.txt datasets/yago37/test.txt \
  --output datasets/yago37/inverse_exclusion_groundings.txt \
  --min-support 20 --min-confidence 0.8
```

Sans `--relation`, toutes les relations retenues par les seuils sont générées.
Répéter `--relation "<nom>"` pour limiter les groundings à plusieurs relations.

Le fichier généré peut être fourni au trainer avec `--negative-rule`, en plus
des règles positives passées à `-rule`. Il faut d'abord examiner le rapport et
les groundings générés.
