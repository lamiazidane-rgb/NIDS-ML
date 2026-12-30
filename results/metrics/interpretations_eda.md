# Interprétation des graphiques (calculée sur le train)

## 01_classes.png

![01_classes.png](../graphs/01_classes.png)

Normal : 56000 flux (31.94 %) ; malveillant : 119341 flux (68.06 %). La classe majoritaire est « Malveillant (1) ». Prédire toujours cette classe donnerait déjà 68.06 % d'accuracy : il faut donc aussi regarder precision, recall et F1-score.

## 02_categories_attaques.png

![02_categories_attaques.png](../graphs/02_categories_attaques.png)

9 catégories. La plus fréquente est Generic (33.52 % des attaques), la plus rare Worms (0.11 %, soit 130 flux). Les catégories rares risquent d'être moins bien détectées. attack_cat sert à décrire les données, jamais à prédire label.

## 03_importance.png

![03_importance.png](../graphs/03_importance.png)

Les 5 variables les plus informatives sont : sbytes, sttl, dbytes, ct_state_ttl, dttl. L'information mutuelle mesure ce que chaque variable, prise seule, apprend sur la classe (calcul sur 20000 lignes du train). C'est un indice, pas une preuve de causalité ; aucune variable n'est supprimée.

## 04_distributions_numeriques.png

![04_distributions_numeriques.png](../graphs/04_distributions_numeriques.png)

Plus les deux histogrammes sont séparés, plus la variable aide à distinguer les classes. Médianes normal / malveillant — sbytes : 1470 / 200 ; sttl : 31 / 254 ; dbytes : 1112 / 0 ; ct_state_ttl : 0 / 2 ; dttl : 29 / 0 ; rate : 1382 / 1.111e+05.

## 05_boites_a_moustaches.png

![05_boites_a_moustaches.png](../graphs/05_boites_a_moustaches.png)

Les points au-delà des moustaches sont des valeurs extrêmes. La variable la plus asymétrique ici est sbytes (asymétrie 45.3). On ne les supprime pas : en sécurité réseau, une valeur extrême peut justement signaler une attaque.

## 06_proto.png

![06_proto.png](../graphs/06_proto.png)

proto compte 133 modalités. La plus fréquente est « tcp » (45.59 %). Parmi ces 10, la part d'attaques va de 0.00 % (« arp ») à 100.00 % (« unas »).

## 07_service.png

![07_service.png](../graphs/07_service.png)

service compte 13 modalités. La plus fréquente est « - » (53.71 %). Parmi ces 10, la part d'attaques va de 0.84 % (« ssh ») à 100.00 % (« dhcp »). Le tiret « - » signifie service non renseigné.

## 08_state.png

![08_state.png](../graphs/08_state.png)

state compte 9 modalités. La plus fréquente est « INT » (46.92 %). Parmi ces 10, la part d'attaques va de 0.00 % (« ECO ») à 93.05 % (« INT »).

## 09_correlation.png

![09_correlation.png](../graphs/09_correlation.png)

16 paires ont |r| > 0.9, par exemple is_ftp_login/ct_ftp_cmd (1.00), dbytes/dloss (1.00), sbytes/sloss (1.00), swin/dwin (0.99), ct_srv_src/ct_srv_dst (0.98). Variables les plus corrélées à label : sttl (0.69), ct_state_ttl (0.58), dload (-0.39), ct_dst_sport_ltm (0.36), dmean (-0.34). Des variables très corrélées sont redondantes, ce qui rend les coefficients d'une régression logistique moins interprétables. Pearson ne mesure que les liens linéaires.

